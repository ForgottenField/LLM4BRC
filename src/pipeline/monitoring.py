"""Per-stage timing and LLM token accounting for the Stage 1-5 runner."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

from llm_client.base import LLMRequest


@dataclass
class StageMeasurement:
    outputs: dict[str, Any] = field(default_factory=dict)

    def set_output(self, **values: Any) -> None:
        self.outputs.update(values)


@dataclass(frozen=True)
class StageTiming:
    stage: str
    module: str
    status: str
    elapsed_ms: float
    started_at_utc: str
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "module": self.module,
            "status": self.status,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "started_at_utc": self.started_at_utc,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "error": self.error or None,
        }


@dataclass(frozen=True)
class LLMCallMetric:
    sequence: int
    stage: str
    module: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_chars: int
    completion_chars: int
    reasoning_chars: int
    response_time_sec: float
    finish_reason: str
    status: str = "ok"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "stage": self.stage,
            "module": self.module,
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "prompt_chars": self.prompt_chars,
            "completion_chars": self.completion_chars,
            "reasoning_chars": self.reasoning_chars,
            "response_time_sec": round(self.response_time_sec, 3),
            "finish_reason": self.finish_reason,
            "status": self.status,
            "error": self.error or None,
        }


class ExecutionMonitor:
    """Record stage timings and provider usage for one report."""

    def __init__(self) -> None:
        self.stage_timings: list[StageTiming] = []
        self.llm_calls: list[LLMCallMetric] = []
        self._stage_stack: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    @contextmanager
    def measure(
        self,
        *,
        stage: str,
        module: str,
        inputs: dict[str, Any] | None = None,
    ) -> Iterator[StageMeasurement]:
        measurement = StageMeasurement()
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        status = "ok"
        error = ""
        with self._lock:
            self._stage_stack.append((stage, module))
        try:
            yield measurement
        except Exception as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            with self._lock:
                self._stage_stack.pop()
                self.stage_timings.append(StageTiming(
                    stage=stage,
                    module=module,
                    status=status,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    started_at_utc=started_at,
                    inputs=dict(inputs or {}),
                    outputs=dict(measurement.outputs),
                    error=error,
                ))

    @property
    def current_stage(self) -> tuple[str, str]:
        with self._lock:
            return (
                self._stage_stack[-1]
                if self._stage_stack else ("0", "setup")
            )

    def wrap_provider(self, provider):
        return _MeteredProvider(provider, self) if provider is not None else None

    def record_llm_call(
        self,
        *,
        request: LLMRequest,
        response=None,
        elapsed: float,
        error: Exception | None = None,
    ) -> None:
        usage = getattr(response, "usage", None) or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        messages = request.normalized_messages()
        prompt_chars = sum(
            len(str(message.get("content", "")))
            for message in messages
        )
        content = str(getattr(response, "content", "") or "")
        with self._lock:
            stage, module = (
                self._stage_stack[-1]
                if self._stage_stack else ("0", "setup")
            )
            self.llm_calls.append(LLMCallMetric(
                sequence=len(self.llm_calls) + 1,
                stage=stage,
                module=module,
                provider=str(getattr(response, "provider", "") or ""),
                model=str(
                    getattr(response, "model", "")
                    or request.model
                    or ""
                ),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                prompt_chars=prompt_chars,
                completion_chars=len(content),
                reasoning_chars=int(
                    getattr(response, "reasoning_chars", 0) or 0
                )
                if response is not None else 0,
                response_time_sec=elapsed,
                finish_reason=str(
                    getattr(response, "finish_reason", "") or ""
                ),
                status="error" if error is not None else "ok",
                error=(
                    f"{type(error).__name__}: {error}"
                    if error is not None else ""
                ),
            ))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            stage_timings = tuple(self.stage_timings)
            llm_calls = tuple(self.llm_calls)
        stage_totals: dict[str, float] = {}
        for record in stage_timings:
            stage_totals[record.stage] = (
                stage_totals.get(record.stage, 0.0)
                + record.elapsed_ms
            )
        token_by_stage: dict[str, dict[str, int]] = {}
        for call in llm_calls:
            slot = token_by_stage.setdefault(call.stage, {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            })
            slot["calls"] += 1
            slot["prompt_tokens"] += call.prompt_tokens
            slot["completion_tokens"] += call.completion_tokens
            slot["total_tokens"] += call.total_tokens
        return {
            "stage_totals_ms": {
                stage: round(elapsed, 3)
                for stage, elapsed in sorted(stage_totals.items())
            },
            "stage_timings": [
                record.to_dict() for record in stage_timings
            ],
            "llm": {
                "call_count": len(llm_calls),
                "prompt_tokens": sum(
                    call.prompt_tokens for call in llm_calls
                ),
                "completion_tokens": sum(
                    call.completion_tokens for call in llm_calls
                ),
                "total_tokens": sum(
                    call.total_tokens for call in llm_calls
                ),
                "by_stage": token_by_stage,
                "calls": [call.to_dict() for call in llm_calls],
            },
        }


class _MeteredProvider:
    """Transparent provider proxy that records response usage."""

    def __init__(self, provider, monitor: ExecutionMonitor) -> None:
        self._provider = provider
        self._monitor = monitor

    @property
    def config(self):
        return self._provider.config

    def send(self, request: LLMRequest):
        started = time.perf_counter()
        try:
            response = self._provider.send(request)
        except Exception as exc:
            self._monitor.record_llm_call(
                request=request,
                elapsed=time.perf_counter() - started,
                error=exc,
            )
            raise
        self._monitor.record_llm_call(
            request=request,
            response=response,
            elapsed=time.perf_counter() - started,
        )
        return response

    def __getattr__(self, name: str):
        return getattr(self._provider, name)


__all__ = [
    "ExecutionMonitor",
    "LLMCallMetric",
    "StageMeasurement",
    "StageTiming",
]
