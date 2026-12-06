"""Tests for Stage 1-5 timing and token monitoring."""

from __future__ import annotations

from llm_client.base import LLMRequest, LLMResponse
from pipeline.monitoring import ExecutionMonitor


class _Provider:
    config = object()

    def send(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content="answer",
            model=request.model,
            provider="test",
            usage={
                "prompt_tokens": 11,
                "completion_tokens": 7,
            },
            response_time=0.01,
            reasoning_chars=5,
            finish_reason="stop",
        )


def test_monitor_records_stage_time_and_llm_usage() -> None:
    monitor = ExecutionMonitor()
    provider = monitor.wrap_provider(_Provider())

    with monitor.measure(stage="7", module="solve") as measurement:
        response = provider.send(LLMRequest(
            prompt="prompt",
            model="test-model",
            max_tokens=32,
        ))
        measurement.set_output(status="ok")

    payload = monitor.to_dict()

    assert response.content == "answer"
    assert payload["stage_totals_ms"]["7"] >= 0
    assert payload["llm"]["call_count"] == 1
    assert payload["llm"]["prompt_tokens"] == 11
    assert payload["llm"]["completion_tokens"] == 7
    assert payload["llm"]["total_tokens"] == 18
    assert payload["llm"]["by_stage"]["7"]["calls"] == 1
    assert payload["llm"]["calls"][0]["provider"] == "test"
    assert payload["llm"]["calls"][0]["reasoning_chars"] == 5


def test_monitor_records_failed_llm_call_without_tokens() -> None:
    class _FailingProvider:
        config = object()

        def send(self, request: LLMRequest):
            del request
            raise RuntimeError("network down")

    monitor = ExecutionMonitor()
    provider = monitor.wrap_provider(_FailingProvider())

    try:
        with monitor.measure(stage="4", module="solve"):
            provider.send(LLMRequest(
                prompt="prompt",
                model="test-model",
            ))
    except RuntimeError:
        pass

    payload = monitor.to_dict()
    call = payload["llm"]["calls"][0]

    assert call["status"] == "error"
    assert call["total_tokens"] == 0
    assert "network down" in call["error"]
    assert payload["stage_timings"][0]["status"] == "error"
