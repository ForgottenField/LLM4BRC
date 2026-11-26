"""Structured per-module timing and input logging for pipeline experiments."""

from __future__ import annotations

import json
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from pipeline.io import write_json_atomic


@dataclass
class StageProfile:
    """One completed module measurement."""

    run_id: str
    report: str
    project: str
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
            "run_id": self.run_id,
            "report": self.report,
            "project": self.project,
            "stage": self.stage,
            "module": self.module,
            "status": self.status,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "started_at_utc": self.started_at_utc,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "error": self.error or None,
        }


class _Measurement:
    def __init__(self) -> None:
        self.outputs: dict[str, Any] = {}

    def set_output(self, **values: Any) -> None:
        self.outputs.update(values)


class StageProfiler:
    """Write module timings to JSONL, console, and a summary JSON."""

    def __init__(
        self,
        log_path: str | Path,
        *,
        summary_path: str | Path | None = None,
        run_id: str | None = None,
        echo: bool = True,
        load_existing: bool = False,
    ) -> None:
        self.log_path = Path(log_path).resolve()
        self.summary_path = (
            Path(summary_path).resolve()
            if summary_path is not None
            else self.log_path.with_suffix(".summary.json")
        )
        self.run_id = run_id or datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ",
        )
        self.echo = echo
        self.records: list[StageProfile] = (
            self._load_records() if load_existing else []
        )

    @contextmanager
    def measure(
        self,
        *,
        stage: str,
        module: str,
        report: str,
        project: str,
        inputs: dict[str, Any] | None = None,
    ) -> Iterator[_Measurement]:
        measurement = _Measurement()
        started_utc = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        status = "ok"
        error = ""
        try:
            yield measurement
        except Exception as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record = StageProfile(
                run_id=self.run_id,
                report=report,
                project=project,
                stage=stage,
                module=module,
                status=status,
                elapsed_ms=elapsed_ms,
                started_at_utc=started_utc,
                inputs=_jsonable(inputs or {}),
                outputs=_jsonable(measurement.outputs),
                error=error,
            )
            self.records.append(record)
            self._write_record(record)
            if self.echo:
                print(
                    f"[PROFILE] stage={stage} module={module} "
                    f"report={report} status={status} "
                    f"elapsed={elapsed_ms / 1000.0:.3f}s "
                    f"inputs={json.dumps(record.inputs, sort_keys=True)} "
                    f"outputs={json.dumps(record.outputs, sort_keys=True)}"
                    + (f" error={error}" if error else "")
                )

    def write_summary(self) -> dict[str, Any]:
        grouped: dict[tuple[str, str], list[StageProfile]] = {}
        for record in self.records:
            grouped.setdefault((record.stage, record.module), []).append(record)
        modules = []
        for (stage, module), records in sorted(grouped.items()):
            durations = sorted(record.elapsed_ms for record in records)
            modules.append({
                "stage": stage,
                "module": module,
                "count": len(records),
                "errors": sum(record.status == "error" for record in records),
                "total_ms": round(sum(durations), 3),
                "mean_ms": round(statistics.mean(durations), 3),
                "p50_ms": round(_percentile(durations, 0.50), 3),
                "p95_ms": round(_percentile(durations, 0.95), 3),
                "max_ms": round(max(durations), 3),
            })
        summary = {
            "run_id": self.run_id,
            "record_count": len(self.records),
            "modules": modules,
            "slowest": [
                record.to_dict()
                for record in sorted(
                    self.records,
                    key=lambda item: item.elapsed_ms,
                    reverse=True,
                )[:50]
            ],
        }
        write_json_atomic(self.summary_path, summary)
        return summary

    def _write_record(self, record: StageProfile) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(
                record.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
            ))
            stream.write("\n")

    def _load_records(self) -> list[StageProfile]:
        if not self.log_path.is_file():
            return []
        records: list[StageProfile] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                records.append(StageProfile(
                    run_id=str(data.get("run_id", "")),
                    report=str(data.get("report", "")),
                    project=str(data.get("project", "")),
                    stage=str(data.get("stage", "")),
                    module=str(data.get("module", "")),
                    status=str(data.get("status", "ok")),
                    elapsed_ms=float(data.get("elapsed_ms", 0.0)),
                    started_at_utc=str(data.get("started_at_utc", "")),
                    inputs=dict(data.get("inputs") or {}),
                    outputs=dict(data.get("outputs") or {}),
                    error=str(data.get("error") or ""),
                ))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        return records


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    position = (len(values) - 1) * fraction
    low = int(position)
    high = min(len(values) - 1, low + 1)
    if low == high:
        return values[low]
    weight = position - low
    return values[low] * (1 - weight) + values[high] * weight


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): _jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    return str(value)


__all__ = ["StageProfile", "StageProfiler"]
