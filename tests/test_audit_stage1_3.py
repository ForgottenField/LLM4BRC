"""Tests for the Stage 1-3 audit runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_audit_module():
    path = Path(__file__).resolve().parents[1] / "tools" / "audit_stage1_3.py"
    spec = importlib.util.spec_from_file_location("audit_stage1_3", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_deduplicate_results_keeps_latest_record() -> None:
    audit = _load_audit_module()
    results = [
        {"report": "report-a", "status": "error"},
        {"report": "report-b", "status": "ok"},
        {"report": "report-a", "status": "ok"},
    ]

    deduplicated = audit._deduplicate_results(results)

    assert [result["report"] for result in deduplicated] == [
        "report-a",
        "report-b",
    ]
    assert deduplicated[0]["status"] == "ok"
