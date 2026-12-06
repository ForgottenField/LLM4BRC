"""Tests for the optional post-Stage-5 PoC helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from pipeline.optional_poc import (
    poc_enabled,
    run_optional_poc_verification,
)


class _Completed:
    def model_dump(self, mode="python"):
        del mode
        return {
            "completed_steps": [],
            "final_path_summary": "test path",
            "preconditions": [],
            "concretized_values": {},
        }


class _Analyzer:
    def analyze_report_view(self, parsed_report, report_ref=None):
        del parsed_report, report_ref
        return "analysis"

    def complete_constraints(self, analysis, selected_branches=None):
        del analysis
        assert selected_branches
        return _Completed()

    def generate_poc(self, completed, analysis, selected_branches=None):
        del completed, analysis
        assert selected_branches
        return "int main() { return 1; }\n"


class _Verifier:
    def __init__(self, analyzer):
        self.analyzer = analyzer

    def verify_with_feedback(
        self,
        code,
        completed,
        analysis,
        *,
        max_rounds,
        selected_branches,
    ):
        del completed, analysis, max_rounds, selected_branches
        return {
            "triggered": True,
            "conclusion": "tp",
            "final_reason": "simulated trigger",
            "rounds": [{
                "round": 1,
                "poc_code": code + "// refined\n",
            }],
        }


def test_optional_poc_is_default_off() -> None:
    assert poc_enabled(SimpleNamespace()) is False
    assert poc_enabled(SimpleNamespace(generate_poc=True)) is True


def test_optional_poc_is_advisory_and_saves_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "pipeline.optional_poc.SimulationVerifier",
        _Verifier,
    )
    path = SimpleNamespace(
        path_constraints=({
            "line": 10,
            "condition": "x > 0",
            "outcome": "T",
        },),
        witness_outcomes={"branch": "T"},
    )
    stage5 = SimpleNamespace(
        plan=SimpleNamespace(selected_paths=(path,)),
    )
    report_ref = SimpleNamespace(path=tmp_path / "report-test.html")

    result = run_optional_poc_verification(
        _Analyzer(),
        object(),
        tmp_path,
        stage5,
        report_ref=report_ref,
        poc_output_dir=tmp_path / "pocs",
    )

    assert result["advisory_only"] is True
    assert result["verdict_unchanged"] is True
    assert result["stage5_verdict"] == "TP"
    assert result["triggered"] is True
    assert Path(result["poc_path"]).is_file()
    assert Path(result["poc_path"]).read_text().endswith("// refined\n")
