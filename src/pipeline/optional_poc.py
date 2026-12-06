"""Optional PoC generation and simulation after a Stage 5 TP verdict.

This module is deliberately outside the verdict pipeline. The Stage 1-5
result is authoritative; PoC output is retained only as debugging evidence and
never changes the TP/FP/UNKNOWN classification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from poc.simulation import SimulationVerifier


def run_optional_poc_verification(
    analyzer,
    parsed_report,
    source_root: Path,
    stage5_analysis,
    *,
    report_ref,
    poc_output_dir: str | Path,
    max_rounds: int = 3,
) -> dict[str, Any]:
    """Generate and simulate a PoC for a Stage 5 TP result."""
    selections = _stage5_selections(stage5_analysis)
    analysis = analyzer.analyze_report_view(
        parsed_report,
        report_ref=report_ref,
    )
    completed = analyzer.complete_constraints(
        analysis,
        selected_branches=selections,
    )
    code = analyzer.generate_poc(
        completed,
        analysis,
        selected_branches=selections,
    )

    poc_dir = Path(poc_output_dir)
    poc_dir.mkdir(parents=True, exist_ok=True)
    report_stem = _report_stem(report_ref)
    canonical_path = poc_dir / f"poc_{report_stem}.cpp"
    if code.strip():
        canonical_path.write_text(code, encoding="utf-8")

    simulation = None
    if code.strip():
        simulation = SimulationVerifier(analyzer).verify_with_feedback(
            code,
            completed,
            analysis,
            max_rounds=max(1, int(max_rounds)),
            selected_branches=selections,
        )
        for round_result in simulation.get("rounds", ()):
            round_code = str(round_result.get("poc_code") or "")
            round_number = int(round_result.get("round", 0) or 0)
            round_path = (
                poc_dir
                / f"poc_{report_stem}_round_{round_number}.cpp"
            )
            if round_code.strip():
                round_path.write_text(round_code, encoding="utf-8")
            round_result["poc_path"] = str(round_path)
        rounds = simulation.get("rounds") or ()
        if rounds:
            final_code = str(rounds[-1].get("poc_code") or "")
            if final_code.strip():
                code = final_code
                canonical_path.write_text(code, encoding="utf-8")

    return {
        "enabled": True,
        "advisory_only": True,
        "verdict_unchanged": True,
        "stage5_verdict": "TP",
        "poc_output_dir": str(poc_dir),
        "poc_path": str(canonical_path) if code.strip() else None,
        "poc_code": code,
        "poc_code_lines": len(code.splitlines()),
        "selected_branch_count": len(selections),
        "completed_path": completed.model_dump(mode="json"),
        "simulation": simulation,
        "conclusion": (
            simulation.get("conclusion") if simulation is not None else None
        ),
        "triggered": (
            bool(simulation.get("triggered")) if simulation is not None else None
        ),
        "reason": (
            simulation.get("final_reason")
            if simulation is not None else
            "PoC generation returned no source code"
        ),
    }


def _stage5_selections(stage5_analysis) -> list[dict[str, Any]]:
    """Project Stage 5 paths into the legacy per-segment branch format."""
    selections: list[dict[str, Any]] = []
    plan = getattr(stage5_analysis, "plan", None)
    paths = tuple(getattr(plan, "selected_paths", ()) or ())
    for index, path in enumerate(paths, 1):
        decisions = [
            {
                "line": int(item.get("line", 0) or 0),
                "condition": str(item.get("condition") or ""),
                "branch_taken": str(item.get("outcome") or "") == "T",
            }
            for item in getattr(path, "path_constraints", ()) or ()
            if str(item.get("outcome") or "") in {"T", "F"}
        ]
        selections.append({
            "segment_index": index,
            "branch_decisions": decisions,
            "established_state": _established_state(path),
        })
    return selections


def _established_state(path) -> str:
    witness = getattr(path, "witness_outcomes", {}) or {}
    return "; ".join(
        f"{branch}={outcome}"
        for branch, outcome in witness.items()
    )


def _report_stem(report_ref) -> str:
    path = getattr(report_ref, "path", report_ref)
    return Path(path).stem.removeprefix("report-")


def poc_enabled(args) -> bool:
    return bool(getattr(args, "generate_poc", False))


__all__ = ["poc_enabled", "run_optional_poc_verification"]
