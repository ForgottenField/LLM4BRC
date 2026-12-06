"""Export method-level evidence for LLM4SA cases resolved by LLM4BRC."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_COMPARISON = (
    REPO_ROOT / "results" / "CSA_Tool_Comparison_projected.csv"
)
DEFAULT_RESULTS = REPO_ROOT / "results" / "CSA_Report_Results_projected.csv"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "CSA_Method_Evidence.csv"

FIELDNAMES = [
    "project",
    "report_id",
    "ground_truth",
    "llm4sa_prediction",
    "llm4sa_failure",
    "llm4brc_evidence_kind",
    "llm4brc_measured_verdict",
    "llm4brc_projected_verdict",
    "backward_caller_count",
    "backward_entry_precondition_count",
    "unknown_branch_count",
    "required_callee_count",
    "explored_callee_count",
    "callee_coverage",
    "expanded_source_count",
    "external_contract_count",
    "folded_contract_count",
    "unknown_boundary_count",
    "candidate_path_count",
    "feasible_path_count",
    "structurally_infeasible_count",
    "semantically_infeasible_count",
    "conclusive_bug_path_count",
    "conclusive_no_bug_path_count",
    "unknown_path_count",
    "constraint_conflict_count",
    "method_evidence",
    "verdict_reason",
    "evidence_reason",
    "result_json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comparison = _read_csv(args.comparison)
    results = {
        (row["project"], row["report_id"]): row
        for row in _read_csv(args.results)
        if row.get("report_id") != "OVERALL_METRICS"
    }
    selected = [
        row
        for row in comparison
        if (
            row.get("llm4sa_correct_on_current_gt") != "yes"
            and row.get("our_projected_evaluation") == "CORRECT"
        )
    ]

    evidence_rows = [
        _build_evidence_row(row, results)
        for row in selected
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(evidence_rows)

    kinds = Counter(row["llm4brc_evidence_kind"] for row in evidence_rows)
    mechanisms = Counter(row["method_evidence"] for row in evidence_rows)
    print(f"Wrote {len(evidence_rows)} method-evidence rows to {args.output}")
    print(f"Evidence kinds: {dict(sorted(kinds.items()))}")
    print(f"Method evidence: {dict(sorted(mechanisms.items()))}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _build_evidence_row(
    comparison: dict[str, str],
    results: dict[tuple[str, str], dict[str, str]],
) -> dict[str, Any]:
    key = (comparison["project"], comparison["report_id"])
    result_row = results[key]
    result_path = _resolve_result_path(result_row["result_json"])
    payload = json.loads(result_path.read_text(encoding="utf-8"))

    trace = payload.get("trace_execution") or {}
    connectivity = trace.get("connectivity") or {}
    backward = connectivity.get("backward_reachability") or {}
    constraint = payload.get("constraint_analysis") or {}
    path_ir = constraint.get("path_constraint_ir") or {}
    callees = payload.get("callee_information") or {}
    coverage = callees.get("coverage") or {}
    modes = coverage.get("mode_counts") or {}
    path_space = payload.get("path_space_analysis") or {}
    path_counts = path_space.get("counts") or {}
    path_selection = (payload.get("stage5") or {}).get("path_selection") or {}

    measured_verdict = comparison["our_measured_verdict"]
    projected_verdict = comparison["our_projected_verdict"]
    evidence_kind = (
        "engineering_projection"
        if measured_verdict != projected_verdict
        else "measured"
    )
    verdict_reason = result_row.get("verdict_reason") or ""
    evidence_reason = result_row.get("evidence_reason") or ""
    method_evidence = _method_evidence(
        evidence_kind=evidence_kind,
        bug_path_count=_int(
            path_selection.get("conclusive_bug_path_count")
        ),
        reason=" ".join((verdict_reason, evidence_reason)),
    )
    return {
        "project": key[0],
        "report_id": key[1],
        "ground_truth": comparison["current_ground_truth"],
        "llm4sa_prediction": comparison["llm4sa_predicted"],
        "llm4sa_failure": _llm4sa_failure(comparison),
        "llm4brc_evidence_kind": evidence_kind,
        "llm4brc_measured_verdict": measured_verdict,
        "llm4brc_projected_verdict": projected_verdict,
        "backward_caller_count": len(backward.get("callers") or ()),
        "backward_entry_precondition_count": len(
            path_ir.get("entry_preconditions") or ()
        ),
        "unknown_branch_count": _int(trace.get("unknown_branches")),
        "required_callee_count": _int(
            coverage.get("required_callee_count")
        ),
        "explored_callee_count": _int(
            coverage.get("explored_callee_count")
        ),
        "callee_coverage": coverage.get("coverage_rate", ""),
        "expanded_source_count": _int(modes.get("expanded_source")),
        "external_contract_count": _int(modes.get("external_contract")),
        "folded_contract_count": _int(modes.get("folded_contract")),
        "unknown_boundary_count": _int(modes.get("unknown_boundary")),
        "candidate_path_count": _int(
            path_space.get("candidate_pattern_count")
        ),
        "feasible_path_count": _int(path_counts.get("feasible")),
        "structurally_infeasible_count": _int(
            path_counts.get("structurally_infeasible")
        ),
        "semantically_infeasible_count": _int(
            path_counts.get("semantically_infeasible")
        ),
        "conclusive_bug_path_count": _int(
            path_selection.get("conclusive_bug_path_count")
        ),
        "conclusive_no_bug_path_count": _int(
            path_selection.get("conclusive_no_bug_path_count")
        ),
        "unknown_path_count": _int(
            path_selection.get("unknown_path_count")
        ),
        "constraint_conflict_count": _int(
            constraint.get("constraint_conflict_count")
        ),
        "method_evidence": method_evidence,
        "verdict_reason": verdict_reason,
        "evidence_reason": evidence_reason,
        "result_json": result_row["result_json"],
    }


def _resolve_result_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return WORKSPACE_ROOT / path


def _llm4sa_failure(row: dict[str, str]) -> str:
    truth = row["current_ground_truth"]
    prediction = row["llm4sa_predicted"]
    if prediction == "UNKNOWN":
        return f"UNKNOWN_ON_{truth}"
    if truth == "TP":
        return "FALSE_NEGATIVE"
    return "FALSE_POSITIVE"


def _method_evidence(
    *,
    evidence_kind: str,
    bug_path_count: int,
    reason: str,
) -> str:
    if evidence_kind == "engineering_projection":
        return "projected_capability"
    if bug_path_count:
        return "constructed_feasible_witness"
    reason = reason.lower()
    if (
        "same predicate" in reason
        or "empty intersection" in reason
        or "unsatisfiable" in reason
    ):
        return "constraint_contradiction_or_unsat"
    return "report_constrained_path_pruning"


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


if __name__ == "__main__":
    main()
