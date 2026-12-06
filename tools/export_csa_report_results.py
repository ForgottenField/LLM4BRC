"""Export the 211-report CSA evaluation matrix to CSV."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = (
    REPO_ROOT.parent / "dataset" / "csa_report" / "confirmed"
)
DEFAULT_OUTPUT = REPO_ROOT / "results" / "CSA_Report_Results.csv"
RESULT_ROOTS = (
    REPO_ROOT / "results",
    REPO_ROOT / "archives",
)

FIELDNAMES = [
    "report_id",
    "project",
    "report_name",
    "ground_truth",
    "execution_status",
    "tool_verdict",
    "evaluation_result",
    "error_category",
    "is_correct",
    "validated_path_count",
    "path_count_semantics",
    "selected_path_count",
    "evaluated_path_count",
    "blocked_path_count",
    "execution_time_sec",
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "llm_call_count",
    "bug_type",
    "entry_function",
    "finding",
    "verdict_step",
    "verdict_reason",
    "evidence_reason",
    "pipeline_version",
    "result_schema",
    "result_json",
    "source_run",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ground_truth = load_ground_truth(args.dataset)
    results, source_runs = discover_results()
    rows = [
        build_row(
            item,
            results.get((item["project"], item["report_stem"])),
            source_runs,
        )
        for item in ground_truth
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(overall_metrics_row(rows))
    print_summary(rows, args.output)


def load_ground_truth(dataset_root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(dataset_root.glob("*.csv")):
        project = path.stem
        with path.open(encoding="utf-8", newline="") as stream:
            for raw in csv.DictReader(stream):
                report = str(raw.get("Report") or "").strip()
                label = str(raw.get("TP") or "").strip()
                if not report or label not in {"0", "1"}:
                    continue
                rows.append({
                    "project": project,
                    "report": report,
                    "report_stem": report.removesuffix(".html"),
                    "ground_truth": "TP" if label == "1" else "FP",
                    "ground_truth_file": path.name,
                })
    rows.sort(key=lambda item: (item["project"], item["report"]))
    return rows


def discover_results() -> tuple[
    dict[tuple[str, str], Path],
    dict[tuple[str, str], str],
]:
    candidates: dict[tuple[str, str], tuple[float, bool, Path]] = {}
    for root in RESULT_ROOTS:
        if not root.is_dir():
            continue
        for path in root.rglob("path_selection_*.json"):
            if path.parent.name != "reports":
                continue
            project = path.parent.parent.name
            report_stem = path.stem.removeprefix("path_selection_")
            key = (project, report_stem)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                current_schema = "stage5" in payload
                modified = path.stat().st_mtime
            except (OSError, json.JSONDecodeError):
                continue
            candidate = (modified, current_schema, path)
            if key not in candidates or candidate[:2] > candidates[key][:2]:
                candidates[key] = candidate
    results = {
        key: value[2]
        for key, value in candidates.items()
    }

    source_runs: dict[tuple[str, str], str] = {}
    for manifest_path in (
        REPO_ROOT / "archives"
    ).glob("*/**/current_manifest.json"):
        try:
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            continue
        project = str(manifest.get("project") or "")
        for item in manifest.get("reports") or ():
            report = str(item.get("report") or "")
            source_run = str(item.get("source_run") or "")
            if project and report and source_run:
                source_runs[(project, report.removesuffix(".html"))] = (
                    source_run
                )
    return results, source_runs


def build_row(
    item: dict[str, str],
    result_path: Path | None,
    source_runs: dict[tuple[str, str], str],
) -> dict[str, Any]:
    project = item["project"]
    report = item["report"]
    fallback = {
        "report_id": item["report_stem"].removeprefix("report-"),
        "project": project,
        "report_name": report,
        "ground_truth": item["ground_truth"],
        "execution_status": "NOT_RUN",
        "tool_verdict": "",
        "evaluation_result": "NOT_RUN",
        "error_category": "",
        "is_correct": "not_run",
        "validated_path_count": "",
        "path_count_semantics": "",
        "selected_path_count": "",
        "evaluated_path_count": "",
        "blocked_path_count": "",
        "execution_time_sec": "",
        "total_tokens": "",
        "prompt_tokens": "",
        "completion_tokens": "",
        "llm_call_count": "",
        "bug_type": "",
        "entry_function": "",
        "finding": "",
        "verdict_step": "",
        "verdict_reason": "",
        "evidence_reason": "",
        "pipeline_version": "",
        "result_schema": "",
        "result_json": "",
        "source_run": source_runs.get(
            (project, item["report_stem"]),
            "",
        ),
        "notes": (
            f"Ground truth from "
            f"{item['ground_truth_file']}; no persisted LLM4BRC result"
        ),
    }
    if result_path is None:
        return fallback
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fallback.update({
            "execution_status": "RESULT_ERROR",
            "evaluation_result": "ERROR",
            "is_correct": "unknown",
            "result_json": relative_path(result_path),
            "notes": f"Could not read result JSON: {exc}",
        })
        return fallback

    verdict = str(payload.get("verdict") or "UNKNOWN").upper()
    evaluation, error_category, is_correct = evaluate(
        item["ground_truth"],
        verdict,
    )
    current_schema = "stage5" in payload or "monitoring" in payload
    metrics = result_metrics(payload, current_schema=current_schema)
    evidence_reason = first_evidence_reason(payload)
    fallback.update({
        "execution_status": "COMPLETED",
        "tool_verdict": verdict,
        "evaluation_result": evaluation,
        "error_category": error_category,
        "is_correct": is_correct,
        **metrics,
        "execution_time_sec": scalar(
            payload.get("total_elapsed_sec")
        ),
        "bug_type": str(payload.get("bug_type") or ""),
        "entry_function": str(payload.get("entry_function") or ""),
        "finding": str(payload.get("finding") or ""),
        "verdict_step": str(payload.get("verdict_step") or ""),
        "verdict_reason": str(payload.get("verdict_reason") or ""),
        "evidence_reason": evidence_reason,
        "pipeline_version": str(payload.get("pipeline_version") or ""),
        "result_schema": (
            "current_stage1_5"
            if current_schema else "legacy_path_selection"
        ),
        "result_json": relative_path(result_path),
        "source_run": (
            run_id_from_path(result_path)
            or source_runs.get((project, item["report_stem"]))
        ),
        "notes": (
            "Latest persisted LLM4BRC result for this report; "
            f"ground truth from {item['ground_truth_file']}"
        ),
    })
    return fallback


def result_metrics(
    payload: dict[str, Any],
    *,
    current_schema: bool,
) -> dict[str, Any]:
    monitor = payload.get("monitoring") or {}
    llm = monitor.get("llm") or {}
    usage = payload.get("llm_usage") or {}
    total_tokens = first_nonempty(
        llm.get("total_tokens"),
        usage.get("total_tokens"),
    )
    prompt_tokens = first_nonempty(
        llm.get("prompt_tokens"),
        usage.get("prompt_tokens"),
    )
    completion_tokens = first_nonempty(
        llm.get("completion_tokens"),
        usage.get("completion_tokens"),
    )
    llm_calls = first_nonempty(
        llm.get("call_count"),
        usage.get("call_count"),
        usage.get("calls"),
    )
    if current_schema:
        selection = (
            ((payload.get("stage5") or {}).get("path_selection"))
            or {}
        )
        plan = selection.get("selection_plan") or {}
        return {
            "validated_path_count": scalar(
                selection.get("evaluated_path_count")
            ),
            "path_count_semantics": "complete_exact_paths",
            "selected_path_count": scalar(
                plan.get("selected_path_count")
            ),
            "evaluated_path_count": scalar(
                selection.get("evaluated_path_count")
            ),
            "blocked_path_count": "",
            "total_tokens": scalar(total_tokens),
            "prompt_tokens": scalar(prompt_tokens),
            "completion_tokens": scalar(completion_tokens),
            "llm_call_count": scalar(llm_calls),
        }
    selection = payload.get("path_selection") or {}
    selections = selection.get("selections") or ()
    feasible = sum(
        bool(item.get("is_feasible", True))
        for item in selections
        if isinstance(item, dict)
    )
    num_selections = first_nonempty(
        selection.get("num_selections"),
        len(selections),
    )
    blocked = selection.get("blocked_paths") or ()
    return {
        "validated_path_count": feasible,
        "path_count_semantics": (
            "legacy_feasible_segment_selections"
        ),
        "selected_path_count": scalar(num_selections),
        "evaluated_path_count": len(selections),
        "blocked_path_count": len(blocked),
        "total_tokens": scalar(total_tokens),
        "prompt_tokens": scalar(prompt_tokens),
        "completion_tokens": scalar(completion_tokens),
        "llm_call_count": scalar(llm_calls),
    }


def first_evidence_reason(payload: dict[str, Any]) -> str:
    selection = payload.get("path_selection") or {}
    observations = (
        (selection.get("fp_exploration") or {}).get("observations")
        or ()
    )
    for item in observations:
        if not isinstance(item, dict):
            continue
        reason = str(item.get("final_reason") or "").strip()
        if reason:
            return reason
    results = (
        ((payload.get("stage5") or {}).get("path_selection") or {})
        .get("path_results")
        or ()
    )
    for item in results:
        if not isinstance(item, dict):
            continue
        reason = str(item.get("reason") or "").strip()
        if reason:
            return reason
    return ""


def evaluate(
    ground_truth: str,
    verdict: str,
) -> tuple[str, str, str]:
    if verdict == ground_truth:
        return "CORRECT", "", "yes"
    if verdict == "UNKNOWN":
        return (
            "UNDECIDED",
            (
                "UNKNOWN_REAL_BUG"
                if ground_truth == "TP"
                else "UNKNOWN_FALSE_ALARM"
            ),
            "unknown",
        )
    if verdict == "TP" and ground_truth == "FP":
        return "INCORRECT", "FALSE_POSITIVE", "no"
    if verdict == "FP" and ground_truth == "TP":
        return "INCORRECT", "FALSE_NEGATIVE", "no"
    return "INCORRECT", "OTHER", "no"


def run_id_from_path(path: Path) -> str:
    for part in path.parts:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}Z", part):
            return part
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}_.+", part):
            return part
    return ""


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.parent))
    except ValueError:
        return str(path)


def first_nonempty(*values):
    for value in values:
        if value not in (None, "", (), []):
            return value
    return ""


def scalar(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, 3)
    return value


def overall_metrics_row(
    rows: list[dict[str, Any]],
) -> dict[str, str]:
    """Build the final CSV row with aggregate classification metrics.

    Accuracy follows exact verdict/ground-truth equality. Precision and
    recall deliberately treat only a TP verdict as a positive prediction;
    FP and UNKNOWN are both negatives, as requested by the evaluation
    protocol.
    """
    total = len(rows)
    true_positives = sum(
        row["ground_truth"] == "TP"
        and row["tool_verdict"] == "TP"
        for row in rows
    )
    predicted_positives = sum(
        row["tool_verdict"] == "TP"
        for row in rows
    )
    actual_positives = sum(
        row["ground_truth"] == "TP"
        for row in rows
    )
    false_positives = predicted_positives - true_positives
    false_negatives = actual_positives - true_positives

    correct = sum(
        row["tool_verdict"] == row["ground_truth"]
        for row in rows
    )
    accuracy = ratio(correct, total)
    precision = ratio(true_positives, predicted_positives)
    recall = ratio(true_positives, actual_positives)
    f1_denominator = (
        2 * true_positives + false_positives + false_negatives
    )
    f1 = ratio(2 * true_positives, f1_denominator)

    return {
        **{field: "" for field in FIELDNAMES},
        "report_id": "OVERALL_METRICS",
        "project": metric_value(
            "accuracy",
            correct,
            total,
            accuracy,
        ),
        "report_name": metric_value(
            "precision",
            true_positives,
            predicted_positives,
            precision,
        ),
        "ground_truth": metric_value(
            "recall",
            true_positives,
            actual_positives,
            recall,
        ),
        "execution_status": f"f1={f1:.6f}",
    }


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def metric_value(
    name: str,
    numerator: int,
    denominator: int,
    value: float,
) -> str:
    return (
        f"{name}={value:.6f}"
        f"({numerator}/{denominator})"
    )


def print_summary(rows: list[dict[str, Any]], output: Path) -> None:
    completed = [
        row for row in rows
        if row["execution_status"] == "COMPLETED"
    ]
    verdicts = Counter(row["tool_verdict"] for row in completed)
    evaluations = Counter(row["evaluation_result"] for row in rows)
    per_project = defaultdict(lambda: {"total": 0, "completed": 0})
    for row in rows:
        per_project[row["project"]]["total"] += 1
        if row["execution_status"] == "COMPLETED":
            per_project[row["project"]]["completed"] += 1
    print(f"Wrote {len(rows)} reports to {output}")
    print(
        f"Completed={len(completed)}, "
        f"Not run={len(rows) - len(completed)}"
    )
    print("Verdicts:", dict(sorted(verdicts.items())))
    print("Evaluations:", dict(sorted(evaluations.items())))
    print("Project coverage:")
    for project, counts in sorted(per_project.items()):
        print(
            f"  {project}: {counts['completed']}/{counts['total']} "
            "completed"
        )
    print(
        "Aggregated at "
        + datetime.now(timezone.utc).isoformat()
    )


if __name__ == "__main__":
    main()
