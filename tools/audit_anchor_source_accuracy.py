"""Audit Stage 2 anchor source extraction against CSA embedded source."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from pipeline.function_catalog import build_function_catalog
from pipeline.lite_graph import build_lite_graph
from pipeline.trace_path import build_trace_execution
from report.bridge import to_legacy
from report_frontend import ReportFrontend, ReportRef

DEFAULT_REPORTS = Path(
    "/workspace/dataset/csa_report/confirmed_reports"
)
DEFAULT_PROJECTS = Path("/workspace/dataset/project")


def _normalise_source(text: str) -> str:
    return " ".join((text or "").split())


def _selected_reports(limit_per_project: int) -> list[Path]:
    selected: list[Path] = []
    for project_dir in sorted(DEFAULT_REPORTS.iterdir()):
        if not project_dir.is_dir():
            continue
        reports = sorted(project_dir.glob("report-*.html"))
        if len(reports) <= limit_per_project:
            selected.extend(reports)
            continue
        if limit_per_project == 1:
            selected.append(reports[len(reports) // 2])
            continue
        indexes = {
            round(index * (len(reports) - 1) / (limit_per_project - 1))
            for index in range(limit_per_project)
        }
        selected.extend(reports[index] for index in sorted(indexes))
    return selected


def _audit_report(report: Path) -> dict:
    project = report.parent.name
    root = DEFAULT_PROJECTS / project
    result = {
        "report": str(report),
        "project": project,
        "status": "ok",
        "error": "",
        "metrics": Counter(),
        "mismatches": [],
    }
    try:
        loaded = ReportFrontend(source_root=str(root)).load(ReportRef(report))
        parsed, bug_path = to_legacy(loaded)
        lite = build_lite_graph(
            loaded,
            root,
            timeout=60.0,
            compile_commands=root / "compile_commands.json",
        )
        if not lite.available or lite.index is None or lite.sdg is None:
            result["status"] = "graph_unavailable"
            result["error"] = lite.error
            return _json_ready(result)
        catalog = build_function_catalog(
            parsed,
            bug_path,
            lite.index,
            lite.sdg,
            root,
            loaded=loaded,
        )
        trace = build_trace_execution(
            parsed,
            bug_path,
            lite.sdg,
            root,
            loaded.code,
            lite_graph=lite,
            function_catalog=catalog,
        )
    except Exception as exc:  # noqa: BLE001 - audit must continue
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return _json_ready(result)

    metrics = result["metrics"]
    metrics["reports"] = 1
    metrics["events"] = len(trace.anchors)
    metrics["catalog_bound"] = catalog.summary()["bound"]
    metrics["catalog_exact"] = catalog.summary()["exact"]
    metrics["catalog_near_line"] = catalog.summary()["near_line"]
    metrics["catalog_function_only"] = catalog.summary()["function_only"]
    metrics["catalog_unresolved"] = catalog.summary()["unresolved"]
    metrics["branches"] = len(trace.branch_anchors)
    metrics["branches_selected"] = sum(
        branch.cfg_matched for branch in trace.branch_anchors
    )
    for key, value in trace.origin_coverage.items():
        metrics[f"origin_{key}"] = value
    result["branch_statuses"] = dict(Counter(
        branch.cfg_status for branch in trace.branch_anchors
    ))
    result["branch_gaps"] = [
        {
            "event_number": branch.event_number,
            "file": branch.file,
            "line": branch.line,
            "function": branch.function_name,
            "function_id": branch.function_id,
            "condition": branch.condition,
            "direction": branch.direction,
            "status": branch.cfg_status,
            "control_block": branch.control_block,
            "selected_blocks": list(branch.selected_blocks),
            "excluded_blocks": list(branch.excluded_blocks),
        }
        for branch in trace.branch_anchors
        if not branch.cfg_matched
    ]

    for index, (event, anchor) in enumerate(zip(bug_path.events, trace.anchors)):
        metrics["anchor_events"] += 1
        metrics["report_function_nonempty"] += bool(anchor.report_function)
        metrics["file_resolved"] += bool(anchor.local_file)
        metrics["function_bound"] += bool(anchor.function_id)
        binding = catalog.binding_for_event(index)
        if binding is not None and binding.target is not None:
            metrics["function_contains_anchor_line"] += (
                binding.target.start_line
                <= event.line_number
                <= binding.target.end_line
            )

        expected_local = loaded.code.resolve_from_report_context(
            event.file_path, loaded.finding,
        )
        if expected_local.is_usable and anchor.local_file:
            metrics["file_matches_expected"] += (
                Path(anchor.local_file).resolve()
                == Path(expected_local.local).resolve()
            )

        embedded = loaded.code._embedded_for(event.file_path)
        expected = embedded.get(event.line_number, "")
        actual = anchor.code
        metrics["anchor_source_nonempty"] += bool(_normalise_source(actual))
        if not _normalise_source(expected):
            metrics["embedded_source_missing"] += 1
            continue
        metrics["embedded_source_available"] += 1
        if not _normalise_source(actual):
            metrics["anchor_source_missing"] += 1
            outcome = "anchor_missing"
        elif _normalise_source(actual) == _normalise_source(expected):
            metrics["anchor_source_exact_normalized"] += 1
            outcome = "exact"
        else:
            metrics["anchor_source_mismatch"] += 1
            outcome = "mismatch"
        if outcome != "exact" and len(result["mismatches"]) < 20:
            result["mismatches"].append({
                "event_index": index,
                "event_number": anchor.event_number,
                "file": event.file_path,
                "line": event.line_number,
                "function": anchor.function_name,
                "match_status": anchor.match_status,
                "expected": expected,
                "actual": actual,
                "outcome": outcome,
            })
    return _json_ready(result)


def _json_ready(result: dict) -> dict:
    result["metrics"] = dict(result["metrics"])
    return result


def _print_progress(index: int, total: int, report: Path, result: dict) -> None:
    metrics = result["metrics"]
    comparable = metrics.get("embedded_source_available", 0)
    exact = metrics.get("anchor_source_exact_normalized", 0)
    ratio = f"{exact / comparable:.1%}" if comparable else "n/a"
    print(
        f"[{index}/{total}] {report.parent.name}/{report.name}: "
        f"{result['status']}, source exact {ratio}",
        file=sys.stderr,
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-per-project", type=int, default=5)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("invalid shard coordinates")

    reports = [
        report for index, report in enumerate(_selected_reports(
            args.limit_per_project,
        ))
        if index % args.shard_count == args.shard_index
    ]
    results = []
    for index, report in enumerate(reports, 1):
        result = _audit_report(report)
        results.append(result)
        _print_progress(index, len(reports), report, result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
