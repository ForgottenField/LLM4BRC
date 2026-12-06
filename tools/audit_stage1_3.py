#!/usr/bin/env python3
"""Run only Stages 1-3 for the report corpus with module-level profiling."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pipeline.compile_commands import compile_commands_for_root
from pipeline.io import write_json_atomic
from pipeline.lite_graph import build_lite_graph
from pipeline.stage_drivers import (
    _stage1_assemble,
    _stage1_parse,
    _stage1_resolve_entry,
    _stage2_extend_caches,
    _stage2_trace,
    _stage3_slice,
)
from pipeline.stage_profiler import StageProfiler
from report_frontend import ReportRef
from tree_sitter_backend import (
    configure_graph_cache,
    configure_preprocess_cache,
)

DEFAULT_REPORTS = Path("/workspace/dataset/csa_report/confirmed_reports")
DEFAULT_PROJECTS = Path("/workspace/dataset/project")


def _arguments(args, root: Path) -> SimpleNamespace:
    compile_commands = compile_commands_for_root(args, root)
    if compile_commands is None:
        default_database = root / "compile_commands.json"
        if default_database.is_file():
            compile_commands = default_database.resolve()
    return SimpleNamespace(
        report_format=None,
        lite_graph_timeout=args.lite_graph_timeout,
        no_lite_graph=False,
        pdg=None,
        callgraph=None,
        max_call_depth=args.max_call_depth,
        compile_commands=(
            str(compile_commands) if compile_commands is not None else None
        ),
        compile_commands_by_root=(
            {str(root): str(compile_commands)}
            if compile_commands is not None else {}
        ),
    )


def _collect(args) -> list[tuple[Path, str]]:
    selected: list[tuple[Path, str]] = []
    for report in sorted(args.reports_root.rglob("report-*.html")):
        if args.report_name and args.report_name not in {
            report.name, report.stem,
        }:
            continue
        project = report.parent.name
        if args.project and project != args.project:
            continue
        selected.append((report, project))
    return selected[:args.max_reports] if args.max_reports else selected


def _analyze_report(
    report: Path,
    project: str,
    args,
    profiler: StageProfiler,
) -> dict:
    report_ref = ReportRef(report.resolve())
    report_key = report_ref.key
    source_root = args.projects_root / project
    stage_args = _arguments(args, source_root)
    started = time.perf_counter()
    result = {
        "report": report_key,
        "project": project,
        "status": "ok",
        "issues": [],
        "warnings": [],
        "elapsed_source": "stage1_3",
    }

    with profiler.measure(
        stage="1",
        module="report_parse",
        report=report_key,
        project=project,
        inputs={
            "report": str(report),
            "source_root": str(source_root),
            "report_format": args.report_format,
        },
    ) as span:
        stage1 = _stage1_parse(stage_args, report_ref, source_root)
        span.set_output(
            function=stage1.entry_fn,
            bug_type=stage1.parsed_report.metadata.bug_type,
            path_events=len(stage1.parsed_report.path_events),
            reported_files=stage1.loaded.summary()["code"]["reported_files"],
        )

    compile_commands = compile_commands_for_root(stage_args, source_root)
    with profiler.measure(
        stage="1",
        module="tree_sitter_graph_build",
        report=report_key,
        project=project,
        inputs={
            "compile_commands": compile_commands,
            "timeout_sec": args.lite_graph_timeout,
        },
    ) as span:
        lite_graph = build_lite_graph(
            stage1.loaded,
            source_root,
            timeout=args.lite_graph_timeout,
            compile_commands=compile_commands,
        )
        span.set_output(
            available=lite_graph.available,
            graph_cache=lite_graph.summary.get("graph_cache"),
            preprocessor_mode=lite_graph.summary.get("preprocessor_mode"),
            source_files=lite_graph.summary.get("source_files", 0),
            parsed_functions=lite_graph.summary.get("parsed_functions", 0),
            graph_functions=lite_graph.summary.get("graph_functions", 0),
            worker_failures=lite_graph.summary.get("worker_failures", []),
            error=lite_graph.error,
        )
    if not lite_graph.available:
        raise RuntimeError(f"Tree-sitter graph unavailable: {lite_graph.error}")

    with profiler.measure(
        stage="1",
        module="project_assemble",
        report=report_key,
        project=project,
        inputs={
            "sdg_functions_before": len(lite_graph.sdg.pdgs),
            "path_events": len(stage1.bug_path.events),
        },
    ) as span:
        project_state = _stage1_assemble(
            source_root,
            None,
            None,
            stage1.parsed_report,
            lite_graph=lite_graph,
            loaded=stage1.loaded,
            bug_path=stage1.bug_path,
        )
        catalog_summary = project_state.function_catalog.summary()
        span.set_output(
            backend=project_state.graph_backend,
            sdg_functions=len(project_state.sdg.pdgs),
            catalog_bound=catalog_summary["bound"],
            catalog_targets=catalog_summary["targets"],
        )

    with profiler.measure(
        stage="1",
        module="entry_resolution",
        report=report_key,
        project=project,
        inputs={"reported_function": stage1.entry_fn},
    ) as span:
        entry_fn = _stage1_resolve_entry(
            stage1.entry_fn,
            project_state.sdg,
            stage1.parsed_report,
        )
        span.set_output(resolved_entry=entry_fn)

    with profiler.measure(
        stage="2",
        module="global_trace",
        report=report_key,
        project=project,
        inputs={
            "path_events": len(stage1.bug_path.events),
            "catalog_targets": len(project_state.function_catalog.targets),
        },
    ) as span:
        stage2 = _stage2_trace(
            stage1.parsed_report,
            stage1.bug_path,
            project_state.sdg,
            source_root,
            stage1.loaded,
            lite_graph,
            project_state.function_catalog,
            compile_commands=compile_commands,
            max_call_depth=args.max_call_depth,
        )
        trace = stage2.trace
        span.set_output(
            anchors=len(trace.anchors),
            branch_anchors=len(trace.branch_anchors),
            regions=len(trace.regions),
            unknown_branches=trace.unknown_branches,
            anchor_coverage=trace.anchor_coverage,
        )

    anchor_gaps = []
    for anchor in trace.anchors:
        if (
            anchor.function_id
            and anchor.match_status not in {"unresolved", "ambiguous"}
        ):
            continue
        classification = _anchor_gap_kind(anchor, source_root)
        gap = {
            "event_number": anchor.event_number,
            "event_kind": anchor.event_kind,
            "line": anchor.line,
            "description": anchor.description,
            "local_file": anchor.local_file,
            "classification": classification,
        }
        anchor_gaps.append(gap)
        if classification == "internal_anchor_unresolved":
            result["issues"].append(
                f"internal anchor unresolved:event {anchor.event_number}"
            )
        else:
            result["warnings"].append(
                f"{classification}:event {anchor.event_number}"
            )

    with profiler.measure(
        stage="2",
        module="cfg_cache_extension",
        report=report_key,
        project=project,
        inputs={"legacy_segments": len(stage2.legacy_segments)},
    ) as span:
        _stage2_extend_caches(
            project_state.cache_set,
            stage2.legacy_segments,
            project_state.cfg_cache,
            None,
            source_root,
            entry_fn,
        )
        span.set_output(cfg_cache_functions=len(project_state.cfg_cache))

    with profiler.measure(
        stage="3",
        module="critical_branch_pipeline",
        report=report_key,
        project=project,
        inputs={
            "trace_regions": len(trace.regions),
            "trace_anchors": len(trace.anchors),
            "expanded_regions": (
                len(stage2.expansion.expanded_regions)
                if stage2.expansion is not None else 0
            ),
        },
    ) as span:
        stage3 = _stage3_slice(
            project_state.sdg,
            stage1.parsed_report,
            stage1.bug_path,
            source_root,
            time.perf_counter(),
            trace_execution=trace,
            function_catalog=project_state.function_catalog,
            lite_graph=lite_graph,
            profiler=profiler,
            report_key=report_key,
            project_name=project,
            trace_expansion=stage2.expansion,
        )
        analysis = stage3.critical_analysis
        span.set_output(
            fault_variables=(
                len(analysis.fault_variables) if analysis else 0
            ),
            path_branches=(
                analysis.path_branch_count if analysis else 0
            ),
            critical_branches=(
                analysis.critical_branch_count if analysis else 0
            ),
            dependency_functions=(
                len(analysis.dependency_functions) if analysis else 0
            ),
            connectivity_call_candidates=(
                len(analysis.call_candidates) if analysis else 0
            ),
            pruned_branches=(
                len(analysis.pruned_branches) if analysis else 0
            ),
            path_space_patterns=(
                analysis.path_space.materialized_pattern_count
                if analysis is not None
                and analysis.path_space is not None else 0
            ),
            slice_nodes=len(stage3.slice_result.nodes),
        )

    result.update({
        "function": entry_fn,
        "bug_type": stage1.parsed_report.metadata.bug_type,
        "trace": trace.to_dict()["anchor_coverage"],
        "anchor_gaps": anchor_gaps,
        "branch_coverage": trace.branch_coverage,
        "path_events": len(stage1.bug_path.events),
        "sdg_functions": len(project_state.sdg.pdgs),
        "catalog": project_state.function_catalog.summary(),
        "lite_graph": {
            "graph_cache": lite_graph.summary.get("graph_cache"),
            "preprocessor_mode": lite_graph.summary.get("preprocessor_mode"),
            "worker_failures": lite_graph.summary.get("worker_failures", []),
        },
        "slice_nodes": len(stage3.slice_result.nodes),
        "elapsed_sec": round(time.perf_counter() - started, 3),
    })
    if lite_graph.summary.get("worker_failures"):
        result["issues"].append("stage1 graph worker failure")
    if analysis is None:
        result["issues"].append("stage3 produced no critical analysis")
        return result

    expansion = analysis.graph_expansion
    result.update({
        "fault_variables": [
            variable.to_dict() for variable in analysis.fault_variables
        ],
        "path_branch_count": analysis.path_branch_count,
        "critical_branch_count": analysis.critical_branch_count,
        "dependency_function_count": len(analysis.dependency_functions),
        "dependency_node_count": len(analysis.dependency_nodes),
        "candidate_sources": dict(analysis.candidate_sources or {}),
        "connectivity_call_candidate_count": len(
            analysis.call_candidates
        ),
        "pruned_branch_count": len(analysis.pruned_branches),
        "pruned_branches": [
            branch.to_dict() for branch in analysis.pruned_branches
        ],
        "truncated": analysis.truncated,
        "stage3_diagnostics": list(analysis.diagnostics),
    })
    if analysis.path_space is not None:
        result["stage3_path_space"] = analysis.path_space.to_dict(
            include_patterns=False,
        )
    if expansion is not None:
        kinds = Counter(call.kind for call in expansion.call_sites)
        statuses = Counter(call.status for call in expansion.call_sites)
        result["graph_expansion"] = {
            "call_kind_counts": dict(kinds),
            "call_status_counts": dict(statuses),
            "call_sites": len(expansion.call_sites),
            "expanded_functions": len(expansion.expanded_functions),
            "max_expanded_depth": max(
                (
                    function.depth
                    for function in expansion.expanded_functions
                ),
                default=0,
            ),
            "resolution_confidence": dict(Counter(
                call.resolution_confidence
                for call in expansion.call_sites
            )),
            "cache": {
                "status": expansion.cache_status,
                "key": expansion.cache_key or None,
                "cached_function_count": expansion.cached_function_count,
                "stats": dict(expansion.cache_stats or {}),
            },
            "truncated": expansion.truncated,
            "diagnostics": list(expansion.diagnostics),
        }
    if not analysis.fault_variables:
        result["issues"].append("no fault variables")
    if not expansion:
        result["issues"].append("no graph expansion summary")
    elif not expansion.call_sites:
        result["warnings"].append("execution path has no classified call sites")
    if result["dependency_node_count"] == 0:
        result["issues"].append("empty dependency closure")
    if result["critical_branch_count"] == 0 and result["path_branch_count"] > 0:
        result["warnings"].append(
            "no path branch is controlled by the fault-variable closure"
        )
    elif result["path_branch_count"] == 0:
        result["warnings"].append("execution path has no branches")
    if result["truncated"]:
        result["warnings"].append("stage3 depth-limited")
    return result


def _anchor_gap_kind(anchor, source_root: Path) -> str:
    local_file = str(getattr(anchor, "local_file", "") or "")
    if local_file:
        path = Path(local_file).resolve()
        try:
            relative = path.relative_to(source_root.resolve())
        except ValueError:
            return "external_anchor_skipped"
        lowered = {part.lower() for part in relative.parts}
        if lowered & {
            "_external", "deps", "third_party", "third-party", "vendor",
        }:
            return "external_anchor_skipped"
    description = str(getattr(anchor, "description", "") or "")
    code = str(getattr(anchor, "code", "") or "")
    if (
        "test_method" in description
        and any(marker in code for marker in (
            "BOOST_", "TEST_CASE", "TEST_F", "TEST(",
        ))
    ):
        return "synthetic_macro_anchor_skipped"
    return "internal_anchor_unresolved"


def _aggregate(results: list[dict]) -> dict:
    issues = Counter(
        issue for result in results for issue in result.get("issues", ())
    )
    warnings = Counter(
        warning for result in results for warning in result.get("warnings", ())
    )
    projects: dict[str, dict] = defaultdict(lambda: {
        "reports": 0,
        "errors": 0,
        "elapsed_sec": 0.0,
    })
    for result in results:
        project = result["project"]
        projects[project]["reports"] += 1
        projects[project]["errors"] += result["status"] == "error"
        projects[project]["elapsed_sec"] += result.get("elapsed_sec", 0.0)
    return {
        "reports": len(results),
        "errors": sum(result["status"] == "error" for result in results),
        "issue_counts": dict(issues),
        "warning_counts": dict(warnings),
        "projects": {
            project: {
                **values,
                "elapsed_sec": round(values["elapsed_sec"], 3),
            }
            for project, values in sorted(projects.items())
        },
        "total_report_elapsed_sec": round(sum(
            result.get("elapsed_sec", 0.0) for result in results
        ), 3),
        "slowest_reports": sorted(
            (
                {
                    "report": result["report"],
                    "elapsed_sec": result.get("elapsed_sec", 0.0),
                }
                for result in results
            ),
            key=lambda item: item["elapsed_sec"],
            reverse=True,
        )[:20],
    }


def _load_results(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    results = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            results.append(value)
    return results


def _write_results(path: Path, results: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(result, sort_keys=True) + "\n" for result in results),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _resume_key(result: dict) -> str:
    return str(result.get("report", ""))


def _deduplicate_results(results: list[dict]) -> list[dict]:
    """Keep the latest record for each report while preserving first-seen order."""
    latest: dict[str, dict] = {}
    order: list[str] = []
    for result in results:
        key = _resume_key(result)
        if key not in latest:
            order.append(key)
        latest[key] = result
    return [latest[key] for key in order]


def _should_retry(result: dict) -> bool:
    if result.get("status") != "ok":
        return True
    catalog = result.get("catalog") or {}
    events = int(result.get("path_events", 0) or 0)
    if events and int(catalog.get("bound", 0) or 0) < events:
        return True
    return bool(result.get("issues"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-root", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--projects-root", type=Path, default=DEFAULT_PROJECTS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--report-name", default=None)
    parser.add_argument("--max-reports", type=int, default=None)
    parser.add_argument("--max-call-depth", type=int, default=3)
    parser.add_argument("--lite-graph-timeout", type=float, default=60.0)
    parser.add_argument("--report-format", default=None)
    parser.add_argument("--echo-profile", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed report records already present in results.jsonl.",
    )
    parser.add_argument(
        "--retry-issues",
        action="store_true",
        help="With --resume, rerun reports that recorded issues.",
    )
    parser.add_argument(
        "--continue-on-issue",
        action="store_true",
        help="Continue after a blocking issue; the default is to stop immediately.",
    )
    args = parser.parse_args()
    args.reports_root = args.reports_root.resolve()
    args.projects_root = args.projects_root.resolve()
    configure_graph_cache(
        enabled=not args.no_cache,
        cache_dir=args.cache_dir,
    )
    configure_preprocess_cache(
        enabled=not args.no_cache,
        cache_dir=args.cache_dir,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (
        args.output.resolve()
        if args.output is not None
        else REPO_ROOT / "output" / f"stage1_3_audit_{stamp}"
    )
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "results.jsonl"
    existing_results = _load_results(results_path) if args.resume else []
    if existing_results:
        existing_results = _deduplicate_results(existing_results)
    if results_path.is_file() and results_path.stat().st_size and not args.resume:
        parser.error(
            f"{results_path} already contains results; pass --resume or "
            "choose a new --output directory"
        )
    results_path.touch()
    profiler = StageProfiler(
        output / "stage_profile.jsonl",
        summary_path=output / "stage_profile_summary.json",
        run_id=stamp,
        echo=args.echo_profile,
        load_existing=args.resume,
    )
    all_reports = _collect(args)
    existing_by_key = {
        _resume_key(result): result for result in existing_results
    }
    reports = []
    skipped = 0
    for report, project in all_reports:
        existing = existing_by_key.get(ReportRef(report.resolve()).key)
        if existing is not None and not (
            args.retry_issues and _should_retry(existing)
        ):
            skipped += 1
            continue
        reports.append((report, project))
    print(
        f"Stage 1-3 audit: {len(reports)} report(s), "
        f"{skipped} resumed/skipped"
    )
    print(f"Results: {results_path}")
    print(f"Profile: {profiler.log_path}")
    results: list[dict] = [
        result for result in existing_results
        if _resume_key(result) not in {
            ReportRef(report.resolve()).key for report, _project in reports
        }
    ]
    if args.resume:
        _write_results(results_path, results)
    started = time.perf_counter()
    stopped_early = False
    for index, (report, project) in enumerate(reports, 1):
        print(f"[{index}/{len(reports)}] {project}/{report.name}", flush=True)
        try:
            result = _analyze_report(report, project, args, profiler)
        except Exception as exc:
            result = {
                "report": str(report),
                "project": project,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_sec": 0.0,
                "issues": ["fatal stage1-3 error"],
            }
            print(f"  ERROR: {result['error']}", flush=True)
        results.append(result)
        with results_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, sort_keys=True) + "\n")
        print(
            f"  status={result['status']} "
            f"elapsed={result.get('elapsed_sec', 0):.2f}s "
            f"path/critical={result.get('path_branch_count', '?')}/"
            f"{result.get('critical_branch_count', '?')} "
            f"issues={result.get('issues', [])}",
            flush=True,
        )
        if result.get("issues") and not args.continue_on_issue:
            stopped_early = True
            print(
                "  STOP: blocking issue found; "
                "use --continue-on-issue to keep auditing",
                flush=True,
            )
            break
    _write_results(results_path, results)
    profile_summary = profiler.write_summary()
    summary = _aggregate(results)
    summary["profile_summary"] = profile_summary
    summary["wall_elapsed_sec"] = round(time.perf_counter() - started, 3)
    summary["stopped_early"] = stopped_early
    write_json_atomic(output / "summary.json", summary)
    print("\nSUMMARY")
    print(json.dumps(_aggregate(results), indent=2, sort_keys=True))
    print(f"\nSaved: {output}")
    return 1 if summary["errors"] or summary["issue_counts"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
