"""Integrated deterministic Stages 1-7 runner with monitoring."""

from __future__ import annotations

import re
import time
from pathlib import Path

from pipeline.artifacts import (
    _write_output,
    code_model_report,
    report_fields,
    report_out_path,
)
from pipeline.compile_commands import compile_commands_for_root
from pipeline.lite_graph import build_lite_graph
from pipeline.monitoring import ExecutionMonitor
from pipeline.outcomes import Verdict
from pipeline.path_coverage import analyze_path_coverage
from pipeline.project_paths import resolve_paths
from pipeline.runner import (
    _build_analyzer,
    _constraint_analysis_dict,
    _stage1_assemble,
    _stage1_parse,
    _stage1_resolve_entry,
    _stage2_extend_caches,
    _stage2_trace,
    _stage3_slice,
    _stage4_constraints,
    _stage4_solution_dict,
    _stage5_semantic_recovery,
)
from pipeline.stage7_path_selection import (
    Stage7Analysis,
    analyze_stage7,
    build_stage7_selection_plan,
)
from pipeline.stages import stage_label, stage_step


def process_report_stage1_7(args, report_ref):
    """Run one report through the complete Stage 1-7 pipeline."""
    total_start = time.time()
    monitor = ExecutionMonitor()
    report_ref, cfg_cache_path, pdg_path, source_root = resolve_paths(
        args,
        report_ref,
        require_pdg=bool(getattr(args, "no_lite_graph", False)),
    )
    report_ref = _ensure_report_ref(report_ref)
    source_root = Path(source_root).resolve()
    compile_commands = compile_commands_for_root(args, source_root)

    print(f"\n{'=' * 70}")
    print(f"{stage_label(1)}: report and project assembly")
    print(f"{'=' * 70}")
    with monitor.measure(
        stage="1",
        module="report_frontend",
        inputs={"report": str(report_ref.path)},
    ) as stage1_parse_span:
        stage1 = _stage1_parse(args, report_ref, source_root)
        stage1_parse_span.set_output(
            events=len(stage1.parsed_report.path_events),
            bug_type=stage1.parsed_report.metadata.bug_type,
            function=stage1.entry_fn,
        )
    with monitor.measure(
        stage="1",
        module="lite_graph",
        inputs={
            "source_root": str(source_root),
            "compile_commands": (
                str(compile_commands) if compile_commands else None
            ),
        },
    ) as graph_span:
        lite_graph = build_lite_graph(
            stage1.loaded,
            source_root,
            enabled=not (
                getattr(args, "no_lite_graph", False)
                or getattr(args, "pdg", None)
            ),
            timeout=getattr(args, "lite_graph_timeout", 60.0),
            compile_commands=compile_commands,
        )
        graph_span.set_output(
            available=lite_graph.available,
            error=lite_graph.error,
        )
    with monitor.measure(
        stage="1",
        module="project_assembly",
        inputs={
            "source_root": str(source_root),
            "exact_pdg": str(pdg_path) if pdg_path else None,
        },
    ) as assembly_span:
        project = _stage1_assemble(
            source_root,
            cfg_cache_path,
            pdg_path,
            stage1.parsed_report,
            lite_graph=lite_graph,
            loaded=stage1.loaded,
            bug_path=stage1.bug_path,
            prefer_exact=bool(getattr(args, "pdg", None)),
            callgraph_path=(
                Path(args.callgraph).resolve()
                if getattr(args, "callgraph", None)
                else None
            ),
        )
        entry_fn = _stage1_resolve_entry(
            stage1.entry_fn,
            project.sdg,
            stage1.parsed_report,
        )
        assembly_span.set_output(
            functions=len(project.sdg.pdgs),
            backend=project.graph_backend,
            catalog_targets=len(project.function_catalog.targets),
            entry_function=entry_fn,
        )

    with monitor.measure(
        stage="2",
        module="execution_trace",
        inputs={
            "events": len(stage1.parsed_report.path_events),
            "catalog_targets": len(project.function_catalog.targets),
        },
    ) as stage2_span:
        stage2 = _stage2_trace(
            stage1.parsed_report,
            stage1.bug_path,
            project.sdg,
            source_root,
            stage1.loaded,
            lite_graph,
            project.function_catalog,
        )
        stage2_span.set_output(
            anchors=len(stage2.trace.anchors),
            branches=len(stage2.trace.branch_anchors),
            unknown_branches=stage2.trace.unknown_branches,
            regions=len(stage2.trace.regions),
        )
    with monitor.measure(
        stage="2",
        module="cfg_cache_extension",
        inputs={"segments": len(stage2.legacy_segments)},
    ) as cache_span:
        _stage2_extend_caches(
            project.cache_set,
            stage2.legacy_segments,
            project.cfg_cache,
            cfg_cache_path,
            source_root,
            entry_fn,
        )
        cache_span.set_output(cfg_cache_functions=len(project.cfg_cache))

    with monitor.measure(
        stage="3",
        module="critical_branch_analysis",
        inputs={
            "trace_anchors": len(stage2.trace.anchors),
            "max_call_depth": int(getattr(args, "max_call_depth", 3)),
        },
    ) as stage3_span:
        stage3 = _stage3_slice(
            project.sdg,
            stage1.parsed_report,
            stage1.bug_path,
            source_root,
            time.time(),
            trace_execution=stage2.trace,
            function_catalog=project.function_catalog,
            lite_graph=lite_graph,
            compile_commands=compile_commands,
            max_call_depth=int(getattr(args, "max_call_depth", 3)),
            report_key=report_ref.key,
            project_name=source_root.name,
        )
        critical = stage3.critical_analysis
        stage3_span.set_output(
            path_branches=(critical.path_branch_count if critical else 0),
            critical_branches=(
                critical.critical_branch_count if critical else 0
            ),
            dependency_functions=(
                len(critical.dependency_functions) if critical else 0
            ),
        )

    with monitor.measure(
        stage="4",
        module="analyzer_init",
        inputs={
            "provider": getattr(args, "provider", "deepseek"),
            "model": getattr(args, "model", None),
        },
    ) as analyzer_span:
        analyzer = _build_analyzer(
            args,
            source_root,
            pdg_path,
            time.time(),
            sdg=project.sdg,
            lite_graph=lite_graph,
        )
        analyzer._provider = monitor.wrap_provider(analyzer._provider)
        analyzer_span.set_output(
            model=analyzer.model_name,
            provider_available=analyzer._provider is not None,
        )
    with monitor.measure(
        stage="4",
        module="constraint_solve",
        inputs={
            "path_events": len(stage1.parsed_report.path_events),
            "critical_branches": (
                critical.critical_branch_count if critical else 0
            ),
            "llm_votes": int(getattr(args, "stage4_llm_votes", 1)),
        },
    ) as stage4_span:
        stage4 = _stage4_constraints(
            analyzer,
            stage1.parsed_report,
            source_root,
            trace_execution=stage2.trace,
            critical_analysis=critical,
            function_catalog=project.function_catalog,
            sdg=project.sdg,
            compile_commands=compile_commands,
            llm_votes=int(getattr(args, "stage4_llm_votes", 1)),
            report_key=report_ref.key,
            project_name=source_root.name,
        )
        stage4_span.set_output(
            status=stage4.status,
            constraints=(
                len(stage4.constraint_representation.path_constraints)
                if stage4.constraint_representation else 0
            ),
            contradictions=len(stage4.contradictions),
        )

    if _stage4_is_decisive(stage4):
        return _write_result(
            args=args,
            report_ref=report_ref,
            source_root=source_root,
            parsed_report=stage1.parsed_report,
            entry_fn=entry_fn,
            verdict=Verdict.FP.value,
            verdict_step=_stage4_verdict_step(stage4),
            verdict_reason=_stage4_reason(stage4),
            verdict_steps=[_stage4_reason(stage4)],
            stage4=stage4,
            stage5=None,
            coverage=None,
            stage7=None,
            lite_graph=lite_graph,
            trace=stage2.trace,
            critical=critical,
            monitor=monitor,
            total_start=total_start,
        )

    with monitor.measure(
        stage="5",
        module="semantic_recovery",
        inputs={
            "trace_regions": len(stage2.trace.regions),
            "dependency_functions": (
                len(critical.dependency_functions) if critical else 0
            ),
        },
    ) as stage5_span:
        stage5 = _stage5_semantic_recovery(
            analyzer,
            stage1.parsed_report,
            source_root,
            trace_execution=stage2.trace,
            critical_analysis=critical,
            constraint_representation=stage4.constraint_representation,
            function_catalog=project.function_catalog,
            sdg=project.sdg,
            report_key=report_ref.key,
            project_name=source_root.name,
            enable_llm_candidates=bool(
                getattr(args, "semantic_llm_candidates", True)
            ),
        )
        stage5_span.set_output(
            facts=len(stage5.recovery.fact_set.facts),
            summaries=len(stage5.recovery.summaries),
            constraints=len(stage5.recovery.constraints),
        )

    with monitor.measure(
        stage="6",
        module="critical_path_coverage",
        inputs={
            "critical_branches": (
                critical.critical_branch_count if critical else 0
            ),
            "max_patterns": int(getattr(args, "max_patterns", 200_000)),
            "max_graph_states": int(
                getattr(args, "max_graph_states", 200_000)
            ),
        },
    ) as stage6_span:
        coverage = analyze_path_coverage(
            stage1.parsed_report,
            stage2.trace,
            critical,
            stage5.recovery,
            project.sdg,
            project.function_catalog,
            max_patterns=int(getattr(args, "max_patterns", 200_000)),
            max_graph_states=int(
                getattr(args, "max_graph_states", 200_000)
            ),
        )
        stage6_span.set_output(
            obligations=coverage.coverage_obligation_count,
            candidate_patterns=coverage.candidate_pattern_count,
            feasible=coverage.feasible,
            structurally_infeasible=coverage.structurally_infeasible,
            semantically_infeasible=coverage.semantically_infeasible,
            unresolved=coverage.unresolved,
            structural_fp=coverage.structural_fp,
        )
        print(
            f"{stage_label(6)}: {coverage.coverage_obligation_count} "
            f"obligation(s), {coverage.candidate_pattern_count} candidate "
            f"pattern(s), {coverage.feasible} exact feasible, "
            f"{coverage.structurally_infeasible} structurally infeasible"
        )

    with monitor.measure(
        stage="7",
        module="path_selection_and_feasibility",
        inputs={
            "feasible_paths": coverage.feasible,
            "max_paths": int(getattr(args, "stage7_max_paths", 0)),
            "solver_calls_per_path": 1,
            "select_only": bool(getattr(args, "stage7_select_only", False)),
        },
    ) as stage7_span:
        if bool(getattr(args, "stage7_select_only", False)):
            selection_plan = build_stage7_selection_plan(
                coverage,
                project.function_catalog,
                stage5.recovery.constraint_index,
                max_paths=int(getattr(args, "stage7_max_paths", 0)),
                max_source_lines_per_function=int(
                    getattr(args, "stage7_source_lines", 60)
                ),
                max_semantic_constraints=int(
                    getattr(args, "stage7_semantic_limit", 32)
                ),
                trace=stage2.trace,
                report_function=stage1.parsed_report.metadata.function_name,
                constraint_representation=stage4.constraint_representation,
            )
            stage7 = Stage7Analysis(
                verdict="UNKNOWN",
                reason="selection-only mode requested",
                plan=selection_plan,
                path_results=(),
                evaluated_path_count=0,
                conclusive_bug_path_count=0,
                conclusive_no_bug_path_count=0,
                uncertified_bug_path_count=0,
                unknown_path_count=0,
                exhausted_path_space=False,
                coverage_truncated=coverage.truncated,
                diagnostics=("LLM solving was skipped",),
            )
        else:
            stage7 = analyze_stage7(
                stage1.parsed_report,
                coverage,
                project.function_catalog,
                stage5.recovery.constraint_index,
                llm_call=lambda system, prompt, max_tokens: (
                    analyzer.call_llm(system, prompt, max_tokens=max_tokens)
                ),
                max_paths=int(getattr(args, "stage7_max_paths", 0)),
                vote_count=1,
                max_source_lines_per_function=int(
                    getattr(args, "stage7_source_lines", 60)
                ),
                max_semantic_constraints=int(
                    getattr(args, "stage7_semantic_limit", 32)
                ),
                trace=stage2.trace,
                constraint_representation=stage4.constraint_representation,
                enable_unsat_core_reuse=bool(
                    getattr(args, "unsat_core_reuse", True)
                ),
            )
        stage7_span.set_output(
            verdict=stage7.verdict,
            feasible_paths=stage7.plan.feasible_path_count,
            selected_paths=stage7.plan.selected_path_count,
            evaluated_paths=stage7.evaluated_path_count,
            conclusive_bug_paths=stage7.conclusive_bug_path_count,
            conclusive_no_bug_paths=(
                stage7.conclusive_no_bug_path_count
            ),
            unknown_paths=stage7.unknown_path_count,
        )
        print(
            f"{stage_label(7)}: verdict={stage7.verdict}; "
            f"feasible={stage7.plan.feasible_path_count}, "
            f"selected={stage7.plan.selected_path_count}, "
            f"evaluated={stage7.evaluated_path_count}"
        )

    return _write_result(
        args=args,
        report_ref=report_ref,
        source_root=source_root,
        parsed_report=stage1.parsed_report,
        entry_fn=entry_fn,
        verdict=stage7.verdict,
        verdict_step=_stage7_verdict_step(stage7),
        verdict_reason=stage7.reason,
        verdict_steps=[stage7.reason],
        stage4=stage4,
        stage5=stage5,
        coverage=coverage,
        stage7=stage7,
        lite_graph=lite_graph,
        trace=stage2.trace,
        critical=critical,
        monitor=monitor,
        total_start=total_start,
    )


def _write_result(
    *,
    args,
    report_ref,
    source_root,
    parsed_report,
    entry_fn,
    verdict,
    verdict_step,
    verdict_reason,
    verdict_steps,
    stage4,
    stage5,
    coverage,
    stage7,
    lite_graph,
    trace,
    critical,
    monitor: ExecutionMonitor,
    total_start: float,
):
    monitoring = monitor.to_dict()
    output = {
        **report_fields(report_ref),
        "algorithm": "stage1-7",
        "pipeline_version": "stage1-7",
        "project": source_root.name,
        "entry_function": entry_fn,
        "bug_type": parsed_report.metadata.bug_type,
        "verdict": verdict,
        "verdict_step": verdict_step,
        "verdict_reason": verdict_reason,
        "verdict_steps": list(verdict_steps),
        "constraint_analysis": _constraint_analysis_dict(stage4),
        "semantic_constraints": (
            stage5.recovery.to_dict() if stage5 is not None else None
        ),
        "path_coverage": (
            coverage.to_dict(include_patterns=False)
            if coverage is not None else None
        ),
        "stage7": stage7.to_dict() if stage7 is not None else None,
        "path_space": {
            "total_feasible_candidates": (
                coverage.feasible if coverage is not None else 0
            ),
            "whole_path_bound": (
                coverage.candidate_pattern_count
                if coverage is not None else 0
            ),
        },
        "trace_execution": trace.to_dict(),
        "critical_branches": (
            critical.to_dict() if critical is not None else None
        ),
        "lite_graph": (
            lite_graph.to_dict() if lite_graph is not None else None
        ),
        "code_model": code_model_report(parsed_report, source_root),
        "monitoring": monitoring,
        "llm_usage": monitoring["llm"],
        "total_elapsed_sec": round(time.time() - total_start, 3),
    }
    out_path = report_out_path(args, report_ref)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _print_monitoring(monitor.to_dict())
    _write_output(out_path, output, total_start)
    return output


def _ensure_report_ref(report_ref):
    from report_frontend import ReportRef

    if isinstance(report_ref, ReportRef):
        return report_ref
    return ReportRef.parse(str(report_ref))


def _stage4_is_decisive(stage4) -> bool:
    if stage4.report_contradictions or stage4.entry_finding is not None:
        return True
    if stage4.status != "unsat":
        return False
    return not _stage4_contradictions_span_loop_writes(stage4)


def _stage4_contradictions_span_loop_writes(stage4) -> bool:
    solution = getattr(stage4, "constraint_solution", None)
    bundle = getattr(solution, "bundle", None) or {}
    facts = {
        str(item.get("fact_id") or ""): item
        for item in bundle.get("facts") or ()
        if isinstance(item, dict)
    }
    bindings = (
        bundle.get("state_bindings")
        or getattr(stage4, "cumulative_state", None)
        or {}
    )
    contradictions = list(stage4.contradictions or ())
    if not contradictions:
        return False
    for contradiction in contradictions:
        subject = str(contradiction.get("subject") or "")
        basis = [
            facts.get(str(item))
            for item in contradiction.get("basis_ids") or ()
        ]
        basis = [item for item in basis if item is not None]
        events = {
            event
            for item in basis
            for event in item.get("event_numbers") or ()
        }
        if not subject or len(events) < 2:
            continue
        for value in bindings.values():
            if re.search(
                rf"\b{re.escape(subject)}\s*=",
                str(value),
            ):
                return True
    return False


def _stage4_reason(stage4) -> str:
    solution = _stage4_solution_dict(stage4)
    if stage4.report_contradictions:
        return stage4.report_contradictions[0].reason()
    if stage4.entry_finding is not None:
        return stage4.entry_finding.reason()
    return str(
        solution.get("reason")
        or solution.get("vote_reason")
        or "Stage 4 constraints are unsatisfiable"
    )


def _stage4_verdict_step(stage4) -> str:
    if stage4.report_contradictions:
        return stage_step(4, "（报告路径同一条件反向）")
    if stage4.entry_finding is not None:
        return stage_step(4, "（入口状态穿过必然终止的检查）")
    return stage_step(4, "（全局数据约束不可满足）")


def _stage7_verdict_step(stage7: Stage7Analysis) -> str:
    if stage7.verdict == "TP":
        return stage_step(7, "路径可行且报告 bug 可达")
    if stage7.verdict == "FP":
        return stage_step(7, "精确可行路径空间全部被否定")
    return stage_step(7, "路径空间未完全解决")


def _print_monitoring(monitoring: dict) -> None:
    print(f"\n{'=' * 70}")
    print("STAGE TIMING AND LLM TOKENS")
    print(f"{'=' * 70}")
    token_by_stage = (
        monitoring.get("llm", {}).get("by_stage", {})
    )
    for stage, elapsed_ms in monitoring.get("stage_totals_ms", {}).items():
        usage = token_by_stage.get(stage, {})
        print(
            f"Stage {stage}: {elapsed_ms / 1000.0:.3f}s"
            f" | LLM calls={usage.get('calls', 0)}"
            f" | tokens={usage.get('total_tokens', 0)}"
            f" (prompt={usage.get('prompt_tokens', 0)}, "
            f"completion={usage.get('completion_tokens', 0)})"
        )
    llm = monitoring.get("llm", {})
    print(
        f"LLM total: calls={llm.get('call_count', 0)} "
        f"prompt={llm.get('prompt_tokens', 0)} "
        f"completion={llm.get('completion_tokens', 0)} "
        f"total={llm.get('total_tokens', 0)}"
    )


__all__ = ["process_report_stage1_7"]
