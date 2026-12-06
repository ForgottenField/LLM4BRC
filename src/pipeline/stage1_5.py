"""Integrated deterministic Stages 1-5 runner with monitoring."""

from __future__ import annotations

import re
import time
from dataclasses import replace
from pathlib import Path

from llm_client.base import current_llm_thinking_mode, llm_thinking_mode
from pipeline.artifacts import (
    _write_output,
    code_model_report,
    report_fields,
    report_out_path,
)
from pipeline.compile_commands import compile_commands_for_root
from pipeline.lite_graph import build_lite_graph
from pipeline.monitoring import ExecutionMonitor
from pipeline.optional_poc import poc_enabled, run_optional_poc_verification
from pipeline.outcomes import Verdict
from pipeline.models import (
    Stage5FinalAnalysis,
)
from pipeline.path_coverage import (
    PathCoverageAnalysis,
    refine_materialized_path_space,
)
from pipeline.project_paths import resolve_paths
from pipeline.stage_drivers import (
    _build_analyzer,
    _constraint_analysis_dict,
    _stage1_assemble,
    _stage1_parse,
    _stage1_resolve_entry,
    _stage2_extend_caches,
    _stage2_trace,
    _stage3_slice,
    _stage4_extract_unified_constraints,
    _report_path_solution_dict,
)
from pipeline.final_stage import run_path_constraint_precheck
from pipeline.stage5_path_selection import (
    Stage5Analysis,
    analyze_stage5,
    build_stage5_selection_plan,
)
from pipeline.stages import stage_label, stage_step


def _stage5_arg(args, name: str, default):
    """Read one Stage 5 option."""
    return getattr(args, f"stage5_{name}", default)


def _stage4_semantic_categories(args) -> tuple[str, ...]:
    raw = str(getattr(
        args,
        "stage4_semantic_categories",
        "call_memory",
    ) or "call_memory")
    return tuple(dict.fromkeys(
        item.strip()
        for item in raw.split(",")
        if item.strip()
    ))


def process_report_stage1_5(args, report_ref):
    """Run one report through the complete Stage 1-5 pipeline."""
    with llm_thinking_mode(getattr(args, "llm_thinking", None)):
        return _process_report_stage1_5(args, report_ref)


def _process_report_stage1_5(args, report_ref):
    """Run the Stage 1-5 pipeline under the active thinking-mode context."""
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
            "max_call_depth": int(getattr(args, "max_call_depth", 3)),
            "compile_commands": (
                str(compile_commands) if compile_commands else None
            ),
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
            compile_commands=compile_commands,
            max_call_depth=int(getattr(args, "max_call_depth", 3)),
            timeout=float(getattr(args, "lite_graph_timeout", 60.0)),
            use_project_syntax_index=bool(
                getattr(args, "project_syntax_index", True)
            ),
            project_index_timeout=float(
                getattr(args, "project_syntax_index_timeout", 300.0)
            ),
            project_index_chunk_size=int(
                getattr(args, "project_syntax_index_chunk_size", 256)
            ),
            project_index_parallelism=int(
                getattr(args, "project_syntax_index_parallelism", 8)
            ),
        )
        stage2_span.set_output(
            anchors=len(stage2.trace.anchors),
            branches=len(stage2.trace.branch_anchors),
            unknown_branches=stage2.trace.unknown_branches,
            regions=len(stage2.trace.regions),
            expanded_regions=(
                len(stage2.expansion.expanded_regions)
                if stage2.expansion is not None else 0
            ),
            resolved_call_sites=(
                len(stage2.expansion.graph_expansion.call_sites)
                if stage2.expansion is not None
                and stage2.expansion.graph_expansion is not None else 0
            ),
            project_syntax_index=(
                stage2.expansion.graph_expansion.project_syntax_index
                if stage2.expansion is not None
                and stage2.expansion.graph_expansion is not None else None
            ),
            connectivity=(
                stage2.trace.connectivity.get("counts")
                if stage2.trace.connectivity is not None else None
            ),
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

    if bool(getattr(args, "cache_prewarm_only", False)):
        monitoring = monitor.to_dict()
        return {
            **report_fields(report_ref),
            "project": source_root.name,
            "report_file": report_ref.path.name,
            "algorithm": "stage1-2-cache-prewarm",
            "pipeline_version": "stage1-5",
            "verdict": "CACHE_PREWARMED",
            "verdict_step": "Stage 2 cache prewarm completed",
            "verdict_reason": (
                "Stage 1-2 completed; analysis stopped before Stage 3."
            ),
            "total_elapsed_sec": round(time.time() - total_start, 1),
            "entry_function": entry_fn,
            "bug_type": stage1.parsed_report.metadata.bug_type,
            "trace_execution": stage2.trace.to_dict(),
            "code_model": code_model_report(
                stage1.parsed_report,
                source_root,
            ),
            "monitoring": monitoring,
            "llm_usage": monitoring["llm"],
        }

    with monitor.measure(
        stage="3",
        module="critical_branch_analysis",
        inputs={
            "trace_anchors": len(stage2.trace.anchors),
            "expanded_regions": (
                len(stage2.expansion.expanded_regions)
                if stage2.expansion is not None else 0
            ),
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
            report_key=report_ref.key,
            project_name=source_root.name,
            trace_expansion=stage2.expansion,
            max_patterns=int(getattr(args, "max_patterns", 200_000)),
            max_graph_states=int(
                getattr(args, "max_graph_states", 200_000)
            ),
            max_loop_iterations=int(
                getattr(args, "max_loop_iterations", 2)
            ),
            max_loop_paths_per_scc=int(
                getattr(args, "max_loop_paths_per_scc", 64)
            ),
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
            path_patterns=(
                critical.path_space.materialized_pattern_count
                if critical is not None
                and critical.path_space is not None else 0
            ),
            guard_pruned_patterns=(
                critical.path_space.guard_pruned_pattern_count
                if critical is not None
                and critical.path_space is not None else 0
            ),
        )
        if critical is not None and critical.path_space is not None:
            path_space = critical.path_space
            print(
                f"{stage_label(3)} path space: "
                f"{path_space.coverage_obligation_count} obligation(s), "
                f"{path_space.candidate_pattern_count} candidate "
                f"pattern(s), {path_space.feasible} feasible, "
                f"{path_space.structurally_infeasible} structurally "
                f"infeasible, "
                f"{path_space.guard_pruned_pattern_count} guard-pruned"
            )

    if (
        stage3.rule_findings is not None
        and stage3.rule_findings.decisive
    ):
        reason = stage3.rule_findings.findings[0].reason
        return _write_result(
            args=args,
            report_ref=report_ref,
            source_root=source_root,
            parsed_report=stage1.parsed_report,
            entry_fn=entry_fn,
            verdict=Verdict.FP.value,
            verdict_step=stage_step(3, "（报告路径规则不可满足）"),
            verdict_reason=reason,
            verdict_steps=[reason],
            stage4=None,
            semantic_recovery=None,
            coverage=stage3.path_space,
            path_selection=None,
            lite_graph=lite_graph,
            trace=stage2.trace,
            critical=critical,
            monitor=monitor,
            total_start=total_start,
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
        module="unified_constraint_extraction",
        inputs={
            "trace_regions": len(stage2.trace.regions),
            "dependency_functions": (
                len(critical.dependency_functions) if critical else 0
            ),
            "path_constraints": (
                len(stage3.path_constraint_ir.path_constraints)
                if stage3.path_constraint_ir is not None else 0
            ),
            "semantic_fact_cases_per_batch": int(getattr(
                args,
                "stage4_semantic_cases_per_batch",
                6,
            )),
            "semantic_fact_parallelism": int(getattr(
                args,
                "stage4_semantic_parallelism",
                3,
            )),
            "semantic_fact_categories": list(_stage4_semantic_categories(
                args
            )),
        },
    ) as stage4_span:
        unified_constraints = _stage4_extract_unified_constraints(
            analyzer,
            stage1.parsed_report,
            source_root,
            stage3=stage3,
            trace_execution=stage2.trace,
            critical_analysis=critical,
            function_catalog=project.function_catalog,
            sdg=project.sdg,
            compile_commands=compile_commands,
            profiler=getattr(args, "stage_profiler", None),
            report_key=report_ref.key,
            project_name=source_root.name,
            enable_llm_candidates=bool(
                getattr(args, "semantic_llm_candidates", True)
            ),
            semantic_fact_cases_per_batch=int(getattr(
                args,
                "stage4_semantic_cases_per_batch",
                6,
            )),
            semantic_fact_parallelism=int(getattr(
                args,
                "stage4_semantic_parallelism",
                3,
            )),
            semantic_fact_categories=_stage4_semantic_categories(args),
        )
        stage4_span.set_output(
            atoms=len(unified_constraints.constraint_ir.atoms),
            path_constraints=len(
                unified_constraints.path_constraint_ir.path_constraints
            ),
            semantic_constraints=len(
                unified_constraints.semantic_recovery.constraints
            ),
            external_contract_cache=dict(
                unified_constraints.external_contract_cache
            ),
        )

    fault_variables = tuple(
        str(getattr(item, "name", "") or "")
        for item in getattr(critical, "fault_variables", ())
        if str(getattr(item, "name", "") or "")
    )

    with monitor.measure(
        stage="5",
        module="path_constraint_precheck",
        inputs={
            "structural_patterns": (
                stage3.path_space.materialized_pattern_count
                if stage3.path_space is not None else 0
            ),
            "semantic_constraints": len(
                unified_constraints.semantic_recovery.constraints
            ),
        },
    ) as report_path_span:
        stage4 = run_path_constraint_precheck(
            analyzer,
            stage1.parsed_report,
            source_root,
            unified_constraints,
            sdg=project.sdg,
            compile_commands=compile_commands,
            trace_execution=stage2.trace,
            function_catalog=project.function_catalog,
        )
        report_path_span.set_output(
            status=stage4.status,
            contradictions=len(stage4.contradictions),
        )

    if _report_path_is_decisive(stage4):
        final_analysis = Stage5FinalAnalysis(
            verdict=Verdict.FP.value,
            reason=_report_path_reason(stage4),
            report_path_solution=stage4,
            coverage=stage3.path_space,
        )
        return _write_result(
            args=args,
            report_ref=report_ref,
            source_root=source_root,
            parsed_report=stage1.parsed_report,
            entry_fn=entry_fn,
            verdict=Verdict.FP.value,
            verdict_step=_report_path_verdict_step(stage4),
            verdict_reason=_report_path_reason(stage4),
            verdict_steps=[_report_path_reason(stage4)],
            stage4=stage4,
            semantic_recovery=unified_constraints.semantic_recovery,
            coverage=stage3.path_space,
            path_selection=None,
            lite_graph=lite_graph,
            trace=stage2.trace,
            critical=critical,
            monitor=monitor,
            total_start=total_start,
            unified_constraints=unified_constraints,
            stage5_final=final_analysis,
        )

    with monitor.measure(
        stage="5",
        module="stage3_path_space_semantic_filter",
        inputs={
            "structural_patterns": (
                stage3.path_space.materialized_pattern_count
                if stage3.path_space is not None else 0
            ),
            "semantic_constraints": len(
                unified_constraints.semantic_recovery.constraints
            ),
        },
    ) as path_space_span:
        if stage3.path_space is not None:
            coverage = refine_materialized_path_space(
                stage3.path_space,
                unified_constraints.semantic_recovery,
            )
            diagnostics = list(critical.diagnostics if critical else ())
            diagnostics.extend(
                item for item in coverage.diagnostics
                if item not in diagnostics
            )
            if critical is not None:
                critical = replace(
                    critical,
                    path_space=coverage,
                    truncated=critical.truncated or coverage.truncated,
                    diagnostics=tuple(diagnostics),
                )
        else:
            coverage = PathCoverageAnalysis(
                critical_branches=(),
                patterns=(),
                diagnostics=("no Stage 3 path space available",),
            )
        path_space_span.set_output(
            feasible=coverage.feasible,
            structurally_infeasible=coverage.structurally_infeasible,
            semantically_infeasible=coverage.semantically_infeasible,
            unresolved=coverage.unresolved,
            truncated=coverage.truncated,
        )
        print(
            f"{stage_label(3)} semantic path filter: "
            f"{coverage.feasible} feasible, "
            f"{coverage.semantically_infeasible} semantically infeasible, "
            f"{coverage.unresolved} unresolved"
        )

    with monitor.measure(
        stage="5",
        module="path_selection_and_feasibility",
        inputs={
            "feasible_paths": coverage.feasible,
            "max_feasible_paths": int(
                _stage5_arg(args, "max_feasible_paths", 128)
            ),
            "max_paths": int(_stage5_arg(args, "max_paths", 0)),
            "solver_phases": "constraint_then_optional_construction",
            "select_only": bool(_stage5_arg(args, "select_only", False)),
            "llm_parallelism": int(
                _stage5_arg(args, "llm_parallelism", 2)
            ),
            "scout_first": bool(
                _stage5_arg(args, "scout_first", True)
            ),
            "scout_first_min_paths": int(
                _stage5_arg(args, "scout_first_min_paths", 4)
            ),
            "split_constraint_construction": bool(
                _stage5_arg(
                    args,
                    "split_constraint_construction",
                    True,
                )
            ),
        },
    ) as stage5_span:
        if bool(_stage5_arg(args, "select_only", False)):
            selection_plan = build_stage5_selection_plan(
                coverage,
                project.function_catalog,
                unified_constraints.semantic_recovery.constraint_index,
                max_paths=int(_stage5_arg(args, "max_paths", 0)),
                max_source_lines_per_function=int(
                    _stage5_arg(args, "source_lines", 60)
                ),
                max_semantic_constraints=int(
                    _stage5_arg(args, "semantic_limit", 32)
                ),
                trace=stage2.trace,
                report_function=stage1.parsed_report.metadata.function_name,
                path_constraint_ir=stage4.path_constraint_ir,
                semantic_facts=unified_constraints.semantic_fact_ir.facts,
                fault_variables=fault_variables,
            )
            stage5_analysis = Stage5Analysis(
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
            stage5_analysis = analyze_stage5(
                stage1.parsed_report,
                coverage,
                project.function_catalog,
                unified_constraints.semantic_recovery.constraint_index,
                llm_call=lambda system, prompt, max_tokens: (
                    analyzer.call_llm(
                        system,
                        prompt,
                        max_tokens=max_tokens,
                        thinking=current_llm_thinking_mode(),
                    )
                ),
                max_feasible_paths=int(
                    _stage5_arg(args, "max_feasible_paths", 128)
                ),
                max_paths=int(_stage5_arg(args, "max_paths", 0)),
                vote_count=1,
                max_source_lines_per_function=int(
                    _stage5_arg(args, "source_lines", 60)
                ),
                max_semantic_constraints=int(
                    _stage5_arg(args, "semantic_limit", 32)
                ),
                trace=stage2.trace,
                path_constraint_ir=stage4.path_constraint_ir,
                semantic_facts=unified_constraints.semantic_fact_ir.facts,
                fault_variables=fault_variables,
                enable_unsat_core_reuse=bool(
                    getattr(args, "unsat_core_reuse", True)
                ),
                llm_parallelism=int(
                    _stage5_arg(args, "llm_parallelism", 2)
                ),
                scout_first=bool(
                    _stage5_arg(args, "scout_first", True)
                ),
                scout_first_min_paths=int(
                    _stage5_arg(args, "scout_first_min_paths", 4)
                ),
                split_constraint_construction=bool(
                    _stage5_arg(
                        args,
                        "split_constraint_construction",
                        True,
                    )
                ),
            )
        stage5_span.set_output(
            verdict=stage5_analysis.verdict,
            feasible_paths=stage5_analysis.plan.feasible_path_count,
            selected_paths=stage5_analysis.plan.selected_path_count,
            evaluated_paths=stage5_analysis.evaluated_path_count,
            conclusive_bug_paths=stage5_analysis.conclusive_bug_path_count,
            conclusive_no_bug_paths=(
                stage5_analysis.conclusive_no_bug_path_count
            ),
            unknown_paths=stage5_analysis.unknown_path_count,
        )
        print(
            f"{stage_label(5)}: verdict={stage5_analysis.verdict}; "
            f"feasible={stage5_analysis.plan.feasible_path_count}, "
            f"selected={stage5_analysis.plan.selected_path_count}, "
            f"evaluated={stage5_analysis.evaluated_path_count}"
        )

    final_analysis = Stage5FinalAnalysis(
        verdict=stage5_analysis.verdict,
        reason=stage5_analysis.reason,
        report_path_solution=stage4,
        path_selection=stage5_analysis,
        coverage=coverage,
        diagnostics=stage5_analysis.diagnostics,
    )
    poc_verification = None
    if stage5_analysis.verdict == "TP" and poc_enabled(args):
        with monitor.measure(
            stage="5",
            module="optional_poc_verification",
            inputs={
                "selected_paths": (
                    stage5_analysis.plan.selected_path_count
                ),
                "max_rounds": int(
                    getattr(args, "poc_max_rounds", 3)
                ),
            },
        ) as poc_span:
            try:
                poc_verification = run_optional_poc_verification(
                    analyzer,
                    stage1.parsed_report,
                    source_root,
                    stage5_analysis,
                    report_ref=report_ref,
                    poc_output_dir=(
                        getattr(args, "poc_output_dir", None)
                        or report_out_path(args, report_ref).parent / "pocs"
                    ),
                    max_rounds=int(getattr(args, "poc_max_rounds", 3)),
                )
            except Exception as exc:  # noqa: BLE001 - debug helper only
                poc_verification = {
                    "enabled": True,
                    "advisory_only": True,
                    "verdict_unchanged": True,
                    "stage5_verdict": "TP",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            poc_span.set_output(
                conclusion=(
                    poc_verification or {}
                ).get("conclusion"),
                triggered=(poc_verification or {}).get("triggered"),
                error=(poc_verification or {}).get("error"),
            )
    return _write_result(
        args=args,
        report_ref=report_ref,
        source_root=source_root,
        parsed_report=stage1.parsed_report,
        entry_fn=entry_fn,
        verdict=stage5_analysis.verdict,
        verdict_step=_stage5_verdict_step(stage5_analysis),
        verdict_reason=stage5_analysis.reason,
        verdict_steps=[stage5_analysis.reason],
        stage4=stage4,
        semantic_recovery=unified_constraints.semantic_recovery,
        coverage=coverage,
        path_selection=stage5_analysis,
        lite_graph=lite_graph,
        trace=stage2.trace,
        critical=critical,
        monitor=monitor,
        total_start=total_start,
        unified_constraints=unified_constraints,
        stage5_final=final_analysis,
        poc_verification=poc_verification,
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
    semantic_recovery,
    coverage,
    path_selection,
    lite_graph,
    trace,
    critical,
    monitor: ExecutionMonitor,
    total_start: float,
    unified_constraints=None,
    stage5_final=None,
    poc_verification=None,
):
    monitoring = monitor.to_dict()
    output = {
        **report_fields(report_ref),
        "algorithm": "stage1-5",
        "pipeline_version": "stage1-5",
        "project": source_root.name,
        "entry_function": entry_fn,
        "bug_type": parsed_report.metadata.bug_type,
        "verdict": verdict,
        "verdict_step": verdict_step,
        "verdict_reason": verdict_reason,
        "verdict_steps": list(verdict_steps),
        "constraint_analysis": _constraint_analysis_dict(stage4),
        "constraint_ir": (
            unified_constraints.constraint_ir.to_dict()
            if unified_constraints is not None else None
        ),
        "semantic_fact_ir": (
            unified_constraints.semantic_fact_ir.to_dict()
            if unified_constraints is not None else None
        ),
        "callee_information": (
            unified_constraints.callee_information.to_dict()
            if (
                unified_constraints is not None
                and unified_constraints.callee_information is not None
            ) else None
        ),
        "external_contract_cache": (
            dict(unified_constraints.external_contract_cache)
            if unified_constraints is not None else None
        ),
        "semantic_constraints": (
            (
                getattr(
                    semantic_recovery,
                    "recovery",
                    semantic_recovery,
                ).to_dict()
            ) if semantic_recovery is not None else None
        ),
        "path_space_analysis": (
            coverage.to_dict(include_patterns=False)
            if coverage is not None else None
        ),
        "stage5": (
            stage5_final.to_dict()
            if stage5_final is not None
            else (
                path_selection.to_dict()
                if path_selection is not None else None
            )
        ),
        "poc_verification": poc_verification,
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


def _report_path_is_decisive(stage4) -> bool:
    if stage4.report_contradictions or stage4.entry_finding is not None:
        return True
    if stage4.status != "unsat":
        return False
    return not _report_path_contradictions_span_loop_writes(stage4)


def _report_path_contradictions_span_loop_writes(stage4) -> bool:
    solution = getattr(stage4, "constraint_solution", None)
    bundle = (
        solution.get("bundle")
        if isinstance(solution, dict) else
        getattr(solution, "bundle", None)
    ) or {}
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


def _report_path_reason(stage4) -> str:
    solution = _report_path_solution_dict(stage4)
    if stage4.report_contradictions:
        return stage4.report_contradictions[0].reason()
    if stage4.entry_finding is not None:
        return stage4.entry_finding.reason()
    return str(
        solution.get("reason")
        or solution.get("vote_reason")
        or "Stage 4 constraints are unsatisfiable"
    )


def _report_path_verdict_step(stage4) -> str:
    if stage4.report_contradictions:
        return stage_step(5, "（报告路径同一条件反向）")
    if stage4.entry_finding is not None:
        return stage_step(5, "（入口状态穿过必然终止的检查）")
    return stage_step(5, "（全局数据约束不可满足）")


def _stage5_verdict_step(stage5: Stage5Analysis) -> str:
    if stage5.verdict == "TP":
        return stage_step(5, "路径可行且报告 bug 可达")
    if stage5.verdict == "FP":
        return stage_step(5, "精确可行路径空间全部被否定")
    return stage_step(5, "路径空间未完全解决")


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


__all__ = [
    "process_report_stage1_5",
]
