"""Internal drivers for the active Stage 1-5 pipeline.

These adapters retain the proven stage behavior while exposing only the
entry points consumed by ``stage1_5.py``. Legacy report-level exploration and
PoC verdict code is intentionally not part of this module.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from llm_client.base import LLMConfig
from llm_client.config import provider_spec
from llm_client.credentials import (
    CredentialConfigError,
    ProviderConfig,
    load_provider_config,
)
from graph.cfg.cache import CFGCacheSet
from graph.cfg.feasibility import (
    extract_assumptions_from_events,
    resolve_source_file_for_cfg,
)
from graph.callgraph.builder import ensure_callgraph
from constraints.report_bundle import build_global_constraint_bundle
from report.models import code_model_of
from services.path_analyzer import FPAnalyzer
from pipeline.compile_commands import compile_commands_for_root
from pipeline.critical_branches import analyze_critical_branches
from pipeline.callee_information import build_callee_information_audit
from pipeline.external_contract_cache import ExternalCalleeContractCache
from pipeline.unknown_callee_contracts import recover_unknown_callee_contracts
from pipeline.path_rules import validate_report_path_rules
from pipeline.execution_constraints import build_path_constraint_ir
from pipeline.report_path_solver import (
    entry_state_finding_payload,
    report_path_contradiction_payload,
)
from pipeline.function_catalog import build_function_catalog
from pipeline.layout import REPO_ROOT, get_logger
from tree_sitter_backend import get_graph_cache
from pipeline.models import (
    AssembledProject,
    Stage1Parse,
    Stage2Trace,
    Stage3Slice,
    ReportPathAnalysis,
    Stage4UnifiedConstraints,
    Stage5SemanticRecovery,
)
from pipeline.unified_constraints import build_unified_constraint_ir_from_ir
from pipeline.semantic_fact_ir import build_semantic_fact_ir
from pipeline.project_paths import resolve_cfg_cache, load_sdg
from pipeline.semantic_constraints import (
    SemanticConstraintRecovery,
    recover_semantic_constraints,
)
from pipeline.semantic_dependencies import BugRelevantSemanticDependencySet
from pipeline.semantic_facts import SemanticFactSet
from pipeline.semantic_fact_llm import recover_llm_semantic_facts
from pipeline.stages import (
    infer_entry_function,
    build_slice_mask,
    parse_report,
    segment_path,
    stage_label,
)
from pipeline.trace_expansion import expand_trace_execution
from pipeline.trace_path import build_trace_execution

logger = get_logger()

def _stage1_parse(args, report_ref, source_root) -> Stage1Parse:
    """Stage 1a: the report through the frontend, rendered into the legacy dicts."""
    # ── Stage 1: parse the report, then assemble the project data ──
    t0 = time.time()
    # Parse through the *ref*, not `report_path`: one finding is one unit of
    # work, and the selector is the half of the ref that names which one.  It
    # was dropped here (the line above rebinds `report_path` to `ref.path`), so
    # every run reached the frontend with a selector-less ref and a
    # multi-finding document — which `load` correctly refuses, since picking one
    # itself would be a silent choice.  `--report '<doc>::<finding>'` and the
    # `--scan-dir` expansion both died there, i.e. no SARIF finding could be
    # analysed at all.
    parsed_report, bug_path, loaded = parse_report(
        report_ref, source_root, report_format=getattr(args, "report_format", None),
    )
    entry_fn = parsed_report.metadata.function_name
    print(f"{stage_label(1)}: Parsed report — {entry_fn or '(unnamed)'} | "
          f"{parsed_report.metadata.bug_type} "
          f"({len(parsed_report.path_events)} events) [{time.time()-t0:.1f}s]")
    code_summary = loaded.summary()["code"]
    print(f"  └ {loaded.document.format.value} / {loaded.finding.analyzer.value}"
          + (f" · finding {loaded.ref.selector}" if loaded.ref.selector else "")
          + f" · 报告路径解析 {code_summary['resolved_files']}/"
            f"{code_summary['reported_files']}"
          + (f" · 弱匹配 {len(code_summary['weak'])}" if code_summary["weak"] else "")
          + (f" · 未解析 {len(code_summary['unresolved'])}"
             if code_summary["unresolved"] else ""))
    return Stage1Parse(parsed_report, bug_path, loaded, entry_fn)

def _stage1_assemble(
    source_root,
    cfg_cache_path,
    pdg_path,
    parsed_report,
    *,
    lite_graph=None,
    loaded=None,
    bug_path=None,
    prefer_exact: bool = False,
    callgraph_path: Path | None = None,
) -> AssembledProject:
    """Stage 1b: select the graph backend and load the available CFG cache."""
    # ── Stage 1 (cont.): load the SDG + the CFG cache ──
    # The CFG cache is per translation unit, so start from the bug host's own
    # cache and pull in the rest on demand once segmentation reveals which
    # files the path actually visits (stage 2 below).
    t0 = time.time()
    cache_set = CFGCacheSet(
        project_name=source_root.name, source_root=str(source_root),
    )
    if cfg_cache_path is not None:
        cache_set.add_cache_file(cfg_cache_path)
    else:
        bug_source = resolve_source_file_for_cfg(parsed_report, str(source_root))
        if not cache_set.ensure(bug_source):
            logger.warning(
                "no CFG cache for bug file %s — path files will be loaded on "
                "demand; preheat cfg_cache/%s/ offline to cover the rest",
                bug_source, source_root.name,
            )
    cfg_cache = cache_set.as_dict()
    use_lite = (
        not prefer_exact
        and lite_graph is not None
        and lite_graph.available
        and (
            _lite_covers_report(lite_graph, parsed_report)
            or pdg_path is None
        )
    )
    if use_lite:
        sdg = lite_graph.sdg
        graph_backend = "tree-sitter"
    elif pdg_path is not None:
        sdg = load_sdg(pdg_path)
        graph_backend = "exact"
    else:
        detail = getattr(lite_graph, "error", "") if lite_graph is not None else ""
        raise RuntimeError(
            "No analysis graph is available: Tree-sitter produced no usable "
            "graph"
            + (f" ({detail})" if detail else "")
            + " and no exact PDG artifact exists. Pass --pdg to use the exact "
              "fallback."
        )
    effective_callgraph_path = (
        callgraph_path
        if callgraph_path is not None
        else REPO_ROOT / f"callgraph_{source_root.name}.json"
    )
    if callgraph_path is not None and not callgraph_path.is_file():
        raise ValueError(
            f"Call graph artifact not found: {callgraph_path}"
        )
    graph_context = (
        getattr(lite_graph, "graph_cache_context", None)
        if use_lite and lite_graph is not None
        else get_graph_cache().prepare_sdg(
            source_root, sdg, backend=graph_backend,
        )
    )
    callgraph = ensure_callgraph(
        sdg,
        artifact_path=effective_callgraph_path,
        source=graph_backend,
        closed_world=False,
        cache_context=graph_context,
    )
    function_catalog = build_function_catalog(
        parsed_report,
        bug_path,
        getattr(lite_graph, "index", None),
        sdg,
        source_root,
        loaded=loaded,
    )
    catalog_summary = function_catalog.summary()
    if lite_graph is not None:
        lite_graph.summary["function_catalog"] = catalog_summary
    if lite_graph is not None:
        lite_graph.summary["selected_backend"] = graph_backend
        lite_graph.summary["exact_fallback_available"] = pdg_path is not None
    logger.info(
        "Call graph: %d functions, %d calls, %d unresolved",
        len(callgraph.functions),
        callgraph.metadata.get("call_count", 0),
        len(callgraph.unresolved_calls),
    )
    print(
        f"{stage_label(1)}: Loaded CFG ({len(cfg_cache)} fn) + "
        f"{graph_backend} SDG ({len(sdg.pdgs)} fn) "
        f"+ function catalog ({catalog_summary['bound']}/"
        f"{catalog_summary['events']} anchored) "
        f"[{time.time()-t0:.1f}s]"
    )
    return AssembledProject(
        cache_set,
        cfg_cache,
        sdg,
        graph_backend,
        function_catalog,
    )

def _lite_covers_report(lite_graph, parsed_report) -> bool:
    """Whether the bounded syntax graph covers the report entry location."""
    if lite_graph is None or not lite_graph.available:
        return False
    function_name = getattr(
        getattr(parsed_report, "metadata", None), "function_name", "",
    )
    if function_name and lite_graph.sdg.get_pdg(function_name) is not None:
        return True
    bug_file = getattr(
        getattr(parsed_report, "metadata", None), "bug_file", "",
    )
    bug_line = int(getattr(
        getattr(parsed_report, "metadata", None), "bug_line", 0,
    ) or 0)
    bug_name = Path(bug_file).name if bug_file else ""
    if not bug_name:
        return False
    for pdg in lite_graph.sdg.pdgs.values():
        if Path(pdg.source_file or "").name != bug_name:
            continue
        if not bug_line or any(
            node.source_line == bug_line for node in pdg.nodes.values()
        ):
            return True
    return False

def _stage1_resolve_entry(entry_fn, sdg, parsed_report) -> str:
    """The entry function, inferred from the PDG when the report named none."""
    # A report that names no entry function (every SARIF one) gets it from the
    # PDG now that the PDG is loaded.  Before segmentation, because the
    # caller-map walk and the CFG-cache last resort both want it.
    if not entry_fn:
        entry_fn = infer_entry_function(sdg, parsed_report)
        parsed_report.metadata.function_name = entry_fn
        print(f"{stage_label(1)}: entry function from PDG — {entry_fn or '(none found)'}")
    return entry_fn

def _stage2_trace(
    parsed_report,
    bug_path,
    sdg,
    source_root,
    loaded,
    lite_graph,
    function_catalog=None,
    *,
    compile_commands=None,
    max_call_depth: int = 3,
    timeout: float = 30.0,
    expand_interprocedural: bool = True,
    use_project_syntax_index: bool = True,
    project_index_timeout: float = 300.0,
    project_index_chunk_size: int = 256,
    project_index_parallelism: int = 8,
):
    """Stage 2: anchor the report, then expand local calls interprocedurally."""
    t0 = time.time()
    trace = build_trace_execution(
        parsed_report,
        bug_path,
        sdg,
        source_root,
        getattr(loaded, "code", None),
        lite_graph=lite_graph,
        function_catalog=function_catalog,
    )
    expansion = None
    if (
        expand_interprocedural
        and function_catalog is not None
        and getattr(lite_graph, "index", None) is not None
    ):
        expansion = expand_trace_execution(
            trace,
            sdg=sdg,
            function_catalog=function_catalog,
            code_index=getattr(lite_graph, "index", None),
            source_root=source_root,
            compile_commands=compile_commands,
            max_call_depth=max_call_depth,
            timeout=timeout,
            use_project_syntax_index=use_project_syntax_index,
            project_index_timeout=project_index_timeout,
            project_index_chunk_size=project_index_chunk_size,
            project_index_parallelism=project_index_parallelism,
        )
        trace = expansion.trace
    # Compatibility projection for stages that have not yet moved to the
    # global trace.  It is not the Stage 2 result contract.
    legacy = segment_path(
        parsed_report, sdg=sdg, source_root=str(source_root),
    )
    executed = sum(
        len(region.code) for region in trace.regions
    )
    pruned = sum(len(region.pruned_lines) for region in trace.regions)
    coverage = trace.anchor_coverage
    print(
        f"{stage_label(2)}: Anchored {coverage['function']}/{coverage['total']} "
        f"events; branches {coverage['branches_with_direction']}/"
        f"{coverage['branches']} directed; "
        f"executed code {executed} line(s), pruned {pruned} line(s), "
        f"unknown CFG branches {trace.unknown_branches}"
        + (
            f"; expanded {len(expansion.expanded_regions)} callable region(s), "
            f"resolved {len(expansion.graph_expansion.call_sites)} call site(s)"
            if expansion is not None
            and expansion.graph_expansion is not None
            else ""
        )
        + (
            f"; project syntax index "
            f"{expansion.graph_expansion.project_syntax_index.get('parsed_files', 0)}"
            f"/{expansion.graph_expansion.project_syntax_index.get('source_files', 0)} "
            f"file(s), cache="
            f"{expansion.graph_expansion.project_syntax_index.get('cache_status', 'unknown')}"
            if expansion is not None
            and expansion.graph_expansion is not None
            and expansion.graph_expansion.project_syntax_index is not None
            else ""
        )
        + " "
        f"[{time.time()-t0:.1f}s]"
    )
    return Stage2Trace(
        trace,
        legacy,
        time.time() - t0,
        expansion=expansion,
    )

def _stage2_extend_caches(cache_set, segments, cfg_cache, cfg_cache_path,
                          source_root, entry_fn) -> None:
    """Stage 2 (cont.): pull in the CFG of every file the segmented path crosses.

    ``cfg_cache`` is passed in only so the count printed is the merged view's, and
    so the last-resort lookup can tell "no cache anywhere" from "no cache for the
    bug file"; the mutation itself goes through ``cache_set`` so downstream
    compatibility consumers see the merged view.
    """
    # ── Stage 2 (cont.): load the CFG of every file the path crosses ──
    # ``cfg_cache`` is the live merged view shared with downstream stages.
    t0 = time.time()
    new_tus = [seg.function_file for seg in segments
               if seg.function_file and cache_set.ensure(seg.function_file)]
    if new_tus:
        print(f"{stage_label(2)}: +{len(new_tus)} CFG cache(s) for path files "
              f"({len(cfg_cache)} fn total) [{time.time()-t0:.1f}s]")

    # Nothing anywhere: the bug file wasn't a TU and the path's own files are
    # unresolved (report without per-file sections).  Locate the TU that
    # defines the entry function as a last resort.
    if not cfg_cache and cfg_cache_path is None:
        fallback = resolve_cfg_cache(source_root, entry_fn)
        if fallback is not None:
            logger.warning(
                "no CFG cache for any path file — falling back to %s "
                "(defines '%s')", fallback.name, entry_fn,
            )
            cache_set.add_cache_file(fallback)
    cache_set.warn_missing()

def _stage3_slice(
    sdg,
    parsed_report,
    bug_path,
    source_root,
    t0,
    *,
    trace_execution=None,
    function_catalog=None,
    lite_graph=None,
    compile_commands=None,
    max_call_depth: int = 3,
    max_patterns: int = 200_000,
    max_graph_states: int = 200_000,
    max_loop_iterations: int = 2,
    max_loop_paths_per_scc: int = 64,
    profiler=None,
    report_key: str = "",
    project_name: str = "",
    trace_expansion=None,
) -> Stage3Slice:
    """Stage 3: critical branches, dependency closure, and path space.

    ``trace_expansion`` is the Stage 2 result. Passing it avoids any duplicate
    call resolution or graph-cache access in Stage 3.

    ``t0`` is the caller's clock start (see the module docstring): it is *not*
    re-read here, because the analyzer's ready-print downstream measures from
    stage 3's start and the old body shared one local for both.
    """
    # Stage 3: extract fault-variable dependencies and their path space.
    file_index = sdg.build_file_index()
    critical_analysis = None
    path_constraint_ir = None
    rule_findings = None
    if (
        trace_execution is not None
        and trace_execution.anchors
        and function_catalog is not None
        and bug_path is not None
    ):
        critical_analysis = analyze_critical_branches(
            parsed_report,
            trace_execution,
            sdg,
            function_catalog,
            code_index=getattr(lite_graph, "index", None),
            source_root=source_root,
            compile_commands=compile_commands,
            max_call_depth=max_call_depth,
            max_patterns=max_patterns,
            max_graph_states=max_graph_states,
            max_loop_iterations=max_loop_iterations,
            max_loop_paths_per_scc=max_loop_paths_per_scc,
            profiler=profiler,
            report_key=report_key,
            project_name=project_name,
            trace_expansion=trace_expansion,
        )
        slice_mask = critical_analysis.to_slice_mask(sdg)
        slice_result = critical_analysis.to_slice_result(sdg)
        if not critical_analysis.fault_variables:
            logger.warning(
                "Critical-branch extraction found no report-type-specific "
                "fault variable"
            )
        if not slice_result.nodes:
            logger.warning(
                "Critical-branch dependency closure retained no PDG nodes"
            )
        path_constraint_ir = build_path_constraint_ir(
            trace_execution,
            critical_analysis=critical_analysis,
            sdg=sdg,
            function_catalog=function_catalog,
        )
        rule_findings = validate_report_path_rules(
            parsed_report,
            source_root,
            path_constraint_ir,
        )
    else:
        slice_mask, slice_result = build_slice_mask(
            sdg, parsed_report, bug_path, source_root, with_slice_result=True,
            file_index=file_index,
        )

    branch_decision_count = len(
        getattr(trace_execution, "branch_anchors", ())
    )
    if critical_analysis is not None:
        path_space = critical_analysis.path_space
        print(
            f"{stage_label(3)}: fault variables "
            f"{len(critical_analysis.fault_variables)}; path branches "
            f"{critical_analysis.path_branch_count}; critical branches "
            f"{critical_analysis.critical_branch_count}; cross-function "
            f"dependencies {len(critical_analysis.dependency_functions)}; "
            f"{branch_decision_count} trace branch anchor(s)"
        )
        if path_space is not None:
            print(
                f"{stage_label(3)} path space: "
                f"{path_space.coverage_obligation_count} obligation(s), "
                f"{path_space.candidate_pattern_count} candidate "
                f"pattern(s), {path_space.feasible} feasible"
            )
    else:
        print(
            f"{stage_label(3)}: {branch_decision_count} "
            "trace branch anchor(s)"
        )
    return Stage3Slice(
        file_index,
        slice_mask,
        slice_result,
        critical_analysis,
        (
            critical_analysis.path_space
            if critical_analysis is not None else None
        ),
        path_constraint_ir,
        rule_findings,
    )

def _build_analyzer(
    args, source_root, pdg_path, t0, sdg=None, lite_graph=None,
) -> FPAnalyzer:
    """The LLM provider and analyzer used by Stages 4, 9, and 10."""
    spec = provider_spec(getattr(args, "provider", "deepseek"))
    try:
        provider_config = load_provider_config(
            spec.name,
            getattr(args, "api_key_file", None),
        )
    except CredentialConfigError:
        provider_config = ProviderConfig(api_key="")
    api_key = getattr(args, "api_key", "") or provider_config.api_key
    if not api_key:
        raise CredentialConfigError(
            f"no API key is configured for provider {spec.name!r}"
        )
    model = (
        getattr(args, "model", None)
        or provider_config.model
        or spec.default_model
    )
    config = LLMConfig(
        provider_name=spec.name,
        api_key=api_key,
        base_url=(
            getattr(args, "base_url", None)
            or provider_config.base_url
        ),
        default_model=model,
        default_timeout=getattr(args, "llm_timeout", None),
    )
    # FPAnalyzer creates LLMProvider internally from config
    analyzer = FPAnalyzer(
        llm_config=config,
        model=model,
        source_root=str(source_root),
        pdg_path=str(pdg_path) if pdg_path is not None else None,
        report_format=getattr(args, "report_format", None),
        sdg=sdg,
    )
    analyzer._compile_commands = str(
        compile_commands_for_root(args, source_root) or ""
    )
    analyzer._thinking_override = getattr(args, "llm_thinking", None)
    analyzer._reasoning_effort_override = getattr(
        args,
        "llm_reasoning_effort",
        None,
    )
    if lite_graph is not None and lite_graph.prompt_text:
        analyzer.set_lite_evidence(lite_graph.prompt_text)
    print(f"  FPAnalyzer ready (model={analyzer.model_name}) [{time.time()-t0:.1f}s]")
    return analyzer

def _stage4_extract_unified_constraints(
    analyzer,
    parsed_report,
    source_root,
    *,
    stage3,
    trace_execution=None,
    critical_analysis=None,
    function_catalog=None,
    sdg=None,
    compile_commands=None,
    profiler=None,
    report_key: str = "",
    project_name: str = "",
    enable_llm_candidates: bool = True,
    semantic_fact_cases_per_batch: int = 6,
    semantic_fact_parallelism: int = 3,
    semantic_fact_categories: tuple[str, ...] = ("call_memory",),
) -> Stage4UnifiedConstraints:
    """Stage 4: extract one unified constraint IR without solving it."""
    started = time.time()
    path_constraint_ir = getattr(stage3, "path_constraint_ir", None)
    if path_constraint_ir is None:
        path_constraint_ir = build_path_constraint_ir(
            trace_execution,
            critical_analysis=critical_analysis,
            sdg=sdg,
            function_catalog=function_catalog,
        )
    assumptions = tuple(
        (
            fact.model_dump(mode="json")
            if hasattr(fact, "model_dump")
            else dict(fact)
        )
        for fact in extract_assumptions_from_events(
            parsed_report.path_events, (0, 10**9),
        )
    )
    path_constraint_ir = path_constraint_ir.with_report_assumptions(
        assumptions
    )
    semantic = _stage5_semantic_recovery(
        analyzer,
        parsed_report,
        source_root,
        trace_execution=trace_execution,
        critical_analysis=critical_analysis,
        path_constraint_ir=path_constraint_ir,
        function_catalog=function_catalog,
        sdg=sdg,
        profiler=profiler,
        report_key=report_key,
        project_name=project_name,
        enable_llm_candidates=enable_llm_candidates,
        stage_number=4,
        semantic_fact_cases_per_batch=(
            semantic_fact_cases_per_batch
        ),
        semantic_fact_parallelism=semantic_fact_parallelism,
        semantic_fact_categories=semantic_fact_categories,
    )
    project_constraints = analyzer.load_global_constraints(
        str(source_root),
        target_classes=analyzer.extract_class_names_from_path(parsed_report),
    )
    bundle = build_global_constraint_bundle(
        parsed_report,
        source_root,
        sdg=sdg,
        compile_commands=compile_commands,
    )
    analyzer._global_constraint_bundle = bundle
    semantic_fact_ir = build_semantic_fact_ir(
        None,
        semantic.recovery,
        trace=trace_execution,
        path_constraint_ir=path_constraint_ir,
        critical_analysis=critical_analysis,
        sdg=sdg,
        function_catalog=function_catalog,
        compile_commands=compile_commands,
        semantic_context=bundle.semantic_context,
    )
    preliminary_audit = build_callee_information_audit(
        trace_execution,
        bundle.semantic_context,
        call_candidates=(
            (trace_execution.connectivity or {}).get("call_candidates", ())
            if trace_execution is not None else ()
        ),
        semantic_facts=semantic_fact_ir.facts,
    )
    contract_cache = ExternalCalleeContractCache(
        source_root,
        model=str(getattr(analyzer, "model_name", "") or ""),
    )
    inferred_contracts = ()
    if enable_llm_candidates and not preliminary_audit.coverage.get(
        "all_required_explored",
        True,
    ):
        inferred_contracts = recover_unknown_callee_contracts(
            analyzer,
            parsed_report,
            preliminary_audit,
            trace=trace_execution,
            compile_commands=compile_commands,
            contract_cache=contract_cache,
        )
    external_contract_cache = {
        "cache_dir": str(contract_cache.cache_dir),
        **contract_cache.stats.to_dict(),
    }
    if inferred_contracts:
        recovered = semantic.recovery.with_additional_facts(
            inferred_contracts,
            sdg=sdg,
        )
        semantic = replace(
            semantic,
            recovery=recovered,
            prompt_text=recovered.prompt_text,
        )
        print(
            f"{stage_label(4)}: external callee inference — "
            f"{len(inferred_contracts)} contract fact(s); "
            f"cache hits={contract_cache.stats.cache_hits}, "
            f"misses={contract_cache.stats.cache_misses}, "
            f"writes={contract_cache.stats.cache_writes}, "
            f"LLM calls={contract_cache.stats.llm_calls}"
        )
        semantic_fact_ir = build_semantic_fact_ir(
            None,
            recovered,
            trace=trace_execution,
            path_constraint_ir=path_constraint_ir,
            critical_analysis=critical_analysis,
            sdg=sdg,
            function_catalog=function_catalog,
            compile_commands=compile_commands,
            semantic_context=bundle.semantic_context,
        )
    callee_information = build_callee_information_audit(
        trace_execution,
        bundle.semantic_context,
        call_candidates=(
            (trace_execution.connectivity or {}).get("call_candidates", ())
            if trace_execution is not None else ()
        ),
        semantic_facts=semantic_fact_ir.facts,
    )
    if (
        trace_execution is not None
        and isinstance(trace_execution.connectivity, dict)
    ):
        trace_execution.connectivity["callee_information"] = (
            callee_information.to_dict()
        )
        trace_execution.connectivity["external_contract_cache"] = dict(
            external_contract_cache
        )
    print(
        f"{stage_label(4)}: callee information — "
        f"{callee_information.coverage['explored_callee_count']}/"
        f"{callee_information.coverage['required_callee_count']} "
        "required callee(s) fully explored; modes="
        + ", ".join(
            f"{mode}={count}"
            for mode, count in callee_information.coverage[
                "mode_counts"
            ].items()
        )
    )
    ir = build_unified_constraint_ir_from_ir(
        path_constraint_ir,
        semantic_fact_ir,
    )
    diagnostics = tuple(dict.fromkeys(ir.diagnostics))
    return Stage4UnifiedConstraints(
        constraint_ir=ir,
        semantic_fact_ir=semantic_fact_ir,
        path_constraint_ir=path_constraint_ir,
        semantic_recovery=semantic.recovery,
        global_bundle=bundle,
        project_constraints=project_constraints,
        rule_findings=getattr(stage3, "rule_findings", None),
        callee_information=callee_information,
        external_contract_cache=external_contract_cache,
        elapsed_sec=time.time() - started,
        diagnostics=diagnostics,
    )

def _report_path_solution_dict(stage4: ReportPathAnalysis) -> dict:
    """Return a JSON-safe Stage 4 solution with object-backed evidence."""
    solution = stage4.constraint_solution or {}
    solution = dict(solution)
    solution["report_contradictions"] = [
        report_path_contradiction_payload(item)
        for item in stage4.report_contradictions
    ]
    solution["entry_finding"] = (
        entry_state_finding_payload(stage4.entry_finding)
        if stage4.entry_finding is not None else None
    )
    return solution

def _constraint_analysis_dict(
    stage4: ReportPathAnalysis | None,
) -> dict | None:
    """Serialize Stage 4 for both early-FP and full-run result documents."""
    if stage4 is None:
        return None
    path_constraint_ir = stage4.path_constraint_ir
    solution = _report_path_solution_dict(stage4)
    return {
        "status": stage4.status,
        "contradictions": list(stage4.contradictions),
        "derived_facts": list(stage4.derived_facts),
        "missing_information": list(stage4.missing_information),
        "llm_vote_counts": dict(solution.get("vote_counts") or {}),
        "llm_vote_consensus": str(solution.get("vote_consensus") or ""),
        "llm_vote_reason": str(solution.get("vote_reason") or ""),
        "num_hard_constraints": stage4.num_hard_constraints,
        "hard_constraints": stage4.hard_constraints,
        "num_state_bindings": stage4.num_state_bindings,
        "state_bindings": stage4.cumulative_state,
        "global_constraint_solve": solution,
        "report_path_contradictions": solution["report_contradictions"],
        "entry_state_finding": solution["entry_finding"],
        "path_constraint_count": (
            len(path_constraint_ir.path_constraints)
            if path_constraint_ir is not None else 0
        ),
        "enforceable_path_constraint_count": (
            len(path_constraint_ir.enforceable_path_constraints())
            if path_constraint_ir is not None else 0
        ),
        "constraint_conflict_count": (
            len(path_constraint_ir.conflicts)
            if path_constraint_ir is not None else 0
        ),
        "path_constraint_ir": (
            path_constraint_ir.to_dict()
            if path_constraint_ir is not None
            else None
        ),
        "elapsed_sec": round(stage4.elapsed_sec, 1),
    }

def _stage5_semantic_recovery(
    analyzer,
    parsed_report,
    source_root,
    *,
    trace_execution=None,
    critical_analysis=None,
    path_constraint_ir=None,
    function_catalog=None,
    sdg=None,
    profiler=None,
    report_key: str = "",
    project_name: str = "",
    enable_llm_candidates: bool = True,
    stage_number: int = 5,
    semantic_fact_cases_per_batch: int = 6,
    semantic_fact_parallelism: int = 3,
    semantic_fact_categories: tuple[str, ...] = ("call_memory",),
) -> Stage5SemanticRecovery:
    """Stage 5: recover typed semantic constraints from the Stage 4 scope."""
    t0 = time.time()
    try:
        if profiler is not None:
            with profiler.measure(
                stage=str(stage_number),
                module="semantic_constraint_recovery",
                report=report_key,
                project=project_name,
                inputs={
                    "trace_regions": len(
                        getattr(trace_execution, "regions", ())
                    ),
                    "dependency_functions": len(
                        getattr(
                            critical_analysis,
                            "dependency_functions",
                            (),
                        )
                    ),
                    "path_constraints": len(
                        getattr(
                            path_constraint_ir,
                            "path_constraints",
                            (),
                        )
                    ),
                },
            ) as span:
                recovery = recover_semantic_constraints(
                    parsed_report,
                    source_root,
                    trace_execution=trace_execution,
                    critical_analysis=critical_analysis,
                    path_constraint_ir=path_constraint_ir,
                    function_catalog=function_catalog,
                    sdg=sdg,
                    code_model=code_model_of(
                        parsed_report,
                        str(source_root),
                    ),
                )
                span.set_output(
                    functions=len(recovery.scope),
                    summaries=len(recovery.summaries),
                    constraints=len(recovery.constraints),
                    **recovery.constraint_counts(),
                )
        else:
            recovery = recover_semantic_constraints(
                parsed_report,
                source_root,
                trace_execution=trace_execution,
                critical_analysis=critical_analysis,
                path_constraint_ir=path_constraint_ir,
                function_catalog=function_catalog,
                sdg=sdg,
                code_model=code_model_of(
                    parsed_report,
                    str(source_root),
                ),
            )
    except Exception as exc:  # noqa: BLE001 - semantic recovery is advisory
        logger.warning(
            "Stage %d semantic-constraint recovery failed: %s",
            stage_number,
            exc,
        )
        recovery = SemanticConstraintRecovery(
            scope=(),
            summaries=(),
            constraints=(),
            prompt_text="",
            dependency_set=BugRelevantSemanticDependencySet(),
            fact_set=SemanticFactSet(),
            diagnostics=(str(exc),),
        )
    if (
        getattr(analyzer, "_provider", None) is not None
        and enable_llm_candidates
    ):
        candidates = recover_llm_semantic_facts(
            analyzer,
            parsed_report,
            recovery,
            trace_execution=trace_execution,
            max_cases_per_batch=semantic_fact_cases_per_batch,
            parallelism=semantic_fact_parallelism,
            llm_categories=semantic_fact_categories,
        )
        if candidates:
            recovery = recovery.with_additional_facts(
                candidates,
                sdg=sdg,
            )
    analyzer.set_semantic_constraints_text(recovery.prompt_text)
    counts = recovery.constraint_counts()
    print(
        f"{stage_label(stage_number)}: semantic constraints — "
        f"{len(recovery.fact_set.facts)} semantic fact(s), "
        f"{len(recovery.summaries)} function summary/summaries, "
        f"{len(recovery.constraints)} constraint(s)"
        + (
            " (" + ", ".join(
                f"{kind}={count}" for kind, count in counts.items()
            ) + ")"
            if counts else ""
        )
        + f" [{time.time() - t0:.1f}s]"
    )
    return Stage5SemanticRecovery(
        recovery=recovery,
        prompt_text=recovery.prompt_text,
        elapsed_sec=time.time() - t0,
    )

__all__ = [
    "_lite_covers_report",
    "_stage1_parse",
    "_stage1_assemble",
    "_stage1_resolve_entry",
    "_stage2_trace",
    "_stage2_extend_caches",
    "_stage3_slice",
    "_build_analyzer",
    "_stage4_extract_unified_constraints",
    "_report_path_solution_dict",
    "_constraint_analysis_dict",
    "_stage5_semantic_recovery",
]
