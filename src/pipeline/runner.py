"""``process_report`` — one report through the active stages.

This module is where a work item becomes a verdict.  The stage modules below it
(``stages``, ``selection``, ``exploration``) each produce *evidence*; the
report-level TP / FP / UNKNOWN is set here, in ``exploration``'s aggregation, and
nowhere else.

``process_report`` runs the active stages in the order
``docs/pipeline-stages.md`` states. Each ``_stageN_*`` adapter keeps that stage's
printing and data flow together, so call order is statement order is print
order.

Stage 4 may return a deterministic FP result directly. Stage 5 recovers
semantic constraints and enriches every later prompt; it never decides a verdict
by itself.

The elapsed-time clocks are passed explicitly so each stage reports the interval
that actually belongs to it.
"""

from __future__ import annotations

import inspect
import time
from pathlib import Path

from llm_client.base import LLMConfig
from llm_client.config import provider_spec
from llm_client.credentials import (
    CredentialConfigError,
    ProviderConfig,
    load_provider_config,
)
from path.relevance import (
    classify_branch_relevance,
    reduce_path_space,
)
from graph.cfg.cache import CFGCacheSet
from graph.cfg.feasibility import (
    extract_assumptions_from_events,
    resolve_source_file_for_cfg,
)
from graph.callgraph.builder import ensure_callgraph
from path.combinations import iter_combinations
from constraints.report_bundle import render_bundle
from report.models import code_model_of
from services.path_analyzer import FPAnalyzer
from path.space import (
    _chosen_by_seg,
    annotate_ci_groups,
    collect_path_space,
    render_path_space_ascii,
)
from pipeline.artifacts import (
    _write_output,
    code_model_report,
    report_fields,
    report_out_path,
)
from pipeline.compile_commands import compile_commands_for_root
from pipeline.critical_branches import analyze_critical_branches
from pipeline.execution_constraints import build_constraint_representation
from pipeline.stage4_solver import (
    Stage4ConstraintSolver,
    entry_state_finding_payload,
    report_path_contradiction_payload,
)
from pipeline.exploration import (
    _aggregate_exploration,
    _run_path_attempts,
)
from pipeline.function_catalog import build_function_catalog
from pipeline.layout import DEFAULT_PROJECTS_DIR, REPO_ROOT, get_logger
from tree_sitter_backend import get_graph_cache
from pipeline.lite_graph import build_lite_graph
from pipeline.models import (
    AssembledProject,
    ExplorationState,
    SelectionContext,
    Stage1Parse,
    Stage2Trace,
    Stage3Slice,
    Stage4ConstraintAnalysis,
    Stage5SemanticRecovery,
    Stage8PathSpace,
    VerdictState,
)
from pipeline.outcomes import Verdict
from pipeline.project_paths import resolve_cfg_cache, load_sdg
from pipeline.project_paths import resolve_paths
from pipeline.schemas import ResultDocument
from pipeline.semantic_constraints import (
    SemanticConstraintRecovery,
    recover_semantic_constraints,
)
from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
)
from pipeline.semantic_facts import SemanticFactSet
from pipeline.semantic_fact_llm import recover_llm_semantic_facts
from pipeline.selection import _NO_PATH_STEP_KEYWORD
from pipeline.stages import (
    infer_entry_function,
    build_slice_mask,
    parse_report,
    segment_path,
    stage_label,
    stage_step,
)
from pipeline.trace_path import build_trace_execution

logger = get_logger()

_DEFAULT_PATH_ATTEMPT_LIMIT = 10
_MAX_PATH_ATTEMPTS_HARD_CAP = 10

# Compatibility name used by tests and tools that patch the runner seam.
_resolve_paths = resolve_paths


def _entry_closure_dict(analyzer) -> dict | None:
    """Return the serialized entry-closure context currently held by *analyzer*."""

    bundle = getattr(analyzer, "_global_constraint_bundle", None)
    semantic_context = getattr(bundle, "semantic_context", None)
    closure = getattr(semantic_context, "entry_closure", None)
    if hasattr(closure, "to_dict"):
        return closure.to_dict()
    return closure


def _path_exploration_budget(
    requested_max_attempts: int, reduced_bound: int,
) -> tuple[int, bool]:
    """Return the effective attempt count and whether the reduced space is exhausted.

    The configured value is clamped to a hard cap of ten.  A path space is marked
    exhausted only when every reduced-space combination is within that cap; a
    ten-attempt sample of a larger space must remain UNKNOWN when all attempts
    are unresolved or FP.
    """
    requested = max(1, int(requested_max_attempts))
    effective_cap = min(requested, _MAX_PATH_ATTEMPTS_HARD_CAP)
    normalized_bound = max(1, int(reduced_bound))
    attempts = min(normalized_bound, effective_cap)
    exhausted = normalized_bound > 1 and attempts == normalized_bound
    return attempts, exhausted

def _print_run_banner(args, report_ref, source_root, pdg_path, cfg_cache_path) -> None:
    """The run header: what is being analysed and against which project data.

    Printed before stage 1 so that a misinvocation is legible in the log even
    when stage 1 then fails — which is the same reason ``main`` resolves every
    work item up front.
    """
    print("=" * 70)
    print("END-TO-END PATH SELECTION PIPELINE")
    print("=" * 70)
    print(f"Report:      {report_ref.path}"
          + (f"\nFinding:     {report_ref.selector}" if report_ref.selector else ""))
    print(f"Project:     {source_root}      ← 项目源树（报告/源在此）")
    print(f"  └ projects-dir: {args.projects_dir}")
    print(f"PDG:         {pdg_path or 'not present'}")
    print("Graph mode:  "
          + ("exact (forced)" if getattr(args, "no_lite_graph", False)
             else "Tree-sitter fast path; exact PDG fallback"))
    print(f"CFG Cache:   {cfg_cache_path}")
    print("Algorithm:   conflict-driven path selection + POC verification")
    print(f"  (项目源+报告默认在 {DEFAULT_PROJECTS_DIR}/<name>/；"
          f"pdg/cfg 缓存在仓库根 pdg_<name>.json + cfg_cache/<name>/ 下)")
    print()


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


def _stage2_segment(parsed_report, sdg, source_root) -> list:
    """Stage 2: cut the bug path into segments at its control events."""
    # ── Stage 2: segment the bug path ──
    t0 = time.time()
    segments = segment_path(parsed_report, sdg=sdg, source_root=str(source_root))
    print(f"{stage_label(2)}: Segmented into {len(segments)} segment(s) "
          f"[{time.time()-t0:.1f}s]")
    return segments


def _stage2_trace(
    parsed_report,
    bug_path,
    sdg,
    source_root,
    loaded,
    lite_graph,
    function_catalog=None,
):
    """Stage 2: anchor the report globally and extract executed code ranges."""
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
        f"unknown CFG branches {trace.unknown_branches} "
        f"[{time.time()-t0:.1f}s]"
    )
    return Stage2Trace(trace, legacy, time.time() - t0)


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
    profiler=None,
    report_key: str = "",
    project_name: str = "",
) -> Stage3Slice:
    """Stage 3: critical branches and dependency closure.

    ``t0`` is the caller's clock start (see the module docstring): it is *not*
    re-read here, because the analyzer's ready-print downstream measures from
    stage 3's start and the old body shared one local for both.
    """
    # Stage 3: extract fault variables and their dependency closure.
    file_index = sdg.build_file_index()
    critical_analysis = None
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
            profiler=profiler,
            report_key=report_key,
            project_name=project_name,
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
    else:
        slice_mask, slice_result = build_slice_mask(
            sdg, parsed_report, bug_path, source_root, with_slice_result=True,
            file_index=file_index,
        )

    branch_decision_count = len(
        getattr(trace_execution, "branch_anchors", ())
    )
    if critical_analysis is not None:
        print(
            f"{stage_label(3)}: fault variables "
            f"{len(critical_analysis.fault_variables)}; path branches "
            f"{critical_analysis.path_branch_count}; critical branches "
            f"{critical_analysis.critical_branch_count}; cross-function "
            f"dependencies {len(critical_analysis.dependency_functions)}; "
            f"{branch_decision_count} trace branch anchor(s)"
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
        default_timeout=getattr(args, "llm_timeout", 120.0),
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
    if lite_graph is not None and lite_graph.prompt_text:
        analyzer.set_lite_evidence(lite_graph.prompt_text)
    print(f"  FPAnalyzer ready (model={analyzer.model_name}) [{time.time()-t0:.1f}s]")
    return analyzer


def _stage4_constraints(
    analyzer,
    parsed_report,
    source_root,
    *,
    trace_execution=None,
    critical_analysis=None,
    function_catalog=None,
    sdg=None,
    compile_commands=None,
    llm_votes: int = 3,
    profiler=None,
    report_key: str = "",
    project_name: str = "",
) -> Stage4ConstraintAnalysis:
    """Stage 4: build constraints and run deterministic consistency checks."""
    t0 = time.time()
    constraint_representation = None
    if trace_execution is not None:
        if profiler is not None:
            with profiler.measure(
                stage="4",
                module="constraint_representation",
                report=report_key,
                project=project_name,
                inputs={
                    "branch_anchors": len(trace_execution.branch_anchors),
                    "regions": len(
                        getattr(critical_analysis, "execution_regions", ())
                    ) or len(trace_execution.regions),
                },
            ) as span:
                constraint_representation = build_constraint_representation(
                    trace_execution,
                    critical_analysis=critical_analysis,
                    sdg=sdg,
                    function_catalog=function_catalog,
                )
                span.set_output(
                    path_constraints=len(
                        constraint_representation.path_constraints
                    ),
                    enforceable_path_constraints=len(
                        constraint_representation.enforceable_path_constraints()
                    ),
                    state_transitions=len(
                        constraint_representation.state_transitions
                    ),
                    branch_induced_state=sum(
                        item.branch_induced
                        for item in constraint_representation.state_transitions
                    ),
                    conflicts=len(constraint_representation.conflicts),
                )
        else:
            constraint_representation = build_constraint_representation(
                trace_execution,
                critical_analysis=critical_analysis,
                sdg=sdg,
                function_catalog=function_catalog,
            )
    project_constraints = analyzer.load_global_constraints(
        str(source_root),
        target_classes=analyzer.extract_class_names_from_path(parsed_report),
    )
    if constraint_representation is None:
        constraint_representation = build_constraint_representation(
            trace_execution,
            critical_analysis=critical_analysis,
            sdg=sdg,
            function_catalog=function_catalog,
        )
    constraint_representation.merge_legacy(
        assumptions=extract_assumptions_from_events(
            parsed_report.path_events,
            (0, 10**9),
        ),
    )
    hard_constraints = constraint_representation.hard_constraints()
    cumulative_state = constraint_representation.cumulative_state()

    solver = Stage4ConstraintSolver(
        analyzer,
        parsed_report,
        source_root,
        sdg=sdg,
        compile_commands=compile_commands,
        trace_execution=trace_execution,
        function_catalog=function_catalog,
        vote_count=llm_votes,
    )
    if profiler is not None:
        with profiler.measure(
            stage="4",
            module="constraint_sequence_solve",
            report=report_key,
            project=project_name,
            inputs={
                "sequence_steps": len(constraint_representation.sequence),
                "path_constraints": len(
                    constraint_representation.path_constraints
                ),
                "state_transitions": len(
                    constraint_representation.state_transitions
                ),
            },
        ) as span:
            solve_result = solver.solve(
                constraint_representation,
                project_constraints=project_constraints,
            )
            span.set_output(
                status=solve_result.status,
                contradictions=len(solve_result.contradictions),
                derived_facts=len(solve_result.derived_facts),
                missing_information=len(solve_result.missing_information),
            )
    else:
        solve_result = solver.solve(
            constraint_representation,
            project_constraints=project_constraints,
        )
    constraint_solution = solve_result.to_dict()
    analyzer._global_constraint_solution = constraint_solution
    constraint_representation.global_solution = dict(constraint_solution)
    constraint_representation.global_bundle = solve_result.bundle
    stage_elapsed = time.time() - t0
    n_hc = len(hard_constraints)
    n_state = len(cumulative_state)
    path_count = (
        len(constraint_representation.path_constraints)
        if constraint_representation is not None else 0
    )
    enforceable_count = (
        len(constraint_representation.enforceable_path_constraints())
        if constraint_representation is not None else 0
    )
    branch_state_count = (
        sum(
            item.branch_induced
            for item in constraint_representation.state_transitions
        )
        if constraint_representation is not None else 0
    )
    print(
        f"{stage_label(4)}: Constraint representation — "
        f"{path_count} path constraint(s) ({enforceable_count} enforceable), "
        f"{branch_state_count} branch-induced state(s), "
        f"{n_hc} hard constraint(s), {n_state} state binding(s) "
        f"[{stage_elapsed:.1f}s]"
    )
    for hc in hard_constraints:
        print(f"    🔒 {hc}")
    for var, val in cumulative_state.items():
        print(f"    📎 {var}: {val}")
    constraint_solution = getattr(
        analyzer,
        "global_constraint_solution",
        getattr(analyzer, "_global_constraint_solution", None),
    )
    if constraint_solution:
        print(
            f"    🧮 Global data constraints: {constraint_solution.get('status')} "
            f"({len(constraint_solution.get('contradictions') or [])} contradiction(s))"
        )
        vote_counts = constraint_solution.get("vote_counts") or {}
        if vote_counts:
            print(
                "    🗳️ Stage 4 LLM votes: "
                + ", ".join(
                    f"{key}={value}"
                    for key, value in sorted(vote_counts.items())
                )
                + f" ({constraint_solution.get('vote_consensus', 'unknown')})"
            )
    return Stage4ConstraintAnalysis(
        hard_constraints=hard_constraints,
        cumulative_state=cumulative_state,
        elapsed_sec=stage_elapsed,
        num_hard_constraints=n_hc,
        num_state_bindings=n_state,
        constraint_solution=constraint_solution,
        constraint_representation=constraint_representation,
        status=solve_result.status,
        contradictions=list(solve_result.contradictions),
        derived_facts=list(solve_result.derived_facts),
        missing_information=list(solve_result.missing_information),
        report_contradictions=list(
            getattr(solve_result, "report_contradictions", ())
        ),
        entry_finding=getattr(solve_result, "entry_finding", None),
    )


def _stage4_solution_dict(stage4: Stage4ConstraintAnalysis) -> dict:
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


def _constraint_analysis_dict(stage4: Stage4ConstraintAnalysis) -> dict:
    """Serialize Stage 4 for both early-FP and full-run result documents."""
    representation = stage4.constraint_representation
    solution = _stage4_solution_dict(stage4)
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
            len(representation.path_constraints)
            if representation is not None else 0
        ),
        "enforceable_path_constraint_count": (
            len(representation.enforceable_path_constraints())
            if representation is not None else 0
        ),
        "branch_induced_state_count": (
            sum(
                item.branch_induced
                for item in representation.state_transitions
            )
            if representation is not None else 0
        ),
        "constraint_conflict_count": (
            len(representation.conflicts)
            if representation is not None else 0
        ),
        "constraint_sequence_length": (
            len(representation.sequence)
            if representation is not None else 0
        ),
        "constraint_sequence_complete": (
            representation.sequence_complete
            if representation is not None else False
        ),
        "constraint_representation": (
            representation.to_dict()
            if representation is not None
            else None
        ),
        "elapsed_sec": round(stage4.elapsed_sec, 1),
    }


def _stage4_early_exit(
    args,
    report_ref,
    parsed_report,
    source_root,
    entry_fn,
    total_start,
    stage4: Stage4ConstraintAnalysis,
    *,
    lite_graph=None,
    entry_closure=None,
    trace_execution=None,
) -> ResultDocument | None:
    """Return a Stage 4 FP result when its deterministic checks are decisive."""
    if stage4.status != "unsat" and not (
        stage4.report_contradictions or stage4.entry_finding
    ):
        return None

    solution = _stage4_solution_dict(stage4)
    reasons: list[str] = []
    steps: list[str] = []
    if stage4.report_contradictions:
        first = stage4.report_contradictions[0]
        print(
            f"\n{stage_label(4)}: report path contradiction — "
            f"{len(stage4.report_contradictions)} pair(s)"
        )
        for contradiction in stage4.report_contradictions[:3]:
            print(
                f"    ✗ {contradiction.condition} — "
                f"L{contradiction.first.line}"
                f"({'TRUE' if contradiction.first.direction else 'FALSE'}, "
                f"event #{contradiction.first.event_number}) vs "
                f"L{contradiction.second.line}"
                f"({'TRUE' if contradiction.second.direction else 'FALSE'}, "
                f"event #{contradiction.second.event_number})"
            )
        reasons.append(first.reason())
        steps.extend(
            f"报告自相矛盾判定: {item.reason()}"
            for item in stage4.report_contradictions
        )
    if stage4.entry_finding is not None:
        finding = stage4.entry_finding
        print(
            f"\n{stage_label(4)}: fabricated entry state — "
            f"{finding.guard_macro} at L{finding.guard_line}"
        )
        print(f"    ✗ {finding.guard_source}")
        print(
            f"    ✗ CSA 报告在 L{finding.guard_line} 取失败分支"
            f"（事件 #{finding.branch_event_number}），"
            f"却声明 L{finding.deref_line} 处解引用 "
            f"'{finding.parameter}'"
        )
        reasons.append(finding.reason())
        steps.append(f"入口状态不可实现判定: {finding.reason()}")
    if not reasons:
        vote_reason = str(solution.get("vote_reason") or "")
        solver_reason = str(
            solution.get("reason")
            or next(
                (
                    item.get("reason", "")
                    for item in stage4.contradictions
                    if isinstance(item, dict)
                ),
                "",
            )
        )
        fallback = vote_reason or solver_reason
        reasons.append(fallback or "Stage 4 global constraints are unsatisfiable")
        print(
            f"\n{stage_label(4)}: global constraints unsatisfiable — "
            f"{len(stage4.contradictions)} contradiction(s)"
        )
        steps.extend(
            "全局数据约束求解: "
            + (
                str(item.get("reason", ""))
                if isinstance(item, dict) else str(item)
            )
            for item in stage4.contradictions
        )

    reason = " ".join(item for item in reasons if item)
    print(f"\n{'=' * 70}")
    print("RESULTS")
    print(f"{'=' * 70}")
    print("  Verdict:    ❌ FP (no feasible path — Stage 4 constraints disagree)")
    print(f"  Reason:     {reason}")

    out_path = report_out_path(args, report_ref)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        **report_fields(report_ref),
        "algorithm": "conflict-driven",
        "entry_function": entry_fn,
        "bug_type": parsed_report.metadata.bug_type,
        "entry_closure": entry_closure,
        "constraint_analysis": _constraint_analysis_dict(stage4),
        "verdict": Verdict.FP.value,
        "verdict_reason": reason,
        "verdict_steps": steps,
        "total_elapsed_sec": round(time.time() - total_start, 1),
        "trace_execution": (
            trace_execution.to_dict()
            if trace_execution is not None else None
        ),
        "global_constraint_solve": {
            "decisive_fp": True,
            **solution,
        },
    }
    if stage4.report_contradictions:
        output["report_self_contradiction"] = {
            **report_path_contradiction_payload(
                stage4.report_contradictions[0]
            ),
            "pairs": [
                {
                    "condition": item.condition,
                    "line": item.first.line,
                    "event_number": item.first.event_number,
                    "other_line": item.second.line,
                    "other_event_number": item.second.event_number,
                }
                for item in stage4.report_contradictions
            ],
        }
    if stage4.entry_finding is not None:
        output["entry_state_fabrication"] = entry_state_finding_payload(
            stage4.entry_finding
        )
    output["verdict_step"] = (
        stage_step(4, "（报告路径同一条件反向）")
        if stage4.report_contradictions
        else (
            stage_step(4, "（入口状态穿过必然终止的检查）")
            if stage4.entry_finding is not None
            else stage_step(4, "（全局数据约束不可满足）")
        )
    )
    output["code_model"] = code_model_report(parsed_report, source_root)
    output["lite_graph"] = (
        lite_graph.to_dict() if lite_graph is not None else None
    )
    _write_output(out_path, output, total_start)
    return output


def _stage4_prompt_context(
    cumulative_state,
    constraint_solution=None,
    constraint_bundle=None,
    constraint_representation=None,
) -> list[str]:
    """Project Stage 4's state and constraints into downstream prompts."""
    extra_preconditions: list[str] = []
    state_for_prompt = (
        constraint_representation.legacy_state_bindings
        if constraint_representation is not None
        else cumulative_state
    )
    if state_for_prompt:
        state_lines = "\n".join(
            f"  - {var}: {val}" for var, val in state_for_prompt.items()
        )
        extra_preconditions.append(
            f"[Assumption-derived state from Error Start / CSA assumptions]\n"
            f"{state_lines}"
        )
    if constraint_solution or constraint_bundle is not None:
        parts = ["[Global structured data constraints]"]
        if constraint_solution:
            parts.append(f"Solver status: {constraint_solution.get('status')}")
            if constraint_solution.get("derived_facts"):
                parts.append(
                    "Derived facts: "
                    + "; ".join(
                        f"{item.get('subject')} {item.get('operator')} "
                        f"{item.get('value')}"
                        for item in constraint_solution["derived_facts"][:20]
                    )
                )
            if constraint_solution.get("missing_information"):
                parts.append(
                    "Missing information: "
                    + "; ".join(constraint_solution["missing_information"][:10])
                )
        if constraint_bundle is not None:
            parts.append(render_bundle(constraint_bundle))
        extra_preconditions.append("\n".join(parts))
    if constraint_representation is not None:
        extra_preconditions.append(constraint_representation.render())
    return extra_preconditions


def _stage5_semantic_recovery(
    analyzer,
    parsed_report,
    source_root,
    *,
    trace_execution=None,
    critical_analysis=None,
    constraint_representation=None,
    function_catalog=None,
    sdg=None,
    profiler=None,
    report_key: str = "",
    project_name: str = "",
    enable_llm_candidates: bool = True,
) -> Stage5SemanticRecovery:
    """Stage 5: recover typed semantic constraints from the Stage 4 scope."""
    t0 = time.time()
    try:
        if profiler is not None:
            with profiler.measure(
                stage="5",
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
                            constraint_representation,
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
                    constraint_representation=constraint_representation,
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
                constraint_representation=constraint_representation,
                function_catalog=function_catalog,
                sdg=sdg,
                code_model=code_model_of(
                    parsed_report,
                    str(source_root),
                ),
            )
    except Exception as exc:  # noqa: BLE001 - semantic recovery is advisory
        logger.warning("Stage 5 semantic-constraint recovery failed: %s", exc)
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
        )
        if candidates:
            recovery = recovery.with_additional_facts(
                candidates,
                sdg=sdg,
            )
    analyzer.set_semantic_constraints_text(recovery.prompt_text)
    counts = recovery.constraint_counts()
    print(
        f"{stage_label(5)}: semantic constraints — "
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


def _stage8_path_space(args, report_ref, analyzer, segments, parsed_report,
                      slice_mask, slice_result, sdg, verdict_state,
                      explore) -> Stage8PathSpace:
    """Stage 8: collect and compress the feasible path space; set the budget.

    Also the stage-9 boundary: this is where the verdict and exploration state are
    reset (``final_step``/``final_reason`` go from ``""`` to ``None``) and where
    the stage-9 banner prints.  Both are here rather than in the caller because
    nothing between them prints, so the console order is unchanged either way —
    and keeping them adjacent to the state they belong to is what makes the
    ``""``→``None`` reset legible.
    """
    report_stem = report_ref.key
    out_path = report_out_path(args, report_ref)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(stage_label(8))
    print(f"{'='*70}")

    # ── Path traversal with a third outcome (UNKNOWN).  When a selected path's
    # simulation comes back conflicted/unresolved, we abandon that path, mark it
    # blocked, and re-select a DIFFERENT feasible path, up to ``max_path_attempts``.
    # Exceeding the threshold with no decisive TP/FP → UNKNOWN (path space too
    # large / undecided). ──
    #
    # Diversity mechanism = SYSTEMATIC WHOLE-PATH COMBINATION ENUMERATION.  We
    # collect the per-segment feasible candidates once (deterministic, no LLM)
    # and walk their cross-product on re-selection.  We block WHOLE-PATH
    # combinations (never a per-segment branch): infeasibility is combination-
    # dependent — (segA=b1, segB=c1) being FP does not make b1 infeasible, since
    # (segA=b1, segB=c2) may be feasible.  So a path's FP blocks that exact
    # combination and the next enumeration step tries a different one.
    requested_max_attempts = (
        getattr(args, "max_path_attempts", _DEFAULT_PATH_ATTEMPT_LIMIT)
        or _DEFAULT_PATH_ATTEMPT_LIMIT
    )
    max_path_attempts = min(
        max(1, int(requested_max_attempts)),
        _MAX_PATH_ATTEMPTS_HARD_CAP,
    )
    path_space_enum = collect_path_space(analyzer, segments)

    # ── Slice-driven branch relevance: fix root-cause-irrelevant branches and
    # enumerate only the relevant ones.  Compressing the space both avoids wasted
    # enumeration over branches that cannot change the verdict and, when the
    # reduced bound collapses to 1, lets a single decisive FP generalize to the
    # whole space (graph evidence, not text matching). ──
    bug_file = parsed_report.metadata.bug_file
    slice_truncated = bool(getattr(slice_result, "truncated", False))
    slice_relevance = classify_branch_relevance(
        sdg, slice_mask, path_space_enum,
        bug_file=bug_file, truncated=slice_truncated,
    )
    reduced_ps, slice_reduce_stats = reduce_path_space(
        path_space_enum, slice_relevance["node_relevance"], segments,
    )
    # Context-insensitive collapse: segments carrying the IDENTICAL branch set
    # (the same function's branches re-appearing across multiple segments, e.g.
    # insertThousandsGroupingUnsafe's loop B5/B8/B10 in 4 segments) become ONE
    # enumeration dimension — their directions are bound together (全路径一致),
    # collapsing the whole-path cross-product from ∏counts to the distinct
    # branch-set product (GlogFormatter: 4096 → 8).
    reduced_ps = annotate_ci_groups(reduced_ps, segments)
    ci_stats = {
        "collapsed_bound": int(reduced_ps.get("whole_path_bound", 1)),
        "num_groups": len(reduced_ps.get("ci_groups", [])),
        "grouped_segments": reduced_ps.get("ci_groups", []),
    }
    reduced_bound_one = reduced_ps.get("whole_path_bound", 1) == 1

    # Exploration budget.  At most ten distinct path attempts are executed.  A
    # reduced space is exhausted only when it fits inside that hard cap; larger
    # spaces are sampled, so per-path FP observations remain insufficient for a
    # report-level FP.
    # (There used to be a `_STRUCTURAL_GP_MAX = 1000` cap here, gating the
    # structural-FP cause-invariance generalization on the reduced bound.  It was
    # a *soundness* cap, not a cost one: `cause_invariant` enumerated the
    # cross-product, which combination_enum bounds (200k enumerated / 100k
    # yielded), so above the cap the "invariant" answer would have come from a
    # partial scan.  The scan is now exhaustive without enumerating the
    # cross-product, so a decisive structural FP generalizes inside a huge space
    # too — that is what makes it possible to conclude FP instead of UNKNOWN
    # there.  Do not reintroduce a bound-based cap without re-checking that.)
    reduced_bound = int(reduced_ps.get("whole_path_bound", 1))
    loop_attempts, full_space_explore = _path_exploration_budget(
        max_path_attempts, reduced_bound,
    )
    combo_iter = iter_combinations(
        reduced_ps, segments,
        cap=max(loop_attempts, 16),
    )
    verdict_state.verdict = None
    verdict_state.final_step = None
    verdict_state.final_reason = None
    explore.selections = None
    explore.ps_stats = {}
    explore.poc_result = None
    explore.poc_code = None
    explore.poc_path = None
    explore.poc_attempts: list[dict] = []
    explore.path_consistency_violations: list[dict] = []
    explore.attempts_run = 0

    # Exploration state: a decisive FP on ONE path never concludes the report is
    # FP (that path may just be the wrong one).  We collect evidence across the
    # distinct feasible paths we explore (blocking each FP signature and
    # re-selecting another), then aggregate at the end.
    explore.saw_unresolved = False
    explore.fp_observations: list[dict] = []  # {signature, final_reason}
    # Leak-layer (memory-leak reports) verdicts per attempt.  The leak layer settles a
    # leak from the object's ownership chain — a code-level claim, not a per-path
    # execution result — so the report-level loop requires the attempts to AGREE
    # before either direction is accepted (see the post-loop consensus).  Keeping them
    # here also keeps the verdict independent of the attempt order.
    explore.leak_fp_reasons: list[str] = []
    explore.leak_tp_reasons: list[str] = []

    explore.combo = None
    explore.combo_sig = None
    print(f"\n{'='*70}")
    print(stage_label(9))
    print(f"{'='*70}")
    return Stage8PathSpace(
        report_stem=report_stem,
        out_path=out_path,
        max_path_attempts=max_path_attempts,
        path_space_enum=path_space_enum,
        slice_truncated=slice_truncated,
        slice_relevance=slice_relevance,
        reduced_ps=reduced_ps,
        slice_reduce_stats=slice_reduce_stats,
        ci_stats=ci_stats,
        reduced_bound_one=reduced_bound_one,
        reduced_bound=reduced_bound,
        loop_attempts=loop_attempts,
        full_space_explore=full_space_explore,
        combo_iter=combo_iter,
    )


def _print_results(ctx, verdict_state, explore) -> dict:
    """Print the RESULTS block and the path-space summaries; return the latter.

    The returned ``path_space`` is the *collected* space (candidates, bound,
    attempts used) — a different object from the ``path_space_enum`` stage 8
    enumerated, and the one the result JSON serializes.
    """
    args = ctx.args
    analyzer = ctx.analyzer
    segments = ctx.segments
    reduced_ps = ctx.reduced_ps
    loop_attempts = ctx.loop_attempts
    max_path_attempts = ctx.max_path_attempts
    full_space_explore = ctx.full_space_explore
    slice_relevance = ctx.slice_relevance
    slice_reduce_stats = ctx.slice_reduce_stats
    fp_observations = explore.fp_observations
    selections = explore.selections
    ps_stats = explore.ps_stats
    verdict = verdict_state.verdict
    final_step = verdict_state.final_step

    # ── Print results ──
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print("  Algorithm:  conflict-driven path selection + POC verification")
    print(f"  Duration:   {ps_stats.get('elapsed_sec', 0):.1f}s")
    print(f"  Segments:   {ps_stats.get('num_segments', 0)}")
    if verdict == "TP":
        print("  Verdict:    ✅ TP (feasible path found)")
    elif verdict == "FP":
        print("  Verdict:    ❌ FP (no feasible path)")
    else:
        print("  Verdict:    ❓ UNKNOWN ("
              + (f"{_NO_PATH_STEP_KEYWORD}（报告无路径，不作 TP 验证）"
                 if _NO_PATH_STEP_KEYWORD in (final_step or "")
                 else "path space too large / undecided") + ")")

    if fp_observations:
        print("\n  🧭 可行路径空间探索 (探索式 FP 判定):")
        print(f"    已探索不同可行路径: {len(fp_observations)} 条")
        for obs in fp_observations:
            print(f"      - {obs.get('signature', '')[:80]}")
            r = obs.get('final_reason', '')
            if r:
                print(f"         理由: {r[:120]}")

    # ── Feasible path-space collection + display ──
    # Deterministic, no LLM: re-enumerates the per-segment feasible candidates
    # (via compute_topk with an unbounded k) and serializes them, so future
    # efficient path-space-search algorithms can consume the structured data.
    chosen_by_seg = _chosen_by_seg(selections)
    path_space = collect_path_space(analyzer, segments, selections)
    path_space["attempts_used"] = explore.attempts_run
    path_space["max_path_attempts"] = loop_attempts
    path_space["configured_max_path_attempts"] = max_path_attempts
    path_space["full_space_explore"] = full_space_explore
    path_space["chosen_by_seg"] = {
        str(k): sorted(v) for k, v in chosen_by_seg.items()
    }
    if getattr(args, "path_space", False):
        print(f"\n{'='*70}")
        print("FEASIBLE PATH SPACE (per-segment candidates + whole-path bound)")
        print(f"{'='*70}")
        print(render_path_space_ascii(
            segments, chosen_by_seg, path_space,
            attempts=path_space["attempts_used"], max_attempts=loop_attempts,
        ))
    else:
        # Compact always-on summary in the RESULTS block.
        seg_summary = ", ".join(
            f"S{info.get('segment_index')}:{info.get('num_feasible_candidates')}"
            for info in path_space.get("per_segment", [])
        )
        print("\n  Path space:")
        print(f"    per-segment candidates: {seg_summary}")
        print(f"    total enumerated      : {path_space.get('total_feasible_candidates')}")
        print(f"    whole-path bound ∏N_i : {path_space.get('whole_path_bound'):_}"
              + (f" → {reduced_ps.get('whole_path_bound'):_}"
                 f" (上下文不敏感折叠 {len(reduced_ps.get('ci_groups', []))} 组)"
                 if reduced_ps.get('ci_groups') else ""))
        print(f"    attempts used         : {path_space.get('attempts_used')}/{loop_attempts}"
              + ("  [全空间探索]" if full_space_explore else ""))

    # ── Slice-driven branch-relevance summary (compression) ──
    rel_stats = slice_relevance["stats"]
    print("\n  Slice relevance (root-cause branches):")
    print(f"    branch nodes: {rel_stats['num_branch_nodes']} "
          f"| relevant: {rel_stats['num_relevant']} "
          f"| irrelevant: {rel_stats['num_irrelevant']} "
          f"(irrelevant ratio {rel_stats['irrelevant_ratio']})"
          + (" | ⚠️ slice truncated → 保守不压缩" if rel_stats["truncated"] else ""))
    print(f"    path space: {slice_reduce_stats['original_bound']:_} "
          f"→ {slice_reduce_stats['reduced_bound']:_}"
          f"  (compression {slice_reduce_stats['compression_ratio']})")
    return path_space


def _build_output_dict(
    ctx, verdict_state, explore, stage4, path_space,
) -> ResultDocument:
    """Assemble the result JSON.  Does not write it — :func:`_write_output` does.

    Every key here has a reader: ``tools/summarize_faiss_eval.py`` and the eval
    tooling match ``verdict_step``'s Chinese keywords and read
    ``path_selection.{generalized_fp,structural_generalized_fp,leak_consensus_fp,
    leak_layer,fp_exploration}`` by name, which is why those are emitted as
    explicit booleans rather than being left to be inferred from prose.
    """
    report_ref = ctx.report_ref
    entry_fn = ctx.entry_fn
    parsed_report = ctx.parsed_report
    source_root = ctx.source_root
    total_start = ctx.total_start
    ci_stats = ctx.ci_stats
    slice_relevance = ctx.slice_relevance
    slice_reduce_stats = ctx.slice_reduce_stats
    blocked_paths = explore.blocked_paths
    fp_observations = explore.fp_observations
    leak_fp_reasons = explore.leak_fp_reasons
    leak_tp_reasons = explore.leak_tp_reasons
    saw_unresolved = explore.saw_unresolved
    selections = explore.selections
    ps_stats = explore.ps_stats
    poc_result = explore.poc_result
    verdict = verdict_state.verdict
    final_step = verdict_state.final_step
    final_reason = verdict_state.final_reason
    verdict_steps = verdict_state.steps
    loop_attempts = ctx.loop_attempts
    max_path_attempts = ctx.max_path_attempts
    full_space_explore = ctx.full_space_explore
    output = {
        **report_fields(report_ref),
        "algorithm": "conflict-driven",
        "entry_function": entry_fn,
        "bug_type": parsed_report.metadata.bug_type,
        "constraint_analysis": _constraint_analysis_dict(stage4),
        "entry_closure": _entry_closure_dict(ctx.analyzer),
        "trace_execution": (
            ctx.trace_execution.to_dict()
            if getattr(ctx, "trace_execution", None) is not None
            else None
        ),
        "critical_branches": (
            ctx.critical_analysis.to_dict()
            if getattr(ctx, "critical_analysis", None) is not None
            else None
        ),
        "semantic_constraints": (
            ctx.semantic_constraints.to_dict()
            if getattr(ctx, "semantic_constraints", None) is not None
            else None
        ),
        "path_selection": {
            "verdict": verdict,
            "elapsed_sec": ps_stats.get("elapsed_sec", 0),
            "num_selections": len(selections) if selections else 0,
            "selections": selections if selections else None,
            "blocked_paths": blocked_paths,
            "max_path_attempts": loop_attempts,
            "configured_max_path_attempts": max_path_attempts,
            "full_space_explore": full_space_explore,
            "generalized_fp": bool(ps_stats.get("generalized_fp", False)),
            "structural_generalized_fp": bool(ps_stats.get("structural_generalized_fp", False)),
            "leak_consensus_fp": bool(ps_stats.get("leak_consensus_fp", False)),
            "csa_contradiction_fp": bool(ps_stats.get("csa_contradiction_fp", False)),
            "report_control_contradiction": ps_stats.get(
                "report_control_contradiction", []
            ),
            "path_consistency": {
                "violation_count": sum(
                    len(entry.get("violations") or [])
                    for entry in explore.path_consistency_violations
                ),
                "attempts": explore.path_consistency_violations,
            },
            "leak_layer": {
                "fp_verdicts": len(leak_fp_reasons),
                "tp_verdicts": len(leak_tp_reasons),
                "reasons": (leak_fp_reasons or leak_tp_reasons)[:3],
            },
            "fp_exploration": {
                "num_distinct_paths_fp": len(fp_observations),
                "saw_unresolved": saw_unresolved,
                "observations": fp_observations,
            },
        },
        "slice_relevance": {
            "branch_stats": slice_relevance["stats"],
            "reduction": slice_reduce_stats,
        },
        "context_insensitive": ci_stats,
        "total_elapsed_sec": round(time.time() - total_start, 1),
        "poc_attempts": explore.poc_attempts,
    }
    if poc_result is not None:
        output["poc_verification"] = poc_result
        sim = poc_result.get("simulation") or {}
        output["verification_status"] = sim.get("verified_status", "NONE")
    else:
        output["verification_status"] = "NONE"
    # Record whether the verification feedback loop flipped an initial TP to FP
    # (only a conclusive FP judgment flips; unresolved stays TP/UNVERIFIED).
    output["verification_flipped_to_fp"] = (
        (poc_result or {}).get("simulation", {}).get("conclusion") == "fp"
    )
    output["project"] = source_root.name
    output["verdict"] = verdict
    output["verdict_step"] = final_step
    output["verdict_reason"] = final_reason
    output["verdict_steps"] = verdict_steps
    output["path_space"] = path_space
    # ── Code model: the report's own copy vs the local checkout, plus what the
    #    report's index made the model read.  See `code_model_report`. ──
    output["code_model"] = code_model_report(parsed_report, source_root)
    output["lite_graph"] = (
        ctx.lite_graph.to_dict() if getattr(ctx, "lite_graph", None) is not None else None
    )
    return output


def _print_final_verdict(verdict_state, explore) -> None:
    """The consolidated verdict block: decisive step, evidence, and the POC."""
    verdict = verdict_state.verdict
    final_step = verdict_state.final_step
    final_reason = verdict_state.final_reason
    verdict_steps = verdict_state.steps
    poc_code = explore.poc_code
    poc_path = explore.poc_path
    poc_result = explore.poc_result

    # ── Final consolidated verdict: decisive step + evidence (TP test case &
    #    execution-passed result; FP cause; UNKNOWN reason) ──
    print("\n" + "=" * 70)
    print("最终判定 VERDICT — 判定步骤与依据")
    print("=" * 70)
    if verdict == "TP":
        print("  Verdict:  ✅ TP (真阳性，路径可达且可复现)")
    elif verdict == "FP":
        print("  Verdict:  ❌ FP (假阳性，路径不可达/不成立)")
    else:
        print("  Verdict:  ❓ UNKNOWN ("
              + (f"{_NO_PATH_STEP_KEYWORD}：报告只给出位置，POC 逐步对照无对象"
                 if _NO_PATH_STEP_KEYWORD in (final_step or "")
                 else "路径空间过大 / 经多轮探索仍无法确定") + ")")
    print(f"  判定步骤: {final_step or '（未记录）'}")
    if verdict == "TP":
        if poc_code:
            print(f"  测试用例: {poc_path if poc_path else '（未保存到文件）'}  "
                  f"({len(poc_code.splitlines())} 行)")
            print("      -----------------------------------------------------")
            for ln in poc_code.splitlines():
                print(f"      {ln}")
            print("      -----------------------------------------------------")
            print("  反馈执行通过结果（模拟执行判定触发 bug 的轮次）：")
            rounds = (poc_result or {}).get("simulation", {}).get("rounds", [])
            if rounds:
                for r in rounds:
                    tag = "✅触发" if r.get("triggered") else "❌未触发"
                    print(f"      Round {r['round']} [{tag}] "
                          f"fp_likelihood={r.get('fp_likelihood')}")
                    for tr in (r.get("trace") or [])[:6]:
                        print(f"          {tr}")
                    print(f"          依据: {(r.get('reason') or '')[:220]}")
            else:
                print("      （模拟执行未产生轮次记录）")
        else:
            print("  测试用例: （未生成 —— 未获得 POC）")
    else:
        print(f"  原因: {final_reason or '（未提供具体原因）'}")
    if verdict_steps:
        print("  判定过程:")
        for s in verdict_steps:
            print(f"      · {s}")


def process_report(args, report_path) -> ResultDocument:
    """Run the full pipeline for a single report and write its result JSON.

    Returns the output dict (with a ``verdict`` field) for batch aggregation.

    Stage 4 may return early with the JSON it wrote. Everything else records
    into ``verdict_state`` and ``explore``, which the aggregation then reasons
    over.
    """
    # Resolve paths
    require_pdg = bool(getattr(args, "no_lite_graph", False))
    if "require_pdg" in inspect.signature(_resolve_paths).parameters:
        report_ref, cfg_cache_path, pdg_path, source_root = _resolve_paths(
            args, report_path, require_pdg=require_pdg,
        )
    else:
        # Compatibility with test/evaluation seams that still expose the
        # historical two-argument resolver.
        report_ref, cfg_cache_path, pdg_path, source_root = _resolve_paths(
            args, report_path,
        )
    report_path = report_ref.path
    total_start = time.time()

    verdict_state = VerdictState()
    explore = ExplorationState()

    _print_run_banner(args, report_ref, source_root, pdg_path, cfg_cache_path)

    stage1 = _stage1_parse(args, report_ref, source_root)
    lite_graph = build_lite_graph(
        stage1.loaded,
        source_root,
        enabled=not (
            getattr(args, "no_lite_graph", False)
            or getattr(args, "pdg", None)
        ),
        timeout=getattr(args, "lite_graph_timeout", 30.0),
        compile_commands=compile_commands_for_root(args, source_root),
    )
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
    entry_fn = _stage1_resolve_entry(stage1.entry_fn, project.sdg, stage1.parsed_report)
    stage2 = _stage2_trace(
        stage1.parsed_report,
        stage1.bug_path,
        project.sdg,
        source_root,
        stage1.loaded,
        lite_graph,
        project.function_catalog,
    )
    segments = stage2.legacy_segments
    _stage2_extend_caches(project.cache_set, segments, project.cfg_cache,
                          cfg_cache_path, source_root, entry_fn)

    t0 = time.time()          # stage 3's clock start (shared with _build_analyzer)
    stage3 = _stage3_slice(
        project.sdg,
        stage1.parsed_report,
        stage1.bug_path,
        source_root,
        t0,
        trace_execution=stage2.trace,
        function_catalog=project.function_catalog,
        lite_graph=lite_graph,
        compile_commands=compile_commands_for_root(args, source_root),
        max_call_depth=int(getattr(args, "max_call_depth", 3)),
        profiler=getattr(args, "stage_profiler", None),
        report_key=report_ref.key,
        project_name=source_root.name,
    )
    analyzer = _build_analyzer(
        args, source_root, pdg_path, t0, sdg=project.sdg, lite_graph=lite_graph,
    )
    stage4 = _stage4_constraints(
        analyzer,
        stage1.parsed_report,
        source_root,
        trace_execution=stage2.trace,
        critical_analysis=stage3.critical_analysis,
        function_catalog=project.function_catalog,
        sdg=project.sdg,
        compile_commands=compile_commands_for_root(args, source_root),
        llm_votes=int(getattr(args, "stage4_llm_votes", 3)),
        profiler=getattr(args, "stage_profiler", None),
        report_key=report_ref.key,
        project_name=source_root.name,
    )

    early = _stage4_early_exit(
        args,
        report_ref,
        stage1.parsed_report,
        source_root,
        entry_fn,
        total_start,
        stage4,
        lite_graph=lite_graph,
        entry_closure=_entry_closure_dict(analyzer),
        trace_execution=stage2.trace,
    )
    if early is not None:
        return early

    stage5 = _stage5_semantic_recovery(
        analyzer,
        stage1.parsed_report,
        source_root,
        trace_execution=stage2.trace,
        critical_analysis=stage3.critical_analysis,
        constraint_representation=stage4.constraint_representation,
        function_catalog=project.function_catalog,
        sdg=project.sdg,
        profiler=getattr(args, "stage_profiler", None),
        report_key=report_ref.key,
        project_name=source_root.name,
        enable_llm_candidates=bool(
            getattr(args, "semantic_llm_candidates", True)
        ),
    )
    extra_preconditions = _stage4_prompt_context(
        stage4.cumulative_state,
        constraint_solution=stage4.constraint_solution,
        constraint_bundle=getattr(
            analyzer,
            "global_constraint_bundle",
            getattr(analyzer, "_global_constraint_bundle", None),
        ),
        constraint_representation=stage4.constraint_representation,
    )
    if stage5.prompt_text:
        extra_preconditions.append(stage5.prompt_text)
    if lite_graph is not None and lite_graph.prompt_text:
        extra_preconditions.append(lite_graph.prompt_text)

    stage8 = _stage8_path_space(
        args, report_ref, analyzer, segments, stage1.parsed_report,
        stage3.slice_mask, stage3.slice_result, project.sdg,
        verdict_state, explore,
    )
    ctx = SelectionContext(
        args=args,
        report_ref=report_ref,
        analyzer=analyzer,
        parsed_report=stage1.parsed_report,
        loaded=stage1.loaded,
        segments=segments,
        slice_mask=stage3.slice_mask,
        source_root=source_root,
        cfg_cache=project.cfg_cache,
        sdg=project.sdg,
        extra_preconditions=extra_preconditions,
        hard_constraints=stage4.hard_constraints,
        reduced_ps=stage8.reduced_ps,
        reduced_bound_one=stage8.reduced_bound_one,
        slice_truncated=stage8.slice_truncated,
        slice_relevance=stage8.slice_relevance,
        combo_iter=stage8.combo_iter,
        loop_attempts=stage8.loop_attempts,
        max_path_attempts=stage8.max_path_attempts,
        full_space_explore=stage8.full_space_explore,
        slice_reduce_stats=stage8.slice_reduce_stats,
        ci_stats=stage8.ci_stats,
        out_path=stage8.out_path,
        report_stem=stage8.report_stem,
        entry_fn=entry_fn,
        lite_graph=lite_graph,
        total_start=total_start,
        trace_execution=stage2.trace,
        critical_analysis=stage3.critical_analysis,
        constraint_representation=stage4.constraint_representation,
        constraint_status=stage4.status,
        semantic_constraints=stage5.recovery,
    )

    _run_path_attempts(ctx, verdict_state, explore)
    _aggregate_exploration(ctx, verdict_state, explore)
    path_space = _print_results(ctx, verdict_state, explore)
    output = _build_output_dict(
        ctx, verdict_state, explore, stage4, path_space,
    )
    _write_output(stage8.out_path, output, total_start)
    _print_final_verdict(verdict_state, explore)

    return output
