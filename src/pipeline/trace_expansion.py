"""Stage 2 interprocedural expansion of an anchored execution trace."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from graph.pdg.models import SDG
from pipeline.backward_reachability import trace_backward_entry_guards
from pipeline.function_catalog import FunctionCatalog
from pipeline.graph_expansion import (
    GraphExpansionSummary,
    OnDemandGraphExpander,
)
from pipeline.trace_path import (
    ExecutedCodeRegion,
    TraceExecution,
    trace_executed_nodes,
)
from pipeline.trace_connectivity import (
    CandidateCallSite,
    TraceCandidateAnalysis,
    build_trace_connectivity,
    extract_trace_candidates,
)
from tree_sitter_backend import build_project_syntax_index


@dataclass(frozen=True)
class TraceExpansion:
    """An anchored trace plus the Stage 2 call-resolution evidence."""

    trace: TraceExecution
    graph_expansion: GraphExpansionSummary | None = None
    expanded_regions: tuple[ExecutedCodeRegion, ...] = ()
    project_syntax_index: dict[str, object] | None = None
    connectivity: dict[str, object] | None = None
    candidate_analysis: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "trace": self.trace.to_dict(),
            "graph_expansion": (
                self.graph_expansion.to_dict()
                if self.graph_expansion is not None else None
            ),
            "expanded_region_count": len(self.expanded_regions),
            "project_syntax_index": (
                dict(self.project_syntax_index)
                if self.project_syntax_index is not None else None
            ),
            "connectivity": (
                dict(self.connectivity)
                if self.connectivity is not None else None
            ),
            "candidate_analysis": (
                dict(self.candidate_analysis)
                if self.candidate_analysis is not None else None
            ),
        }


def expand_trace_execution(
    trace: TraceExecution,
    *,
    sdg: SDG,
    function_catalog: FunctionCatalog,
    code_index,
    source_root: str | Path,
    compile_commands: str | Path | None = None,
    max_call_depth: int = 3,
    timeout: float = 30.0,
    project_index=None,
    project_index_timeout: float = 300.0,
    project_index_chunk_size: int = 256,
    project_index_parallelism: int = 8,
    use_project_syntax_index: bool = True,
) -> TraceExpansion:
    """Resolve calls and add repository-local callee regions to *trace*.

    Call expansion runs only after Stage 2 has anchored report events to local
    source and CFG nodes. Existing behavior is preserved: only internal callees
    are expanded, external and vendored calls are classified as evidence, and
    unresolved calls remain explicit in the expansion summary.
    """
    if code_index is None or not trace.regions:
        return TraceExpansion(trace=trace)

    project_syntax = None
    if project_index is None and use_project_syntax_index:
        project_syntax = build_project_syntax_index(
            source_root,
            timeout=project_index_timeout,
            chunk_size=project_index_chunk_size,
            parallelism=project_index_parallelism,
        )
        project_index = project_syntax.index
    project_summary = (
        project_syntax.summary()
        if project_syntax is not None else None
    )

    executed = trace_executed_nodes(
        trace,
        function_catalog,
        sdg,
    )
    expander = OnDemandGraphExpander(
        sdg=sdg,
        catalog=function_catalog,
        code_index=code_index,
        source_root=source_root,
        compile_commands=compile_commands,
        max_call_depth=max_call_depth,
        timeout=timeout,
        executed=executed,
        project_index=project_index,
        project_syntax_index=project_summary,
    )
    candidate_analysis = extract_trace_candidates(
        trace,
        function_catalog,
        sdg,
        code_index,
        project_index=project_index,
    )
    expander.load_sharded_cache()
    expander.expand_execution_trace(
        trace.regions,
        candidate_analysis=candidate_analysis,
    )
    expander.finalize()
    summary = expander.summary()
    candidate_analysis = _annotate_condition_candidates(
        candidate_analysis,
        summary,
    )
    expanded_regions = tuple(expander.regions)
    combined = _merge_expanded_trace(
        trace,
        expanded_regions,
        summary,
    )
    connectivity = build_trace_connectivity(
        combined,
        function_catalog,
        summary,
        candidate_analysis,
    )
    backward_reachability = trace_backward_entry_guards(
        combined,
        project_index or code_index,
        source_root=source_root,
        max_depth=1,
    )
    connectivity_payload = connectivity.to_dict()
    connectivity_payload["backward_reachability"] = (
        backward_reachability.to_dict()
    )
    combined = replace(
        combined,
        connectivity=connectivity_payload,
    )
    return TraceExpansion(
        trace=combined,
        graph_expansion=summary,
        expanded_regions=expanded_regions,
        project_syntax_index=project_summary,
        connectivity=connectivity_payload,
        candidate_analysis=candidate_analysis.to_dict(),
    )


def _annotate_condition_candidates(
    analysis: TraceCandidateAnalysis,
    expansion: GraphExpansionSummary,
) -> TraceCandidateAnalysis:
    if not analysis.call_candidates:
        return analysis
    call_sites = tuple(expansion.call_sites or ())
    annotated: list[CandidateCallSite] = []
    for candidate in analysis.call_candidates:
        if not candidate.condition_embedded:
            annotated.append(candidate)
            continue
        matching = [
            call for call in call_sites
            if (
                _same_name(call.caller, candidate.caller)
                and call.line == candidate.line
                and (
                    _same_name(call.callee, candidate.callee)
                    or _same_name(call.resolved_function, candidate.callee)
                )
            )
        ]
        best = next(
            (
                call for call in matching
                if call.status == "folded_contract"
            ),
            matching[-1] if matching else None,
        )
        status = best.status if best is not None else ""
        complexity = (
            "simple_contract"
            if status == "folded_contract" else
            "complex_region"
            if status in {"expanded", "existing"} else
            "unresolved"
        )
        annotated.append(replace(
            candidate,
            resolved_callee=(
                best.resolved_function
                if best is not None and best.resolved_function
                else candidate.callee
            ),
            callee_complexity=complexity,
            reason=(
                f"{candidate.reason}; {best.reason}"
                if best is not None and best.reason
                else candidate.reason
            ),
        ))
    return replace(
        analysis,
        call_candidates=tuple(annotated),
    )


def _same_name(left: str, right: str) -> bool:
    if left == right:
        return True
    return (
        left.replace("->", "::").rsplit("::", 1)[-1]
        == right.replace("->", "::").rsplit("::", 1)[-1]
    )


def _merge_expanded_trace(
    trace: TraceExecution,
    expanded_regions: tuple[ExecutedCodeRegion, ...],
    summary: GraphExpansionSummary,
) -> TraceExecution:
    regions = _ordered_regions(trace.regions, expanded_regions)
    executed_code = {
        file: dict(lines)
        for file, lines in trace.executed_code.items()
    }
    executed_fragments = {
        file: list(fragments)
        for file, fragments in trace.executed_fragments.items()
    }
    for region in regions:
        executed_code.setdefault(
            region.file,
            {},
        ).update(region.code)
        fragments = executed_fragments.setdefault(region.file, [])
        fragments.extend(region.code_fragments)
    return replace(
        trace,
        regions=regions,
        executed_code={
            file: dict(sorted(lines.items()))
            for file, lines in sorted(executed_code.items())
        },
        executed_fragments={
            file: tuple(dict.fromkeys(fragments))
            for file, fragments in sorted(executed_fragments.items())
        },
        graph_expansion=summary.to_dict(),
    )


def _ordered_regions(
    roots: Iterable[ExecutedCodeRegion],
    expanded: Iterable[ExecutedCodeRegion],
) -> tuple[ExecutedCodeRegion, ...]:
    """Place each expanded callee after its caller while preserving roots."""
    base = tuple(roots)
    additions = tuple(expanded)
    children_by_caller: dict[str, list[ExecutedCodeRegion]] = {}
    for region in additions:
        children_by_caller.setdefault(
            region.caller_function,
            [],
        ).append(region)
    for children in children_by_caller.values():
        children.sort(key=lambda region: (
            region.call_line,
            region.call_depth,
            region.function_name,
        ))

    ordered: list[ExecutedCodeRegion] = []
    seen: set[tuple[str, int, int, str, int]] = set()

    def emit(region: ExecutedCodeRegion) -> None:
        key = _region_key(region)
        if key in seen:
            return
        seen.add(key)
        ordered.append(region)
        callers = [
            function
            for function in children_by_caller
            if _same_function(function, region.function_name)
        ]
        for caller in callers:
            for child in children_by_caller[caller]:
                emit(child)

    for region in base:
        emit(region)
    for region in sorted(additions, key=lambda item: (
        item.call_depth,
        item.call_line,
        item.function_name,
    )):
        emit(region)
    return tuple(ordered)


def _region_key(
    region: ExecutedCodeRegion,
) -> tuple[str, int, int, str, int]:
    return (
        region.function_id or region.function_name,
        region.start_line,
        region.end_line,
        region.caller_function,
        region.call_line,
    )


def _same_function(left: str, right: str) -> bool:
    return (
        left == right
        or left.replace("->", "::").rsplit("::", 1)[-1]
        == right.replace("->", "::").rsplit("::", 1)[-1]
    )


__all__ = [
    "TraceExpansion",
    "expand_trace_execution",
]
