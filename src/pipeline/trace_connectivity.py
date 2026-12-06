"""Explicit connectivity and uncertainty model for Stage 2 traces."""

from __future__ import annotations

import os
import re
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from pipeline.function_catalog import FunctionCatalog
from pipeline.graph_expansion import GraphExpansionSummary
from pipeline.trace_path import (
    ExecutedCodeRegion,
    TraceAnchor,
    TraceExecution,
)
from tree_sitter_backend.models import CodeIndex


@dataclass(frozen=True)
class CallGuard:
    """One control predicate on the path to a candidate call."""

    function_name: str
    line: int
    condition: str
    possible_outcomes: tuple[str, ...] = ()
    observed_outcome: str = ""
    cfg_status: str = "unknown"
    event_numbers: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name or None,
            "line": self.line,
            "condition": self.condition,
            "possible_outcomes": list(self.possible_outcomes),
            "observed_outcome": self.observed_outcome or None,
            "cfg_status": self.cfg_status,
            "event_numbers": list(self.event_numbers),
        }


@dataclass(frozen=True)
class CandidateCallSite:
    """One call candidate plus whether it passed report-trace validation."""

    candidate_id: str
    caller: str
    callee: str
    file: str
    line: int
    actual_params: tuple[str, ...]
    function_id: str = ""
    pdg_node_id: str = ""
    cfg_block_id: int | None = None
    region_index: int = -1
    source: str = ""
    status: str = "accepted"
    execution_certainty: str = "may"
    reason: str = ""
    report_events: tuple[int, ...] = ()
    guards: tuple[CallGuard, ...] = ()
    condition_embedded: bool = False
    condition: str = ""
    resolved_callee: str = ""
    callee_complexity: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "caller": self.caller,
            "callee": self.callee,
            "file": self.file,
            "line": self.line,
            "actual_params": list(self.actual_params),
            "function_id": self.function_id or None,
            "pdg_node_id": self.pdg_node_id or None,
            "cfg_block_id": self.cfg_block_id,
            "region_index": self.region_index,
            "source": self.source,
            "status": self.status,
            "execution_certainty": self.execution_certainty,
            "reason": self.reason,
            "report_events": list(self.report_events),
            "guards": [guard.to_dict() for guard in self.guards],
            "condition_embedded": self.condition_embedded,
            "condition": self.condition or None,
            "resolved_callee": self.resolved_callee or None,
            "callee_complexity": self.callee_complexity or None,
        }


@dataclass(frozen=True)
class TraceCandidateAnalysis:
    """Candidate calls/branches before call expansion and final rendering."""

    call_candidates: tuple[CandidateCallSite, ...] = ()
    unknown_branches: tuple["UnknownBranchCondition", ...] = ()
    diagnostics: tuple[str, ...] = ()

    @property
    def accepted_calls(self) -> tuple[CandidateCallSite, ...]:
        return tuple(
            item for item in self.call_candidates
            if item.status == "accepted"
        )

    @property
    def executable_calls(self) -> tuple[CandidateCallSite, ...]:
        return tuple(
            item for item in self.accepted_calls
            if item.execution_certainty in {"must", "reported"}
        )

    @property
    def conditional_calls(self) -> tuple[CandidateCallSite, ...]:
        return tuple(
            item for item in self.accepted_calls
            if item.execution_certainty == "may"
        )

    @property
    def expandable_calls(self) -> tuple[CandidateCallSite, ...]:
        """Calls that need expansion or contract folding during Stage 2."""
        return tuple(
            item for item in self.accepted_calls
            if (
                item.execution_certainty in {"must", "reported"}
                or item.condition_embedded
            )
        )

    @property
    def rejected_calls(self) -> tuple[CandidateCallSite, ...]:
        return tuple(
            item for item in self.call_candidates
            if item.status == "rejected"
        )

    def counts(self) -> dict[str, int]:
        return {
            "calls": len(self.call_candidates),
            "accepted_calls": len(self.accepted_calls),
            "executable_calls": len(self.executable_calls),
            "conditional_calls": len(self.conditional_calls),
            "rejected_calls": len(self.rejected_calls),
            "unknown_branches": len(self.unknown_branches),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts": self.counts(),
            "call_candidates": [
                item.to_dict() for item in self.call_candidates
            ],
            "unknown_branches": [
                item.to_dict() for item in self.unknown_branches
            ],
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True)
class AnchorCFGLink:
    """Connectivity evidence between two consecutive report anchors."""

    source_event: int
    target_event: int
    source_function: str
    target_function: str
    source_line: int
    target_line: int
    kind: str
    status: str
    source_blocks: tuple[int, ...] = ()
    target_blocks: tuple[int, ...] = ()
    path_blocks: tuple[int, ...] = ()
    edge_kinds: tuple[str, ...] = ()
    unknown_branch_lines: tuple[int, ...] = ()
    confidence: str = "low"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_event": self.source_event,
            "target_event": self.target_event,
            "source_function": self.source_function or None,
            "target_function": self.target_function or None,
            "source_line": self.source_line,
            "target_line": self.target_line,
            "kind": self.kind,
            "status": self.status,
            "source_blocks": list(self.source_blocks),
            "target_blocks": list(self.target_blocks),
            "path_blocks": list(self.path_blocks),
            "edge_kinds": list(self.edge_kinds),
            "unknown_branch_lines": list(self.unknown_branch_lines),
            "confidence": self.confidence,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class UnknownBranchCondition:
    """A branch on the trace whose condition or selected edge is unresolved."""

    function_name: str
    function_id: str
    file: str
    line: int
    condition: str
    reason: str
    cfg_status: str = "unknown"
    known_direction: bool | None = None
    candidate_blocks: tuple[int, ...] = ()
    selected_blocks: tuple[int, ...] = ()
    excluded_blocks: tuple[int, ...] = ()
    event_numbers: tuple[int, ...] = ()
    execution_scope: str = "report_path"
    caller_function: str = ""
    call_line: int = 0
    call_depth: int = 0
    inherited_execution_certainty: str = "reported"

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name or None,
            "function_id": self.function_id or None,
            "file": self.file,
            "line": self.line,
            "condition": self.condition,
            "reason": self.reason,
            "cfg_status": self.cfg_status,
            "known_direction": self.known_direction,
            "candidate_blocks": list(self.candidate_blocks),
            "selected_blocks": list(self.selected_blocks),
            "excluded_blocks": list(self.excluded_blocks),
            "event_numbers": list(self.event_numbers),
            "execution_scope": self.execution_scope,
            "caller_function": self.caller_function or None,
            "call_line": self.call_line,
            "call_depth": self.call_depth,
            "inherited_execution_certainty": (
                self.inherited_execution_certainty
            ),
        }


@dataclass
class _ConnectivityCaches:
    immediate_dominators: dict[
        tuple[int, frozenset[int]],
        dict[int, int],
    ] = field(default_factory=dict)
    outgoing_edges: dict[
        int,
        dict[int, tuple[Any, ...]],
    ] = field(default_factory=dict)
    reverse_edges: dict[
        int,
        dict[int, tuple[int, ...]],
    ] = field(default_factory=dict)
    control_blocks: dict[int, dict[int, Any]] = field(default_factory=dict)
    reaching_blocks: dict[
        tuple[int, int],
        frozenset[int],
    ] = field(default_factory=dict)


@dataclass(frozen=True)
class UncertainCallSite:
    """A call site whose target or actual execution remains unresolved."""

    caller: str
    callee: str
    file: str
    line: int
    kind: str
    status: str
    reason: str
    uncertainty: str
    execution_certainty: str
    confidence: str = "low"
    candidates: tuple[str, ...] = ()
    report_events: tuple[int, ...] = ()
    guards: tuple[CallGuard, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "caller": self.caller or None,
            "callee": self.callee,
            "file": self.file,
            "line": self.line,
            "kind": self.kind,
            "status": self.status,
            "reason": self.reason,
            "uncertainty": self.uncertainty,
            "execution_certainty": self.execution_certainty,
            "confidence": self.confidence,
            "candidates": list(self.candidates),
            "report_events": list(self.report_events),
            "guards": [guard.to_dict() for guard in self.guards],
        }


@dataclass(frozen=True)
class TraceConnectivity:
    """All known links and unresolved facts needed by later path analysis."""

    anchor_links: tuple[AnchorCFGLink, ...] = ()
    unknown_branches: tuple[UnknownBranchCondition, ...] = ()
    uncertain_calls: tuple[UncertainCallSite, ...] = ()
    call_candidates: tuple[CandidateCallSite, ...] = ()
    diagnostics: tuple[str, ...] = ()
    counts: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_links": [item.to_dict() for item in self.anchor_links],
            "unknown_branches": [
                item.to_dict() for item in self.unknown_branches
            ],
            "uncertain_calls": [
                item.to_dict() for item in self.uncertain_calls
            ],
            "call_candidates": [
                item.to_dict() for item in self.call_candidates
            ],
            "diagnostics": list(self.diagnostics),
            "counts": {
                key: dict(sorted(value.items()))
                for key, value in self.counts.items()
            },
        }


def extract_trace_candidates(
    trace: TraceExecution,
    function_catalog: FunctionCatalog | None,
    sdg,
    code_index: CodeIndex | None,
    *,
    project_index: CodeIndex | None = None,
) -> TraceCandidateAnalysis:
    """Extract calls and validate whether each belongs to the report trace."""
    if function_catalog is None or code_index is None:
        return TraceCandidateAnalysis(
            unknown_branches=_unknown_branches(trace, function_catalog),
            diagnostics=("candidate extraction requires a function catalog",),
        )
    report_calls: dict[tuple[str, int], list[TraceAnchor]] = {}
    for anchor in trace.anchors:
        if _call_like(anchor):
            report_calls.setdefault((
                _short_name(anchor.function_name),
                anchor.matched_line or anchor.line,
            ), []).append(anchor)
    condition_anchors: dict[
        tuple[str, int], list[TraceAnchor],
    ] = {}
    condition_sources = (
        *trace.branch_anchors,
        *(
            anchor for anchor in trace.anchors
            if anchor.event_kind in {"assume", "control", "report"}
            and anchor.condition
        ),
    )
    for anchor in condition_sources:
        if not anchor.condition:
            continue
        condition_anchors.setdefault((
            _short_name(anchor.function_name),
            int(getattr(anchor, "matched_line", 0) or 0) or anchor.line,
        ), []).append(anchor)
    call_refs: dict[str, list] = {}
    for call in (
        *(code_index.calls or ()),
        *((project_index.calls or ()) if project_index is not None else ()),
    ):
        call_refs.setdefault(call.caller, []).append(call)
    macro_points = {
        (
            _path_key(invocation.file),
            invocation.line,
            _short_name(invocation.macro),
        )
        for invocation in code_index.macro_invocations
    }
    known_function_names = {
        *(function.qualified_name for function in code_index.functions.values()),
        *(function.qualified_name for function in code_index.raw_functions.values()),
        *(
            function.qualified_name
            for function in (
                project_index.functions.values()
                if project_index is not None else ()
            )
        ),
        *(
            function.qualified_name
            for function in (
                project_index.raw_functions.values()
                if project_index is not None else ()
            )
        ),
    }
    known_short_names = {
        _short_name(name) for name in known_function_names
    }

    candidates: dict[
        tuple[str, int, str], CandidateCallSite,
    ] = {}

    def add_candidate(
        *,
        caller: str,
        callee: str,
        file: str,
        line: int,
        actuals: Iterable[str],
        function_id: str,
        pdg_node_id: str,
        call_block: int | None,
        region_index: int,
        source: str,
        accepted: bool,
        execution_certainty: str,
        reason: str,
        guards: tuple[CallGuard, ...] = (),
        report_anchors: tuple[TraceAnchor, ...] = (),
        condition_embedded: bool = False,
        condition: str = "",
    ) -> None:
        actual_tuple = tuple(actuals)
        key = (caller, line, callee)
        value = CandidateCallSite(
            candidate_id=f"C{len(candidates) + 1}",
            caller=caller,
            callee=callee,
            file=file,
            line=line,
            actual_params=actual_tuple,
            function_id=function_id,
            pdg_node_id=pdg_node_id,
            cfg_block_id=call_block,
            region_index=region_index,
            source=source,
            status="accepted" if accepted else "rejected",
            execution_certainty=(
                execution_certainty if accepted else "impossible"
            ),
            reason=reason,
            report_events=tuple(
                anchor.event_number for anchor in report_anchors
            ),
            guards=guards,
            condition_embedded=condition_embedded,
            condition=condition,
        )
        existing = candidates.get(key)
        if (
            existing is None
            or (existing.status == "rejected" and accepted)
        ):
            candidates[key] = value

    connectivity_caches = _ConnectivityCaches()
    for region_index, region in enumerate(trace.regions):
        if region.trace_anchor_count == 0:
            continue
        target = function_catalog.target(region.function_id)
        if target is None or target.graph is None:
            continue
        pdg = _pdg_for_region(region, function_catalog, sdg)
        reached = set(region.reachable_blocks)
        allowed_lines = set(region.trace_call_lines)
        for graph_node in target.graph.nodes:
            pdg_node = pdg.nodes.get(graph_node.node_id) if pdg else None
            if pdg_node is None or not pdg_node.is_call:
                continue
            for callee, actuals in _node_call_targets(pdg_node):
                call_block = _call_block_for_callee(
                    target.graph,
                    graph_node.line,
                    callee,
                    fallback=graph_node.block_id,
                )
                call_anchors = _matching_call_anchors(
                    report_calls,
                    pdg.function_name if pdg else region.function_name,
                    callee,
                    graph_node.line,
                )
                condition_context = _embedded_condition_context(
                    callee,
                    pdg.function_name if pdg else region.function_name,
                    graph_node.line,
                    condition_anchors,
                )
                condition_embedded = bool(condition_context)
                failures: list[str] = []
                if graph_node.block_id not in reached:
                    failures.append("CFG block is outside reached blocks")
                if (
                    region.trace_end_line > 0
                    and graph_node.line > region.trace_end_line
                ):
                    failures.append("call is after the report trace cutoff")
                if (
                    allowed_lines
                    and graph_node.line not in allowed_lines
                    and not condition_embedded
                ):
                    failures.append("call line is not a reported call line")
                if condition_embedded:
                    condition, condition_nodes = condition_context
                    certainty = _condition_call_certainty(
                        condition,
                        condition_nodes,
                    )
                    guards = _condition_guards(
                        condition_nodes,
                        target,
                    )
                    call_anchors = tuple(condition_nodes)
                    reason = (
                        "resolved embedded call in report condition"
                        if not failures else "; ".join(failures)
                    )
                else:
                    condition = ""
                    certainty, guards = _call_execution_certainty(
                        trace,
                        region,
                        target,
                        call_block,
                        graph_node.line,
                        call_anchors,
                        connectivity_caches,
                    )
                    reason = (
                        "passed report-trace call validation"
                        if not failures else "; ".join(failures)
                    )
                add_candidate(
                    caller=pdg.function_name if pdg else region.function_name,
                    callee=callee,
                    file=region.file,
                    line=graph_node.line,
                    actuals=actuals,
                    function_id=region.function_id,
                    pdg_node_id=pdg_node.id,
                    call_block=call_block,
                    region_index=region_index,
                    source="pdg_call_node",
                    accepted=not failures,
                    execution_certainty=certainty,
                    reason=reason,
                    guards=guards,
                    report_anchors=call_anchors,
                    condition_embedded=condition_embedded,
                    condition=condition,
                )

        source_file = _path_key(region.file)
        for caller_name in (region.function_name, target.qualified_name):
            for call in call_refs.get(caller_name, ()):
                if _path_key(call.file) != source_file:
                    continue
                if not (target.start_line <= call.line <= target.end_line):
                    continue
                condition_context = _embedded_condition_context(
                    call.callee,
                    caller_name,
                    call.line,
                    condition_anchors,
                )
                condition_embedded = bool(condition_context)
                failures = []
                if call.line not in set(region.reachable_lines):
                    failures.append("call line is not in reached source lines")
                if (
                    region.trace_end_line > 0
                    and call.line > region.trace_end_line
                ):
                    failures.append("call is after the report trace cutoff")
                if (
                    allowed_lines
                    and call.line not in allowed_lines
                    and not condition_embedded
                ):
                    failures.append("call line is not a reported call line")
                if (
                    _path_key(call.file),
                    call.line,
                    _short_name(call.callee),
                ) in macro_points:
                    failures.append("macro invocation is not a function call")
                short_callee = _short_name(call.callee)
                if (
                    re.fullmatch(r"[A-Z][A-Z0-9_]+", short_callee)
                    and short_callee not in known_short_names
                ):
                    failures.append(
                        "uppercase macro-like symbol has no function target"
                    )
                call_anchors = _matching_call_anchors(
                    report_calls,
                    caller_name,
                    call.callee,
                    call.line,
                )
                call_blocks = _blocks_for_line(region, target, call.line)
                if condition_embedded:
                    condition, condition_nodes = condition_context
                    certainty = _condition_call_certainty(
                        condition,
                        condition_nodes,
                    )
                    guards = _condition_guards(
                        condition_nodes,
                        target,
                    )
                    call_anchors = tuple(condition_nodes)
                else:
                    condition = ""
                    certainty, guards = _call_execution_certainty(
                        trace,
                        region,
                        target,
                        next(iter(call_blocks), None),
                        call.line,
                        call_anchors,
                        connectivity_caches,
                    )
                add_candidate(
                    caller=caller_name,
                    callee=call.callee,
                    file=call.file,
                    line=call.line,
                    actuals=(),
                    function_id=region.function_id,
                    pdg_node_id="",
                    call_block=next(iter(call_blocks), None),
                    region_index=region_index,
                    source="call_ref",
                    accepted=not failures,
                    execution_certainty=certainty,
                    reason=(
                        (
                            "resolved embedded call in report condition"
                            if condition_embedded else
                            "passed report-trace call validation"
                        )
                        if not failures else "; ".join(failures)
                    ),
                    guards=guards,
                    report_anchors=call_anchors,
                    condition_embedded=condition_embedded,
                    condition=condition,
                )

    ordered = tuple(sorted(
        candidates.values(),
        key=lambda item: (
            item.region_index,
            item.line,
            item.callee,
            item.status,
        ),
    ))
    diagnostics = tuple(
        f"{len([item for item in ordered if item.status == 'rejected'])} "
        "call candidate(s) were excluded by report-trace validation"
    ) if any(item.status == "rejected" for item in ordered) else ()
    return TraceCandidateAnalysis(
        call_candidates=ordered,
        unknown_branches=_unknown_branches(trace, function_catalog),
        diagnostics=diagnostics,
    )


def build_trace_connectivity(
    trace: TraceExecution,
    function_catalog: FunctionCatalog | None,
    expansion: GraphExpansionSummary | None,
    candidate_analysis: TraceCandidateAnalysis | None = None,
) -> TraceConnectivity:
    """Build the explicit anchor-link and uncertainty map for one Stage 2 trace."""
    links = tuple(
        _anchor_link(left, right, trace, function_catalog)
        for left, right in zip(trace.anchors, trace.anchors[1:])
    )
    unknown_branches = _unknown_branches(
        trace,
        function_catalog,
        candidate_analysis,
        expansion,
    )
    uncertain_calls = _uncertain_calls(
        trace,
        expansion,
        candidate_analysis,
    )
    diagnostics = (
        *(
            "trace has no report anchors"
            if not trace.anchors else ()
        ),
        *(
            "trace has no resolved graph-expansion call evidence"
            if expansion is None else ()
        ),
    )
    return TraceConnectivity(
        anchor_links=links,
        unknown_branches=unknown_branches,
        uncertain_calls=uncertain_calls,
        call_candidates=(
            candidate_analysis.call_candidates
            if candidate_analysis is not None else ()
        ),
        diagnostics=diagnostics,
        counts={
            "anchor_links": dict(Counter(item.status for item in links)),
            "unknown_branches": dict(Counter(
                item.cfg_status for item in unknown_branches
            )),
            "uncertain_calls": dict(Counter(
                item.uncertainty for item in uncertain_calls
            )),
            "call_candidates": dict(Counter(
                item.status
                for item in (
                    candidate_analysis.call_candidates
                    if candidate_analysis is not None else ()
                )
            )),
        },
    )


def _anchor_link(
    source: TraceAnchor,
    target: TraceAnchor,
    trace: TraceExecution,
    catalog: FunctionCatalog | None,
) -> AnchorCFGLink:
    if _same_function(source, target):
        source_region = _region_for_anchor(source, trace.regions)
        target_region = _region_for_anchor(target, trace.regions)
        source_blocks = _anchor_blocks(source, catalog)
        target_blocks = _anchor_blocks(target, catalog)
        result = _cfg_path(
            source,
            target,
            source_blocks,
            target_blocks,
            source_region or target_region,
            catalog,
        )
        return AnchorCFGLink(
            source_event=source.event_number,
            target_event=target.event_number,
            source_function=source.function_name,
            target_function=target.function_name,
            source_line=source.matched_line or source.line,
            target_line=target.matched_line or target.line,
            kind="same_function",
            status=result["status"],
            source_blocks=source_blocks,
            target_blocks=target_blocks,
            path_blocks=tuple(result["path_blocks"]),
            edge_kinds=tuple(result["edge_kinds"]),
            unknown_branch_lines=tuple(result["unknown_branch_lines"]),
            confidence=str(result["confidence"]),
            reason=str(result["reason"]),
        )

    call_like = _call_like(source)
    return_like = target.event_kind == "return"
    if call_like:
        kind = "call_transition"
        status = "proven_call"
        confidence = "high"
        reason = "report provides a call transition into the target function"
    elif return_like:
        kind = "return_transition"
        status = "proven_return"
        confidence = "high"
        reason = "report provides a return transition into the target function"
    else:
        kind = "cross_function_unknown"
        status = "unknown"
        confidence = "low"
        reason = "function changed without explicit call/return evidence"
    return AnchorCFGLink(
        source_event=source.event_number,
        target_event=target.event_number,
        source_function=source.function_name,
        target_function=target.function_name,
        source_line=source.matched_line or source.line,
        target_line=target.matched_line or target.line,
        kind=kind,
        status=status,
        confidence=confidence,
        reason=reason,
    )


def _cfg_path(
    source: TraceAnchor,
    target: TraceAnchor,
    source_blocks: tuple[int, ...],
    target_blocks: tuple[int, ...],
    region: ExecutedCodeRegion | None,
    catalog: FunctionCatalog | None,
) -> dict[str, Any]:
    if not source_blocks or not target_blocks:
        return {
            "status": "unknown",
            "path_blocks": (),
            "edge_kinds": (),
            "unknown_branch_lines": (),
            "confidence": "low",
            "reason": "source or target anchor has no CFG block mapping",
        }
    if set(source_blocks) & set(target_blocks):
        return {
            "status": "same_block",
            "path_blocks": tuple(source_blocks),
            "edge_kinds": (),
            "unknown_branch_lines": (),
            "confidence": "high",
            "reason": "anchors share a CFG block",
        }
    graph = _graph_for_anchor(source, catalog)
    if graph is None:
        return {
            "status": "unknown",
            "path_blocks": (),
            "edge_kinds": (),
            "unknown_branch_lines": (),
            "confidence": "low",
            "reason": "function CFG is unavailable",
        }
    adjacency: dict[int, list[tuple[int, str]]] = {}
    for edge in graph.cfg_edges:
        adjacency.setdefault(edge.source_block, []).append(
            (edge.target_block, edge.kind)
        )
    starts = set(source_blocks)
    goals = set(target_blocks)
    queue: deque[int] = deque(sorted(starts))
    parents: dict[int, tuple[int, str] | None] = {
        block: None for block in starts
    }
    endpoint = next((block for block in queue if block in goals), None)
    while queue and endpoint is None:
        block = queue.popleft()
        for next_block, edge_kind in adjacency.get(block, ()):
            if next_block in parents:
                continue
            parents[next_block] = (block, edge_kind)
            if next_block in goals:
                endpoint = next_block
                break
            queue.append(next_block)
    if endpoint is None:
        return {
            "status": "disconnected",
            "path_blocks": (),
            "edge_kinds": (),
            "unknown_branch_lines": (),
            "confidence": "high",
            "reason": "no CFG path connects the consecutive anchors",
        }
    path: list[int] = []
    edge_kinds: list[str] = []
    current: int | None = endpoint
    while current is not None:
        path.append(current)
        parent = parents.get(current)
        if parent is None:
            current = None
        else:
            current, edge_kind = parent
            edge_kinds.append(edge_kind)
    path.reverse()
    edge_kinds.reverse()
    unknown_lines = tuple(sorted(
        set(region.unknown_branch_lines)
        if region is not None else ()
    ))
    return {
        "status": (
            "connected_with_unknown_branches"
            if unknown_lines else "connected"
        ),
        "path_blocks": tuple(path),
        "edge_kinds": tuple(edge_kinds),
        "unknown_branch_lines": unknown_lines,
        "confidence": "medium" if unknown_lines else "high",
        "reason": (
            "CFG path exists but passes branches without a known direction"
            if unknown_lines else "CFG path connects the consecutive anchors"
        ),
    }


def _unknown_branches(
    trace: TraceExecution,
    catalog: FunctionCatalog | None,
    candidate_analysis: TraceCandidateAnalysis | None = None,
    expansion: GraphExpansionSummary | None = None,
) -> tuple[UnknownBranchCondition, ...]:
    result: dict[
        tuple[str, str, int, str, int], UnknownBranchCondition,
    ] = {}
    for branch in trace.branch_anchors:
        if branch.cfg_matched and branch.direction is not None:
            continue
        key = (
            "report_path",
            branch.function_id or branch.function_name,
            branch.line,
            "",
            0,
        )
        result[key] = UnknownBranchCondition(
            function_name=branch.function_name,
            function_id=branch.function_id,
            file=branch.file,
            line=branch.line,
            condition=branch.condition,
            reason=(
                "condition direction is absent"
                if branch.direction is None
                else "reported direction has no matched CFG edge"
            ),
            cfg_status=branch.cfg_status,
            known_direction=branch.direction,
            candidate_blocks=branch.candidate_blocks,
            selected_blocks=branch.selected_blocks,
            excluded_blocks=branch.excluded_blocks,
            event_numbers=(branch.event_number,),
            execution_scope="report_path",
            inherited_execution_certainty="reported",
        )
    for region in trace.regions:
        execution_scope = (
            "report_path"
            if region.trace_anchor_count > 0
            else "callee"
            if region.discovered_by_call else ""
        )
        if not execution_scope:
            continue
        inherited_certainty = "reported"
        if execution_scope == "callee":
            inherited_certainty = _callee_execution_certainty(
                region,
                candidate_analysis,
                expansion,
            )
            if inherited_certainty not in {"must", "reported"}:
                continue
        target = (
            catalog.target(region.function_id)
            if catalog is not None else None
        )
        if target is None or target.graph is None:
            continue
        controls = {
            node.line: node.text
            for node in target.graph.nodes
            if node.kind in {"control", "case"}
        }
        for line in region.unknown_branch_lines:
            if not line:
                continue
            key = (
                execution_scope,
                region.function_id or region.function_name,
                line,
                region.caller_function,
                region.call_line,
            )
            if key in result:
                continue
            result[key] = UnknownBranchCondition(
                function_name=region.function_name,
                function_id=region.function_id,
                file=region.file,
                line=line,
                condition=controls.get(line, ""),
                reason="branch is present in the reached region without report evidence",
                cfg_status="unobserved",
                execution_scope=execution_scope,
                caller_function=region.caller_function,
                call_line=region.call_line,
                call_depth=region.call_depth,
                inherited_execution_certainty=inherited_certainty,
            )
    return tuple(sorted(
        result.values(),
        key=lambda item: (item.file, item.line, item.function_name),
    ))


def _callee_execution_certainty(
    region: ExecutedCodeRegion,
    candidate_analysis: TraceCandidateAnalysis | None,
    expansion: GraphExpansionSummary | None,
) -> str:
    if candidate_analysis is None or expansion is None:
        return ""
    matching_callees = [
        call.callee
        for call in expansion.call_sites
        if (
            _short_name(call.caller)
            == _short_name(region.caller_function)
            and call.line == region.call_line
            and _short_name(call.resolved_function)
            == _short_name(region.function_name)
        )
    ]
    candidates = [
        candidate for candidate in candidate_analysis.accepted_calls
        if (
            _short_name(candidate.caller)
            == _short_name(region.caller_function)
            and candidate.line == region.call_line
            and (
                not matching_callees
                or _short_name(candidate.callee)
                in {_short_name(callee) for callee in matching_callees}
            )
        )
    ]
    rank = {"may": 0, "must": 1, "reported": 2}
    return max(
        (candidate.execution_certainty for candidate in candidates),
        key=lambda value: rank.get(value, -1),
        default="",
    )


def _embedded_condition_context(
    callee: str,
    function_name: str,
    line: int,
    conditions: dict[tuple[str, int], list[TraceAnchor]],
) -> tuple[str, tuple[TraceAnchor, ...]] | None:
    anchors = tuple(
        anchor
        for anchor in conditions.get((
            _short_name(function_name),
            line,
        ), ())
        if _call_in_condition(callee, anchor.condition)
    )
    if not anchors:
        return None
    condition = next((
        anchor.condition for anchor in anchors if anchor.condition
    ), "")
    return condition, anchors


def _call_in_condition(callee: str, condition: str) -> bool:
    short = _short_name(callee)
    return bool(
        short
        and re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(short)}\s*\(",
            condition or "",
        )
    )


def _condition_call_certainty(
    condition: str,
    anchors: Iterable[TraceAnchor],
) -> str:
    anchors = tuple(anchors)
    if any(anchor.switch_target is not None for anchor in anchors):
        return "must"
    directions = {
        anchor.direction for anchor in anchors
        if anchor.direction is not None
    }
    if directions == {True} and "&&" in condition:
        return "must"
    if directions == {False} and "||" in condition:
        return "must"
    return "may"


def _condition_guards(
    anchors: Iterable[TraceAnchor],
    target,
) -> tuple[CallGuard, ...]:
    grouped: dict[tuple[str, int, str], list[TraceAnchor]] = {}
    for anchor in anchors:
        grouped.setdefault((
            anchor.function_name,
            int(getattr(anchor, "matched_line", 0) or 0) or anchor.line,
            anchor.condition,
        ), []).append(anchor)
    result: list[CallGuard] = []
    for (_, line, condition), items in grouped.items():
        directions = {
            item.direction for item in items
            if item.direction is not None
        }
        result.append(CallGuard(
            function_name=(
                target.pdg_function_name
                or target.qualified_name
                or items[0].function_name
            ),
            line=line,
            condition=condition,
            possible_outcomes=("T", "F"),
            observed_outcome=(
                "T" if directions == {True}
                else "F" if directions == {False}
                else ""
            ),
            cfg_status=(
                "selected"
                if directions in ({True}, {False})
                else "unknown"
            ),
            event_numbers=tuple(sorted({
                item.event_number for item in items
            })),
        ))
    return tuple(result)


def _uncertain_calls(
    trace: TraceExecution,
    expansion: GraphExpansionSummary | None,
    candidate_analysis: TraceCandidateAnalysis | None = None,
) -> tuple[UncertainCallSite, ...]:
    if expansion is None and candidate_analysis is None:
        return ()
    report_calls: dict[tuple[str, int], list[TraceAnchor]] = {}
    for anchor in trace.anchors:
        if _call_like(anchor):
            report_calls.setdefault((
                _short_name(anchor.function_name),
                anchor.matched_line or anchor.line,
            ), []).append(anchor)

    result: list[UncertainCallSite] = []
    matched_report_calls: set[int] = set()
    for call in expansion.call_sites:
        events = report_calls.get((
            _short_name(call.caller),
            call.line,
        ), [])
        matched_report_calls.update(
            anchor.event_number for anchor in events
            if _call_matches_anchor(call, anchor)
        )
        unique_candidates = tuple(dict.fromkeys(call.resolved_candidates))
        target_uncertain = (
            call.kind in {"unknown", "external"}
            or call.status not in {"expanded", "existing"}
            or len(unique_candidates) > 1
            or (
                call.resolution_confidence == "low"
                and unique_candidates
            )
        )
        if not target_uncertain:
            continue
        if len(unique_candidates) > 1:
            uncertainty = "target_ambiguous"
        elif call.kind == "unknown":
            uncertainty = "target_unknown"
        elif call.kind == "external":
            uncertainty = "external_body_unknown"
        elif call.status == "depth_limited":
            uncertainty = "expansion_depth_limited"
        elif call.status == "graph_unavailable":
            uncertainty = "target_graph_unavailable"
        else:
            uncertainty = "target_ambiguous"
        execution = (
            "reported"
            if any(_call_matches_anchor(call, anchor) for anchor in events)
            else "within_reported_region"
        )
        result.append(UncertainCallSite(
            caller=call.caller,
            callee=call.callee,
            file=call.file,
            line=call.line,
            kind=call.kind,
            status=call.status,
            reason=call.reason,
            uncertainty=uncertainty,
            execution_certainty=execution,
            confidence=call.resolution_confidence,
            candidates=call.resolved_candidates,
            report_events=tuple(
                anchor.event_number for anchor in events
                if _call_matches_anchor(call, anchor)
            ),
        ))

    if candidate_analysis is not None:
        for candidate in candidate_analysis.conditional_calls:
            result.append(UncertainCallSite(
                caller=candidate.caller,
                callee=candidate.callee,
                file=candidate.file,
                line=candidate.line,
                kind="call_candidate",
                status="conditional",
                reason="call is guarded by an unresolved control path",
                uncertainty="conditional_execution",
                execution_certainty="conditional",
                confidence="low",
                report_events=candidate.report_events,
                guards=candidate.guards,
            ))

    for events in report_calls.values():
        for anchor in events:
            if anchor.event_number in matched_report_calls:
                continue
            result.append(UncertainCallSite(
                caller=anchor.function_name,
                callee=anchor.callee or anchor.description,
                file=anchor.local_file or anchor.file,
                line=anchor.matched_line or anchor.line,
                kind="unknown",
                status="missing_call_fact",
                reason="report call anchor has no matching call-site fact",
                uncertainty="missing_call_fact",
                execution_certainty="reported",
                confidence="low",
                report_events=(anchor.event_number,),
            ))
    return _merge_uncertain_calls(result)


def _call_matches_anchor(call, anchor: TraceAnchor) -> bool:
    if not anchor.callee:
        return True
    wanted = _short_name(anchor.callee)
    candidates = {
        _short_name(call.callee),
        _short_name(call.resolved_function),
        *(_short_name(value) for value in call.resolved_candidates),
    }
    return wanted in candidates


def _merge_uncertain_calls(
    values: Iterable[UncertainCallSite],
) -> tuple[UncertainCallSite, ...]:
    priority = {
        "target_unknown": 5,
        "target_ambiguous": 4,
        "target_graph_unavailable": 3,
        "expansion_depth_limited": 2,
        "external_body_unknown": 1,
        "conditional_execution": 3,
        "missing_call_fact": 6,
    }
    confidence_rank = {"low": 0, "medium": 1, "high": 2}
    execution_rank = {
        "within_reported_region": 0,
        "conditional": 1,
        "reported": 2,
    }
    grouped: dict[
        tuple[str, str, int, str], list[UncertainCallSite],
    ] = {}
    for item in values:
        grouped.setdefault((
            _short_name(item.caller),
            item.file,
            item.line,
            _short_name(item.callee),
        ), []).append(item)
    merged: list[UncertainCallSite] = []
    for group in grouped.values():
        best = max(
            group,
            key=lambda item: (
                priority.get(item.uncertainty, 0),
                execution_rank.get(item.execution_certainty, 0),
            ),
        )
        merged.append(UncertainCallSite(
            caller=best.caller,
            callee=best.callee,
            file=best.file,
            line=best.line,
            kind=best.kind,
            status=best.status,
            reason=" | ".join(dict.fromkeys(
                item.reason for item in group if item.reason
            )),
            uncertainty=best.uncertainty,
            execution_certainty=(
                "reported"
                if any(
                    item.execution_certainty == "reported"
                    for item in group
                )
                else (
                    "conditional"
                    if any(
                        item.execution_certainty == "conditional"
                        for item in group
                    )
                    else best.execution_certainty
                )
            ),
            confidence=max(
                (item.confidence for item in group),
                key=lambda value: confidence_rank.get(value, 0),
            ),
            candidates=tuple(dict.fromkeys(
                candidate
                for item in group
                for candidate in item.candidates
            )),
            report_events=tuple(sorted({
                event
                for item in group
                for event in item.report_events
            })),
            guards=tuple(dict.fromkeys(
                guard
                for item in group
                for guard in item.guards
            )),
        ))
    return tuple(sorted(
        merged,
        key=lambda item: (item.file, item.line, item.callee),
    ))


def _region_for_anchor(
    anchor: TraceAnchor,
    regions: Iterable[ExecutedCodeRegion],
) -> ExecutedCodeRegion | None:
    line = anchor.matched_line or anchor.line
    candidates = [
        region for region in regions
        if (
            region.function_id == anchor.function_id
            or (
                not anchor.function_id
                and region.function_name == anchor.function_name
            )
        )
        and region.start_line <= line <= region.end_line
    ]
    return candidates[0] if candidates else None


def _matching_call_anchors(
    report_calls: dict[tuple[str, int], list[TraceAnchor]],
    caller: str,
    callee: str,
    line: int,
) -> tuple[TraceAnchor, ...]:
    return tuple(
        anchor for anchor in report_calls.get((
            _short_name(caller), line,
        ), ())
        if not anchor.callee
        or _short_name(anchor.callee) == _short_name(callee)
    )


def _blocks_for_line(region, target, line: int) -> tuple[int, ...]:
    blocks = {
        block
        for binding in target.source_bindings(line)
        for block in binding.cfg_block_ids
    }
    if target.graph is not None:
        blocks.update(
            node.block_id for node in target.graph.nodes
            if node.line <= line <= max(node.end_line, node.line)
        )
        blocks.update(
            block.block_id for block in target.graph.basic_blocks
            if block.start_line <= line <= block.end_line
        )
    return tuple(sorted(blocks))


def _call_block_for_callee(
    graph,
    line: int,
    callee: str,
    *,
    fallback: int | None,
) -> int | None:
    wanted = _short_name(callee)
    blocks = {
        node.block_id for node in graph.nodes
        if (
            node.line <= line <= max(node.end_line, node.line)
            and (
                node.text == callee
                or wanted
                and re.search(
                    rf"\b{re.escape(wanted)}\s*\(",
                    node.text,
                )
            )
        )
    }
    return next(iter(blocks)) if len(blocks) == 1 else fallback


def _call_execution_certainty(
    trace: TraceExecution,
    region: ExecutedCodeRegion,
    target,
    call_block: int | None,
    call_line: int,
    report_anchors: tuple[TraceAnchor, ...],
    connectivity_caches: _ConnectivityCaches | None = None,
) -> tuple[str, tuple[CallGuard, ...]]:
    guards = _call_guards(
        trace,
        target,
        call_block,
        call_line,
        connectivity_caches,
    )
    if report_anchors:
        return "reported", guards
    if call_block is None or target.graph is None or target.graph is None:
        return "may", guards
    targets = _continuation_blocks(trace, region, target, call_line)
    if not targets:
        return "may", guards
    dominators = _dominators(
        target.graph,
        region.reachable_blocks,
        targets,
        cache=(
            connectivity_caches.immediate_dominators
            if connectivity_caches is not None else None
        ),
    )
    return ("must" if call_block in dominators else "may"), guards


def _continuation_blocks(
    trace: TraceExecution,
    region: ExecutedCodeRegion,
    target,
    call_line: int,
) -> set[int]:
    anchors = [
        anchor for anchor in trace.anchors
        if (
            anchor.function_id == region.function_id
            or anchor.function_name == region.function_name
        )
        and (anchor.matched_line or anchor.line) >= call_line
    ]
    anchors.sort(key=lambda anchor: (
        anchor.matched_line or anchor.line,
        anchor.event_number,
    ))
    if anchors:
        line = anchors[0].matched_line or anchors[0].line
        return set(_blocks_for_line(region, target, line))
    if target.graph is None:
        return set()
    if region.trace_end_line <= 0:
        return {target.graph.exit_block}
    return set(_blocks_for_line(region, target, region.trace_end_line))


def _dominators(
    graph,
    reached_blocks,
    target_blocks: set[int],
    *,
    cache: dict[
        tuple[int, frozenset[int]],
        dict[int, int],
    ] | None = None,
) -> set[int]:
    allowed = set(reached_blocks)
    entry = graph.entry_block
    if not allowed or entry not in allowed:
        return set()

    cache_key = (id(graph), frozenset(allowed))
    immediate = cache.get(cache_key) if cache is not None else None
    if immediate is None:
        immediate = _immediate_dominators(graph, allowed)
        if cache is not None:
            cache[cache_key] = immediate

    reachable_targets = [
        block
        for block in target_blocks
        if block in allowed and block in immediate
    ]
    if not reachable_targets:
        return set()

    common: set[int] | None = None
    for block in reachable_targets:
        chain = set()
        cursor = block
        while True:
            chain.add(cursor)
            parent = immediate[cursor]
            if parent == cursor:
                break
            cursor = parent
        common = chain if common is None else common & chain
        if not common:
            break
    return common or set()


def _immediate_dominators(
    graph,
    allowed: set[int],
) -> dict[int, int]:
    """Compute immediate dominators in near-linear time.

    Cooper-Harvey-Kennedy iteration avoids materializing a full dominator
    set for every block. That distinction matters for large macro-expanded
    CFGs, where the previous fixed-point set implementation could spend tens
    of minutes on one report.
    """
    entry = graph.entry_block
    predecessors: dict[int, set[int]] = {block: set() for block in allowed}
    successors: dict[int, set[int]] = {block: set() for block in allowed}
    for edge in graph.cfg_edges:
        if edge.source_block in allowed and edge.target_block in allowed:
            predecessors.setdefault(edge.target_block, set()).add(
                edge.source_block
            )
            successors.setdefault(edge.source_block, set()).add(
                edge.target_block
            )

    postorder: list[int] = []
    visited = {entry}
    stack: list[tuple[int, Iterable[int]]] = [
        (entry, iter(successors.get(entry, ())))
    ]
    while stack:
        block, children = stack[-1]
        child = next(children, None)
        if child is None:
            stack.pop()
            postorder.append(block)
            continue
        if child in visited:
            continue
        visited.add(child)
        stack.append((child, iter(successors.get(child, ()))))

    reverse_postorder = list(reversed(postorder))
    positions = {
        block: position
        for position, block in enumerate(reverse_postorder)
    }
    immediate = {entry: entry}

    def intersect(left: int, right: int) -> int:
        while left != right:
            while positions[left] > positions[right]:
                left = immediate[left]
            while positions[right] > positions[left]:
                right = immediate[right]
        return left

    changed = True
    while changed:
        changed = False
        for block in reverse_postorder[1:]:
            if block == entry:
                continue
            processed = [
                predecessor
                for predecessor in predecessors.get(block, ())
                if predecessor in immediate
            ]
            if not processed:
                continue
            new = processed[0]
            for predecessor in processed[1:]:
                new = intersect(predecessor, new)
            if immediate.get(block) != new:
                immediate[block] = new
                changed = True
    return immediate


def _call_guards(
    trace: TraceExecution,
    target,
    call_block: int | None,
    call_line: int,
    caches: _ConnectivityCaches | None = None,
) -> tuple[CallGuard, ...]:
    if target.graph is None or call_block is None:
        return ()
    graph = target.graph
    graph_id = id(graph)
    if caches is not None:
        outgoing = caches.outgoing_edges.get(graph_id)
        controls = caches.control_blocks.get(graph_id)
    else:
        outgoing = None
        controls = None
    if outgoing is None:
        grouped: dict[int, list[Any]] = {}
        for edge in graph.cfg_edges:
            grouped.setdefault(edge.source_block, []).append(edge)
        outgoing = {
            block: tuple(edges)
            for block, edges in grouped.items()
        }
        if caches is not None:
            caches.outgoing_edges[graph_id] = outgoing
    if controls is None:
        controls = {
            node.block_id: node
            for node in graph.nodes
            if node.kind in {"control", "case"}
        }
        if caches is not None:
            caches.control_blocks[graph_id] = controls
    reaching = _blocks_reaching(graph, call_block, caches)
    guards: list[CallGuard] = []
    for block_id, edges in outgoing.items():
        if len(edges) < 2 or block_id not in controls:
            continue
        reaches = [
            edge for edge in edges
            if edge.target_block in reaching
        ]
        if len(reaches) != 1:
            continue
        selected_edge = reaches[0]
        outcomes = {
            "true": "T",
            "false": "F",
            "switch_case": str(selected_edge.label or "case"),
            "switch_default": "default",
        }
        possible = tuple(dict.fromkeys(
            outcomes.get(edge.kind, edge.kind or "unknown")
            for edge in edges
        ))
        anchors = [
            anchor for anchor in trace.branch_anchors
            if (
                anchor.function_name == target.qualified_name
                or anchor.function_name == target.pdg_function_name
            )
            and (
                anchor.control_block == block_id
                or anchor.line == controls[block_id].line
            )
        ]
        observed = ""
        status = "unknown"
        if anchors and len({
            anchor.direction for anchor in anchors
            if anchor.direction is not None
        }) == 1:
            direction = next(
                anchor.direction for anchor in anchors
                if anchor.direction is not None
            )
            observed = "T" if direction else "F"
            status = "selected"
        guards.append(CallGuard(
            function_name=target.qualified_name,
            line=controls[block_id].line,
            condition=controls[block_id].text,
            possible_outcomes=possible,
            observed_outcome=observed,
            cfg_status=status,
            event_numbers=tuple(
                anchor.event_number for anchor in anchors
            ),
        ))
    return tuple(sorted(guards, key=lambda guard: guard.line))


def _blocks_reaching(
    graph,
    goal: int,
    caches: _ConnectivityCaches | None = None,
) -> frozenset[int]:
    graph_id = id(graph)
    cache_key = (graph_id, goal)
    if caches is not None:
        cached = caches.reaching_blocks.get(cache_key)
        if cached is not None:
            return cached

    adjacency = None
    if caches is not None:
        adjacency = caches.reverse_edges.get(graph_id)
    if adjacency is None:
        grouped: dict[int, set[int]] = {}
        for edge in graph.cfg_edges:
            grouped.setdefault(edge.target_block, set()).add(
                edge.source_block
            )
        adjacency = {
            block: tuple(predecessors)
            for block, predecessors in grouped.items()
        }
        if caches is not None:
            caches.reverse_edges[graph_id] = adjacency
    queue = deque([goal])
    seen = {goal}
    while queue:
        block = queue.popleft()
        for previous_block in adjacency.get(block, ()):
            if previous_block not in seen:
                seen.add(previous_block)
                queue.append(previous_block)
    result = frozenset(seen)
    if caches is not None:
        caches.reaching_blocks[cache_key] = result
    return result


def _pdg_for_region(region, catalog, sdg):
    if sdg is None:
        return None
    target = catalog.target(region.function_id) if catalog is not None else None
    if target is not None and target.pdg_function_name:
        pdg = sdg.get_pdg(target.pdg_function_name)
        if pdg is not None:
            return pdg
    return sdg.get_pdg(region.function_name)


def _node_call_targets(node) -> list[tuple[str, list[str]]]:
    if node.callees:
        return list(zip(node.callees, node.call_actual_params))
    if node.callee:
        return [(node.callee, list(node.actual_params))]
    return []


def _anchor_blocks(
    anchor: TraceAnchor,
    catalog: FunctionCatalog | None,
) -> tuple[int, ...]:
    blocks = {
        block
        for binding in anchor.source_bindings
        for block in binding.cfg_block_ids
    }
    target = (
        catalog.target(anchor.function_id)
        if catalog is not None and anchor.function_id else None
    )
    if target is not None:
        blocks.update(
            site.block_id for site in target.control_sites(anchor.line)
        )
        if target.graph is not None:
            blocks.update(
                node.block_id for node in target.graph.nodes
                if node.line <= anchor.line <= max(node.end_line, node.line)
            )
    return tuple(sorted(blocks))


def _graph_for_anchor(anchor: TraceAnchor, catalog: FunctionCatalog | None):
    target = (
        catalog.target(anchor.function_id)
        if catalog is not None and anchor.function_id else None
    )
    return target.graph if target is not None else None


def _same_function(source: TraceAnchor, target: TraceAnchor) -> bool:
    if source.function_id and target.function_id:
        return source.function_id == target.function_id
    return _short_name(source.function_name) == _short_name(target.function_name)


def _call_like(anchor: TraceAnchor) -> bool:
    description = anchor.description.lower()
    return (
        anchor.event_kind == "call"
        or (
            "calling " in description
            and "returning " not in description
        )
    )


def _short_name(value: str) -> str:
    text = (value or "").replace("->", "::").replace(".", "::")
    return text.rsplit("::", 1)[-1].split("<", 1)[0]


def _path_key(value: str) -> str:
    return os.path.normcase(os.path.normpath(str(value or "")))


__all__ = [
    "AnchorCFGLink",
    "TraceConnectivity",
    "UncertainCallSite",
    "UnknownBranchCondition",
    "build_trace_connectivity",
]
