"""Global report-trace anchoring and concrete executed-code extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from csa_analysis import EventKind
from graph.pdg.models import SDG
from path.seeds import build_dense_path_annotations, find_pdg_nodes_for_event
from pipeline.function_catalog import (
    FunctionBinding,
    FunctionCatalog,
    FunctionTarget,
    SourceCFGBinding,
)
from tree_sitter_backend.models import CFGEdge, FunctionGraph

_DIRECTION_RE = re.compile(
    r"(?:Taking|condition is|Loop condition is)\s+(true|false)",
    re.IGNORECASE,
)
_SWITCH_TARGET_RE = re.compile(
    r"Control jumps to '(case\s+(.+?):|default:?)'"
    r"(?:\s+at line\s+(\d+))?",
    re.IGNORECASE,
)
_BARE_SWITCH_TARGET_RE = re.compile(
    r"^\s*[←→\s]*(case\s+(.+?):|default:?)[←→\s]*$",
    re.IGNORECASE,
)
_SWITCH_PHRASE_RE = re.compile(
    r"Control jumps to the '(case\s+(.+?)|default)' case"
    r"(?:\s+at line\s+(\d+))?",
    re.IGNORECASE,
)
_LINE_JUMP_RE = re.compile(
    r"(?:Control jumps to|Execution continues on)\s+line\s+(\d+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SwitchTarget:
    """A concrete non-boolean branch target reported by the analyzer."""

    label: str
    expression: str = ""
    target_line: int | None = None
    is_default: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "default" if self.is_default else "switch_case",
            "label": self.label,
            "expression": self.expression,
            "target_line": self.target_line,
        }


@dataclass(frozen=True)
class LineJumpTarget:
    """A reported non-boolean jump to a destination source line."""

    target_line: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "line_jump",
            "target_line": self.target_line,
        }


@dataclass(frozen=True)
class TraceAnchor:
    event_number: int
    event_kind: str
    file: str
    line: int
    description: str
    callee: str = ""
    function_name: str = ""
    function_id: str = ""
    report_function: str = ""
    condition: str = ""
    direction: bool | None = None
    switch_target: SwitchTarget | None = None
    line_jump_target: LineJumpTarget | None = None
    match_status: str = "unresolved"
    matched_line: int = 0
    local_file: str = ""
    code: str = ""
    pdg_node_ids: tuple[str, ...] = ()
    source_bindings: tuple[SourceCFGBinding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_number": self.event_number,
            "event_kind": self.event_kind,
            "file": self.file,
            "local_file": self.local_file,
            "line": self.line,
            "description": self.description,
            "callee": self.callee,
            "function_name": self.function_name,
            "function_id": self.function_id,
            "report_function": self.report_function,
            "condition": self.condition,
            "direction": self.direction,
            "switch_target": (
                self.switch_target.to_dict()
                if self.switch_target is not None else None
            ),
            "line_jump_target": (
                self.line_jump_target.to_dict()
                if self.line_jump_target is not None else None
            ),
            "match_status": self.match_status,
            "matched_line": self.matched_line,
            "code": self.code,
            "pdg_node_ids": list(self.pdg_node_ids),
            "source_bindings": [
                binding.to_dict() for binding in self.source_bindings
            ],
        }


@dataclass(frozen=True)
class BranchAnchor:
    event_number: int
    file: str
    line: int
    function_name: str
    function_id: str
    condition: str
    direction: bool | None
    description: str = ""
    switch_target: SwitchTarget | None = None
    line_jump_target: LineJumpTarget | None = None
    event_kinds: tuple[str, ...] = ()
    cfg_status: str = "unresolved"
    control_block: int | None = None
    cfg_matched: bool = False
    selected_blocks: tuple[int, ...] = ()
    excluded_blocks: tuple[int, ...] = ()
    candidate_blocks: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_number": self.event_number,
            "file": self.file,
            "line": self.line,
            "function_name": self.function_name,
            "function_id": self.function_id,
            "condition": self.condition,
            "direction": self.direction,
            "description": self.description,
            "switch_target": (
                self.switch_target.to_dict()
                if self.switch_target is not None else None
            ),
            "line_jump_target": (
                self.line_jump_target.to_dict()
                if self.line_jump_target is not None else None
            ),
            "event_kinds": list(self.event_kinds),
            "cfg_status": self.cfg_status,
            "control_block": self.control_block,
            "cfg_matched": self.cfg_matched,
            "selected_blocks": list(self.selected_blocks),
            "excluded_blocks": list(self.excluded_blocks),
            "candidate_blocks": list(self.candidate_blocks),
        }


@dataclass(frozen=True)
class ExecutedCodeRegion:
    file: str
    function_name: str
    function_id: str
    start_line: int
    end_line: int
    reachable_lines: tuple[int, ...]
    pruned_lines: tuple[int, ...]
    code: dict[int, str]
    reachable_blocks: tuple[int, ...] = ()
    block_order: tuple[int, ...] = ()
    code_fragments: tuple[str, ...] = ()
    cfg_matched: bool = False
    unknown_branches: int = 0
    unknown_branch_lines: tuple[int, ...] = ()
    discovered_by_call: bool = False
    caller_function: str = ""
    call_line: int = 0
    call_depth: int = 0
    branch_interpretation: str = "reported"
    trace_anchor_count: int = 0
    trace_end_line: int = 0
    trace_call_lines: tuple[int, ...] = ()
    trace_branch_lines: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "function_name": self.function_name,
            "function_id": self.function_id,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "reachable_lines": list(self.reachable_lines),
            "pruned_lines": list(self.pruned_lines),
            "code": {str(line): text for line, text in sorted(self.code.items())},
            "reachable_blocks": list(self.reachable_blocks),
            "block_order": list(self.block_order),
            "code_fragments": list(self.code_fragments),
            "cfg_matched": self.cfg_matched,
            "unknown_branches": self.unknown_branches,
            "unknown_branch_lines": list(self.unknown_branch_lines),
            "discovered_by_call": self.discovered_by_call,
            "caller_function": self.caller_function or None,
            "call_line": self.call_line,
            "call_depth": self.call_depth,
            "branch_interpretation": self.branch_interpretation,
            "trace_anchor_count": self.trace_anchor_count,
            "trace_end_line": self.trace_end_line,
            "trace_call_lines": list(self.trace_call_lines),
            "trace_branch_lines": list(self.trace_branch_lines),
        }


@dataclass(frozen=True)
class TraceExecution:
    """One global execution trace; no per-segment analysis unit."""

    has_path: bool
    anchors: tuple[TraceAnchor, ...]
    branch_anchors: tuple[BranchAnchor, ...]
    regions: tuple[ExecutedCodeRegion, ...]
    executed_code: dict[str, dict[int, str]]
    executed_fragments: dict[str, tuple[str, ...]]
    branch_decisions: dict[str, Any]
    anchor_coverage: dict[str, int] = field(default_factory=dict)
    branch_coverage: dict[str, int] = field(default_factory=dict)
    origin_coverage: dict[str, int] = field(default_factory=dict)
    unknown_branches: int = 0
    graph_expansion: dict[str, Any] | None = None
    connectivity: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_path": self.has_path,
            "anchors": [anchor.to_dict() for anchor in self.anchors],
            "branch_anchors": [
                anchor.to_dict() for anchor in self.branch_anchors
            ],
            "regions": [region.to_dict() for region in self.regions],
            "executed_code": {
                file: {
                    str(line): text for line, text in sorted(lines.items())
                }
                for file, lines in sorted(self.executed_code.items())
            },
            "executed_fragments": {
                file: list(fragments)
                for file, fragments in sorted(self.executed_fragments.items())
            },
            "branch_decisions": dict(self.branch_decisions),
            "anchor_coverage": dict(self.anchor_coverage),
            "branch_coverage": dict(self.branch_coverage),
            "origin_coverage": dict(self.origin_coverage),
            "unknown_branches": self.unknown_branches,
            "graph_expansion": (
                dict(self.graph_expansion)
                if self.graph_expansion is not None else None
            ),
            "connectivity": (
                dict(self.connectivity)
                if self.connectivity is not None else None
            ),
        }


def target_pdg_name(target: FunctionTarget, sdg: SDG) -> str:
    """Return the SDG name associated with one catalog target."""
    if target.pdg_function_name in sdg.pdgs:
        return target.pdg_function_name
    pdg = sdg.get_pdg(target.qualified_name)
    return pdg.function_name if pdg is not None else ""


def anchor_pdg_name(
    anchor: TraceAnchor,
    catalog: FunctionCatalog,
    sdg: SDG,
) -> str:
    """Resolve one report anchor to its function name in the SDG."""
    target = catalog.target(anchor.function_id)
    if target is not None:
        name = target_pdg_name(target, sdg)
        if name:
            return name
    pdg = sdg.get_pdg(anchor.function_name)
    return pdg.function_name if pdg is not None else ""


def trace_executed_nodes(
    trace: TraceExecution,
    catalog: FunctionCatalog,
    sdg: SDG,
) -> dict[str, set[str]]:
    """Return PDG nodes reached by the anchored and expanded trace."""
    executed: dict[str, set[str]] = {}
    for region in trace.regions:
        target = catalog.target(region.function_id)
        if target is None or target.graph is None:
            continue
        pdg_name = target_pdg_name(target, sdg)
        if not pdg_name:
            continue
        reached = set(region.reachable_blocks)
        executed.setdefault(pdg_name, set()).update(
            node.node_id
            for node in target.graph.nodes
            if node.block_id in reached
        )
    for anchor in trace.anchors:
        pdg_name = anchor_pdg_name(anchor, catalog, sdg)
        if pdg_name:
            executed.setdefault(pdg_name, set()).update(anchor.pdg_node_ids)
    return executed


def build_trace_execution(
    parsed_report,
    bug_path,
    sdg: SDG,
    source_root: str | Path,
    code_model,
    *,
    lite_graph=None,
    function_catalog: FunctionCatalog | None = None,
) -> TraceExecution:
    """Map report anchors and extract code reachable under reported directions."""
    root = Path(source_root).resolve()
    if bug_path is None or not getattr(bug_path, "events", None):
        return TraceExecution(
            has_path=bool(getattr(parsed_report.metadata, "has_path", False)),
            anchors=(),
            branch_anchors=(),
            regions=(),
            executed_code={},
            executed_fragments={},
            branch_decisions={},
            anchor_coverage={
                "total": 0,
                "exact": 0,
                "function": 0,
                "near_line": 0,
                "unresolved": 0,
                "branches": 0,
                "branches_with_direction": 0,
            },
            branch_coverage={
                "branches": 0,
                "directed": 0,
                "selected": 0,
                "undirected": 0,
                "unmatched": 0,
            },
            origin_coverage={
                "anchors": 0,
                "source_to_function": 0,
                "source_to_cfg": 0,
                "preprocessed": 0,
                "macro": 0,
            },
            unknown_branches=0,
        )
    if function_catalog is None:
        file_index = sdg.build_file_index()
        dense = build_dense_path_annotations(
            bug_path,
            sdg,
            source_root=str(root),
            file_index=file_index,
        )
    else:
        file_index = {}
        dense = {}
    fallback_decisions = {
        f"{function}@{line}": taken
        for (function, line), taken in dense.items()
    }
    anchors: list[TraceAnchor] = []
    branch_anchors: list[BranchAnchor] = []
    function_locations: dict[str, list[TraceAnchor]] = {}
    function_specs: dict[
        str, tuple[str, str, str, FunctionGraph | None],
    ] = {}
    catalog_bindings: dict[int, FunctionBinding] = {}

    for event_index, event in enumerate(bug_path.events):
        event_number = int(
            getattr(event, "event_number", 0) or event_index + 1
        )
        line = int(getattr(event, "line_number", 0) or 0)
        event_file = str(getattr(event, "file_path", "") or "")
        description = str(getattr(event, "description", "") or "")
        kind = _event_kind(event)
        binding = (
            function_catalog.binding_for_event(event_index)
            if function_catalog is not None else None
        )
        if binding is not None:
            catalog_bindings[event_index] = binding
        target = binding.target if binding is not None else None
        local_file = Path(target.local_file) if target is not None else None
        if target is not None:
            function = target.qualified_name
            function_id = target.function_id
            report_function = binding.report_function if binding is not None else ""
            match_status = (
                binding.status if binding is not None else "unresolved"
            )
            matched_line = (
                binding.matched_line if binding is not None else None
            )
            seeds = (
                [
                    (
                        target.pdg_function_name or function,
                        node_id,
                        "stage1_catalog",
                    )
                    for node_id in (binding.node_ids if binding is not None else ())
                ]
            )
            code = (
                target.source_at(line)
                or _line_text(code_model, local_file, line)
            )
            graph = target.graph
        else:
            local_file = _resolve_local_file(
                event_file, code_model, root,
            )
            seeds = find_pdg_nodes_for_event(
                event, sdg, source_root=str(root), file_index=file_index,
            ) if line > 0 and function_catalog is None else []
            function = _preferred_seed_function(seeds, sdg, line)
            if not function and function_catalog is None:
                function = _function_for_location(
                    sdg,
                    file_index,
                    str(local_file) if local_file is not None else event_file,
                    line,
                    root,
                )
            function_id = ""
            report_function = ""
            match_status = _anchor_match_status(seeds, sdg, function, line)
            matched_line = line if seeds else None
            code = (
                _line_text(code_model, local_file, line)
                if local_file is not None and line > 0 else ""
            )
            graph = None
        branch_target = _event_direction(event)
        direction = branch_target if isinstance(branch_target, bool) else None
        switch_target = (
            branch_target if isinstance(branch_target, SwitchTarget) else None
        )
        line_jump_target = (
            branch_target if isinstance(branch_target, LineJumpTarget) else None
        )
        condition = binding.condition if binding is not None else ""
        if not condition:
            condition = _condition_for_location(
                sdg,
                file_index,
                str(local_file) if local_file is not None else event_file,
                line,
                root,
                function,
            )
        if not condition:
            condition = str(getattr(event, "assumption", "") or "")
        anchor = TraceAnchor(
            event_number=event_number,
            event_kind=kind,
            file=event_file,
            line=line,
            description=description,
            callee=str(getattr(event, "callee", "") or ""),
            function_name=function,
            function_id=function_id,
            report_function=report_function,
            condition=condition,
            direction=direction,
            switch_target=switch_target,
            line_jump_target=line_jump_target,
            match_status=match_status,
            matched_line=matched_line or 0,
            local_file=str(local_file) if local_file else "",
            code=code,
            pdg_node_ids=tuple(seed[1] for seed in seeds),
            source_bindings=(
                binding.source_bindings if binding is not None else ()
            ),
        )
        anchors.append(anchor)
        if function and local_file:
            group_key = (
                f"catalog:{function_id}" if function_id
                else f"fallback:{local_file}:{function}"
            )
            function_locations.setdefault(group_key, []).append(anchor)
            function_specs.setdefault(
                group_key,
                (str(local_file), function, function_id, graph),
            )
        if kind == "control" or branch_target is not None:
            branch_anchors.append(BranchAnchor(
                event_number=event_number,
                file=str(local_file) if local_file else event_file,
                line=line,
                function_name=function,
                function_id=function_id,
                condition=condition or description,
                direction=direction,
                description=description,
                switch_target=switch_target,
                line_jump_target=line_jump_target,
                event_kinds=(kind,),
            ))

    regions: list[ExecutedCodeRegion] = []
    all_executed: dict[str, dict[int, str]] = {}
    all_fragments: dict[str, list[str]] = {}
    unknown_branches: set[tuple[str, str, int]] = set()
    graphs = _function_graphs(lite_graph)
    trace_depths = _trace_depths_by_function(anchors)
    block_decision_candidates: dict[
        tuple[str, int], tuple[
            set[bool | SwitchTarget | LineJumpTarget], int, str,
        ],
    ] = {}
    for event_index, binding in catalog_bindings.items():
        branch_target = _event_direction(bug_path.events[event_index])
        if branch_target is None:
            continue
        if len(binding.control_sites) == 1:
            site = binding.control_sites[0]
            control_block = site.block_id
            control_line = site.line
        elif isinstance(branch_target, LineJumpTarget):
            blocks = {
                block_id
                for source in binding.source_bindings
                for block_id in source.cfg_block_ids
            }
            if len(blocks) != 1:
                continue
            control_block = next(iter(blocks))
            control_line = binding.report_line
        else:
            continue
        key = (binding.function_id, control_block)
        record = block_decision_candidates.setdefault(
            key,
            (set(), binding.report_line, control_line),
        )
        record[0].add(branch_target)
    block_decisions_by_function: dict[
        str, dict[int, bool | SwitchTarget | LineJumpTarget],
    ] = {}
    catalog_decisions: dict[str, Any] = {}
    for (function_id, block_id), (directions, report_line, control_line) in (
        block_decision_candidates.items()
    ):
        if len(directions) != 1:
            continue
        taken = next(iter(directions))
        serialized = (
            taken if isinstance(taken, bool) else taken.to_dict()
        )
        block_decisions_by_function.setdefault(function_id, {})[
            block_id
        ] = taken
        target = (
            function_catalog.target(function_id)
            if function_catalog is not None else None
        )
        if target is not None:
            catalog_decisions[
                f"{target.qualified_name}@{control_line}"
            ] = serialized
        else:
            catalog_decisions[
                f"{function_id}@{report_line}"
            ] = serialized

    for group_key, function_anchors in function_locations.items():
        local_file, function, function_id, catalog_graph = function_specs[
            group_key
        ]
        graph = catalog_graph
        trace_end_line = _trace_end_line_for_function(
            function_anchors,
            anchors,
        )
        trace_call_lines = tuple(sorted({
            anchor.line
            for anchor in function_anchors
            if anchor.line > 0
            and (
                anchor.callee
                or "calling " in anchor.description.lower()
            )
        }))
        trace_branch_lines = tuple(sorted({
            anchor.line
            for anchor in function_anchors
            if anchor.line > 0
            and (
                anchor.event_kind == "control"
                or anchor.direction is not None
                or anchor.switch_target is not None
                or anchor.line_jump_target is not None
            )
        }))
        trace_call_depth = min(
            (
                trace_depths.get((
                    anchor.function_id or anchor.function_name,
                    anchor.event_number,
                ), 0)
                for anchor in function_anchors
            ),
            default=0,
        )
        if graph is None:
            graph = _find_graph(
                graphs,
                local_file,
                function,
                line=next(
                    (
                        anchor.line for anchor in function_anchors
                        if anchor.line > 0
                    ),
                    None,
                ),
            )
        if graph is None:
            target = (
                function_catalog.target(function_id)
                if function_catalog is not None and function_id else None
            )
            region = _region_without_cfg(
                local_file,
                function,
                function_id,
                function_anchors,
                code_model,
                target=target,
                trace_end_line=trace_end_line,
                trace_call_lines=trace_call_lines,
                trace_branch_lines=trace_branch_lines,
                trace_call_depth=trace_call_depth,
            )
            for anchor in function_anchors:
                if (
                    anchor.event_kind == "control"
                    or anchor.direction is not None
                    or anchor.switch_target is not None
                    or anchor.line_jump_target is not None
                ):
                    unknown_branches.add(
                        (local_file, function, anchor.line),
                    )
        else:
            block_decisions = (
                block_decisions_by_function.get(function_id)
                if function_id else None
            )
            function_decisions = (
                {}
                if block_decisions is not None else {
                    line: taken
                    for (fn, line), taken in dense.items()
                    if fn == graph.function
                }
            )
            target = (
                function_catalog.target(function_id)
                if function_catalog is not None and function_id else None
            )
            region = _region_from_cfg(
                local_file,
                graph,
                function_decisions,
                block_decisions,
                function_anchors,
                code_model,
                target=target,
                function_id=function_id,
                trace_end_line=trace_end_line,
                trace_call_lines=trace_call_lines,
                trace_branch_lines=trace_branch_lines,
                trace_call_depth=trace_call_depth,
            )
            unknown_branches.update(
                (local_file, function, line)
                for line in region.unknown_branch_lines
            )
        regions.append(region)
        for line, text in region.code.items():
            all_executed.setdefault(local_file, {})[line] = text
        all_fragments.setdefault(local_file, []).extend(region.code_fragments)

    attached_branches = _coalesce_bound_branch_anchors(
        _attach_branch_blocks(
            _coalesce_branch_anchors(branch_anchors),
            graphs,
            function_catalog,
        )
    )
    branch_anchors = [
        anchor for anchor in attached_branches
        if "control" in anchor.event_kinds or anchor.cfg_matched
    ]
    unknown_branches.update(
        (anchor.file, anchor.function_name, anchor.line)
        for anchor in branch_anchors
        if (
            anchor.direction is not None
            or anchor.switch_target is not None
            or anchor.line_jump_target is not None
        ) and not anchor.cfg_matched
    )
    exact_anchors = sum(a.match_status == "exact" for a in anchors)
    function_anchors = sum(
        a.match_status in {"exact", "near_line", "function_only"}
        for a in anchors
    )
    selected_branches = sum(a.cfg_matched for a in branch_anchors)
    directed_branches = sum(
        a.direction is not None or a.switch_target is not None
        or a.line_jump_target is not None
        for a in branch_anchors
    )
    source_function_anchors = sum(
        bool(anchor.source_bindings) for anchor in anchors
    )
    source_cfg_anchors = sum(
        any(binding.cfg_block_ids for binding in anchor.source_bindings)
        for anchor in anchors
    )
    return TraceExecution(
        has_path=bool(parsed_report.metadata.has_path),
        anchors=tuple(anchors),
        branch_anchors=tuple(branch_anchors),
        regions=tuple(regions),
        executed_code=all_executed,
        executed_fragments={
            file: tuple(dict.fromkeys(fragments))
            for file, fragments in all_fragments.items()
        },
        branch_decisions=catalog_decisions or fallback_decisions,
        anchor_coverage={
            "total": len(anchors),
            "exact": exact_anchors,
            "function": function_anchors,
            "near_line": sum(
                a.match_status == "near_line" for a in anchors
            ),
            "unresolved": len(anchors) - function_anchors,
            "branches": len(branch_anchors),
            "branches_with_direction": directed_branches,
        },
        branch_coverage={
            "branches": len(branch_anchors),
            "directed": directed_branches,
            "selected": selected_branches,
            "undirected": len(branch_anchors) - directed_branches,
            "unmatched": directed_branches - selected_branches,
        },
        origin_coverage={
            "anchors": len(anchors),
            "source_to_function": source_function_anchors,
            "source_to_cfg": source_cfg_anchors,
            "preprocessed": sum(
                any(binding.preprocessed_lines for binding in anchor.source_bindings)
                for anchor in anchors
            ),
            "macro": sum(
                any(binding.macro_names for binding in anchor.source_bindings)
                for anchor in anchors
            ),
        },
        unknown_branches=len(unknown_branches),
    )


def _matching_branch_edges(
    edges: list[CFGEdge],
    target: bool | SwitchTarget | LineJumpTarget,
    graph: FunctionGraph,
) -> list[CFGEdge]:
    if isinstance(target, bool):
        wanted = "true" if target else "false"
        return [edge for edge in edges if edge.kind == wanted]
    blocks = {block.block_id: block for block in graph.basic_blocks}
    if isinstance(target, LineJumpTarget):
        return [
            edge for edge in edges
            if (
                edge.target_block in blocks
                and blocks[edge.target_block].start_line
                <= target.target_line
                <= blocks[edge.target_block].end_line
            )
        ]
    switch_edges = [
        edge for edge in edges
        if edge.kind in {"switch_case", "switch_default"}
    ]
    if target.target_line is not None:
        by_line = [
            edge for edge in switch_edges
            if (
                edge.target_block in blocks
                and blocks[edge.target_block].start_line
                <= target.target_line
                <= blocks[edge.target_block].end_line
            )
        ]
        if by_line:
            return by_line
    if target.is_default:
        return [
            edge for edge in switch_edges
            if edge.label == "default"
            or edge.kind == "switch_default"
        ]
    label = target.label.lower()
    nodes = {
        node.node_id: node
        for node in graph.nodes if node.kind == "case"
    }
    return [
        edge for edge in switch_edges
        if edge.target_block in {
            block.block_id for block in graph.basic_blocks
            if any(
                node_id in nodes
                and nodes[node_id].text.lower().startswith(label)
                for node_id in block.node_ids
            )
        }
    ]


def _region_from_cfg(
    local_file: str,
    graph: FunctionGraph,
    decisions: dict[int, bool],
    block_decisions: dict[int, bool | SwitchTarget] | None,
    anchors: list[TraceAnchor],
    code_model,
    *,
    target: FunctionTarget | None = None,
    function_id: str = "",
    trace_end_line: int = 0,
    trace_call_lines: tuple[int, ...] = (),
    trace_branch_lines: tuple[int, ...] = (),
    trace_call_depth: int = 0,
) -> ExecutedCodeRegion:
    blocks = {block.block_id: block for block in graph.basic_blocks}
    nodes_by_block: dict[int, list] = {}
    for node in graph.nodes:
        nodes_by_block.setdefault(node.block_id, []).append(node)
    outgoing: dict[int, list] = {}
    for edge in graph.cfg_edges:
        outgoing.setdefault(edge.source_block, []).append(edge)
    reached: set[int] = set()
    block_order: list[int] = []
    stack = [graph.entry_block]
    unknown_lines: set[int] = set()
    while stack:
        block_id = stack.pop()
        if block_id in reached or block_id not in blocks:
            continue
        if (
            trace_end_line > 0
            and blocks[block_id].start_line > trace_end_line
        ):
            continue
        reached.add(block_id)
        block_order.append(block_id)
        edges = outgoing.get(block_id, [])
        branch_lines = _block_control_lines(
            nodes_by_block.get(block_id, ())
        )
        targets = (
            {block_decisions[block_id]}
            if block_decisions is not None and block_id in block_decisions
            else {
                decisions[line]
                for line in branch_lines
                if line in decisions
            }
        )
        if len(targets) == 1:
            branch_target = next(iter(targets))
            matching = _matching_branch_edges(
                edges,
                branch_target,
                graph,
            )
            if matching:
                stack.extend(edge.target_block for edge in matching)
                continue
        if len(edges) < 2:
            stack.extend(edge.target_block for edge in edges)
            continue
        unknown_lines.update(
            branch_lines or _block_source_lines(
                blocks[block_id], nodes_by_block.get(block_id, ()),
            )
        )
        stack.extend(edge.target_block for edge in edges)

    reachable_lines = sorted({
        line
        for block_id in reached
        for line in _block_source_lines_until(
            blocks[block_id],
            nodes_by_block.get(block_id, ()),
            trace_end_line,
        )
        if line > 0
    })
    reachable_lines.extend(
        anchor.line for anchor in anchors
        if anchor.line > 0 and anchor.line not in reachable_lines
    )
    all_lines = set(range(graph.start_line, graph.end_line + 1))
    pruned = tuple(sorted(all_lines - set(reachable_lines)))
    code = _code_dict(
        code_model,
        Path(local_file),
        reachable_lines,
        target=target,
    )
    fragments = tuple(dict.fromkeys(
        node.text
        for node in graph.nodes
        if node.block_id in reached
        and node.kind not in {"entry"}
        and node.text
        and (
            trace_end_line <= 0
            or node.line <= trace_end_line
        )
    ))
    unknown_lines = {
        line for line in unknown_lines
        if trace_end_line <= 0 or line <= trace_end_line
    }
    return ExecutedCodeRegion(
        file=local_file,
        function_name=graph.function,
        function_id=function_id,
        start_line=graph.start_line,
        end_line=graph.end_line,
        reachable_lines=tuple(sorted(set(reachable_lines))),
        pruned_lines=pruned,
        code=code,
        reachable_blocks=tuple(sorted(reached)),
        block_order=tuple(block_order),
        code_fragments=fragments,
        cfg_matched=True,
        unknown_branches=len(unknown_lines),
        unknown_branch_lines=tuple(sorted(unknown_lines)),
        trace_anchor_count=len(anchors),
        trace_end_line=trace_end_line,
        trace_call_lines=trace_call_lines,
        trace_branch_lines=trace_branch_lines,
        call_depth=trace_call_depth,
    )


def _region_without_cfg(
    local_file: str,
    function: str,
    function_id: str,
    anchors: list[TraceAnchor],
    code_model,
    *,
    target: FunctionTarget | None = None,
    trace_end_line: int = 0,
    trace_call_lines: tuple[int, ...] = (),
    trace_branch_lines: tuple[int, ...] = (),
    trace_call_depth: int = 0,
) -> ExecutedCodeRegion:
    lines = sorted({anchor.line for anchor in anchors if anchor.line > 0})
    if lines:
        start, end = min(lines), max(lines)
        lines = list(range(start, end + 1))
    else:
        start = end = 0
    code = _code_dict(
        code_model,
        Path(local_file),
        lines,
        target=target,
    )
    branch_lines = sorted({
        anchor.line
        for anchor in anchors
        if (
            anchor.event_kind == "control"
            or anchor.direction is not None
            or anchor.switch_target is not None
            or anchor.line_jump_target is not None
        )
        and (
            anchor.direction is not None
            or anchor.switch_target is not None
            or anchor.line_jump_target is not None
            or anchor.condition
        )
        and anchor.line > 0
    })
    return ExecutedCodeRegion(
        file=local_file,
        function_name=function,
        function_id=function_id,
        start_line=start,
        end_line=end,
        reachable_lines=tuple(lines),
        pruned_lines=(),
        code=code,
        code_fragments=tuple(code.values()),
        cfg_matched=False,
        unknown_branches=1,
        unknown_branch_lines=tuple(branch_lines) or (0,),
        trace_anchor_count=len(anchors),
        trace_end_line=trace_end_line,
        trace_call_lines=trace_call_lines,
        trace_branch_lines=trace_branch_lines,
        call_depth=trace_call_depth,
    )


def _attach_branch_blocks(
    anchors: list[BranchAnchor],
    graphs: list[FunctionGraph],
    function_catalog: FunctionCatalog | None = None,
) -> list[BranchAnchor]:
    result: list[BranchAnchor] = []
    for anchor in anchors:
        target = (
            function_catalog.target(anchor.function_id)
            if function_catalog is not None and anchor.function_id
            else None
        )
        graph = (
            target.graph if target is not None
            else _find_graph(
                graphs,
                anchor.file,
                anchor.function_name,
                line=anchor.line,
            )
        )
        selected: tuple[int, ...] = ()
        excluded: tuple[int, ...] = ()
        matched = False
        control_block: int | None = None
        status = "cfg_missing"
        candidate_blocks: tuple[int, ...] = ()
        if graph is not None:
            jump_blocks = (
                {
                    block_id
                    for source in target.source_bindings(anchor.line)
                    for block_id in source.cfg_block_ids
                }
                if (
                    target is not None
                    and anchor.line_jump_target is not None
                )
                else set()
            )
            catalog_sites = (
                target.nearest_control_sites(anchor.line)
                if target is not None else ()
            )
            if len(catalog_sites) > 1 and target is not None:
                condition_sites = _matching_control_sites(
                    target,
                    catalog_sites,
                    anchor.condition,
                )
                if len(condition_sites) == 1:
                    catalog_sites = condition_sites
            if len(jump_blocks) == 1:
                control_block = next(iter(jump_blocks))
            elif len(catalog_sites) == 1:
                control_block = catalog_sites[0].block_id
            elif len(catalog_sites) > 1:
                status = "control_ambiguous"
                candidate_blocks = tuple(sorted({
                    edge.target_block
                    for site in catalog_sites
                    for edge in graph.cfg_edges
                    if edge.source_block == site.block_id
                }))
            else:
                control_block = _control_block_for_line(graph, anchor.line)
            if control_block is not None:
                candidate_blocks = tuple(sorted({
                    edge.target_block for edge in graph.cfg_edges
                    if edge.source_block == control_block
                }))
            if control_block is None:
                if status != "control_ambiguous":
                    status = "control_missing"
            elif (
                anchor.direction is None
                and anchor.switch_target is None
                and anchor.line_jump_target is None
            ):
                status = "undirected"
            else:
                edges = [
                    edge for edge in graph.cfg_edges
                    if edge.source_block == control_block
                ]
                target = (
                    anchor.switch_target
                    if anchor.switch_target is not None
                    else (
                        anchor.line_jump_target
                        if anchor.line_jump_target is not None
                        else anchor.direction
                    )
                )
                matching = _matching_branch_edges(
                    edges,
                    target,
                    graph,
                )
                chosen = [edge.target_block for edge in matching]
                if isinstance(target, bool):
                    rejected_kind = "false" if target else "true"
                    rejected = [
                        edge.target_block for edge in edges
                        if edge.kind == rejected_kind
                    ]
                elif isinstance(target, SwitchTarget):
                    selected_set = set(chosen)
                    rejected = [
                        edge.target_block for edge in edges
                        if (
                            edge.kind in {"switch_case", "switch_default"}
                            and edge.target_block not in selected_set
                        )
                    ]
                else:
                    selected_set = set(chosen)
                    rejected = [
                        edge.target_block for edge in edges
                        if edge.target_block not in selected_set
                    ]
                selected = tuple(chosen)
                excluded = tuple(rejected)
                matched = bool(chosen)
                status = "selected" if matched else "edge_missing"
        result.append(BranchAnchor(
            event_number=anchor.event_number,
            file=anchor.file,
            line=anchor.line,
            function_name=anchor.function_name,
            function_id=anchor.function_id,
            condition=anchor.condition,
            direction=anchor.direction,
            description=anchor.description,
            switch_target=anchor.switch_target,
            line_jump_target=anchor.line_jump_target,
            event_kinds=anchor.event_kinds,
            cfg_status=status,
            control_block=control_block,
            cfg_matched=matched,
            selected_blocks=selected,
            excluded_blocks=excluded,
            candidate_blocks=candidate_blocks,
        ))
    return result


def _matching_control_sites(
    target: FunctionTarget,
    sites: tuple,
    condition: str,
) -> tuple:
    wanted = _normalise_condition(condition)
    if not wanted or target.graph is None:
        return sites
    nodes = {
        node.node_id: node
        for node in target.graph.nodes
    }
    exact = tuple(
        site for site in sites
        if (
            (node := nodes.get(site.node_id)) is not None
            and _normalise_condition(node.text) == wanted
        )
    )
    if exact:
        return exact
    contained = tuple(
        site for site in sites
        if (
            wanted
            and (
                wanted in _normalise_condition(
                    nodes[site.node_id].text
                )
                if site.node_id in nodes else False
            )
        )
    )
    return contained or sites


def _normalise_condition(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def _coalesce_branch_anchors(
    anchors: list[BranchAnchor],
) -> list[BranchAnchor]:
    grouped: dict[
        tuple[str, int, str, str, str], list[BranchAnchor],
    ] = {}
    for anchor in anchors:
        grouped.setdefault((
            str(Path(anchor.file).resolve())
            if anchor.file else "",
            anchor.line,
            anchor.function_name,
            anchor.function_id,
            anchor.condition,
        ), []).append(anchor)
    result: list[BranchAnchor] = []
    for group in grouped.values():
        control_anchors = [
            anchor for anchor in group
            if "control" in anchor.event_kinds
        ]
        direction_sources = control_anchors or group
        targets = {
            (
                anchor.direction
                if anchor.direction is not None
                else (
                    anchor.switch_target
                    if anchor.switch_target is not None
                    else anchor.line_jump_target
                )
            )
            for anchor in direction_sources
            if (
                anchor.direction is not None
                or anchor.switch_target is not None
                or anchor.line_jump_target is not None
            )
        }
        target = next(iter(targets)) if len(targets) == 1 else None
        direction = target if isinstance(target, bool) else None
        switch_target = (
            target if isinstance(target, SwitchTarget) else None
        )
        line_jump_target = (
            target if isinstance(target, LineJumpTarget) else None
        )
        representative = next(
            (
                anchor for anchor in direction_sources
                if (
                    anchor.direction == direction
                    and anchor.switch_target == switch_target
                    and anchor.line_jump_target == line_jump_target
                )
            ),
            group[0],
        )
        event_kinds = tuple(sorted({
            kind for anchor in group for kind in anchor.event_kinds
        }))
        result.append(BranchAnchor(
            event_number=representative.event_number,
            file=representative.file,
            line=representative.line,
            function_name=representative.function_name,
            function_id=representative.function_id,
            condition=representative.condition,
            direction=direction,
            description=representative.description,
            switch_target=switch_target,
            line_jump_target=line_jump_target,
            event_kinds=event_kinds,
            candidate_blocks=tuple(sorted({
                block
                for anchor in group
                for block in anchor.candidate_blocks
            })),
        ))
    return result


def _coalesce_bound_branch_anchors(
    anchors: list[BranchAnchor],
) -> list[BranchAnchor]:
    """Merge source-line fragments that bind to the same CFG decision.

    Report adapters sometimes emit two anchors for one multiline condition:
    one for the branch decision and one for a highlighted call inside the
    condition.  After CFG binding they share the control block and selected
    edge.  Keep the complete condition as the authoritative constraint and
    retain the shorter fragment only as an event-kind annotation.
    """
    grouped: dict[tuple[Any, ...], list[BranchAnchor]] = {}
    unbound: list[BranchAnchor] = []
    for anchor in anchors:
        if anchor.control_block is None:
            unbound.append(anchor)
            continue
        jump = (
            anchor.direction
            if anchor.direction is not None
            else (
                anchor.switch_target
                if anchor.switch_target is not None
                else anchor.line_jump_target
            )
        )
        grouped.setdefault((
            str(Path(anchor.file).resolve()) if anchor.file else "",
            anchor.function_id or anchor.function_name,
            int(anchor.control_block),
            repr(jump),
            tuple(anchor.selected_blocks),
            tuple(anchor.excluded_blocks),
        ), []).append(anchor)

    result = list(unbound)
    for group in grouped.values():
        representative = max(
            group,
            key=lambda anchor: (
                "control" in anchor.event_kinds,
                len(_normalise_condition(anchor.condition)),
                -anchor.line,
            ),
        )
        same_line_groups = {
            (
                _normalise_condition(anchor.condition),
                anchor.direction,
                anchor.switch_target,
                anchor.line_jump_target,
            )
            for anchor in group
        }
        if len(same_line_groups) <= 1:
            result.extend(group)
            continue
        result.append(replace(
            representative,
            event_kinds=tuple(sorted({
                kind for anchor in group for kind in anchor.event_kinds
            })),
            candidate_blocks=tuple(sorted({
                block
                for anchor in group
                for block in anchor.candidate_blocks
            })),
        ))
    return sorted(result, key=lambda anchor: anchor.event_number)


def _event_kind(event) -> str:
    kind = getattr(event, "event_kind", EventKind.EVENT)
    return kind.value if hasattr(kind, "value") else str(kind)


def _event_direction(event) -> bool | SwitchTarget | LineJumpTarget | None:
    value = getattr(event, "branch_condition", None)
    if isinstance(value, bool):
        return value
    description = str(getattr(event, "description", "") or "")
    match = _DIRECTION_RE.search(description)
    if match:
        return match.group(1).lower() == "true"
    switch = _SWITCH_TARGET_RE.search(description)
    if switch is not None:
        raw_label = " ".join(switch.group(1).split()).rstrip(":")
        expression = " ".join(switch.group(2).split())
        target_line = int(switch.group(3)) if switch.group(3) else None
    else:
        switch = _SWITCH_PHRASE_RE.search(description)
    if switch is not None:
        raw_label = " ".join(switch.group(1).split()).rstrip(":")
        expression = (
            "" if switch.group(2) is None
            else " ".join(switch.group(2).split())
        )
        target_line = int(switch.group(3)) if switch.group(3) else None
    else:
        switch = _BARE_SWITCH_TARGET_RE.match(description)
        if switch is not None:
            raw_label = " ".join(switch.group(1).split()).rstrip(":")
            expression = (
                "" if switch.group(2) is None
                else " ".join(switch.group(2).split())
            )
            target_line = None
    if switch is None:
        jump = _LINE_JUMP_RE.search(description)
        if jump is not None:
            return LineJumpTarget(int(jump.group(1)))
        return None
    is_default = raw_label.lower() == "default"
    return SwitchTarget(
        label=raw_label,
        expression=expression,
        target_line=target_line,
        is_default=is_default,
    )


def _resolve_local_file(event_file: str, code_model, root: Path) -> Path | None:
    if not event_file:
        return None
    if code_model is not None:
        resolved = code_model.resolve_strong(event_file)
        if resolved is not None:
            return Path(resolved)
    path = Path(event_file)
    if path.is_absolute() and path.is_file():
        return path.resolve()
    candidates = [
        candidate for candidate in root.rglob(path.name)
        if candidate.is_file()
    ]
    return candidates[0] if len(candidates) == 1 else None


def _function_for_location(
    sdg: SDG,
    file_index,
    event_file: str,
    line: int,
    root: Path,
) -> str:
    if line <= 0:
        return ""
    best: tuple[int, str] | None = None
    for source_file, pdgs in file_index.items():
        if not _same_file(source_file, event_file, root):
            continue
        for pdg in pdgs:
            lines = [node.source_line for node in pdg.nodes.values() if node.source_line]
            if any(node.source_line == line for node in pdg.nodes.values()):
                return pdg.function_name
            if not lines or not (min(lines) <= line <= max(lines)):
                continue
            span = max(lines) - min(lines)
            if best is None or span < best[0]:
                best = (span, pdg.function_name)
    return best[1] if best is not None else ""


def _condition_for_location(
    sdg: SDG,
    file_index,
    event_file: str,
    line: int,
    root: Path,
    function_hint: str,
) -> str:
    if line <= 0:
        return ""
    for source_file, pdgs in file_index.items():
        if not _same_file(source_file, event_file, root):
            continue
        candidates = [
            pdg for pdg in pdgs
            if function_hint and _same_function(
                pdg.function_name, function_hint,
            )
        ]
        for pdg in candidates or pdgs:
            for node in pdg.nodes.values():
                if (
                    node.source_line == line
                    and node.kind in {"binary_op", "unary_op", "call_expr"}
                    and node.expression
                ):
                    return node.expression
    return ""


def _preferred_seed_function(
    seeds: list[tuple[str, str, str]],
    sdg: SDG,
    line: int,
) -> str:
    """Choose the function that owns an exact-line seed when one exists."""
    for function, node_id, _reason in seeds:
        pdg = sdg.pdgs.get(function)
        node = pdg.nodes.get(node_id) if pdg is not None else None
        if node is not None and node.source_line == line:
            return function
    return seeds[0][0] if seeds else ""


def _anchor_match_status(
    seeds: list[tuple[str, str, str]],
    sdg: SDG,
    function: str,
    line: int,
) -> str:
    if line <= 0:
        return "synthetic"
    if not function:
        return "unresolved"
    if not seeds:
        return "function_only"
    for seed_function, node_id, _reason in seeds:
        pdg = sdg.pdgs.get(seed_function)
        node = pdg.nodes.get(node_id) if pdg is not None else None
        if node is not None and node.source_line == line:
            return "exact"
    return "near_line"


def _same_file(left: str, right: str, root: Path) -> bool:
    if not left or not right:
        return False
    left_path, right_path = Path(left), Path(right)
    try:
        if left_path.resolve() == right_path.resolve():
            return True
    except OSError:
        pass
    if left_path.name != right_path.name:
        return False
    left_parts = left_path.parts
    right_parts = right_path.parts
    return (
        len(left_parts) >= 2
        and len(right_parts) >= 2
        and left_parts[-2:] == right_parts[-2:]
    )


def _same_function(left: str, right: str) -> bool:
    return left == right or left.split("::")[-1] == right.split("::")[-1]


def _function_graphs(lite_graph) -> list[FunctionGraph]:
    index = getattr(lite_graph, "index", None)
    return list(getattr(index, "graphs", {}).values())


def _find_graph(
    graphs: list[FunctionGraph],
    local_file: str,
    function: str,
    *,
    line: int | None = None,
) -> FunctionGraph | None:
    file_matches = [
        graph for graph in graphs
        if Path(graph.file).resolve() == Path(local_file).resolve()
    ]
    requested_name, keyed_line = _split_keyed_function(function)
    named = [
        graph for graph in file_matches
        if (
            graph.function == requested_name
            or graph.function.endswith("::" + requested_name)
            or requested_name.endswith("::" + graph.function)
        )
        and (keyed_line is None or graph.start_line == keyed_line)
    ]
    if line is not None:
        containing = [
            graph for graph in named
            if graph.start_line <= line <= graph.end_line
        ]
        if containing:
            tightest = min(
                containing,
                key=lambda graph: graph.end_line - graph.start_line,
            )
            if sum(
                graph.end_line - graph.start_line
                == tightest.end_line - tightest.start_line
                for graph in containing
            ) == 1:
                return tightest
    exact = [
        graph for graph in named
        if graph.function == function
    ]
    if len(exact) == 1:
        return exact[0]
    suffix = [
        graph for graph in named
        if graph.function.endswith("::" + requested_name)
        or requested_name.endswith("::" + graph.function)
    ]
    if len(suffix) == 1:
        return suffix[0]
    same_short = [
        graph for graph in named
        if _same_function(graph.function, requested_name)
    ]
    return same_short[0] if len(same_short) == 1 else None


def _split_keyed_function(function: str) -> tuple[str, int | None]:
    match = re.search(r"#L(\d+)$", function)
    if match is None:
        return function, None
    return function[:match.start()], int(match.group(1))


def _control_block_for_line(graph: FunctionGraph, line: int) -> int | None:
    """Return the CFG block whose own control node is at *line*."""
    for node in graph.nodes:
        if (
            node.line <= line <= node.end_line
            and node.kind in {"control", "case"}
        ):
            return node.block_id
    return None


def _block_control_lines(nodes) -> set[int]:
    lines: set[int] = set()
    for node in nodes:
        if node.line <= 0:
            continue
        if node.kind == "control":
            lines.update(range(node.line, max(node.line, node.end_line) + 1))
        elif node.kind == "case":
            lines.add(node.line)
    return lines


def _block_source_lines(block, nodes) -> set[int]:
    """Source lines owned by a block, excluding control-statement body spans.

    Tree-sitter reports an ``if``/loop node's ``end_line`` as the end of its
    whole statement.  Expanding that range would mark both branch bodies as
    reachable even when only one successor was selected.  Control and case
    nodes therefore contribute their header line only; ordinary statements
    retain their full multiline span.
    """
    lines: set[int] = set()
    for node in nodes:
        if node.line <= 0 or node.kind == "entry":
            continue
        if node.kind == "control":
            lines.update(range(node.line, max(node.line, node.end_line) + 1))
            continue
        if node.kind == "case":
            lines.add(node.line)
            continue
        end_line = max(node.line, node.end_line or node.line)
        lines.update(range(node.line, end_line + 1))
    if lines:
        return lines
    return {block.start_line} if block.start_line > 0 else set()


def _block_source_lines_until(
    block,
    nodes,
    end_line: int,
) -> set[int]:
    """Source lines owned by a block, bounded by a report-trace cutoff."""
    if end_line <= 0:
        return _block_source_lines(block, nodes)
    lines: set[int] = set()
    for node in nodes:
        if node.line <= 0 or node.kind == "entry" or node.line > end_line:
            continue
        if node.kind == "control":
            lines.update(range(
                node.line,
                max(node.line, node.end_line) + 1,
            ))
        elif node.kind == "case":
            lines.add(node.line)
        else:
            lines.update(range(
                node.line,
                max(node.line, node.end_line or node.line) + 1,
            ))
    if lines:
        return lines
    if 0 < block.start_line <= end_line:
        return {block.start_line}
    return set()


def _trace_end_line_for_function(
    function_anchors: list[TraceAnchor],
    all_anchors: list[TraceAnchor],
) -> int:
    """Return the source line after which a function is no longer on the trace."""
    if not function_anchors:
        return 0
    ordered = sorted(all_anchors, key=lambda anchor: anchor.event_number)
    position = {
        anchor.event_number: index
        for index, anchor in enumerate(ordered)
    }
    last = max(function_anchors, key=lambda anchor: anchor.event_number)
    if last.event_kind == "report":
        return last.matched_line or last.line
    last_index = position.get(last.event_number)
    if last_index is None or last_index + 1 >= len(ordered):
        return 0
    following = ordered[last_index + 1]
    if (
        last.event_kind == "call"
        and following.function_id != last.function_id
    ):
        return last.matched_line or last.line
    return 0


def _trace_depths_by_function(
    anchors: list[TraceAnchor],
) -> dict[tuple[str, int], int]:
    """Infer call depth per anchor from the report's call/return sequence."""
    result: dict[tuple[str, int], int] = {}
    stack: list[tuple[str, int]] = []
    previous_depth = 0
    for anchor in anchors:
        key = anchor.function_id or anchor.function_name
        if not key:
            result[(key, anchor.event_number)] = previous_depth
            continue
        if not stack:
            stack.append((key, 0))
            depth = 0
        elif stack[-1][0] == key:
            depth = stack[-1][1]
        elif anchor.event_kind == "return":
            matching = next(
                (
                    index for index in range(len(stack) - 1, -1, -1)
                    if stack[index][0] == key
                ),
                None,
            )
            if matching is not None:
                del stack[matching + 1:]
                depth = stack[matching][1]
            else:
                depth = max(0, previous_depth - 1)
                stack = [(key, depth)]
        else:
            matching = next(
                (
                    index for index in range(len(stack) - 1, -1, -1)
                    if stack[index][0] == key
                ),
                None,
            )
            if matching is not None:
                del stack[matching + 1:]
                depth = stack[matching][1]
            else:
                depth = previous_depth + 1
                stack.append((key, depth))
        result[(key, anchor.event_number)] = depth
        previous_depth = depth
    return result


def _code_dict(
    code_model,
    local_file: Path,
    lines: list[int] | set[int],
    *,
    target: FunctionTarget | None = None,
) -> dict[int, str]:
    requested = sorted(set(lines))
    result: dict[int, str] = {}
    if target is not None:
        result.update({
            line: text for line in requested
            if (text := target.source_at(line))
        })
    missing = [line for line in requested if line not in result]
    if code_model is None or not missing:
        return result
    source = code_model.lines(local_file)
    result.update({
        line: source[line - 1]
        for line in missing
        if 1 <= line <= len(source)
    })
    return dict(sorted(result.items()))


def _line_text(code_model, local_file: Path, line: int) -> str:
    if code_model is None:
        return ""
    source = code_model.lines(local_file)
    return source[line - 1] if 1 <= line <= len(source) else ""


__all__ = [
    "BranchAnchor",
    "ExecutedCodeRegion",
    "TraceAnchor",
    "TraceExecution",
    "anchor_pdg_name",
    "build_trace_execution",
    "target_pdg_name",
    "trace_executed_nodes",
]
