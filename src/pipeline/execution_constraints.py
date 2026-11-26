"""Unified deterministic constraints derived from the Stage 3 execution trace."""

from __future__ import annotations

import hashlib
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from graph.pdg.models import PDGNode, SDG
from pipeline.critical_branches import BranchFact, CriticalBranchAnalysis
from pipeline.boolean_formula import parse_condition_formula
from pipeline.function_catalog import FunctionCatalog
from pipeline.trace_path import (
    BranchAnchor,
    ExecutedCodeRegion,
    SwitchTarget,
    TraceExecution,
)

_SIMPLE_CONDITION_RE = re.compile(
    r"^\s*(?P<variable>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*(?P<operator>==|!=|<=|>=|<|>)\s*(?P<value>[^&|]+?)\s*$"
)
_ASSIGNMENT_RE = re.compile(
    r"(?<![=!<>])=(?!=)"
)
_IDENTIFIER_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
)
_CONDITION_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "case", "return", "true",
    "false", "null", "nullptr", "static_cast", "reinterpret_cast",
    "const_cast", "dynamic_cast", "sizeof", "decltype", "alignof",
})
_OPPOSITE_OPERATOR = {
    "==": "!=",
    "!=": "==",
    "<": ">=",
    "<=": ">",
    ">": "<=",
    ">=": "<",
}


@dataclass(frozen=True)
class PathConstraint:
    """A deterministic branch decision derived from the report trace."""

    constraint_id: str
    source: str
    event_numbers: tuple[int, ...]
    function_name: str
    function_id: str
    file: str
    line: int
    node_id: str
    control_block: int | None
    condition: str
    operator: str
    value: str
    status: str
    selected_blocks: tuple[int, ...] = ()
    excluded_blocks: tuple[int, ...] = ()
    enforceable: bool = False
    detail: str = ""
    region_index: int = -1
    call_depth: int = 0
    caller_function: str = ""
    call_line: int = 0
    block_position: int = -1
    node_position: int = -1
    formula: dict[str, Any] | None = None
    invocation_id: str = ""

    @property
    def subject(self) -> str:
        return f"{self.function_name or '<unknown>'}@{self.line}:{self.node_id or '?'}"

    def render(self) -> str:
        condition = self.condition.strip() or "<condition unavailable>"
        if self.operator == "switch":
            return f"switch({condition}) selects {self.value}"
        if self.operator == "jump":
            return f"control jumps from {condition} to line {self.value}"
        if self.operator == "undirected":
            return f"{condition} direction is unspecified"
        if self.value == "false":
            return f"not ({condition})"
        return condition

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "source": self.source,
            "event_numbers": list(self.event_numbers),
            "function_name": self.function_name or None,
            "function_id": self.function_id or None,
            "file": self.file,
            "line": self.line,
            "node_id": self.node_id or None,
            "control_block": self.control_block,
            "condition": self.condition,
            "operator": self.operator,
            "value": self.value,
            "status": self.status,
            "selected_blocks": list(self.selected_blocks),
            "excluded_blocks": list(self.excluded_blocks),
            "enforceable": self.enforceable,
            "detail": self.detail or None,
            "region_index": self.region_index,
            "call_depth": self.call_depth,
            "caller_function": self.caller_function or None,
            "call_line": self.call_line,
            "block_position": self.block_position,
            "node_position": self.node_position,
            "formula": self.formula,
            "invocation_id": self.invocation_id or None,
        }


@dataclass(frozen=True)
class StateTransition:
    """One state-changing operation on the reported execution path."""

    transition_id: str
    function_name: str
    file: str
    line: int
    node_id: str
    block_id: int
    kind: str
    subject: str
    value: str
    expression: str
    guard_constraint_ids: tuple[str, ...] = ()
    branch_induced: bool = False
    confidence: str = "syntactic"
    region_index: int = -1
    call_depth: int = 0
    caller_function: str = ""
    call_line: int = 0
    block_position: int = -1
    node_position: int = -1
    report_event_number: int = 0

    def render(self) -> str:
        guard = ""
        if self.guard_constraint_ids:
            guard = (
                " when "
                + " and ".join(self.guard_constraint_ids)
            )
        if self.kind == "call":
            return f"call {self.subject}{guard}"
        if self.kind == "return":
            return f"return {self.value}{guard}"
        return f"{self.subject} = {self.value}{guard}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "function_name": self.function_name,
            "file": self.file,
            "line": self.line,
            "node_id": self.node_id,
            "block_id": self.block_id,
            "kind": self.kind,
            "subject": self.subject,
            "value": self.value,
            "expression": self.expression,
            "guard_constraint_ids": list(self.guard_constraint_ids),
            "branch_induced": self.branch_induced,
            "confidence": self.confidence,
            "region_index": self.region_index,
            "call_depth": self.call_depth,
            "caller_function": self.caller_function or None,
            "call_line": self.call_line,
            "block_position": self.block_position,
            "node_position": self.node_position,
            "report_event_number": self.report_event_number or None,
        }


@dataclass(frozen=True)
class ConstraintConflict:
    """Two report anchors require incompatible values for one branch."""

    subject: str
    constraint_ids: tuple[str, ...]
    values: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "constraint_ids": list(self.constraint_ids),
            "values": list(self.values),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ConstraintRelation:
    """A graph edge linking branch, state, and conflict constraints."""

    source_id: str
    target_id: str
    kind: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class ConstraintSequenceStep:
    """One branch or state constraint in execution-path order."""

    sequence_index: int
    step_id: str
    kind: str
    function_name: str
    file: str
    line: int
    description: str
    region_index: int
    call_depth: int
    report_event_number: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_index": self.sequence_index,
            "step_id": self.step_id,
            "kind": self.kind,
            "function_name": self.function_name or None,
            "file": self.file,
            "line": self.line,
            "description": self.description,
            "region_index": self.region_index,
            "call_depth": self.call_depth,
            "report_event_number": self.report_event_number or None,
        }


@dataclass
class ConstraintRepresentation:
    """One representation for path decisions, state evolution, and assumptions."""

    path_constraints: list[PathConstraint] = field(default_factory=list)
    state_transitions: list[StateTransition] = field(default_factory=list)
    relations: list[ConstraintRelation] = field(default_factory=list)
    sequence: list[ConstraintSequenceStep] = field(default_factory=list)
    sequence_complete: bool = False
    sequence_diagnostics: list[str] = field(default_factory=list)
    conflicts: list[ConstraintConflict] = field(default_factory=list)
    legacy_facts: list[dict[str, Any]] = field(default_factory=list)
    legacy_hard_constraints: list[str] = field(default_factory=list)
    legacy_state_bindings: dict[str, str] = field(default_factory=dict)
    global_bundle: dict[str, Any] | None = None
    global_solution: dict[str, Any] | None = None
    diagnostics: list[str] = field(default_factory=list)

    def merge_legacy(
        self,
        *,
        assumptions: Iterable[Any] = (),
        hard_constraints: Iterable[str] = (),
        state_bindings: dict[str, str] | None = None,
    ) -> None:
        for fact in assumptions:
            payload = (
                fact.model_dump(mode="json")
                if hasattr(fact, "model_dump")
                else dict(fact) if isinstance(fact, dict) else None
            )
            if payload is not None:
                self.legacy_facts.append(payload)
        for constraint in hard_constraints:
            if constraint and constraint not in self.legacy_hard_constraints:
                self.legacy_hard_constraints.append(constraint)
        self.legacy_state_bindings.update(state_bindings or {})

    def enforceable_path_constraints(self) -> tuple[PathConstraint, ...]:
        return tuple(
            constraint for constraint in self.path_constraints
            if constraint.enforceable
        )

    def hard_constraints(self) -> list[str]:
        constraints = list(self.legacy_hard_constraints)
        for item in self.enforceable_path_constraints():
            expression = _legacy_expression(item)
            if expression and expression not in constraints:
                constraints.append(expression)
        return constraints

    def cumulative_state(self) -> dict[str, str]:
        state = dict(self.legacy_state_bindings)
        for item in self.enforceable_path_constraints():
            state[
                f"branch:{item.function_name}@L{item.line}"
            ] = item.render()
        for item in self.state_transitions:
            state[
                f"state:{item.function_name}@L{item.line}:{item.node_id}"
            ] = item.render()
        return state

    def render(self, max_path: int = 80, max_state: int = 120) -> str:
        lines = ["[Execution Trace Constraint Sequence]"]
        if self.sequence:
            for item in self.sequence[:max_path + max_state]:
                lines.append(
                    f"- {item.sequence_index}: {item.kind} {item.step_id} "
                    f"{item.file}:{item.line} {item.description}"
                )
        else:
            lines.extend(("PATH:", "<no path constraints>"))
        if self.sequence_diagnostics:
            lines.append("SEQUENCE DIAGNOSTICS:")
            lines.extend(
                f"- {item}" for item in self.sequence_diagnostics
            )
        if self.conflicts:
            lines.append("CONFLICTS:")
            lines.extend(
                f"- {item.reason}" for item in self.conflicts
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_constraints": [
                item.to_dict() for item in self.path_constraints
            ],
            "enforceable_path_count": len(
                self.enforceable_path_constraints()
            ),
            "state_transitions": [
                item.to_dict() for item in self.state_transitions
            ],
            "relations": [item.to_dict() for item in self.relations],
            "sequence": [item.to_dict() for item in self.sequence],
            "sequence_complete": self.sequence_complete,
            "sequence_diagnostics": list(self.sequence_diagnostics),
            "branch_induced_state_count": sum(
                item.branch_induced for item in self.state_transitions
            ),
            "conflicts": [item.to_dict() for item in self.conflicts],
            "legacy_facts": list(self.legacy_facts),
            "legacy_hard_constraints": list(self.legacy_hard_constraints),
            "legacy_state_bindings": dict(self.legacy_state_bindings),
            "global_bundle": self.global_bundle,
            "global_solution": self.global_solution,
            "diagnostics": list(self.diagnostics),
        }


def build_constraint_representation(
    trace: TraceExecution,
    *,
    critical_analysis: CriticalBranchAnalysis | None = None,
    sdg: SDG | None = None,
    function_catalog: FunctionCatalog | None = None,
) -> ConstraintRepresentation:
    """Build deterministic path and branch-state constraints from Stage 3."""
    representation = ConstraintRepresentation()
    regions = tuple(
        critical_analysis.execution_regions
        if critical_analysis is not None
        and critical_analysis.execution_regions
        else trace.regions
    )
    constraints: list[PathConstraint] = []
    for anchor in trace.branch_anchors:
        constraints.append(_constraint_from_anchor(
            anchor,
            len(constraints) + 1,
            function_catalog,
            sdg,
            regions,
        ))
    if critical_analysis is not None:
        for branch in critical_analysis.path_branches:
            if _constraint_exists(branch, constraints):
                continue
            constraints.append(_constraint_from_branch(
                branch,
                len(constraints) + 1,
                regions,
                function_catalog,
            ))
    representation.path_constraints = _deduplicate_constraints(constraints)
    representation.conflicts = _find_conflicts(
        representation.path_constraints,
    )
    representation.state_transitions = _extract_state_transitions(
        trace,
        regions,
        representation.path_constraints,
        sdg,
        function_catalog,
    )
    representation.relations = _build_relations(
        representation.path_constraints,
        representation.state_transitions,
        representation.conflicts,
    )
    representation.sequence = _build_sequence(
        representation.path_constraints,
        representation.state_transitions,
        regions,
        trace,
    )
    representation.relations.extend(_sequence_relations(
        representation.sequence,
    ))
    assigned_constraints = {
        item.step_id
        for item in representation.sequence
        if item.kind == "path_constraint"
    }
    assigned_transitions = {
        item.step_id
        for item in representation.sequence
        if item.kind == "state_transition"
    }
    missing_constraints = [
        item.constraint_id for item in representation.path_constraints
        if item.constraint_id not in assigned_constraints
        or item.region_index < 0
    ]
    missing_transitions = [
        item.transition_id for item in representation.state_transitions
        if item.transition_id not in assigned_transitions
        or item.region_index < 0
    ]
    if missing_constraints:
        representation.sequence_diagnostics.append(
            "unplaced path constraints: " + ", ".join(missing_constraints[:20])
        )
    if missing_transitions:
        representation.sequence_diagnostics.append(
            "unplaced state transitions: "
            + ", ".join(missing_transitions[:20])
        )
    if any(
        item.status in {"undirected", "conservative_all_successors"}
        for item in representation.path_constraints
    ):
        representation.sequence_diagnostics.append(
            "sequence contains conservative or undirected branches"
        )
    representation.sequence_complete = not (
        missing_constraints or missing_transitions
    )
    return representation


def _constraint_from_anchor(
    anchor: BranchAnchor,
    index: int,
    function_catalog: FunctionCatalog | None,
    sdg: SDG | None,
    regions: tuple[ExecutedCodeRegion, ...],
) -> PathConstraint:
    node_id = _constraint_node_id(anchor, function_catalog, sdg)
    operator, value = _anchor_operator_value(anchor)
    region_index, region, block_position, node_position = (
        _constraint_region_position(
            anchor.function_name,
            anchor.function_id,
            anchor.file,
            anchor.line,
            anchor.control_block,
            node_id,
            regions,
            function_catalog,
        )
    )
    enforceable = bool(
        anchor.cfg_matched
        and operator != "undirected"
        and value
    )
    return PathConstraint(
        constraint_id=f"P{index}",
        source="report_anchor",
        event_numbers=(anchor.event_number,),
        function_name=anchor.function_name,
        function_id=anchor.function_id,
        file=anchor.file,
        line=anchor.line,
        node_id=node_id,
        control_block=anchor.control_block,
        condition=anchor.condition,
        operator=operator,
        value=value,
        status=(
            "resolved"
            if enforceable else (
                "undirected"
                if operator == "undirected" else f"cfg_{anchor.cfg_status}"
            )
        ),
        selected_blocks=anchor.selected_blocks,
        excluded_blocks=anchor.excluded_blocks,
        enforceable=enforceable,
        region_index=region_index,
        call_depth=region.call_depth if region is not None else 0,
        caller_function=(
            region.caller_function if region is not None else ""
        ),
        call_line=region.call_line if region is not None else 0,
        block_position=block_position,
        node_position=node_position,
        formula=parse_condition_formula(anchor.condition),
        invocation_id=_invocation_id(
            anchor.function_name,
            anchor.function_id,
            region,
        ),
    )


def _constraint_from_branch(
    branch: BranchFact,
    index: int,
    regions: tuple[ExecutedCodeRegion, ...],
    function_catalog: FunctionCatalog | None,
) -> PathConstraint:
    if branch.switch_target:
        operator, value = "switch", branch.switch_target
    elif branch.direction is not None:
        operator, value = "==", (
            "true" if branch.direction else "false"
        )
    else:
        operator, value = "undirected", ""
    region_index, region, block_position, node_position = (
        _constraint_region_position(
            branch.function_name,
            branch.function_id,
            branch.file,
            branch.line,
            branch.block_id,
            branch.node_id,
            regions,
            function_catalog,
        )
    )
    return PathConstraint(
        constraint_id=f"P{index}",
        source="expanded_branch",
        event_numbers=branch.event_numbers,
        function_name=branch.function_name,
        function_id=branch.function_id,
        file=branch.file,
        line=branch.line,
        node_id=branch.node_id,
        control_block=branch.block_id,
        condition=branch.condition,
        operator=operator,
        value=value,
        status=(
            "resolved" if operator != "undirected"
            else "conservative_all_successors"
        ),
        enforceable=operator != "undirected",
        detail=branch.reason,
        region_index=region_index,
        call_depth=region.call_depth if region is not None else 0,
        caller_function=(
            region.caller_function if region is not None else ""
        ),
        call_line=region.call_line if region is not None else 0,
        block_position=block_position,
        node_position=node_position,
        formula=parse_condition_formula(branch.condition),
        invocation_id=_invocation_id(
            branch.function_name,
            branch.function_id,
            region,
        ),
    )


def _invocation_id(
    function_name: str,
    function_id: str,
    region: ExecutedCodeRegion | None,
) -> str:
    if region is None:
        return ""
    return (
        f"{function_id or function_name}@region{region.call_depth}:"
        f"{region.caller_function or '<root>'}@{region.call_line}"
    )


def _anchor_operator_value(anchor: BranchAnchor) -> tuple[str, str]:
    if isinstance(anchor.switch_target, SwitchTarget):
        return "switch", anchor.switch_target.to_dict().get("label", "")
    if anchor.line_jump_target is not None:
        return "jump", str(anchor.line_jump_target.target_line)
    if anchor.direction is not None:
        return "==", "true" if anchor.direction else "false"
    return "undirected", ""


def _constraint_node_id(
    anchor: BranchAnchor,
    function_catalog: FunctionCatalog | None,
    sdg: SDG | None,
) -> str:
    target = (
        function_catalog.target(anchor.function_id)
        if function_catalog is not None and anchor.function_id else None
    )
    if target is not None:
        sites = target.control_sites(anchor.line)
        matching = [
            site for site in sites
            if (
                anchor.control_block is None
                or site.block_id == anchor.control_block
            )
        ]
        if len(matching) == 1:
            return matching[0].node_id
        if len(sites) == 1:
            return sites[0].node_id
    if sdg is None:
        return ""
    pdg = sdg.get_pdg(anchor.function_name)
    if pdg is None:
        return ""
    nodes = [
        node for node in pdg.nodes.values()
        if node.source_line == anchor.line
        and node.kind in {"control", "case"}
        and (
            anchor.control_block is None
            or node.block_id == anchor.control_block
        )
    ]
    return nodes[0].id if len(nodes) == 1 else ""


def _constraint_region_position(
    function_name: str,
    function_id: str,
    file: str,
    line: int,
    block_id: int | None,
    node_id: str,
    regions: tuple[ExecutedCodeRegion, ...],
    function_catalog: FunctionCatalog | None,
) -> tuple[
    int,
    ExecutedCodeRegion | None,
    int,
    int,
]:
    candidates: list[tuple[int, ExecutedCodeRegion]] = []
    for index, region in enumerate(regions):
        if region.function_name != function_name and (
            not function_id or region.function_id != function_id
        ):
            continue
        if region.file != file and Path(region.file).name != Path(file).name:
            continue
        if (
            block_id is not None
            and block_id not in region.reachable_blocks
            and not (region.start_line <= line <= region.end_line)
        ):
            continue
        candidates.append((index, region))
    if not candidates:
        return -1, None, -1, -1
    index, region = candidates[0]
    block_position = (
        region.block_order.index(block_id)
        if block_id is not None and block_id in region.block_order
        else -1
    )
    node_position = -1
    target = (
        function_catalog.target(region.function_id)
        if function_catalog is not None and region.function_id
        else None
    )
    if target is not None and target.graph is not None:
        for position, graph_node in enumerate(target.graph.nodes):
            if graph_node.node_id == node_id:
                node_position = position
                break
    return index, region, block_position, node_position


def _constraint_exists(
    branch: BranchFact,
    constraints: Iterable[PathConstraint],
) -> bool:
    for constraint in constraints:
        if (
            constraint.function_name == branch.function_name
            and constraint.line == branch.line
            and constraint.node_id == branch.node_id
        ):
            return True
        if (
            constraint.function_name == branch.function_name
            and constraint.line == branch.line
            and constraint.condition == branch.condition
        ):
            return True
    return False


def _deduplicate_constraints(
    constraints: Iterable[PathConstraint],
) -> list[PathConstraint]:
    grouped: dict[
        tuple[str, str, int, str, str, str],
        PathConstraint,
    ] = {}
    for item in constraints:
        key = (
            item.function_name,
            item.file,
            item.line,
            item.node_id,
            item.operator,
            item.value,
        )
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = item
            continue
        grouped[key] = PathConstraint(
            **{
                **existing.__dict__,
                "event_numbers": tuple(sorted(set(
                    (*existing.event_numbers, *item.event_numbers)
                ))),
                "selected_blocks": tuple(sorted(set(
                    (*existing.selected_blocks, *item.selected_blocks)
                ))),
                "excluded_blocks": tuple(sorted(set(
                    (*existing.excluded_blocks, *item.excluded_blocks)
                ))),
                "enforceable": existing.enforceable or item.enforceable,
            }
        )
    return list(grouped.values())


def _find_conflicts(
    constraints: Iterable[PathConstraint],
) -> list[ConstraintConflict]:
    grouped: dict[
        tuple[str, str, int, str, str], list[PathConstraint],
    ] = {}
    for item in constraints:
        if not item.enforceable:
            continue
        key = (
            item.function_name,
            item.file,
            item.line,
            item.node_id,
            item.condition,
        )
        grouped.setdefault(key, []).append(item)
    conflicts: list[ConstraintConflict] = []
    for items in grouped.values():
        values = sorted({item.value for item in items})
        if len(values) <= 1:
            continue
        subject = items[0].subject
        conflicts.append(ConstraintConflict(
            subject=subject,
            constraint_ids=tuple(
                item.constraint_id for item in items
            ),
            values=tuple(values),
            reason=(
                f"Report anchors require incompatible directions for {subject}: "
                + ", ".join(values)
            ),
        ))
    return conflicts


def _extract_state_transitions(
    trace: TraceExecution,
    regions: Iterable[ExecutedCodeRegion],
    constraints: Iterable[PathConstraint],
    sdg: SDG | None,
    function_catalog: FunctionCatalog | None,
) -> list[StateTransition]:
    if sdg is None:
        return []
    by_node = {
        (item.function_name, item.node_id, item.region_index): item
        for item in constraints
        if item.node_id
    }
    by_line: dict[
        tuple[str, int, int], list[PathConstraint],
    ] = {}
    for item in constraints:
        by_line.setdefault(
            (item.function_name, item.line, item.region_index), [],
        ).append(item)
    event_by_region: dict[int, int] = {}
    for item in constraints:
        if item.region_index < 0 or not item.event_numbers:
            continue
        event_by_region[item.region_index] = min(
            event_by_region.get(item.region_index, 10**9),
            min(item.event_numbers),
        )
    transitions: dict[tuple[int, str], StateTransition] = {}
    for region_index, region in enumerate(regions):
        pdg = sdg.get_pdg(region.function_name)
        if pdg is None:
            continue
        reachable = set(region.reachable_blocks)
        block_positions = {
            block_id: position
            for position, block_id in enumerate(region.block_order)
        }
        target = (
            function_catalog.target(region.function_id)
            if function_catalog is not None and region.function_id
            else None
        )
        node_positions = {
            node_id: position
            for position, node_id in enumerate(
                (
                    graph_node.node_id
                    for graph_node in target.graph.nodes
                )
                if target is not None and target.graph is not None
                else ()
            )
        }
        for node in pdg.nodes.values():
            if node.block_id not in reachable or not _is_state_writer(node):
                continue
            guards = _guard_constraints(
                pdg,
                node,
                by_node,
                by_line,
                region_index,
            )
            subject, value, kind = _state_payload(node)
            transition = StateTransition(
                transition_id=_transition_id(
                    region.function_name, node, region_index,
                ),
                function_name=region.function_name,
                file=region.file,
                line=node.source_line,
                node_id=node.id,
                block_id=node.block_id,
                kind=kind,
                subject=subject,
                value=value,
                expression=node.expression,
                guard_constraint_ids=tuple(
                    item.constraint_id for item in guards
                ),
                branch_induced=bool(guards),
                confidence=(
                    "reported_path"
                    if region.branch_interpretation == "reported"
                    else "conservative"
                ),
                region_index=region_index,
                call_depth=region.call_depth,
                caller_function=region.caller_function,
                call_line=region.call_line,
                block_position=block_positions.get(node.block_id, -1),
                node_position=node_positions.get(node.id, -1),
                report_event_number=(
                    event_by_region.get(region_index)
                    or _nearest_report_event(
                        trace, region, node.source_line,
                    )
                ),
            )
            transitions[(region_index, transition.node_id)] = transition
    return list(transitions.values())


def _is_state_writer(node: PDGNode) -> bool:
    if node.kind in {"control", "case", "entry", "exit"}:
        return False
    if node.expression.strip().lower() == "function entry":
        return False
    return bool(node.is_call) or node.kind in {
        "assign", "decl", "initializer", "return", "call_expr",
    }


def _nearest_report_event(
    trace: TraceExecution,
    region: ExecutedCodeRegion,
    line: int,
) -> int:
    candidates = [
        anchor for anchor in trace.anchors
        if (
            anchor.local_file == region.file
            or anchor.function_name == region.function_name
            or (
                region.function_id
                and anchor.function_id == region.function_id
            )
        )
    ]
    if not candidates:
        return 0
    nearest = min(
        candidates,
        key=lambda anchor: (
            abs(anchor.line - line),
            anchor.event_number,
        ),
    )
    return nearest.event_number


def _state_payload(node: PDGNode) -> tuple[str, str, str]:
    if node.is_call:
        subject = node.variable or f"call:{node.callee or '<unknown>'}"
        return subject, node.expression, "call"
    if node.kind == "return":
        value = re.sub(r"^\s*return\s*", "", node.expression)
        return "return", value.rstrip(";\n "), "return"
    value = _assignment_rhs(node.expression) or node.expression
    return node.variable or node.expression, value.rstrip(";\n "), "write"


def _assignment_rhs(expression: str) -> str:
    match = _ASSIGNMENT_RE.search(expression)
    if match is None:
        return ""
    return expression[match.end():].strip()


def _guard_constraints(
    pdg,
    node: PDGNode,
    by_node: dict[tuple[str, str, int], PathConstraint],
    by_line: dict[tuple[str, int, int], list[PathConstraint]],
    region_index: int,
) -> list[PathConstraint]:
    guards: dict[str, PathConstraint] = {}
    queue = deque(pdg.ctrl_preds_by_node.get(node.id, ()))
    seen: set[str] = set()
    while queue:
        node_id = queue.popleft()
        if node_id in seen:
            continue
        seen.add(node_id)
        predicate = pdg.nodes.get(node_id)
        if predicate is None:
            continue
        constraint = by_node.get((
            pdg.function_name, node_id, region_index,
        ))
        if constraint is None:
            candidates = by_line.get(
                (
                    pdg.function_name,
                    predicate.source_line,
                    region_index,
                ),
                (),
            )
            if len(candidates) == 1:
                constraint = candidates[0]
        if constraint is not None:
            guards[constraint.constraint_id] = constraint
        queue.extend(pdg.ctrl_preds_by_node.get(node_id, ()))
    return list(guards.values())


def _transition_id(
    function_name: str,
    node: PDGNode,
    region_index: int,
) -> str:
    digest = hashlib.sha256(
        (
            f"{region_index}:{function_name}:{node.id}:{node.source_line}:"
            f"{node.expression}:{node.variable}"
        ).encode("utf-8")
    ).hexdigest()[:12]
    return f"S{digest}"


def _build_sequence(
    constraints: Iterable[PathConstraint],
    transitions: Iterable[StateTransition],
    regions: tuple[ExecutedCodeRegion, ...],
    trace: TraceExecution,
) -> list[ConstraintSequenceStep]:
    items_by_region: dict[int, list[tuple[Any, str]]] = {}
    for item in constraints:
        items_by_region.setdefault(item.region_index, []).append(
            (item, "path_constraint")
        )
    for item in transitions:
        items_by_region.setdefault(item.region_index, []).append(
            (item, "state_transition")
        )

    parent_by_region: dict[int, int] = {}
    children: dict[int, list[int]] = {}
    for index, region in enumerate(regions):
        if not region.discovered_by_call:
            continue
        candidates = [
            parent_index
            for parent_index, parent in enumerate(regions[:index])
            if (
                parent.function_name == region.caller_function
                and parent.start_line
                <= region.call_line
                <= parent.end_line
            )
        ]
        if not candidates:
            continue
        parent_index = candidates[-1]
        parent_by_region[index] = parent_index
        children.setdefault(parent_index, []).append(index)

    roots = [
        index for index in range(len(regions))
        if index not in parent_by_region
    ]
    region_event = {
        index: min(
            (
                min(item.event_numbers)
                for item, kind in items_by_region.get(index, ())
                if kind == "path_constraint" and item.event_numbers
            ),
            default=10**9,
        )
        for index in range(len(regions))
    }
    roots.sort(key=lambda index: (
        region_event[index],
        index,
    ))
    for child_indexes in children.values():
        child_indexes.sort(key=lambda index: (
            regions[index].call_line,
            index,
        ))

    ordered: list[ConstraintSequenceStep] = []

    def emit_region(index: int) -> None:
        region = regions[index]
        items = sorted(
            items_by_region.get(index, ()),
            key=lambda pair: _sequence_item_key(pair[0], pair[1]),
        )
        child_indexes = list(children.get(index, ()))
        child_cursor = 0
        for item, kind in items:
            while (
                child_cursor < len(child_indexes)
                and regions[child_indexes[child_cursor]].call_line
                < item.line
            ):
                emit_region(child_indexes[child_cursor])
                child_cursor += 1
            ordered.append(_sequence_step(
                len(ordered) + 1,
                item,
                kind,
                region,
            ))
        while child_cursor < len(child_indexes):
            emit_region(child_indexes[child_cursor])
            child_cursor += 1

    for root in roots:
        emit_region(root)

    unplaced = sorted(
        items_by_region.get(-1, ()),
        key=lambda pair: _sequence_item_key(pair[0], pair[1]),
    )
    for item, kind in unplaced:
        ordered.append(_sequence_step(
            len(ordered) + 1,
            item,
            kind,
            None,
        ))
    return ordered


def _sequence_item_key(item: Any, kind: str) -> tuple[int, int, int, int, str]:
    block_position = getattr(item, "block_position", -1)
    node_position = getattr(item, "node_position", -1)
    event_number = (
        min(item.event_numbers)
        if isinstance(item, PathConstraint) and item.event_numbers
        else getattr(item, "report_event_number", 0)
    )
    kind_order = 0 if kind == "path_constraint" else 1
    return (
        block_position if block_position >= 0 else 10**6,
        node_position if node_position >= 0 else 10**6,
        kind_order,
        event_number,
        getattr(item, "constraint_id", "") or getattr(
            item, "transition_id", "",
        ),
    )


def _sequence_step(
    index: int,
    item: Any,
    kind: str,
    region: ExecutedCodeRegion | None,
) -> ConstraintSequenceStep:
    if isinstance(item, PathConstraint):
        step_id = item.constraint_id
        description = item.render()
        event_number = min(item.event_numbers) if item.event_numbers else 0
    else:
        step_id = item.transition_id
        description = item.render()
        event_number = item.report_event_number
    return ConstraintSequenceStep(
        sequence_index=index,
        step_id=step_id,
        kind=kind,
        function_name=item.function_name,
        file=item.file,
        line=item.line,
        description=description,
        region_index=item.region_index,
        call_depth=item.call_depth,
        report_event_number=event_number,
    )


def _sequence_relations(
    sequence: Iterable[ConstraintSequenceStep],
) -> list[ConstraintRelation]:
    steps = list(sequence)
    relations: dict[tuple[str, str, str], ConstraintRelation] = {}
    for left, right in zip(steps, steps[1:]):
        kinds = ["precedes"]
        if right.call_depth > left.call_depth:
            kinds.append("calls")
        if left.call_depth > right.call_depth:
            kinds.append("returns_to")
        for kind in kinds:
            relation = ConstraintRelation(
                source_id=left.step_id,
                target_id=right.step_id,
                kind=kind,
            )
            relations[(
                relation.source_id,
                relation.target_id,
                relation.kind,
            )] = relation
    return list(relations.values())


def _build_relations(
    constraints: Iterable[PathConstraint],
    transitions: Iterable[StateTransition],
    conflicts: Iterable[ConstraintConflict],
) -> list[ConstraintRelation]:
    transition_rows = list(transitions)
    relations: dict[tuple[str, str, str], ConstraintRelation] = {}
    for transition in transition_rows:
        for guard_id in transition.guard_constraint_ids:
            relation = ConstraintRelation(
                source_id=transition.transition_id,
                target_id=guard_id,
                kind="guarded_by",
            )
            relations[(
                relation.source_id,
                relation.target_id,
                relation.kind,
            )] = relation
    for constraint in constraints:
        if not constraint.enforceable:
            continue
        variables = _condition_variables(constraint.condition)
        for variable in variables:
            prior = [
                item for item in transition_rows
                if (
                    item.subject == variable
                    and item.line <= constraint.line
                    and item.file == constraint.file
                )
            ]
            if not prior:
                continue
            definition = max(prior, key=lambda item: item.line)
            relation = ConstraintRelation(
                source_id=constraint.constraint_id,
                target_id=definition.transition_id,
                kind="depends_on_state",
            )
            relations[(
                relation.source_id,
                relation.target_id,
                relation.kind,
            )] = relation
    for conflict in conflicts:
        for constraint_id in conflict.constraint_ids:
            relation = ConstraintRelation(
                source_id=constraint_id,
                target_id=conflict.subject,
                kind="contradicts",
            )
            relations[(
                relation.source_id,
                relation.target_id,
                relation.kind,
            )] = relation
    return list(relations.values())


def _condition_variables(condition: str) -> set[str]:
    return {
        match.group(1).replace(" ", "")
        for match in _IDENTIFIER_RE.finditer(condition or "")
        if match.group(1).split("::")[-1].lower() not in _CONDITION_KEYWORDS
    }


def _legacy_expression(constraint: PathConstraint) -> str:
    condition = constraint.condition.strip()
    if re.fullmatch(
        r"[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*",
        condition,
    ):
        if constraint.operator != "==":
            return ""
        return f"{condition} == {constraint.value}"
    match = _SIMPLE_CONDITION_RE.match(condition)
    if match is None or constraint.operator != "==":
        return ""
    variable = match.group("variable").strip()
    operator = match.group("operator")
    value = match.group("value").strip()
    if constraint.value == "false":
        operator = _OPPOSITE_OPERATOR.get(operator, "")
    return f"{variable} {operator} {value}" if operator else ""


__all__ = [
    "ConstraintConflict",
    "ConstraintRelation",
    "ConstraintRepresentation",
    "PathConstraint",
    "StateTransition",
    "build_constraint_representation",
]
