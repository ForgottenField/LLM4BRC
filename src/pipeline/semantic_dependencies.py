"""Fine-grained bug-relevant semantic dependency recovery.

The set starts from report anchors, critical branches, and fault variables, then
walks data and call dependencies to collect the definitions, uses, calls,
lifecycle operations, and temporal relations that can establish or change the
bug-relevant state.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable

from graph.pdg.models import PDGNode, SDG
from pipeline.critical_branches import CriticalBranchAnalysis
from pipeline.execution_constraints import ConstraintRepresentation
from pipeline.function_catalog import FunctionCatalog
from pipeline.trace_path import TraceExecution

_IDENT_RE = re.compile(r"\b[A-Za-z_]\w*\b")
_REPORT_VARIABLE_RE = re.compile(
    r"(?:variable|field|memory)\s+['\"]([A-Za-z_]\w*)['\"]",
    re.IGNORECASE,
)
_LIFECYCLE_RE = re.compile(
    r"\b(?P<action>new|delete|malloc|calloc|realloc|free|reset|release)\b"
)
_NULL_ASSIGN_RE = re.compile(
    r"(?P<target>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*=\s*(?:nullptr|NULL|null)\b"
)
_ALIAS_ASSIGN_RE = re.compile(
    r"(?P<left>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*=\s*&?\s*"
    r"(?P<right>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)\s*;?\s*$"
)
_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "case", "return", "break",
    "continue", "true", "false", "null", "nullptr", "NULL", "new", "delete",
    "sizeof", "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast",
    "this", "const", "void", "int", "long", "short", "char", "float",
    "double", "bool", "auto", "unsigned", "signed",
})


def _normalise_variable(value: str) -> str:
    text = (value or "").strip().strip(" ;,(){}[]")
    while text.startswith(("*", "&")):
        text = text[1:].lstrip()
    text = re.sub(r"\s+", "", text)
    if not re.fullmatch(
        r"[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*",
        text,
    ):
        return ""
    return text


def _variables_in_expression(value: str) -> tuple[str, ...]:
    result: list[str] = []
    for match in _IDENT_RE.finditer(value or ""):
        name = match.group(0)
        if name in _KEYWORDS or name in result:
            continue
        remainder = (value or "")[match.end():].lstrip()
        if remainder.startswith("("):
            continue
        result.append(name)
    return tuple(result)


def _matches_any(value: str, candidates: Iterable[str]) -> bool:
    target = _normalise_variable(value)
    if not target:
        return False
    tail = target.rsplit(".", 1)[-1].rsplit("->", 1)[-1]
    for candidate in candidates:
        other = _normalise_variable(candidate)
        if target == other or tail == other.rsplit(".", 1)[-1]:
            return True
    return False


def _lifecycle_action(node: PDGNode) -> str:
    if not node.is_call and node.kind not in {"assign", "decl"}:
        return ""
    match = _LIFECYCLE_RE.search(node.expression or "")
    if match:
        return match.group("action")
    if _NULL_ASSIGN_RE.search(node.expression or ""):
        return "nullify"
    if re.search(r"\breturn\s+nullptr\b", node.expression or ""):
        return "return_null"
    return ""


@dataclass(frozen=True)
class SemanticDependencyVariable:
    """One variable/value that can influence the reported failure."""

    variable: str
    functions: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "functions": list(self.functions),
            "categories": list(self.categories),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class SemanticDependencyNode:
    """One fine-grained dependency node."""

    node_id: str
    kind: str
    function_name: str = ""
    file: str = ""
    line: int = 0
    pdg_node_id: str = ""
    variables: tuple[str, ...] = ()
    expression: str = ""
    reason: str = ""
    lifecycle_action: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "function_name": self.function_name or None,
            "file": self.file,
            "line": self.line,
            "pdg_node_id": self.pdg_node_id or None,
            "variables": list(self.variables),
            "expression": self.expression,
            "reason": self.reason,
            "lifecycle_action": self.lifecycle_action or None,
        }


@dataclass(frozen=True)
class SemanticDependencyEdge:
    """One edge in the bug-relevant semantic dependency graph."""

    source_id: str
    target_id: str
    kind: str
    variable: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "kind": self.kind,
            "variable": self.variable or None,
        }


@dataclass(frozen=True)
class BugRelevantSemanticDependencySet:
    """Compact semantic graph rooted at the report's bug evidence."""

    variables: tuple[SemanticDependencyVariable, ...] = ()
    nodes: tuple[SemanticDependencyNode, ...] = ()
    edges: tuple[SemanticDependencyEdge, ...] = ()
    functions: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    unresolved_calls: tuple[dict[str, Any], ...] = ()

    def nodes_for_function(
        self,
        function_name: str,
    ) -> tuple[SemanticDependencyNode, ...]:
        return tuple(
            node for node in self.nodes
            if node.function_name == function_name
        )

    def variables_for_function(
        self,
        function_name: str,
    ) -> tuple[str, ...]:
        return tuple(sorted({
            variable.variable
            for variable in self.variables
            if not variable.functions or function_name in variable.functions
        }))

    def node_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for node in self.nodes:
            counts[node.kind] = counts.get(node.kind, 0) + 1
        return dict(sorted(counts.items()))

    def edge_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for edge in self.edges:
            counts[edge.kind] = counts.get(edge.kind, 0) + 1
        return dict(sorted(counts.items()))

    def to_dict(self) -> dict[str, Any]:
        definitions = [
            node for node in self.nodes
            if node.kind in {"definition", "lifecycle"}
        ]
        calls = [node for node in self.nodes if node.kind == "call"]
        return {
            "variable_count": len(self.variables),
            "variables": [item.to_dict() for item in self.variables],
            "node_count": len(self.nodes),
            "node_counts": self.node_counts(),
            "nodes": [item.to_dict() for item in self.nodes],
            "edge_count": len(self.edges),
            "edge_counts": self.edge_counts(),
            "edges": [item.to_dict() for item in self.edges],
            "function_count": len(self.functions),
            "functions": list(self.functions),
            "definition_count": len(definitions),
            "call_count": len(calls),
            "lifecycle_count": sum(
                bool(node.lifecycle_action) for node in self.nodes
            ),
            "unresolved_calls": list(self.unresolved_calls),
            "diagnostics": list(self.diagnostics),
        }


class _MutableDependencySet:
    def __init__(self) -> None:
        self.variables: dict[str, dict[str, set[str]]] = {}
        self.nodes: dict[str, SemanticDependencyNode] = {}
        self.edges: dict[tuple[str, str, str, str], SemanticDependencyEdge] = {}
        self.diagnostics: list[str] = []
        self.unresolved_calls: list[dict[str, Any]] = []

    def add_variable(
        self,
        variable: str,
        *,
        function_name: str = "",
        category: str = "root",
        reason: str = "",
    ) -> bool:
        name = _normalise_variable(variable)
        if not name or name in _KEYWORDS:
            return False
        slot = self.variables.setdefault(
            name,
            {"functions": set(), "categories": set(), "reasons": set()},
        )
        if function_name:
            slot["functions"].add(function_name)
        slot["categories"].add(category)
        if reason:
            slot["reasons"].add(reason)
        return True

    def is_relevant(self, function_name: str, variable: str) -> bool:
        name = _normalise_variable(variable)
        slot = self.variables.get(name)
        if slot is None:
            return False
        functions = slot["functions"]
        return not functions or function_name in functions

    def relevant_variables_for(self, function_name: str) -> set[str]:
        return {
            name
            for name, slot in self.variables.items()
            if not slot["functions"] or function_name in slot["functions"]
        }

    def add_node(self, node: SemanticDependencyNode) -> None:
        self.nodes.setdefault(node.node_id, node)

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        kind: str,
        variable: str = "",
    ) -> None:
        if not source_id or not target_id or source_id == target_id:
            return
        key = (source_id, target_id, kind, variable)
        self.edges.setdefault(
            key,
            SemanticDependencyEdge(source_id, target_id, kind, variable),
        )

    def finish(self) -> BugRelevantSemanticDependencySet:
        variables = tuple(
            SemanticDependencyVariable(
                variable=name,
                functions=tuple(sorted(slot["functions"])),
                categories=tuple(sorted(slot["categories"])),
                reasons=tuple(sorted(slot["reasons"])),
            )
            for name, slot in sorted(self.variables.items())
        )
        nodes = tuple(sorted(
            self.nodes.values(),
            key=lambda node: (
                node.file,
                node.function_name,
                node.line,
                node.node_id,
            ),
        ))
        functions = tuple(sorted({
            node.function_name for node in nodes if node.function_name
        }))
        return BugRelevantSemanticDependencySet(
            variables=variables,
            nodes=nodes,
            edges=tuple(sorted(
                self.edges.values(),
                key=lambda edge: (
                    edge.source_id,
                    edge.kind,
                    edge.target_id,
                    edge.variable,
                ),
            )),
            functions=functions,
            diagnostics=tuple(dict.fromkeys(self.diagnostics)),
            unresolved_calls=tuple(self.unresolved_calls),
        )


def build_bug_relevant_semantic_dependency_set(
    parsed_report,
    trace_execution: TraceExecution | None,
    critical_analysis: CriticalBranchAnalysis | None,
    constraint_representation: ConstraintRepresentation | None,
    function_catalog: FunctionCatalog | None,
    sdg: SDG | None,
) -> BugRelevantSemanticDependencySet:
    """Build the fine-grained semantic dependency closure without size caps."""
    if sdg is None:
        return _fallback_dependency_set(
            parsed_report,
            trace_execution,
            critical_analysis,
            constraint_representation,
        )
    state = _MutableDependencySet()
    node_queue: deque[tuple[str, str, str]] = deque()
    variable_queue: deque[tuple[str, str, str]] = deque()
    expanded_variables: set[tuple[str, str]] = set()

    _add_report_anchors(
        state,
        trace_execution,
        node_queue,
        variable_queue,
    )
    _add_critical_branches(
        state,
        critical_analysis,
        node_queue,
        variable_queue,
    )
    _add_stage4_constraints(
        state,
        constraint_representation,
        node_queue,
        variable_queue,
    )
    _add_fault_variables(
        state,
        trace_execution,
        critical_analysis,
        variable_queue,
    )
    _seed_dependency_nodes(state, critical_analysis, node_queue)

    while node_queue or variable_queue:
        while node_queue:
            function_name, node_id, reason = node_queue.popleft()
            pdg = sdg.get_pdg(function_name)
            node = pdg.nodes.get(node_id) if pdg is not None else None
            if node is None:
                continue
            dep_node = _dependency_node(pdg.function_name, pdg.source_file, node, reason)
            if dep_node.node_id in state.nodes:
                continue
            state.add_node(dep_node)
            for predecessor in pdg.data_preds_by_node.get(node_id, []):
                state.add_edge(
                    _pdg_key(pdg.function_name, predecessor),
                    dep_node.node_id,
                    "data_dep",
                )
                node_queue.append((
                    pdg.function_name,
                    predecessor,
                    f"data_dep:{node_id}",
                ))
            for predecessor in pdg.ctrl_preds_by_node.get(node_id, []):
                state.add_edge(
                    _pdg_key(pdg.function_name, predecessor),
                    dep_node.node_id,
                    "control_dep",
                )
                node_queue.append((
                    pdg.function_name,
                    predecessor,
                    f"control_dep:{node_id}",
                ))
            defines_relevant = bool(
                node.variable
                and state.is_relevant(pdg.function_name, node.variable)
            )
            if defines_relevant:
                for variable in node.uses:
                    variable_queue.append((
                        pdg.function_name,
                        _normalise_variable(variable),
                        f"value_input:{node.id}",
                    ))
            for successor in pdg.data_succs_by_node.get(node_id, []):
                if defines_relevant or node.is_call:
                    node_queue.append((
                        pdg.function_name,
                        successor,
                        f"data_flow:{node_id}",
                    ))
            if node.is_call:
                _process_call(
                    state,
                    sdg,
                    pdg.function_name,
                    node,
                    dep_node.node_id,
                    node_queue,
                    variable_queue,
                    state.relevant_variables_for(pdg.function_name),
                )

        while variable_queue:
            function_name, variable, reason = variable_queue.popleft()
            variable = _normalise_variable(variable)
            if not variable:
                continue
            key = (function_name, variable)
            if key in expanded_variables:
                continue
            expanded_variables.add(key)
            state.add_variable(
                variable,
                function_name=function_name,
                category="dependency",
                reason=reason,
            )
            pdg = sdg.get_pdg(function_name)
            if pdg is None:
                continue
            definitions = list(pdg.defs_by_variable.get(variable, ()))
            if not definitions:
                definitions = [
                    node_id for node_id, node in pdg.nodes.items()
                    if node.variable and (
                        node.variable == variable
                        or node.variable.endswith(
                            ("." + variable, "->" + variable)
                        )
                    )
                ]
            for definition in definitions:
                node_queue.append((
                    pdg.function_name,
                    definition,
                    f"definition:{variable}",
                ))
            use_nodes = set(pdg.uses_by_variable.get(variable, ()))
            use_nodes.update(
                node_id for node_id, node in pdg.nodes.items()
                if any(
                    _matches_any(use, [variable])
                    for use in node.uses
                )
            )
            for use_node_id in sorted(use_nodes):
                node_queue.append((
                    pdg.function_name,
                    use_node_id,
                    f"use:{variable}",
                ))
            _propagate_variable_to_callers(
                state,
                sdg,
                pdg.function_name,
                variable,
                node_queue,
                variable_queue,
            )

    result = state.finish()
    return _add_temporal_edges(result)


def _fallback_dependency_set(
    parsed_report,
    trace: TraceExecution | None,
    critical: CriticalBranchAnalysis | None,
    constraints: ConstraintRepresentation | None,
) -> BugRelevantSemanticDependencySet:
    """Build a function-level fallback when no PDG/SDG is available."""
    state = _MutableDependencySet()
    state.diagnostics.append(
        "SDG is unavailable; semantic dependencies are function-level only"
    )
    node_queue: deque = deque()
    variable_queue: deque = deque()
    _add_report_anchors(state, trace, node_queue, variable_queue)
    _add_critical_branches(
        state,
        critical,
        node_queue,
        variable_queue,
    )
    _add_stage4_constraints(
        state,
        constraints,
        node_queue,
        variable_queue,
    )
    _add_fault_variables(
        state,
        trace,
        critical,
        variable_queue,
    )
    if trace is not None:
        for region in trace.regions:
            state.add_node(SemanticDependencyNode(
                node_id=f"function:{region.function_name}",
                kind="function_scope",
                function_name=region.function_name,
                file=region.file,
                line=region.start_line,
                reason="trace_region",
            ))
    if critical is not None:
        for function_name in getattr(
            critical, "dependency_functions", (),
        ):
            state.add_node(SemanticDependencyNode(
                node_id=f"function:{function_name}",
                kind="function_scope",
                function_name=function_name,
                reason="critical_dependency_function",
            ))
    entry_fn = str(
        getattr(getattr(parsed_report, "metadata", None), "function_name", "")
        or ""
    )
    if entry_fn:
        state.add_node(SemanticDependencyNode(
            node_id=f"function:{entry_fn}",
            kind="function_scope",
            function_name=entry_fn,
            reason="report_entry",
        ))
    while variable_queue:
        function_name, variable, reason = variable_queue.popleft()
        state.add_variable(
            variable,
            function_name=function_name,
            category="dependency",
            reason=reason,
        )
    return _add_temporal_edges(state.finish())


def _add_report_anchors(
    state: _MutableDependencySet,
    trace: TraceExecution | None,
    node_queue: deque,
    variable_queue: deque,
) -> None:
    if trace is None:
        return
    for anchor in trace.anchors:
        node_id = f"anchor:{anchor.event_number}"
        variables = list(_variables_in_expression(anchor.condition))
        variables.extend(_REPORT_VARIABLE_RE.findall(anchor.description))
        variables = tuple(dict.fromkeys(variables))
        state.add_node(SemanticDependencyNode(
            node_id=node_id,
            kind="anchor",
            function_name=anchor.function_name,
            file=anchor.local_file or anchor.file,
            line=anchor.matched_line or anchor.line,
            variables=variables,
            expression=anchor.condition or anchor.description,
            reason=f"report_anchor:{anchor.event_number}",
        ))
        for variable in variables:
            state.add_variable(
                variable,
                function_name=anchor.function_name,
                category="bug_anchor",
                reason=f"anchor:{anchor.event_number}",
            )
            variable_queue.append((
                anchor.function_name,
                variable,
                f"anchor:{anchor.event_number}",
            ))
        for pdg_node_id in anchor.pdg_node_ids:
            node_queue.append((
                anchor.function_name,
                pdg_node_id,
                f"anchor:{anchor.event_number}",
            ))


def _add_critical_branches(
    state: _MutableDependencySet,
    critical: CriticalBranchAnalysis | None,
    node_queue: deque,
    variable_queue: deque,
) -> None:
    if critical is None:
        return
    for role, branches in (
        ("path_branch", getattr(critical, "path_branches", ())),
        ("critical_branch", getattr(critical, "critical_branches", ())),
        (
            "dependency_branch",
            getattr(critical, "dependency_only_branches", ()),
        ),
    ):
        for branch in branches:
            node_id = f"branch:{role}:{branch.function_name}:{branch.node_id}"
            variables = _variables_in_expression(branch.condition)
            state.add_node(SemanticDependencyNode(
                node_id=node_id,
                kind=role,
                function_name=branch.function_name,
                file=branch.file,
                line=branch.line,
                pdg_node_id=branch.node_id,
                variables=variables,
                expression=branch.condition,
                reason=branch.reason or role,
            ))
            for variable in variables:
                state.add_variable(
                    variable,
                    function_name=branch.function_name,
                    category=role,
                    reason=branch.reason or role,
                )
                variable_queue.append((
                    branch.function_name,
                    variable,
                    role,
                ))
            if branch.node_id:
                node_queue.append((
                    branch.function_name,
                    branch.node_id,
                    role,
                ))


def _add_stage4_constraints(
    state: _MutableDependencySet,
    constraints: ConstraintRepresentation | None,
    node_queue: deque,
    variable_queue: deque,
) -> None:
    if constraints is None:
        return
    for item in constraints.path_constraints:
        variables = _variables_in_expression(item.condition)
        for variable in variables:
            state.add_variable(
                variable,
                function_name=item.function_name,
                category="path_constraint",
                reason=item.constraint_id,
            )
            variable_queue.append((
                item.function_name,
                variable,
                f"path_constraint:{item.constraint_id}",
            ))
        if item.node_id:
            node_queue.append((
                item.function_name,
                item.node_id,
                f"stage4:{item.constraint_id}",
            ))
    for item in constraints.state_transitions:
        variable_queue.append((
            item.function_name,
            _normalise_variable(item.subject),
            f"stage4_state:{item.transition_id}",
        ))


def _add_fault_variables(
    state: _MutableDependencySet,
    trace: TraceExecution | None,
    critical: CriticalBranchAnalysis | None,
    variable_queue: deque,
) -> None:
    if trace is not None:
        for anchor in trace.anchors:
            for variable in _REPORT_VARIABLE_RE.findall(anchor.description):
                state.add_variable(
                    variable,
                    function_name=anchor.function_name,
                    category="report_variable",
                    reason=f"anchor:{anchor.event_number}",
                )
                variable_queue.append((
                    anchor.function_name,
                    variable,
                    f"report_variable:{anchor.event_number}",
                ))
    if critical is None:
        return
    for fault in getattr(critical, "fault_variables", ()):
        state.add_variable(
            fault.name,
            function_name=fault.function_name,
            category=fault.category,
            reason=fault.evidence,
        )
        variable_queue.append((
            fault.function_name,
            fault.name,
            f"fault_variable:{fault.category}",
        ))


def _seed_dependency_nodes(
    state: _MutableDependencySet,
    critical: CriticalBranchAnalysis | None,
    node_queue: deque,
) -> None:
    if critical is None:
        return
    for dependency in critical.dependency_nodes:
        state.add_node(SemanticDependencyNode(
            node_id=dependency.function_name + "::" + dependency.node_id,
            kind="dependency",
            function_name=dependency.function_name,
            file=dependency.source_file,
            line=dependency.line,
            pdg_node_id=dependency.node_id,
            variables=(dependency.variable,) if dependency.variable else (),
            reason=dependency.reason,
        ))
        node_queue.append((
            dependency.function_name,
            dependency.node_id,
            dependency.reason,
        ))


def _dependency_node(
    function_name: str,
    source_file: str,
    node: PDGNode,
    reason: str,
) -> SemanticDependencyNode:
    lifecycle = _lifecycle_action(node)
    variables = tuple(dict.fromkeys((
        *([_normalise_variable(node.variable)] if node.variable else []),
        *(
            _normalise_variable(variable)
            for variable in node.uses
            if _normalise_variable(variable)
        ),
    )))
    kind = (
        "call" if node.is_call
        else "lifecycle" if lifecycle
        else "definition" if node.variable
        else "statement"
    )
    return SemanticDependencyNode(
        node_id=_pdg_key(function_name, node.id),
        kind=kind,
        function_name=function_name,
        file=source_file,
        line=node.source_line,
        pdg_node_id=node.id,
        variables=variables,
        expression=node.expression,
        reason=reason,
        lifecycle_action=lifecycle,
    )


def _pdg_key(function_name: str, node_id: str) -> str:
    return f"{function_name}::{node_id}"


def _process_call(
    state: _MutableDependencySet,
    sdg: SDG,
    caller_name: str,
    node: PDGNode,
    dep_node_id: str,
    node_queue: deque,
    variable_queue: deque,
    relevant_variables: set[str],
) -> None:
    call_pairs = list(zip(node.callees, node.call_actual_params))
    if not call_pairs:
        call_pairs = [(node.callee, node.actual_params)] if node.callee else []
    for callee, actual_params in call_pairs:
        if not callee:
            continue
        callee_pdg = sdg.get_pdg(callee)
        if callee_pdg is None:
            state.unresolved_calls.append({
                "caller": caller_name,
                "callee": callee,
                "file": node.expression,
                "line": node.source_line,
                "reason": "callee is not in the SDG",
            })
            state.add_edge(
                dep_node_id,
                f"external:{callee}:{node.source_line}",
                "unresolved_call",
                node.variable,
            )
            continue
        formal_names = callee_pdg.summary.input_variables
        call_is_relevant = bool(
            node.variable
            and _matches_any(node.variable, relevant_variables)
        )
        for index, actual in enumerate(actual_params):
            actual_variables = _variables_in_expression(actual)
            if not actual_variables:
                continue
            formal = formal_names[index] if index < len(formal_names) else ""
            for actual_variable in actual_variables:
                if (
                    not call_is_relevant
                    and not _matches_any(
                        actual_variable,
                        relevant_variables,
                    )
                ):
                    continue
                call_is_relevant = True
                formal_node_id = (
                    f"formal:{callee_pdg.function_name}:"
                    f"{formal or index}"
                )
                state.add_node(SemanticDependencyNode(
                    node_id=formal_node_id,
                    kind="parameter",
                    function_name=callee_pdg.function_name,
                    file=callee_pdg.source_file,
                    variables=(formal,) if formal else (),
                    reason=f"call_parameter:{actual_variable}",
                ))
                state.add_edge(
                    dep_node_id,
                    formal_node_id,
                    "call_parameter",
                    actual_variable,
                )
                if formal:
                    variable_queue.append((
                        callee_pdg.function_name,
                        formal,
                        f"call_parameter:{actual_variable}",
                    ))
        if call_is_relevant and node.variable:
            for return_node in callee_pdg.nodes.values():
                if return_node.kind == "return":
                    node_queue.append((
                        callee_pdg.function_name,
                        return_node.id,
                        f"call_result:{node.variable}",
                    ))
            for output in callee_pdg.summary.output_variables:
                variable_queue.append((
                    callee_pdg.function_name,
                    output,
                    f"call_side_effect:{node.variable}",
                ))


def _propagate_variable_to_callers(
    state: _MutableDependencySet,
    sdg: SDG,
    callee_name: str,
    variable: str,
    node_queue: deque,
    variable_queue: deque,
) -> None:
    callgraph = getattr(sdg, "callgraph", None)
    if callgraph is None:
        return
    callee_pdg = sdg.get_pdg(callee_name)
    if callee_pdg is None:
        return
    formal_index = next(
        (
            index for index, formal in enumerate(
                callee_pdg.summary.input_variables
            )
            if _matches_any(variable, [formal])
        ),
        None,
    )
    for site in callgraph.calls_by_callee.get(callee_pdg.function_name, ()):
        caller_pdg = sdg.get_pdg(site.caller)
        if caller_pdg is None:
            continue
        call_nodes = [
            node for node in caller_pdg.nodes.values()
            if node.is_call and node.source_line == site.line
        ]
        for call_node in call_nodes:
            node_queue.append((
                caller_pdg.function_name,
                call_node.id,
                f"caller_of:{callee_pdg.function_name}:{variable}",
            ))
            actuals = node_actuals_for_callee(call_node, site.callee)
            if formal_index is not None and formal_index < len(actuals):
                for actual_variable in _variables_in_expression(
                    actuals[formal_index]
                ):
                    variable_queue.append((
                        caller_pdg.function_name,
                        actual_variable,
                        f"call_actual:{variable}",
                    ))


def node_actuals_for_callee(node: PDGNode, callee: str) -> list[str]:
    """Return actual arguments paired with one callee at a call node."""
    for name, actuals in zip(node.callees, node.call_actual_params):
        if name == callee or name.endswith("::" + callee):
            return list(actuals)
    return list(node.actual_params)


def _add_temporal_edges(
    result: BugRelevantSemanticDependencySet,
) -> BugRelevantSemanticDependencySet:
    edges = list(result.edges)
    by_function: dict[str, list[SemanticDependencyNode]] = {}
    for node in result.nodes:
        if node.kind in {
            "definition", "call", "lifecycle", "critical_branch",
            "path_branch",
        }:
            by_function.setdefault(node.function_name, []).append(node)
    for nodes in by_function.values():
        ordered = sorted(nodes, key=lambda node: (node.line, node.node_id))
        for previous, current in zip(ordered, ordered[1:]):
            overlap = set(previous.variables) & set(current.variables)
            if not overlap:
                continue
            edges.append(SemanticDependencyEdge(
                source_id=previous.node_id,
                target_id=current.node_id,
                kind="temporal_order",
                variable=sorted(overlap)[0],
            ))
    return BugRelevantSemanticDependencySet(
        variables=result.variables,
        nodes=result.nodes,
        edges=tuple(sorted(
            set(edges),
            key=lambda edge: (
                edge.source_id,
                edge.kind,
                edge.target_id,
                edge.variable,
            ),
        )),
        functions=result.functions,
        diagnostics=result.diagnostics,
        unresolved_calls=result.unresolved_calls,
    )


__all__ = [
    "BugRelevantSemanticDependencySet",
    "SemanticDependencyEdge",
    "SemanticDependencyNode",
    "SemanticDependencyVariable",
    "build_bug_relevant_semantic_dependency_set",
]
