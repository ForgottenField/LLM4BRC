"""Repository-entry closure for one static-analysis report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from graph.callgraph.builder import ensure_callgraph
from graph.callgraph.entrypoints import (
    EntryPolicy,
    discover_entry_paths,
    resolve_target_node,
)
from graph.pdg.models import SDG
from report.models import ParsedReport


@dataclass(frozen=True)
class EntryEdgeContext:
    call_site_id: str
    caller: str
    callee: str
    file: str
    line: int
    call_expression: str = ""
    guards: tuple[str, ...] = ()
    parameter_bindings: tuple[dict[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_site_id": self.call_site_id,
            "caller": self.caller,
            "callee": self.callee,
            "file": self.file,
            "line": self.line,
            "call_expression": self.call_expression,
            "guards": list(self.guards),
            "parameter_bindings": list(self.parameter_bindings),
        }


@dataclass(frozen=True)
class EntryBridge:
    entry_function: str
    entry_kind: str
    entry_confidence: str
    entry_file: str
    entry_line: int
    functions: tuple[str, ...]
    edges: tuple[EntryEdgeContext, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_function": self.entry_function,
            "entry_kind": self.entry_kind,
            "entry_confidence": self.entry_confidence,
            "entry_file": self.entry_file,
            "entry_line": self.entry_line,
            "functions": list(self.functions),
            "edges": [edge.to_dict() for edge in self.edges],
        }


@dataclass
class EntryClosureContext:
    """The bounded proof-relevant bridge from repository entry to report entry."""

    report_function: str
    status: str
    selected: EntryBridge | None = None
    alternatives: list[EntryBridge] = field(default_factory=list)
    context_functions: tuple[str, ...] = ()
    unresolved_calls: int = 0
    closed_world: bool = False
    graph_source: str = ""
    missing_information: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_function": self.report_function,
            "status": self.status,
            "selected": self.selected.to_dict() if self.selected else None,
            "alternatives": [
                path.to_dict() for path in self.alternatives
            ],
            "context_functions": list(self.context_functions),
            "unresolved_calls": self.unresolved_calls,
            "closed_world": self.closed_world,
            "graph_source": self.graph_source,
            "missing_information": list(self.missing_information),
        }


def _call_node(sdg: SDG, caller: str, file_path: str, line: int):
    pdg = sdg.get_pdg(caller)
    if pdg is None:
        return None
    matches = [
        node
        for node in pdg.nodes.values()
        if node.is_call and node.source_line == line
    ]
    if not matches:
        return None
    matching_file = [
        node for node in matches
        if not file_path or Path(pdg.source_file).name == Path(file_path).name
    ]
    return (matching_file or matches)[0]


def _edge_context(sdg: SDG, edge) -> EntryEdgeContext:
    call_node = _call_node(
        sdg,
        edge.caller,
        edge.file,
        edge.line,
    )
    guards: list[str] = []
    bindings: list[dict[str, str]] = []
    expression = ""
    if call_node is not None:
        expression = call_node.expression
        caller_pdg = sdg.get_pdg(edge.caller)
        if caller_pdg is not None:
            for predicate_id in caller_pdg.ctrl_preds_by_node.get(
                call_node.id,
                [],
            ):
                predicate = caller_pdg.nodes.get(predicate_id)
                if predicate is not None and predicate.expression:
                    guards.append(predicate.expression)
        callee_pdg = sdg.get_pdg(edge.callee)
        formal_names = (
            list(callee_pdg.summary.input_variables)
            if callee_pdg is not None
            else []
        )
        for index, actual in enumerate(call_node.actual_params):
            formal = (
                formal_names[index]
                if index < len(formal_names)
                else f"arg{index}"
            )
            bindings.append({
                "formal": formal,
                "actual": actual,
            })
    return EntryEdgeContext(
        call_site_id=edge.call_site_id,
        caller=edge.caller,
        callee=edge.callee,
        file=edge.file,
        line=int(edge.line or 0),
        call_expression=expression,
        guards=tuple(dict.fromkeys(guards)),
        parameter_bindings=tuple(bindings),
    )


def _to_bridge(sdg: SDG, path) -> EntryBridge:
    node = path.entry.node
    return EntryBridge(
        entry_function=node.id,
        entry_kind=path.entry.kind,
        entry_confidence=path.entry.confidence,
        entry_file=node.file,
        entry_line=int(node.line or 0),
        functions=path.functions,
        edges=tuple(_edge_context(sdg, edge) for edge in path.edges),
    )


def build_entry_closure(
    parsed: ParsedReport,
    sdg: SDG,
    *,
    source_root: str | Path | None = None,
    callgraph_path: str | Path | None = None,
    policy: EntryPolicy | None = None,
) -> EntryClosureContext:
    """Build the repository-entry-to-report-entry context.

    A reachable chain is evidence that a real in-repository execution root
    exists. Its argument/state feasibility is checked later by the semantic
    obligation layer. A missing chain is not an FP conclusion unless the call
    graph explicitly declares a complete closed-world scope.
    """

    policy = policy or EntryPolicy()
    graph = ensure_callgraph(
        sdg,
        artifact_path=callgraph_path,
        source="sdg-derived",
        closed_world=False,
    )
    metadata = graph.metadata or {}
    closed_world = bool(metadata.get("closed_world", False))
    metadata_complete = bool(
        metadata.get("complete", False) and closed_world
    )
    report_function = (
        getattr(parsed.metadata, "function_name", "") or ""
    )
    bug_file = getattr(parsed.metadata, "bug_file", "") or ""
    bug_line = int(getattr(parsed.metadata, "bug_line", 0) or 0)
    target = resolve_target_node(
        graph,
        report_function,
        file_path=bug_file,
        line=bug_line,
    )
    missing: list[str] = []
    if target is None:
        missing.append(
            "The report function could not be resolved to an exact call-graph symbol."
        )
        return EntryClosureContext(
            report_function=report_function,
            status="entry_missing",
            unresolved_calls=len(graph.unresolved_calls),
            closed_world=closed_world,
            graph_source=str(metadata.get("source", "")),
            missing_information=missing,
        )

    paths = discover_entry_paths(graph, target, policy)
    bridges = [_to_bridge(sdg, path) for path in paths]
    selected = bridges[0] if bridges else None
    if selected is not None:
        status = (
            "reachable"
            if (
                selected.entry_kind == "executable"
                or selected.entry_confidence in {"high", "medium"}
            )
            else "candidate"
        )
        if status == "candidate":
            missing.append(
                "The selected entry is a low-confidence external root in a "
                "partial call graph; it is a candidate, not a proven entry."
            )
    elif closed_world and metadata_complete and not graph.unresolved_calls:
        status = "unreachable"
    else:
        status = "unknown"
        missing.append(
            "No repository entry path was found, but the call graph is not a "
            "proven closed-world scope."
        )
    if graph.unresolved_calls:
        missing.append(
            f"The call graph contains {len(graph.unresolved_calls)} unresolved "
            "call site(s); caller coverage is partial."
        )
    if selected is not None and len(selected.functions) >= policy.max_depth:
        missing.append(
            "The selected entry bridge reached the configured depth bound."
        )

    return EntryClosureContext(
        report_function=target.id,
        status=status,
        selected=selected,
        alternatives=bridges[1:],
        context_functions=tuple(dict.fromkeys(
            function
            for bridge in bridges
            for function in bridge.functions
        )),
        unresolved_calls=len(graph.unresolved_calls),
        closed_world=closed_world,
        graph_source=str(metadata.get("source", "")),
        missing_information=missing,
    )


def render_entry_closure(
    closure: EntryClosureContext | None,
    *,
    max_edges: int = 24,
) -> str:
    """Render entry-closure evidence for existing LLM prompts."""

    if closure is None:
        return ""
    lines = [
        "## Repository Entry Closure",
        f"- Report function: {closure.report_function or '(unknown)'}",
        f"- Status: {closure.status}",
        f"- Graph source: {closure.graph_source or '(unknown)'}",
        f"- Closed world: {closure.closed_world}",
        f"- Unresolved call sites: {closure.unresolved_calls}",
    ]
    selected = closure.selected
    if selected is not None:
        lines.extend([
            f"- Selected entry: {selected.entry_function} "
            f"({selected.entry_kind}, confidence={selected.entry_confidence})",
            f"- Entry location: {selected.entry_file}:{selected.entry_line}",
            "- Call chain: " + " -> ".join(selected.functions),
            "### Entry-to-report call edges",
        ])
        for edge in selected.edges[:max_edges]:
            lines.append(
                f"- {edge.caller} -> {edge.callee} at "
                f"{edge.file}:{edge.line} [{edge.call_site_id}]"
            )
            if edge.call_expression:
                lines.append(f"  - call: `{edge.call_expression}`")
            if edge.guards:
                lines.append(
                    "  - guards: " + "; ".join(edge.guards)
                )
            for binding in edge.parameter_bindings:
                lines.append(
                    f"  - {binding['formal']} := {binding['actual']}"
                )
        if len(selected.edges) > max_edges:
            lines.append(
                f"- … {len(selected.edges) - max_edges} more edge(s)"
            )
        if closure.status == "reachable":
            lines.append(
                "The POC and feasibility analysis MUST treat this as the "
                "selected repository entry path. Do not replace it with a "
                "direct call to an internal report function."
            )
        else:
            lines.append(
                "This is only a candidate entry path from a partial call graph. "
                "Use it as evidence, but do not treat it as proven reachability."
            )
    elif closure.status == "unreachable":
        lines.append(
            "The call graph is closed-world and no entry can reach the report "
            "function. This may refute reachability."
        )
    else:
        lines.append(
            "No provable repository entry path is available. Treat entry state "
            "as unknown; do not infer that the report is a false positive."
        )
    if closure.missing_information:
        lines.append("### Entry-closure gaps")
        lines.extend(
            f"- {item}" for item in closure.missing_information[:8]
        )
    return "\n".join(lines)
