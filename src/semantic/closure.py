"""Build the semantic-closure IR for one static-analysis report."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Iterable

from semantic.alias_points_to import extract_alias_facts
from semantic.api_contract_registry import (
    ApiContractRegistry,
    default_registry,
)
from semantic.function_contracts import extract_function_contracts
from semantic.global_invariants import ApiFamilySpec, extract_global_invariants
from common.symbols import short_name
from semantic.entry_closure import (
    EntryClosureContext,
    build_entry_closure,
    render_entry_closure,
)
from semantic.memory_state import extract_memory_states
from report.models import ParsedReport
from semantic.ownership_analysis import (
    OwnershipApiModel,
    extract_ownership_effects,
)
from graph.pdg.models import SDG
from semantic.ir import (
    Expr,
    InvariantScope,
    ProofObligation,
    SemanticContext,
    SourceRef,
    StateFact,
)
from semantic.solver import solve_semantic_context


_QUOTED_IDENTIFIER_RE = re.compile(r"['`\"]([A-Za-z_]\w*)['`\"]")
_DEFINE_RE = re.compile(r"(?:^|\s)-D([A-Za-z_]\w*)(?:=([^\s]+))?")


def _event_functions(parsed: ParsedReport, sdg: SDG | None) -> set[str]:
    names: set[str] = set()
    function_name = getattr(parsed.metadata, "function_name", "") or ""
    if function_name:
        names.add(function_name)
    if sdg is None:
        return names
    by_file_line: dict[tuple[str, int], list[str]] = {}
    for (source, line), entries in sdg.build_line_index().items():
        by_file_line.setdefault((Path(source).name, line), []).extend(
            function_name for function_name, _ in entries
        )
    for event in parsed.path_events or []:
        line = int(event.get("line_number") or 0)
        file_name = str(event.get("file_path") or "")
        if line <= 0 or not file_name:
            continue
        matches = by_file_line.get((Path(file_name).name, line))
        if matches:
            names.update(matches)
            continue
        for pdg in sdg.pdgs.values():
            source = pdg.source_file or ""
            if source and not (
                source == file_name
                or source.endswith(file_name)
                or file_name.endswith(source)
            ):
                continue
            if any(
                node.source_line == line
                for node in pdg.nodes.values()
            ):
                names.add(pdg.function_name)
                break
    return names


def _resolve_callers(sdg: SDG, function: str) -> list[str]:
    callgraph = sdg.callgraph
    if callgraph is None:
        return []
    direct = []
    try:
        direct = list(callgraph.get_callers(function))
    except Exception:
        direct = []
    if direct:
        return direct
    short = short_name(function)
    result: list[str] = []
    for caller, edges in getattr(callgraph, "calls_by_caller", {}).items():
        if any(short_name(edge.callee) == short for edge in edges):
            result.append(caller)
    return result


def _resolve_callees(sdg: SDG, pdg) -> list[str]:
    result: list[str] = []
    for node in pdg.nodes.values():
        if not node.is_call or not node.callee:
            continue
        callee_pdg = sdg.get_pdg(node.callee)
        if callee_pdg is not None:
            result.append(callee_pdg.function_name)
    return result


def collect_context_functions(
    sdg: SDG,
    seeds: Iterable[str],
    *,
    caller_depth: int = 3,
    callee_depth: int = 3,
    max_functions: int = 24,
) -> list[str]:
    """Collect a bounded caller/callee context around warning functions."""

    selected: list[str] = []
    queue: list[tuple[str, str, int]] = []
    for seed in seeds:
        pdg = sdg.get_pdg(seed)
        if pdg is not None:
            queue.append((pdg.function_name, "seed", 0))

    seen_direction: set[tuple[str, str]] = set()
    while queue and len(selected) < max_functions:
        function, direction, depth = queue.pop(0)
        pdg = sdg.get_pdg(function)
        canonical = pdg.function_name if pdg is not None else function
        key = (canonical, direction)
        if key in seen_direction:
            continue
        seen_direction.add(key)
        if canonical not in selected:
            selected.append(canonical)

        if pdg is None:
            continue
        if direction in {"seed", "callee"} and depth < callee_depth:
            for callee in _resolve_callees(sdg, pdg):
                queue.append((callee, "callee", depth + 1))
        if direction in {"seed", "caller"} and depth < caller_depth:
            for caller in _resolve_callers(sdg, canonical):
                queue.append((caller, "caller", depth + 1))
    return selected


def collect_entry_context_functions(
    sdg: SDG,
    seeds: Iterable[str],
    entry_closure: EntryClosureContext,
    *,
    callee_depth: int = 3,
    max_functions: int = 24,
) -> list[str]:
    """Collect the selected entry bridge plus relevant callees.

    The caller half of the legacy bounded BFS is intentionally absent: the
    entry bridge is the caller context. Callee context remains bounded because
    it enriches contracts and effects rather than proving entry reachability.
    """

    selected: list[str] = []
    queue: list[tuple[str, int]] = []
    for function in entry_closure.context_functions:
        pdg = sdg.get_pdg(function)
        canonical = pdg.function_name if pdg is not None else function
        if canonical not in selected:
            selected.append(canonical)
            queue.append((canonical, 0))
    for seed in seeds:
        pdg = sdg.get_pdg(seed)
        canonical = pdg.function_name if pdg is not None else seed
        if canonical not in selected:
            selected.append(canonical)
            queue.append((canonical, 0))

    visited: set[tuple[str, int]] = set()
    while queue and len(selected) < max_functions:
        function, depth = queue.pop(0)
        if (function, depth) in visited:
            continue
        visited.add((function, depth))
        pdg = sdg.get_pdg(function)
        if pdg is None or depth >= callee_depth:
            continue
        for callee in _resolve_callees(sdg, pdg):
            if callee not in selected:
                if len(selected) >= max_functions:
                    break
                selected.append(callee)
            queue.append((callee, depth + 1))
    return selected


def _build_defines(compile_commands: str | Path | None) -> tuple[str, ...]:
    if not compile_commands:
        return ()
    path = Path(compile_commands)
    if not path.is_file():
        return ()
    defines: set[str] = set()
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    for entry in entries if isinstance(entries, list) else ():
        command = str(entry.get("command") or "")
        arguments = entry.get("arguments")
        if isinstance(arguments, list):
            command += " " + " ".join(str(item) for item in arguments)
        for name, value in _DEFINE_RE.findall(command):
            defines.add(name if not value else f"{name}={value}")
    return tuple(sorted(defines))


def _obligation_subject(parsed: ParsedReport) -> str:
    qualifier = getattr(parsed.metadata, "qualifier", {}) or {}
    texts = [str(value) for value in qualifier.values()]
    texts.extend(str(event.get("description") or "") for event in parsed.path_events or [])
    ignored = {
        short_name(getattr(parsed.metadata, "function_name", "")),
        "condition",
        "pointer",
        "value",
        "variable",
        "field",
    }
    for text in texts:
        for match in _QUOTED_IDENTIFIER_RE.findall(text):
            if match not in ignored:
                return match
    return "reported_value"


def infer_obligations(parsed: ParsedReport) -> list[ProofObligation]:
    """Infer a conservative proof obligation from the analyzer bug family."""

    bug_type = (
        getattr(parsed.metadata, "bug_type", "")
        or ""
    ).lower()
    subject = _obligation_subject(parsed)
    source = SourceRef(
        file=getattr(parsed.metadata, "bug_file", "") or "",
        line=int(getattr(parsed.metadata, "bug_line", 0) or 0),
        function=getattr(parsed.metadata, "function_name", "") or "",
    )
    if "null" in bug_type or "dereference" in bug_type:
        return [ProofObligation(
            obligation_id="OBL:nonnull",
            kind="dereference_nonnull",
            subject=subject,
            required=Expr.unary("nonnull", Expr.symbol(subject)),
            source=source,
        )]
    if (
        "uninitialized" in bug_type
        or "garbage" in bug_type
        or "undefined" in bug_type
    ):
        return [ProofObligation(
            obligation_id="OBL:initialized",
            kind="use_initialized",
            subject=subject,
            required=Expr.unary("initialized", Expr.symbol(subject)),
            source=source,
        )]
    if "leak" in bug_type:
        return [ProofObligation(
            obligation_id="OBL:disposed",
            kind="object_disposed",
            subject=subject,
            required=Expr.unary("freed", Expr.symbol(subject)),
            source=source,
        )]
    return []


def build_semantic_context(
    parsed: ParsedReport,
    *,
    sdg: SDG | None = None,
    source_root: str | Path | None = None,
    compile_commands: str | Path | None = None,
    project_constraints=None,
    api_families: Iterable[ApiFamilySpec] | None = None,
    ownership_models: Iterable[OwnershipApiModel] | None = None,
    api_registry: ApiContractRegistry | None = None,
    obligations: Iterable[ProofObligation] | None = None,
    entry_closure: EntryClosureContext | None = None,
    caller_depth: int = 3,
    callee_depth: int = 3,
    max_functions: int = 24,
) -> SemanticContext:
    """Build a bounded, deterministic semantic-closure context."""

    report_id = (
        f"{getattr(parsed.metadata, 'function_name', '')}:"
        f"{Path(getattr(parsed.metadata, 'bug_file', '') or '').name}:"
        f"{getattr(parsed.metadata, 'bug_line', 0)}"
    )
    scope_name = (
        Path(source_root).resolve().name
        if source_root and Path(source_root).exists()
        else "report_scope"
    )
    context = SemanticContext(
        report_id=report_id,
        scope=InvariantScope(
            kind="linked_target" if source_root else "report_scope",
            name=scope_name,
            closed_world=False,
        ),
        build_defines=_build_defines(compile_commands),
        obligations=list(
            obligations if obligations is not None else infer_obligations(parsed)
        ),
    )

    if sdg is None:
        context.missing_information.append(
            "SDG/PDG is unavailable: contracts, ownership effects, and "
            "repository invariants were not extracted."
        )
        solve_semantic_context(context)
        return context

    seeds = _event_functions(parsed, sdg)
    closure = entry_closure or build_entry_closure(
        parsed,
        sdg,
        source_root=source_root,
    )
    context.entry_closure = closure
    if closure.closed_world:
        context.scope = InvariantScope(
            kind="linked_target",
            name=scope_name,
            closed_world=True,
        )
    if closure.selected is not None:
        context.context_functions = tuple(collect_entry_context_functions(
            sdg,
            seeds,
            closure,
            callee_depth=callee_depth,
            max_functions=max_functions,
        ))
    else:
        context.context_functions = tuple(collect_context_functions(
            sdg,
            seeds,
            caller_depth=caller_depth,
            callee_depth=callee_depth,
            max_functions=max_functions,
        ))
        context.missing_information.append(
            "Repository entry closure is unavailable for the selected path; "
            "the bounded caller-context fallback was used."
        )
    context.missing_information.extend(closure.missing_information)
    contracts = extract_function_contracts(
        sdg,
        context.context_functions,
        max_functions=max_functions,
    )
    context.contracts = contracts
    for contract in contracts:
        context.evidence.extend(contract.evidence)

    context.ownership_effects = extract_ownership_effects(
        sdg,
        models=(
            list(ownership_models)
            if ownership_models is not None
            else (api_registry or default_registry()).ownership_models()
        ),
        function_names=context.context_functions,
        max_functions=max_functions,
    )
    context.alias_facts, context.points_to_facts = extract_alias_facts(
        sdg,
        function_names=context.context_functions,
        max_functions=max_functions,
    )
    memory_facts, memory_effects = extract_memory_states(
        sdg,
        function_names=context.context_functions,
        max_functions=max_functions,
    )
    context.facts.extend(memory_facts)
    context.effects.extend(memory_effects)

    registry = api_registry or default_registry()
    selected_pdgs = [
        pdg
        for name in context.context_functions
        if (pdg := sdg.get_pdg(name)) is not None
    ]
    for pdg in selected_pdgs:
        for node in pdg.nodes.values():
            if not node.is_call or not node.callee:
                continue
            contract = registry.get(node.callee)
            if contract is None:
                continue
            result = contract.check_format(list(node.actual_params))
            if result is None:
                continue
            context.facts.append(StateFact(
                fact_id=f"FMT:{pdg.function_name}:{node.source_line}",
                subject=short_name(node.callee),
                predicate=Expr(
                    "format_domain",
                    (
                        Expr.symbol(short_name(node.callee)),
                        Expr.const(result.status),
                    ),
                ),
                condition=None,
                modality="must" if result.status in {"holds", "violated"} else "may",
                provenance="api_contract",
                confidence=(
                    "api_model" if result.status != "unknown" else "unknown"
                ),
            ))
            if result.status == "unknown":
                context.missing_information.extend(result.missing_information)
    context.invariants = extract_global_invariants(
        sdg,
        project_constraints=project_constraints,
        api_families=api_families,
        function_names=context.context_functions,
    )
    if not contracts:
        context.missing_information.append(
            "No function contract could be extracted for the selected context."
        )
    if not context.invariants:
        context.missing_information.append(
            "No repository invariant candidate was proven or observed."
        )
    solve_semantic_context(context)
    return context


def render_semantic_context(
    context: SemanticContext | dict,
    *,
    max_contracts: int = 8,
    max_invariants: int = 12,
    max_ownership: int = 12,
    max_obligations: int = 6,
) -> str:
    """Render a compact structured view for the existing solver prompt."""

    if isinstance(context, dict):
        return json.dumps(context, indent=2, sort_keys=True)

    lines = [
        "## Semantic Closure",
        f"- Report: {context.report_id}",
        f"- Scope: {context.scope.name} "
        f"({context.scope.kind}, closed_world={context.scope.closed_world})",
        "- Build defines: "
        + (", ".join(context.build_defines) if context.build_defines else "(none)"),
        f"- Context functions: {len(context.context_functions)}",
    ]
    entry_text = render_entry_closure(
        getattr(context, "entry_closure", None)
    )
    if entry_text:
        lines.extend(["", entry_text])
    if context.contracts:
        lines.append("### Function Contracts")
        for contract in context.contracts[:max_contracts]:
            lines.append(
                f"- {contract.function}: outputs={list(contract.outputs)}, "
                f"must_write={list(contract.must_write)}, "
                f"may_write={list(contract.may_write)}, "
                f"exits={len(contract.exits)}"
            )
            for exit_item in contract.exits[:6]:
                guard = exit_item.guard.render() if exit_item.guard else "unconditional"
                effects = [
                    f"{effect.modality}:{effect.kind}({effect.target})"
                    for effect in exit_item.effects
                ]
                lines.append(
                    f"  - {exit_item.exit_id} when {guard}; "
                    f"return={exit_item.return_expr or '(fallthrough)'}; "
                    f"effects={effects or '(none)'}"
                )
    if context.invariants:
        lines.append("### Repository Invariants")
        for invariant in context.invariants[:max_invariants]:
            lines.append(
                f"- {invariant.invariant_id} [{invariant.confidence}; "
                f"{invariant.coverage.status}]: "
                f"{invariant.predicate.render()}"
            )
    if context.ownership_effects:
        lines.append("### Ownership Effects")
        for effect in context.ownership_effects[:max_ownership]:
            lines.append(
                f"- {effect.caller} calls {effect.callee}({effect.argument}): "
                f"success -> {effect.after_success}; "
                f"failure -> {effect.after_failure}"
            )
    if context.alias_facts:
        lines.append("### Alias Facts")
        for fact in context.alias_facts[:max_ownership]:
            lines.append(
                f"- {fact.function}: {fact.left} may-alias {fact.right}"
            )
    if context.points_to_facts:
        lines.append("### Points-to Facts")
        for fact in context.points_to_facts[:max_ownership]:
            lines.append(
                f"- {fact.function}: {fact.pointer} -> {fact.target} "
                f"({fact.target_kind})"
            )
    if context.obligations:
        lines.append("### Proof Obligations")
        for obligation, result in list(zip(
            context.obligations,
            context.results,
        ))[:max_obligations]:
            lines.append(
                f"- {obligation.obligation_id}: require "
                f"{obligation.required.render()} -> {result.status}"
                + (f" ({result.reason})" if result.reason else "")
            )
        if len(context.obligations) > max_obligations:
            lines.append(
                f"- … {len(context.obligations) - max_obligations} more obligation(s)"
            )
    if context.missing_information:
        lines.append("### Missing Information")
        lines.extend(f"- {item}" for item in context.missing_information[:8])
    return "\n".join(lines)
