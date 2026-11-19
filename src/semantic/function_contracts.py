"""Deterministic extraction of conditional function contracts from PDGs.

The extractor intentionally reports ``partial`` summaries.  It captures what
the graph proves about each return path (guard, return expression, writes, and
initialization effects) while leaving preconditions and unresolved aliases
explicitly absent rather than guessing them.
"""

from __future__ import annotations

from typing import Iterable

from graph.pdg.models import FunctionPDG, PDGNode, SDG
from semantic.ir import (
    Evidence,
    Expr,
    FunctionContract,
    FunctionExit,
    SemanticEffect,
    SourceRef,
    StateFact,
)


def _normalize_symbol(name: str) -> str:
    value = (name or "").strip()
    while value.startswith(("*", "&")):
        value = value[1:].lstrip()
    return value


def _combine_guards(pdg: FunctionPDG, node: PDGNode) -> Expr | None:
    expressions: list[Expr] = []
    seen: set[str] = set()
    for pred_id in pdg.ctrl_preds_by_node.get(node.id, []):
        pred = pdg.nodes.get(pred_id)
        if pred is None or not pred.expression:
            continue
        text = pred.expression.strip()
        if text and text not in seen:
            expressions.append(Expr("symbol", (text,)))
            seen.add(text)
    if not expressions:
        return None
    return expressions[0] if len(expressions) == 1 else Expr.logical("and", *expressions)


def _source_ref(pdg: FunctionPDG, line: int = 0, column: int = 0) -> SourceRef:
    return SourceRef(
        file=pdg.source_file,
        line=line,
        column=column,
        function=pdg.function_name,
    )


def _is_return_node(node: PDGNode) -> bool:
    return node.kind == "return" or node.expression.lstrip().startswith("return")


def _write_nodes_before(
    pdg: FunctionPDG,
    output: str,
    return_line: int,
) -> list[PDGNode]:
    target = _normalize_symbol(output)
    result: list[PDGNode] = []
    for node in pdg.nodes.values():
        if not node.variable:
            continue
        if _normalize_symbol(node.variable) != target:
            continue
        if return_line > 0 and node.source_line > return_line:
            continue
        if node.kind in {"call_expr", "if_cond", "while_cond", "for_cond"}:
            continue
        result.append(node)
    return sorted(result, key=lambda item: (item.source_line, item.source_col, item.id))


def extract_function_contract(
    pdg: FunctionPDG,
    *,
    contract_id: str | None = None,
) -> FunctionContract:
    """Extract a path-conditional contract from one ``FunctionPDG``."""

    evidence: list[Evidence] = []
    evidence_by_node: dict[str, str] = {}
    exits: list[FunctionExit] = []
    output_names = tuple(
        dict.fromkeys(
            _normalize_symbol(name)
            for name in pdg.summary.output_variables
            if _normalize_symbol(name)
        )
    )
    return_nodes = sorted(
        (node for node in pdg.nodes.values() if _is_return_node(node)),
        key=lambda item: (item.source_line, item.source_col, item.id),
    )

    for index, return_node in enumerate(return_nodes, 1):
        exit_guard = _combine_guards(pdg, return_node)
        facts: list[StateFact] = []
        effects: list[SemanticEffect] = []
        return_evidence_id = ""
        for output in output_names:
            writes = _write_nodes_before(pdg, output, return_node.source_line)
            if not writes:
                continue
            write = writes[-1]
            write_guard = _combine_guards(pdg, write)
            condition = write_guard or exit_guard
            modality = "must" if write_guard is None else "may"
            if write.id not in evidence_by_node:
                evidence_id = f"EV:write:{pdg.function_name}:{write.id}"
                evidence_by_node[write.id] = evidence_id
                evidence.append(Evidence(
                    evidence_id=evidence_id,
                    kind="source_write",
                    source=_source_ref(
                        pdg, write.source_line, write.source_col,
                    ),
                    text=write.expression or write.variable,
                    provenance="pdg",
                ))
            write_evidence = evidence_by_node[write.id]
            effects.append(SemanticEffect(
                effect_id=f"E:{pdg.function_name}:{index}:{output}",
                kind="initialize",
                target=output,
                condition=condition,
                modality=modality,
                write_mode="strong_update",
                value=write.expression,
                provenance="pdg_write",
                confidence="partial",
                evidence_ids=(write_evidence,),
            ))
            facts.append(StateFact(
                fact_id=f"F:{pdg.function_name}:{index}:{output}",
                subject=output,
                predicate=Expr.unary("initialized", Expr.symbol(output)),
                condition=condition,
                modality=modality,
                exit_kind="return",
                provenance="pdg_write",
                confidence="partial",
                evidence_ids=(write_evidence,),
            ))

        if return_node.id not in evidence_by_node:
            return_evidence_id = f"EV:return:{pdg.function_name}:{return_node.id}"
            evidence_by_node[return_node.id] = return_evidence_id
            evidence.append(Evidence(
                evidence_id=return_evidence_id,
                kind="return",
                source=_source_ref(
                    pdg, return_node.source_line, return_node.source_col,
                ),
                text=return_node.expression,
                provenance="pdg",
            ))
        else:
            return_evidence_id = evidence_by_node[return_node.id]

        exits.append(FunctionExit(
            exit_id=f"X:{pdg.function_name}:{index}",
            exit_kind="return",
            guard=exit_guard,
            return_expr=return_node.expression,
            facts=tuple(facts),
            effects=tuple(effects),
        ))

    if not exits:
        facts: list[StateFact] = []
        effects: list[SemanticEffect] = []
        for output in output_names:
            writes = _write_nodes_before(pdg, output, 0)
            if not writes:
                continue
            write = writes[-1]
            effects.append(SemanticEffect(
                effect_id=f"E:{pdg.function_name}:fallthrough:{output}",
                kind="initialize",
                target=output,
                condition=_combine_guards(pdg, write),
                modality="may",
                write_mode="strong_update",
                value=write.expression,
                provenance="pdg_write",
                confidence="partial",
            ))
            facts.append(StateFact(
                fact_id=f"F:{pdg.function_name}:fallthrough:{output}",
                subject=output,
                predicate=Expr.unary("initialized", Expr.symbol(output)),
                condition=_combine_guards(pdg, write),
                modality="may",
                exit_kind="fallthrough",
                provenance="pdg_write",
                confidence="partial",
            ))
        exits.append(FunctionExit(
            exit_id=f"X:{pdg.function_name}:fallthrough",
            exit_kind="fallthrough",
            guard=None,
            return_expr="",
            facts=tuple(facts),
            effects=tuple(effects),
        ))

    if exits:
        write_sets = [
            {
                effect.target
                for effect in exit_item.effects
                if effect.kind in {"initialize", "write"}
            }
            for exit_item in exits
        ]
        mandatory_write_sets = [
            {
                effect.target
                for effect in exit_item.effects
                if effect.kind in {"initialize", "write"}
                and effect.modality == "must"
            }
            for exit_item in exits
        ]
        may_write = tuple(sorted(set().union(*write_sets)))
        must_write = (
            tuple(sorted(set.intersection(*mandatory_write_sets)))
            if mandatory_write_sets
            else ()
        )
    else:
        may_write = ()
        must_write = ()

    return FunctionContract(
        contract_id=contract_id or f"C:{pdg.function_name}",
        function=pdg.function_name,
        source=SourceRef(file=pdg.source_file, function=pdg.function_name),
        parameters=(),
        preconditions=(),
        exits=tuple(exits),
        inputs=tuple(pdg.summary.input_variables),
        outputs=output_names,
        must_write=must_write,
        may_write=may_write,
        confidence="partial",
        evidence_ids=tuple(item.evidence_id for item in evidence),
        evidence=tuple(evidence),
    )


def extract_function_contracts(
    sdg: SDG,
    function_names: Iterable[str] | None = None,
    *,
    max_functions: int = 16,
) -> list[FunctionContract]:
    """Extract contracts for the requested functions or a bounded default set."""

    if function_names is None:
        selected = list(sdg.pdgs.values())[:max_functions]
    else:
        selected = []
        seen: set[str] = set()
        for name in function_names:
            pdg = sdg.get_pdg(name)
            if pdg is None or pdg.function_name in seen:
                continue
            selected.append(pdg)
            seen.add(pdg.function_name)
            if len(selected) >= max_functions:
                break
    return [extract_function_contract(pdg) for pdg in selected]
