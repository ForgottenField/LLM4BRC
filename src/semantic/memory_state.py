"""Field-sensitive memory-state facts extracted from PDG assignments."""

from __future__ import annotations

from typing import Iterable
import re

from graph.pdg.models import FunctionPDG, SDG
from semantic.ir import (
    Expr,
    SemanticEffect,
    StateFact,
)


_FIELD_ASSIGN_RE = re.compile(
    r"^\s*(?P<target>[A-Za-z_]\w*"
    r"(?:(?:\s*(?:->|\.)\s*)[A-Za-z_]\w*)+)"
    r"\s*="
)


def _normalize_target(value: str) -> str:
    target = re.sub(r"\s+", "", value or "")
    return target.replace("->", ".")


def _guard(pdg: FunctionPDG, node) -> Expr | None:
    expressions: list[str] = []
    for pred_id in pdg.ctrl_preds_by_node.get(node.id, []):
        pred = pdg.nodes.get(pred_id)
        if pred is not None and pred.expression:
            expressions.append(pred.expression.strip())
    expressions = list(dict.fromkeys(item for item in expressions if item))
    if not expressions:
        return None
    if len(expressions) == 1:
        return Expr.symbol(expressions[0])
    return Expr.logical("and", *(Expr.symbol(item) for item in expressions))


def extract_function_memory_states(
    pdg: FunctionPDG,
) -> tuple[list[StateFact], list[SemanticEffect]]:
    """Extract initialization facts for fields updated by a function."""

    facts: list[StateFact] = []
    effects: list[SemanticEffect] = []
    for node in sorted(
        pdg.nodes.values(),
        key=lambda item: (item.source_line, item.source_col, item.id),
    ):
        if node.kind not in {"assign", "decl"}:
            continue
        match = _FIELD_ASSIGN_RE.match(node.expression or "")
        target = _normalize_target(match.group("target")) if match else ""
        if not target:
            continue
        condition = _guard(pdg, node)
        modality = "must" if condition is None else "may"
        evidence_id = f"EV:memory:{pdg.function_name}:{node.id}"
        effects.append(SemanticEffect(
            effect_id=f"MEMWRITE:{pdg.function_name}:{node.id}",
            kind="initialize",
            target=target,
            condition=condition,
            modality=modality,
            write_mode="strong_update",
            value=node.expression,
            provenance="pdg_field_write",
            confidence="partial",
            evidence_ids=(evidence_id,),
        ))
        facts.append(StateFact(
            fact_id=f"MEMINIT:{pdg.function_name}:{node.id}",
            subject=target,
            predicate=Expr.unary("initialized", Expr.symbol(target)),
            condition=condition,
            modality=modality,
            provenance="pdg_field_write",
            confidence="partial",
            evidence_ids=(evidence_id,),
        ))
    return facts, effects


def extract_memory_states(
    sdg: SDG,
    *,
    function_names: Iterable[str] | None = None,
    max_functions: int = 24,
) -> tuple[list[StateFact], list[SemanticEffect]]:
    """Extract field-sensitive memory states for a bounded function set."""

    selected = (
        [
            pdg
            for name in function_names
            if (pdg := sdg.get_pdg(name)) is not None
        ][:max_functions]
        if function_names is not None
        else list(sdg.pdgs.values())[:max_functions]
    )
    facts: list[StateFact] = []
    effects: list[SemanticEffect] = []
    for pdg in selected:
        pdg_facts, pdg_effects = extract_function_memory_states(pdg)
        facts.extend(pdg_facts)
        effects.extend(pdg_effects)
    return facts, effects
