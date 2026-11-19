"""Adapters from legacy report constraints to the typed semantic IR."""

from __future__ import annotations

from semantic.ir import (
    Evidence,
    Expr,
    SemanticContext,
    SemanticEffect,
    SourceRef,
    StateFact,
)


def _predicate(subject: str, operator: str, value: str) -> Expr:
    op = {
        "==": "eq",
        "!=": "neq",
        "<": "lt",
        "<=": "le",
        ">": "gt",
        ">=": "ge",
    }.get(operator, operator)
    return Expr.binary(op, Expr.symbol(subject), Expr.const(value))


def merge_legacy_constraints(
    context: SemanticContext,
    bundle,
) -> SemanticContext:
    """Append legacy report facts/effects/evidence to the semantic context."""

    existing_facts = {item.fact_id for item in context.facts}
    existing_effects = {item.effect_id for item in context.effects}
    existing_evidence = {item.evidence_id for item in context.evidence}

    for item in bundle.evidence:
        if item.evidence_id in existing_evidence:
            continue
        context.evidence.append(Evidence(
            evidence_id=item.evidence_id,
            kind=item.kind,
            source=SourceRef(
                file=item.source_file,
                line=item.source_line,
            ),
            text=item.text,
            provenance=getattr(item, "provenance", "source"),
        ))
        existing_evidence.add(item.evidence_id)

    for item in bundle.facts:
        if item.fact_id in existing_facts:
            continue
        context.facts.append(StateFact(
            fact_id=item.fact_id,
            subject=item.subject,
            predicate=_predicate(
                item.subject,
                item.operator,
                item.value,
            ),
            condition=None,
            modality="must",
            provenance=item.provenance,
            confidence="report_explicit"
            if item.provenance == "report_explicit"
            else "partial",
            evidence_ids=(),
        ))
        existing_facts.add(item.fact_id)

    for item in bundle.effects:
        if item.effect_id in existing_effects:
            continue
        condition = (
            Expr.symbol(item.condition)
            if item.condition and item.condition != "unconditional"
            else None
        )
        context.effects.append(SemanticEffect(
            effect_id=item.effect_id,
            kind="write",
            target=item.subject,
            condition=condition,
            modality="may" if condition is not None else "must",
            write_mode="unknown",
            value=item.value,
            provenance=getattr(item, "provenance", "source_effect"),
            confidence="partial",
            evidence_ids=(),
        ))
        existing_effects.add(item.effect_id)
    return context
