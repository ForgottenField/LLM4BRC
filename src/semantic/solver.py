"""Small deterministic checker for semantic proof obligations.

This is not an SMT replacement.  It discharges only obligations whose evidence
is already explicit in the semantic IR and returns ``unknown`` otherwise.
"""

from __future__ import annotations

from semantic.ir import (
    ProofObligation,
    SemanticContext,
    VerificationResult,
)


def _matches(required, candidate) -> bool:
    return required.to_dict() == candidate.to_dict()


def verify_obligation(
    context: SemanticContext,
    obligation: ProofObligation,
) -> VerificationResult:
    """Check one obligation against facts, effects, and invariants."""

    required = obligation.required

    for invariant in context.invariants:
        if _matches(required, invariant.predicate):
            return VerificationResult(
                status="holds",
                reason=f"matched invariant {invariant.invariant_id}",
                basis_ids=(invariant.invariant_id, *invariant.evidence_ids),
            )

    for fact in context.facts:
        if _matches(required, fact.predicate) and fact.modality == "must":
            return VerificationResult(
                status="holds",
                reason=f"matched report/source fact {fact.fact_id}",
                basis_ids=(fact.fact_id, *fact.evidence_ids),
            )

    target = obligation.subject
    if required.op == "initialized":
        writes = [
            effect for effect in context.effects
            if effect.target == target
            and effect.kind in {"initialize", "write"}
        ]
        mandatory = [
            effect for effect in writes
            if effect.modality == "must" and effect.condition is None
        ]
        if mandatory:
            return VerificationResult(
                status="holds",
                reason=f"unconditional initializing write for {target}",
                basis_ids=tuple(
                    effect.effect_id for effect in mandatory
                ),
            )
        if writes:
            return VerificationResult(
                status="unknown",
                reason=f"only conditional or may-write effects exist for {target}",
                basis_ids=tuple(effect.effect_id for effect in writes),
            )

    if required.op == "nonnull":
        for fact in context.facts:
            if fact.subject != target:
                continue
            rendered = fact.predicate.render()
            if rendered in {f"{target} == NULL", "null(" + target + ")"}:
                return VerificationResult(
                    status="violated",
                    reason=f"{target} is explicitly null on the reported path",
                    basis_ids=(fact.fact_id,),
                )

    if required.op in {"freed", "allocated"}:
        kind = required.op
        for effect in context.effects:
            if effect.target == target and effect.kind == kind:
                return VerificationResult(
                    status="holds",
                    reason=f"matched {kind} effect",
                    basis_ids=(effect.effect_id,),
                )

    if required.op == "owned_by":
        for effect in context.ownership_effects:
            if effect.argument == target and "owned_by" in effect.after_success:
                return VerificationResult(
                    status="holds",
                    reason=f"matched ownership effect {effect.effect_id}",
                    basis_ids=(effect.effect_id,),
                )

    return VerificationResult(
        status="unknown",
        reason="no decisive semantic evidence for the obligation",
    )


def solve_semantic_context(context: SemanticContext) -> list[VerificationResult]:
    """Resolve every obligation and store the results on the context."""

    results = [
        verify_obligation(context, obligation)
        for obligation in context.obligations
    ]
    context.results = results
    return results
