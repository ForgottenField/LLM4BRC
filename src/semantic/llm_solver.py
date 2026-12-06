"""Independent LLM-based solver for semantic proof obligations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from common.llm_response import parse_json_response_tolerant
from semantic.closure import render_semantic_context
from semantic.ir import (
    ProofObligation,
    SemanticContext,
)
from llm_client.base import LLMProvider, LLMRequest


SYSTEM_PROMPT = """You are a semantic proof judge for C/C++ static-analysis warnings.

You receive a typed semantic context and explicit proof obligations. Decide
each obligation using only the supplied facts, effects, contracts, ownership
effects, aliases, points-to facts, invariants, and missing-information notes.

Rules:
1. `holds` means the supplied evidence proves the required predicate.
2. `violated` means the supplied evidence proves its negation.
3. Missing aliases, unresolved callees, partial contracts, or observed-only
   invariants must produce `unknown`, not a guess.
4. Every non-unknown obligation must cite existing basis IDs.
5. Do not invent source facts, callers, API contracts, or ownership states.
6. Return JSON only.
"""


USER_PROMPT = """## Semantic Context
{context}

## Required Output
Return exactly one JSON object:

{{
  "obligations": [
    {{
      "obligation_id": "OBL:...",
      "status": "holds | violated | unknown",
      "reason": "concise evidence-based reason",
      "basis_ids": ["existing fact/effect/contract/invariant ID"],
      "missing_information": ["specific missing fact if unknown"]
    }}
  ],
  "missing_information": ["context-level gaps"]
}}
"""


@dataclass(frozen=True)
class SemanticObligationVerdict:
    obligation_id: str
    status: str
    reason: str = ""
    basis_ids: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "obligation_id": self.obligation_id,
            "status": self.status,
            "reason": self.reason,
            "basis_ids": list(self.basis_ids),
            "missing_information": list(self.missing_information),
        }


@dataclass
class SemanticLLMVerdict:
    overall: str
    obligations: list[SemanticObligationVerdict] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    raw_response: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "overall": self.overall,
            "obligations": [item.to_dict() for item in self.obligations],
            "missing_information": list(self.missing_information),
            "raw_response": self.raw_response,
        }


def _known_ids(context: SemanticContext) -> set[str]:
    known: set[str] = set()
    known.update(item.evidence_id for item in context.evidence)
    known.update(item.fact_id for item in context.facts)
    known.update(item.effect_id for item in context.effects)
    known.update(item.contract_id for item in context.contracts)
    for contract in context.contracts:
        for exit_item in contract.exits:
            known.add(exit_item.exit_id)
            known.update(effect.effect_id for effect in exit_item.effects)
            known.update(fact.fact_id for fact in exit_item.facts)
    known.update(item.effect_id for item in context.ownership_effects)
    known.update(item.alias_id for item in context.alias_facts)
    known.update(item.points_to_id for item in context.points_to_facts)
    known.update(item.invariant_id for item in context.invariants)
    known.update(item.obligation_id for item in context.obligations)
    return known


def _normalize_verdict(
    item: dict,
    obligations: dict[str, ProofObligation],
    known_ids: set[str],
) -> SemanticObligationVerdict:
    obligation_id = str(item.get("obligation_id") or "")
    if obligation_id not in obligations:
        obligation_id = ""
    status = str(item.get("status") or "unknown").lower()
    if status not in {"holds", "violated", "unknown"}:
        status = "unknown"
    basis = tuple(str(value) for value in (item.get("basis_ids") or []))
    valid_basis = tuple(value for value in basis if value in known_ids)
    reason = str(item.get("reason") or "")
    missing = tuple(
        str(value) for value in (item.get("missing_information") or [])
    )
    if status != "unknown" and not valid_basis:
        status = "unknown"
        reason = "non-unknown verdict had no valid semantic evidence"
        missing = (*missing, "valid basis_ids")
    return SemanticObligationVerdict(
        obligation_id=obligation_id,
        status=status,
        reason=reason,
        basis_ids=valid_basis,
        missing_information=missing,
    )


class SemanticLLMSolver:
    """Call an LLM once to adjudicate the semantic proof obligations."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        model: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout: float | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout

    def solve(
        self,
        context: SemanticContext,
        obligations: Iterable[ProofObligation] | None = None,
    ) -> SemanticLLMVerdict:
        selected = list(obligations or context.obligations)
        if not selected:
            return SemanticLLMVerdict(
                overall="unknown",
                missing_information=["no proof obligation was provided"],
            )
        original = context.obligations
        context.obligations = selected
        try:
            prompt = USER_PROMPT.format(
                context=render_semantic_context(context),
            )
        finally:
            context.obligations = original

        response = self._provider.send(LLMRequest(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            timeout=self._timeout,
        ))
        if response.finish_reason in {"length", "max_tokens"}:
            return SemanticLLMVerdict(
                overall="unknown",
                missing_information=["LLM response was truncated"],
                raw_response=response.content,
            )
        try:
            payload = parse_json_response_tolerant(
                response.content,
                "semantic_llm_solve",
            )
        except RuntimeError as exc:
            return SemanticLLMVerdict(
                overall="unknown",
                missing_information=[str(exc)],
                raw_response=response.content,
            )

        by_id = {item.obligation_id: item for item in selected}
        known = _known_ids(context)
        verdicts = [
            _normalize_verdict(item, by_id, known)
            for item in payload.get("obligations", [])
            if isinstance(item, dict)
        ]
        seen = {item.obligation_id for item in verdicts if item.obligation_id}
        for obligation in selected:
            if obligation.obligation_id not in seen:
                verdicts.append(SemanticObligationVerdict(
                    obligation_id=obligation.obligation_id,
                    status="unknown",
                    reason="LLM did not return a verdict for this obligation",
                    missing_information=("missing LLM verdict",),
                ))

        statuses = {item.status for item in verdicts}
        if "violated" in statuses:
            overall = "bug"
        elif statuses == {"holds"}:
            overall = "safe"
        else:
            overall = "unknown"
        return SemanticLLMVerdict(
            overall=overall,
            obligations=verdicts,
            missing_information=[
                str(item) for item in payload.get("missing_information", [])
            ],
            raw_response=response.content,
        )
