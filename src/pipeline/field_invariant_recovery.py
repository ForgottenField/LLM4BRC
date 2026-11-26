"""Conservative field-implication candidates for semantic solving."""

from __future__ import annotations

import re
from collections import defaultdict

from graph.pdg.models import SDG
from pipeline.semantic_facts import SemanticFact
from semantic.field_invariant_prover import prove_field_implication

_ASSIGN_RE = re.compile(
    r"^\s*(?P<lhs>[A-Za-z_]\w*)"
    r"(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*"
    r"\s*=\s*(?P<rhs>.+?)\s*;?\s*$"
)
_NONNULL_RE = re.compile(r"^(?:new\b|malloc\s*\(|calloc\s*\(|&)")
_NULL_RE = re.compile(r"^(?:nullptr|NULL|null|0)$")


def recover_field_implication_facts(
    sdg: SDG | None,
    *,
    max_candidates: int = 16,
) -> tuple[SemanticFact, ...]:
    if sdg is None:
        return ()
    guards: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    targets: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for pdg in sdg.pdgs.values():
        for node in pdg.nodes.values():
            match = _ASSIGN_RE.match(node.expression or "")
            if match is None:
                continue
            lhs = match.group("lhs").strip()
            rhs = match.group("rhs").strip()
            prefix = _field_prefix(lhs)
            if not prefix:
                continue
            if rhs.lower() == "true":
                guards[prefix].append((lhs, pdg.function_name, node.source_line))
            elif _NONNULL_RE.match(rhs) or _NULL_RE.match(rhs):
                targets[prefix].append((lhs, pdg.function_name, node.source_line))
    facts: list[SemanticFact] = []
    seen: set[tuple[str, str]] = set()
    for prefix in sorted(set(guards) & set(targets)):
        for guard, guard_function, guard_line in guards[prefix]:
            for target, target_function, _target_line in targets[prefix]:
                if guard == target or (guard, target) in seen:
                    continue
                seen.add((guard, target))
                proof = prove_field_implication(
                    sdg,
                    guard,
                    target,
                    closed_world=False,
                )
                if proof.status not in {"observed", "proven"}:
                    continue
                facts.append(SemanticFact(
                    fact_id=f"FIELD_INV{len(facts) + 1}",
                    kind="implication",
                    subject=target,
                    predicate=f"{guard} == true -> {target} != null",
                    expression=f"{guard} == true",
                    condition=f"{guard} == true",
                    payload={
                        "target": target,
                        "state": "non_null",
                        "guard": guard,
                        "proof_status": proof.status,
                        "proof_reason": proof.reason,
                        "target_writer": target_function,
                        "guard_writer": guard_function,
                    },
                    function_name="",
                    file=proof_file(sdg, guard_function),
                    line=guard_line,
                    provenance="field_invariant",
                    confidence=proof.status,
                ))
                if len(facts) >= max_candidates:
                    return tuple(facts)
    return tuple(facts)


def proof_file(sdg: SDG, function_name: str) -> str:
    pdg = sdg.get_pdg(function_name)
    return str(getattr(pdg, "source_file", "") or "") if pdg else ""


def _field_prefix(name: str) -> str:
    value = name.strip().rstrip("_")
    match = re.match(r"([a-z]+)", value)
    return match.group(1) if match else ""


__all__ = ["recover_field_implication_facts"]
