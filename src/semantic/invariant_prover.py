"""Conservative proof helpers for callsite-scoped invariants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from common.literals import literal_text
from common.symbols import short_name
from graph.pdg.models import SDG
from semantic.ir import (
    Expr,
    GlobalInvariant,
    InvariantCoverage,
    InvariantScope,
)


@dataclass(frozen=True)
class InvariantProof:
    status: str
    total_sites: int
    analyzed_sites: int
    unresolved_sites: int
    invariant: GlobalInvariant | None = None
    reason: str = ""


def _selected_pdgs(
    sdg: SDG,
    function_names: Iterable[str] | None,
) -> list:
    if function_names is None:
        return list(sdg.pdgs.values())
    return [
        pdg
        for name in function_names
        if (pdg := sdg.get_pdg(name)) is not None
    ]


def prove_constant_argument_invariant(
    sdg: SDG,
    callee: str,
    argument_index: int,
    expected_literal: str,
    *,
    closed_world: bool,
    function_names: Iterable[str] | None = None,
) -> InvariantProof:
    """Prove or refute one constant-argument invariant candidate."""

    short = short_name(callee)
    total = 0
    analyzed = 0
    unresolved = 0
    refutations: list[str] = []
    for pdg in _selected_pdgs(sdg, function_names):
        for node in pdg.nodes.values():
            if not node.is_call or short_name(node.callee) != short:
                continue
            total += 1
            if argument_index >= len(node.actual_params):
                unresolved += 1
                continue
            actual = node.actual_params[argument_index]
            literal = literal_text(actual)
            if literal is None:
                unresolved += 1
                continue
            analyzed += 1
            if literal != expected_literal.strip():
                refutations.append(
                    f"{pdg.function_name}:{node.source_line} passes {literal}"
                )
    if refutations:
        return InvariantProof(
            status="refuted",
            total_sites=total,
            analyzed_sites=analyzed,
            unresolved_sites=unresolved,
            reason="; ".join(refutations[:3]),
        )
    if total == 0:
        return InvariantProof(
            status="unknown",
            total_sites=0,
            analyzed_sites=0,
            unresolved_sites=0,
            reason="no callsite was found",
        )
    if unresolved:
        return InvariantProof(
            status="observed",
            total_sites=total,
            analyzed_sites=analyzed,
            unresolved_sites=unresolved,
            reason="some callsite arguments remain unresolved",
        )
    confidence = "proven" if closed_world else "observed"
    invariant = GlobalInvariant(
        invariant_id=f"INV:arg:{short}:{argument_index}",
        kind="call_argument_domain",
        scope=InvariantScope(
            kind="call_sites",
            name=short,
            closed_world=closed_world,
        ),
        predicate=Expr.binary(
            "eq",
            Expr("arg", (short, argument_index)),
            Expr.const(expected_literal),
        ),
        assumptions=(
            "complete_link_target_scope",
            "all_call_arguments_resolved",
        ),
        coverage=InvariantCoverage(
            total_sites=total,
            analyzed_sites=analyzed,
            unresolved_sites=0,
            status=confidence,
        ),
        confidence=confidence,
    )
    return InvariantProof(
        status=confidence,
        total_sites=total,
        analyzed_sites=analyzed,
        unresolved_sites=0,
        invariant=invariant,
    )


def prove_api_family_usage(
    sdg: SDG,
    family_name: str,
    allowed_members: set[str],
    *,
    closed_world: bool,
    function_names: Iterable[str] | None = None,
) -> InvariantProof:
    """Check observed callee variants against one declared API family."""

    observed: set[str] = set()
    total = 0
    for pdg in _selected_pdgs(sdg, function_names):
        for node in pdg.nodes.values():
            if not node.is_call or not node.callee:
                continue
            short = short_name(node.callee)
            if short not in allowed_members:
                continue
            observed.add(short)
            total += 1
    if not observed:
        return InvariantProof(
            status="unknown",
            total_sites=0,
            analyzed_sites=0,
            unresolved_sites=0,
            reason="no declared family member was observed",
        )
    confidence = "proven" if closed_world else "observed"
    invariant = GlobalInvariant(
        invariant_id=f"INV:api_family:{family_name}",
        kind="api_family_usage",
        scope=InvariantScope(
            kind="api_family",
            name=family_name,
            closed_world=closed_world,
        ),
        predicate=Expr("in", (Expr("callee"), tuple(sorted(observed)))),
        assumptions=("all_observed_calls_are_in_declared_family",),
        coverage=InvariantCoverage(
            total_sites=total,
            analyzed_sites=total,
            unresolved_sites=0,
            status=confidence,
        ),
        confidence=confidence,
    )
    return InvariantProof(
        status=confidence,
        total_sites=total,
        analyzed_sites=total,
        unresolved_sites=0,
        invariant=invariant,
    )
