"""Conservative field-implication checks over observed writer functions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import re

from graph.pdg.models import SDG
from semantic.ir import (
    Expr,
    GlobalInvariant,
    InvariantCoverage,
    InvariantScope,
)


@dataclass(frozen=True)
class FieldInvariantProof:
    status: str
    guard_field: str
    target_field: str
    guard_writes: int
    target_writes: int
    unresolved_writes: int
    invariant: GlobalInvariant | None = None
    reason: str = ""


_ASSIGN_RE = re.compile(
    r"^\s*(?P<lhs>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*=\s*(?P<rhs>.+?)\s*;?\s*$"
)
_NULL_RE = re.compile(r"^(?:nullptr|NULL|0)$")
_NONNULL_RE = re.compile(r"^(?:new\b|malloc\s*\(|calloc\s*\(|&)")


def _short(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def _selected_pdgs(sdg: SDG, function_names: Iterable[str] | None) -> list:
    if function_names is None:
        return list(sdg.pdgs.values())
    return [
        pdg
        for name in function_names
        if (pdg := sdg.get_pdg(name)) is not None
    ]


def prove_field_implication(
    sdg: SDG,
    guard_field: str,
    target_field: str,
    *,
    closed_world: bool,
    target_initially_nonnull: bool = False,
    function_names: Iterable[str] | None = None,
) -> FieldInvariantProof:
    """Check ``guard == true -> target != null`` over observed writes.

    This verifier is intentionally conservative.  It can refute a null target
    write under a true guard, but it upgrades the candidate to ``proven`` only
    when the caller declares closed-world scope and all guard writes have a
    matching non-null target establishment.
    """

    guard = _short(guard_field)
    target = _short(target_field)
    guard_writes = 0
    target_writes = 0
    unresolved = 0
    supported_true_writes = 0
    refutations: list[str] = []

    for pdg in _selected_pdgs(sdg, function_names):
        target_assignments: list[tuple[int, str]] = []
        for node in pdg.nodes.values():
            match = _ASSIGN_RE.match(node.expression or "")
            if not match:
                continue
            lhs = _short(match.group("lhs"))
            rhs = match.group("rhs").strip()
            if lhs == target or node.variable == target:
                target_writes += 1
                target_assignments.append((node.source_line, rhs))
        for node in pdg.nodes.values():
            match = _ASSIGN_RE.match(node.expression or "")
            if not match:
                continue
            lhs = _short(match.group("lhs"))
            rhs = match.group("rhs").strip()
            if lhs != guard and node.variable != guard:
                continue
            guard_writes += 1
            if rhs.lower() != "true":
                continue
            prior_target = [
                value for line, value in target_assignments
                if line <= node.source_line
            ]
            if any(_NULL_RE.match(value) for value in prior_target[-1:]):
                refutations.append(
                    f"{pdg.function_name}:{node.source_line} sets {guard}=true "
                    f"after `{target}` was nullified"
                )
                continue
            if any(_NONNULL_RE.match(value) for value in prior_target):
                supported_true_writes += 1
                continue
            if target_initially_nonnull:
                supported_true_writes += 1
            else:
                unresolved += 1

    if refutations:
        return FieldInvariantProof(
            status="refuted",
            guard_field=guard,
            target_field=target,
            guard_writes=guard_writes,
            target_writes=target_writes,
            unresolved_writes=unresolved,
            reason="; ".join(refutations[:3]),
        )
    if guard_writes == 0:
        return FieldInvariantProof(
            status="unknown",
            guard_field=guard,
            target_field=target,
            guard_writes=0,
            target_writes=target_writes,
            unresolved_writes=unresolved,
            reason="no write to the guard field was found",
        )
    if unresolved or not closed_world:
        return FieldInvariantProof(
            status="observed",
            guard_field=guard,
            target_field=target,
            guard_writes=guard_writes,
            target_writes=target_writes,
            unresolved_writes=unresolved,
            reason=(
                "scope is not closed-world or some true-guard writes have no "
                "proven non-null target establishment"
            ),
        )
    invariant = GlobalInvariant(
        invariant_id=f"INV:field:{guard}:{target}",
        kind="field_implication",
        scope=InvariantScope(
            kind="object_state",
            name=f"{guard}->{target}",
            closed_world=True,
        ),
        predicate=Expr.binary(
            "implies",
            Expr.binary("eq", Expr.symbol(guard), Expr.const(True)),
            Expr.unary("nonnull", Expr.symbol(target)),
        ),
        assumptions=("all_field_writers_checked",),
        coverage=InvariantCoverage(
            total_sites=guard_writes + target_writes,
            analyzed_sites=guard_writes + target_writes,
            unresolved_sites=0,
            status="proven",
        ),
        confidence="proven",
    )
    return FieldInvariantProof(
        status="proven",
        guard_field=guard,
        target_field=target,
        guard_writes=guard_writes,
        target_writes=target_writes,
        unresolved_writes=0,
        invariant=invariant,
        reason=f"{supported_true_writes} true-guard writes preserve the relation",
    )
