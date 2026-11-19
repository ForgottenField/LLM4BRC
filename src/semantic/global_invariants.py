"""Mine conservative repository-level invariants as typed semantic facts.

The current implementation is intentionally conservative:

* constant-argument invariants require every observed call to agree;
* API-family invariants require every observed callee to be in the declared
  family;
* field implications are lifted only from the existing project constraint
  miner;
* observed results remain ``observed`` unless the caller marks the scope as
  closed-world.

No invariant is upgraded to ``proven`` because a source-tree scan found no
counterexample.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from graph.pdg.models import SDG
from common.literals import literal_text
from common.symbols import short_name
from semantic.ir import (
    Expr,
    GlobalInvariant,
    InvariantCoverage,
    InvariantScope,
)


@dataclass(frozen=True)
class ApiFamilySpec:
    """A named API family whose observed variants can form an invariant."""

    name: str
    members: frozenset[str]
    closed_world: bool = False


def mine_constant_argument_invariants(
    sdg: SDG,
    *,
    min_calls: int = 2,
    target_callees: set[str] | None = None,
    function_names: Iterable[str] | None = None,
    closed_world: bool = False,
) -> list[GlobalInvariant]:
    """Mine ``all calls pass literal X at argument N`` invariants."""

    grouped: dict[tuple[str, int], list[str]] = {}
    unresolved: dict[tuple[str, int], int] = {}
    callee_names: dict[str, str] = {}
    selected = (
        [pdg for name in function_names if (pdg := sdg.get_pdg(name)) is not None]
        if function_names is not None
        else list(sdg.pdgs.values())
    )
    for pdg in selected:
        for node in pdg.nodes.values():
            if not node.is_call or not node.callee:
                continue
            short = short_name(node.callee)
            if target_callees and short not in target_callees:
                continue
            callee_names[short] = node.callee
            for index, argument in enumerate(node.actual_params):
                key = (short, index)
                literal = literal_text(argument)
                if literal is None:
                    unresolved[key] = unresolved.get(key, 0) + 1
                    continue
                grouped.setdefault(key, []).append(literal)

    invariants: list[GlobalInvariant] = []
    for (short, index), values in sorted(grouped.items()):
        if (
            len(values) < min_calls
            or unresolved.get((short, index), 0) > 0
            or len(set(values)) != 1
        ):
            continue
        literal = values[0]
        invariants.append(GlobalInvariant(
            invariant_id=f"INV:arg:{short}:{index}",
            kind="call_argument_domain",
            scope=InvariantScope(
                kind="call_sites",
                name=short,
                closed_world=closed_world,
                function=callee_names.get(short, short),
            ),
            predicate=Expr.binary(
                "eq",
                Expr("arg", (short, index)),
                Expr.const(literal),
            ),
            assumptions=("all_observed_argument_values_agree",),
            coverage=InvariantCoverage(
                total_sites=len(values),
                analyzed_sites=len(values),
                unresolved_sites=0,
                status="proven" if closed_world else "observed",
            ),
            confidence="proven" if closed_world else "observed",
        ))
    return invariants


def mine_api_family_invariants(
    sdg: SDG,
    families: Iterable[ApiFamilySpec],
    *,
    function_names: Iterable[str] | None = None,
) -> list[GlobalInvariant]:
    """Mine invariants over the set of API variants actually called."""

    observed: dict[str, list[str]] = {}
    selected = (
        [pdg for name in function_names if (pdg := sdg.get_pdg(name)) is not None]
        if function_names is not None
        else list(sdg.pdgs.values())
    )
    for pdg in selected:
        for node in pdg.nodes.values():
            if node.is_call and node.callee:
                observed.setdefault(short_name(node.callee), []).append(
                    pdg.function_name,
                )

    invariants: list[GlobalInvariant] = []
    for family in families:
        calls = [
            callee
            for callee in observed
            if callee in family.members
        ]
        if not calls or not set(calls) <= set(family.members):
            continue
        invariants.append(GlobalInvariant(
            invariant_id=f"INV:api_family:{family.name}",
            kind="api_family_usage",
            scope=InvariantScope(
                kind="api_family",
                name=family.name,
                closed_world=family.closed_world,
            ),
            predicate=Expr("in", (Expr("callee"), tuple(sorted(calls)))),
            assumptions=("only_declared_family_members_are_observed",),
            coverage=InvariantCoverage(
                total_sites=len(calls),
                analyzed_sites=len(calls),
                unresolved_sites=0,
                status="proven" if family.closed_world else "observed",
            ),
            confidence="proven" if family.closed_world else "observed",
        ))
    return invariants


def invariants_from_project_constraints(
    project_constraints,
) -> list[GlobalInvariant]:
    """Lift constructor and field-consistency facts into semantic invariants."""

    if project_constraints is None:
        return []
    invariants: list[GlobalInvariant] = []
    for item in getattr(project_constraints, "invariants", ()):
        field = getattr(item, "field_name", "")
        value = getattr(item, "initial_value", "")
        class_name = getattr(item, "class_name", "")
        if not field:
            continue
        sources = list(getattr(item, "sources", ()) or ())
        scope_name = (
            class_name
            or (
                Path(sources[0].file).stem
                if sources and getattr(sources[0], "file", "")
                else "constructor_scope"
            )
        )
        condition = Expr(
            "symbol",
            (getattr(item, "condition", "") or "constructor",),
        ) if getattr(item, "is_conditional", False) else None
        invariants.append(GlobalInvariant(
            invariant_id=f"INV:ctor:{class_name}:{field}",
            kind="constructor_state",
            scope=InvariantScope(
                kind="object_state",
                name=scope_name,
                object_type=class_name,
                closed_world=False,
            ),
            predicate=Expr.binary(
                "eq",
                Expr.symbol(f"{class_name}::{field}" if class_name else field),
                Expr.const(value),
            ),
            assumptions=(
                (condition.render(),)
                if condition is not None
                else ("normal_construction",)
            ),
            coverage=InvariantCoverage(status="partial"),
            confidence=getattr(item, "confidence", "partial"),
        ))

    for item in getattr(project_constraints, "consistency_rules", ()):
        fields = tuple(getattr(item, "fields", ()) or ())
        description = getattr(item, "description", "")
        if len(fields) < 2 or "⇒" not in description:
            continue
        guard, target = fields[0], fields[1]
        invariants.append(GlobalInvariant(
            invariant_id=f"INV:field:{guard}:{target}",
            kind="field_implication",
            scope=InvariantScope(
                kind="object_state",
                name=",".join(fields),
                object_type="",
                closed_world=False,
            ),
            predicate=Expr.binary(
                "implies",
                Expr.binary("eq", Expr.symbol(guard), Expr.const(True)),
                Expr.unary("nonnull", Expr.symbol(target)),
            ),
            assumptions=("all_field_writers_preserve_the_relation",),
            coverage=InvariantCoverage(status="partial"),
            confidence=getattr(item, "confidence", "partial"),
        ))
    return invariants


def extract_global_invariants(
    sdg: SDG,
    *,
    project_constraints=None,
    api_families: Iterable[ApiFamilySpec] | None = None,
    target_callees: set[str] | None = None,
    function_names: Iterable[str] | None = None,
    min_calls: int = 2,
) -> list[GlobalInvariant]:
    """Run all conservative invariant miners and deduplicate by id."""

    invariants = [
        *invariants_from_project_constraints(project_constraints),
        *mine_constant_argument_invariants(
            sdg,
            min_calls=min_calls,
            target_callees=target_callees,
            function_names=function_names,
        ),
        *mine_api_family_invariants(
            sdg,
            api_families or (),
            function_names=function_names,
        ),
    ]
    deduped: dict[str, GlobalInvariant] = {}
    for invariant in invariants:
        deduped.setdefault(invariant.invariant_id, invariant)
    return list(deduped.values())
