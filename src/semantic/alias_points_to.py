"""Conservative function-local alias and points-to facts from PDG assignments.

The analysis handles direct symbol assignment and address-of assignment.  It is
flow-insensitive within a function and therefore emits ``may`` aliases.  The
facts are intended as semantic evidence, not as a sound alias oracle.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from graph.pdg.models import FunctionPDG, SDG
from semantic.ir import AliasFact, PointsToFact


_ASSIGN_RE = re.compile(
    r"^\s*(?P<lhs>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*=\s*(?P<rhs>.+?)\s*;?\s*$"
)
_SYMBOL_RE = re.compile(
    r"^\s*&?\s*(?P<name>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*$"
)
_NEW_RE = re.compile(r"^\s*new(?:\s|\()")


class _DisjointSet:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, value: str) -> None:
        self.parent.setdefault(value, value)

    def find(self, value: str) -> str:
        self.add(value)
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        lroot = self.find(left)
        rroot = self.find(right)
        if lroot != rroot:
            self.parent[rroot] = lroot


@dataclass(frozen=True)
class FunctionAliasSummary:
    function: str
    alias_sets: tuple[tuple[str, ...], ...]
    aliases: tuple[AliasFact, ...]
    points_to: tuple[PointsToFact, ...]


def _normalize_symbol(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def _rhs_symbol(expression: str) -> str | None:
    match = _SYMBOL_RE.match(expression or "")
    return _normalize_symbol(match.group("name")) if match else None


def extract_function_aliases(pdg: FunctionPDG) -> FunctionAliasSummary:
    """Extract may-alias sets and simple points-to facts from one function."""

    dsu = _DisjointSet()
    aliases: list[AliasFact] = []
    points_to: list[PointsToFact] = []
    evidence_by_alias: dict[tuple[str, str], str] = {}

    for node in sorted(
        pdg.nodes.values(),
        key=lambda item: (item.source_line, item.source_col, item.id),
    ):
        if node.kind not in {"assign", "decl"} or not node.expression:
            continue
        match = _ASSIGN_RE.match(node.expression)
        if not match:
            continue
        lhs = _normalize_symbol(match.group("lhs"))
        rhs_text = match.group("rhs").strip()
        if not lhs:
            continue
        rhs = _rhs_symbol(rhs_text)
        evidence_id = f"EV:alias:{pdg.function_name}:{node.id}"
        if rhs is not None:
            dsu.union(lhs, rhs)
            key = tuple(sorted((lhs, rhs)))
            if key not in evidence_by_alias:
                evidence_by_alias[key] = evidence_id
                aliases.append(AliasFact(
                    alias_id=f"ALIAS:{pdg.function_name}:{node.id}",
                    left=lhs,
                    right=rhs,
                    function=pdg.function_name,
                    mode="may",
                    confidence="syntactic",
                    evidence_ids=(evidence_id,),
                ))
        if rhs_text.startswith("&") and rhs is not None:
            points_to.append(PointsToFact(
                points_to_id=f"PT:{pdg.function_name}:{node.id}",
                pointer=lhs,
                target=rhs,
                function=pdg.function_name,
                target_kind="address_of",
                confidence="syntactic",
            ))
        elif _NEW_RE.match(rhs_text):
            points_to.append(PointsToFact(
                points_to_id=f"PT:{pdg.function_name}:{node.id}",
                pointer=lhs,
                target=f"heap@{pdg.function_name}:{node.source_line}",
                function=pdg.function_name,
                target_kind="heap_allocation",
                confidence="syntactic",
            ))

    groups: dict[str, list[str]] = {}
    for symbol in sorted(dsu.parent):
        groups.setdefault(dsu.find(symbol), []).append(symbol)
    alias_sets = tuple(
        tuple(sorted(values))
        for values in sorted(groups.values(), key=lambda group: tuple(group))
        if len(values) > 1
    )
    return FunctionAliasSummary(
        function=pdg.function_name,
        alias_sets=alias_sets,
        aliases=tuple(aliases),
        points_to=tuple(points_to),
    )


def extract_alias_facts(
    sdg: SDG,
    *,
    function_names: Iterable[str] | None = None,
    max_functions: int = 24,
) -> tuple[list[AliasFact], list[PointsToFact]]:
    """Extract aliases and points-to facts for a bounded function set."""

    selected = (
        [
            pdg
            for name in function_names
            if (pdg := sdg.get_pdg(name)) is not None
        ][:max_functions]
        if function_names is not None
        else list(sdg.pdgs.values())[:max_functions]
    )
    aliases: list[AliasFact] = []
    points_to: list[PointsToFact] = []
    seen_alias: set[tuple[str, str, str]] = set()
    seen_points: set[tuple[str, str, str]] = set()
    for pdg in selected:
        summary = extract_function_aliases(pdg)
        for fact in summary.aliases:
            key = (fact.function, fact.left, fact.right)
            if key not in seen_alias:
                aliases.append(fact)
                seen_alias.add(key)
        for fact in summary.points_to:
            key = (fact.function, fact.pointer, fact.target)
            if key not in seen_points:
                points_to.append(fact)
                seen_points.add(key)
    return aliases, points_to
