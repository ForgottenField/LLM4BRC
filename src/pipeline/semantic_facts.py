"""Typed semantic facts and their lowering to usable constraints."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from graph.pdg.models import SDG
from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
    SemanticDependencyNode,
)

_ALIAS_ASSIGN_RE = re.compile(
    r"^\s*(?P<left>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*=\s*&?\s*"
    r"(?P<right>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*;?\s*$"
)
_EXCLUDED_ALIAS_RHS = frozenset({
    "new", "delete", "null", "nullptr", "NULL", "true", "false",
})


@dataclass(frozen=True)
class SemanticFact:
    """One source-grounded semantic claim.

    Facts are intentionally lower-level than constraints. A fact records what a
    source behavior establishes; a constraint records how that knowledge should
    be used during path reasoning.
    """

    fact_id: str
    kind: str
    subject: str
    predicate: str
    expression: str = ""
    condition: str = ""
    modality: str = "must"
    payload: dict[str, Any] = field(default_factory=dict)
    function_name: str = ""
    file: str = ""
    line: int = 0
    dependency_node_ids: tuple[str, ...] = ()
    source_text: str = ""
    provenance: str = "source"
    confidence: str = "syntactic"
    temporal_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "kind": self.kind,
            "subject": self.subject,
            "predicate": self.predicate,
            "expression": self.expression,
            "condition": self.condition or None,
            "modality": self.modality,
            "payload": dict(self.payload),
            "function_name": self.function_name or None,
            "file": self.file,
            "line": self.line,
            "dependency_node_ids": list(self.dependency_node_ids),
            "source_text": self.source_text,
            "provenance": self.provenance,
            "confidence": self.confidence,
            "temporal_index": self.temporal_index,
        }


@dataclass(frozen=True)
class SemanticFactSet:
    """Deterministic and candidate semantic facts for one report."""

    facts: tuple[SemanticFact, ...] = ()
    diagnostics: tuple[str, ...] = ()
    rejected_facts: tuple[dict[str, Any], ...] = ()
    normalization_stats: dict[str, int] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for fact in self.facts:
            counts[fact.kind] = counts.get(fact.kind, 0) + 1
        return dict(sorted(counts.items()))

    def candidate_facts(self) -> tuple[SemanticFact, ...]:
        return tuple(
            fact for fact in self.facts
            if fact.provenance == "llm_candidate"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_count": len(self.facts),
            "fact_counts": self.counts(),
            "candidate_count": len(self.candidate_facts()),
            "facts": [fact.to_dict() for fact in self.facts],
            "diagnostics": list(self.diagnostics),
            "rejected_facts": list(self.rejected_facts),
            "normalization_stats": dict(self.normalization_stats),
        }


@dataclass(frozen=True)
class SemanticConstraint:
    """One typed constraint lowered from one or more semantic facts."""

    constraint_id: str
    kind: str
    subject: str
    expression: str
    summary: dict[str, Any]
    function_name: str
    file: str
    line: int
    function_role: str
    path_related: bool = False
    confidence: str = "syntactic"
    fact_ids: tuple[str, ...] = ()
    provenance: str = "source"

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "kind": self.kind,
            "subject": self.subject,
            "expression": self.expression,
            "summary": dict(self.summary),
            "function_name": self.function_name,
            "file": self.file,
            "line": self.line,
            "function_role": self.function_role,
            "path_related": self.path_related,
            "confidence": self.confidence,
            "fact_ids": list(self.fact_ids),
            "provenance": self.provenance,
        }

    def render(self) -> str:
        if self.kind == "finite_domain":
            values = ", ".join(
                str(value) for value in self.summary.get("domain", ())
            )
            return f"finite_domain({self.subject}) = {{{values}}}"
        if self.kind == "numeric_bound":
            return (
                f"{self.subject} {self.summary.get('operator', '?')} "
                f"{self.summary.get('bound', '?')}"
            )
        if self.kind == "nullability":
            return (
                f"{self.expression}: true -> "
                f"{self.summary.get('true_state', 'unknown')}, false -> "
                f"{self.summary.get('false_state', 'unknown')}"
            )
        if self.kind == "state_implication":
            return (
                f"{self.summary.get('when', self.expression)} -> "
                f"{self.summary.get('target', '?')} "
                f"{self.summary.get('state', 'unknown')}"
            )
        if self.kind == "guard_effect":
            continuation = "true" if self.summary.get(
                "continuation_truth"
            ) else "false"
            return (
                f"continuing after guard block "
                f"{self.summary.get('activation_block', '?')} requires "
                f"{self.expression} to be {continuation}"
            )
        if self.kind == "call_effect":
            return (
                f"after {self.summary.get('callee', '?')}: "
                f"{self.expression}"
            )
        if self.kind == "state_effect":
            return (
                f"{self.summary.get('container', '?')}."
                f"{self.summary.get('operation', '?')}"
                f"({self.summary.get('key', '')})"
            )
        if self.kind == "return_contract":
            return (
                f"{self.summary.get('callee', '?')} always returns "
                f"{self.summary.get('returns', '?')}"
            )
        if self.kind == "object_invariant":
            return self.expression
        if self.kind == "alias":
            return f"alias({self.subject}, {self.summary.get('target', '?')})"
        if self.kind == "function_side_effect":
            access = str(self.summary.get("memory_access") or "")
            if access:
                reads = ", ".join(
                    str(item)
                    for item in self.summary.get("memory_reads") or ()
                ) or "-"
                writes = ", ".join(
                    str(item)
                    for item in self.summary.get("memory_writes") or ()
                ) or "-"
                return (
                    f"{self.summary.get('callee', '?')} "
                    f"memory_access={access} reads={reads} writes={writes}"
                )
            return (
                f"{self.summary.get('callee', '?')} may modify "
                f"{self.subject}"
            )
        if self.kind == "object_lifecycle":
            return (
                f"lifecycle({self.subject}) = "
                f"{self.summary.get('action', '?')}"
            )
        if self.kind == "temporal_order":
            return (
                f"{self.summary.get('before', '?')} precedes "
                f"{self.summary.get('after', '?')}"
            )
        if self.kind == "call_contract":
            return f"{self.summary.get('callee', '?')} contract: {self.expression}"
        return self.expression


def facts_from_dependency_set(
    dependency_set: BugRelevantSemanticDependencySet,
    sdg: SDG | None,
) -> SemanticFactSet:
    """Extract deterministic facts directly represented by the dependency set."""
    facts: list[SemanticFact] = []
    index = 1

    def add(
        kind: str,
        subject: str,
        predicate: str,
        *,
        expression: str = "",
        condition: str = "",
        payload: dict[str, Any] | None = None,
        node: SemanticDependencyNode | None = None,
        dependency_node_ids: tuple[str, ...] = (),
        modality: str = "must",
        confidence: str = "syntactic",
    ) -> None:
        nonlocal index
        facts.append(SemanticFact(
            fact_id=f"SF{index}",
            kind=kind,
            subject=subject,
            predicate=predicate,
            expression=expression,
            condition=condition,
            modality=modality,
            payload=dict(payload or {}),
            function_name=node.function_name if node else "",
            file=node.file if node else "",
            line=node.line if node else 0,
            dependency_node_ids=dependency_node_ids,
            source_text=node.expression if node else "",
            provenance="dependency",
            confidence=confidence,
        ))
        index += 1

    for node in dependency_set.nodes:
        if node.lifecycle_action:
            add(
                "lifecycle",
                node.variables[0] if node.variables else node.expression,
                f"lifecycle({node.variables[0] if node.variables else 'object'},"
                f"{node.lifecycle_action})",
                expression=node.expression,
                payload={"action": node.lifecycle_action},
                node=node,
                dependency_node_ids=(node.node_id,),
            )
        if node.kind == "definition":
            match = _ALIAS_ASSIGN_RE.match(node.expression or "")
            if match:
                right = re.sub(r"\s+", "", match.group("right"))
                if right not in _EXCLUDED_ALIAS_RHS:
                    add(
                        "alias",
                        re.sub(r"\s+", "", match.group("left")),
                        f"alias({match.group('left')},{right})",
                        expression=node.expression,
                        payload={"target": right},
                        node=node,
                        dependency_node_ids=(node.node_id,),
                        modality="may",
                    )

    nodes_by_id = {node.node_id: node for node in dependency_set.nodes}
    for edge in dependency_set.edges:
        if edge.kind != "temporal_order":
            continue
        before = nodes_by_id.get(edge.source_id)
        after = nodes_by_id.get(edge.target_id)
        if before is None or after is None:
            continue
        add(
            "temporal",
            edge.variable,
            (
                f"precedes({before.node_id},{after.node_id})"
            ),
            expression=f"{before.expression} before {after.expression}",
            payload={
                "before": before.node_id,
                "after": after.node_id,
            },
            node=after,
            dependency_node_ids=(before.node_id, after.node_id),
        )

    for unresolved in dependency_set.unresolved_calls:
        add(
            "unresolved_call",
            str(unresolved.get("callee", "")),
            f"unresolved_call({unresolved.get('callee', '')})",
            expression=str(unresolved.get("file", "")),
            payload=dict(unresolved),
            confidence="unknown",
        )

    if sdg is not None:
        for node in dependency_set.nodes:
            if node.kind != "call":
                continue
            contracts = _call_contract_facts(node, dependency_set, sdg)
            facts.extend(contracts)
            index += len(contracts)
            effects = _call_effect_facts(node, dependency_set, sdg)
            facts.extend(effects)
            index += len(effects)

    return SemanticFactSet(
        facts=tuple(_deduplicate_facts(facts)),
        diagnostics=dependency_set.diagnostics,
    )


def lower_semantic_facts(
    facts: Iterable[SemanticFact],
    *,
    constraint_offset: int = 0,
    path_lines: set[int] | None = None,
    relevant_variables: Iterable[str] = (),
) -> list[SemanticConstraint]:
    """Lower facts into constraints, preserving fact provenance."""
    del relevant_variables
    path_lines = path_lines or set()
    constraints: list[SemanticConstraint] = []
    kind_map = {
        "value_domain": "finite_domain",
        "numeric_relation": "numeric_bound",
        "nullability": "nullability",
        "implication": "state_implication",
        "alias": "alias",
        "memory_effect": "function_side_effect",
        "lifecycle": "object_lifecycle",
        "temporal": "temporal_order",
        "call_contract": "call_contract",
        "guard_effect": "guard_effect",
        "call_effect": "call_effect",
        "state_effect": "state_effect",
        "return_contract": "return_contract",
        "object_invariant": "object_invariant",
    }
    for fact in facts:
        kind = kind_map.get(fact.kind)
        if kind is None:
            continue
        constraints.append(SemanticConstraint(
            constraint_id=f"SC{constraint_offset + len(constraints) + 1}",
            kind=kind,
            subject=fact.subject,
            expression=fact.expression or fact.predicate,
            summary=dict(fact.payload),
            function_name=fact.function_name,
            file=fact.file,
            line=fact.line,
            function_role=(
                "candidate"
                if fact.provenance == "llm_candidate"
                else "dependency"
            ),
            path_related=fact.line in path_lines,
            confidence=fact.confidence,
            fact_ids=(fact.fact_id,),
            provenance=fact.provenance,
        ))
    return constraints


def _call_contract_facts(
    node: SemanticDependencyNode,
    dependency_set: BugRelevantSemanticDependencySet,
    sdg: SDG,
) -> list[SemanticFact]:
    callgraph = getattr(sdg, "callgraph", None)
    if callgraph is None:
        return []
    facts: list[SemanticFact] = []
    for site in callgraph.calls_by_caller.get(node.function_name, ()):
        if site.line != node.line:
            continue
        callee = sdg.get_pdg(site.callee)
        if callee is None:
            continue
        relevant = set(dependency_set.variables_for_function(node.function_name))
        if not relevant:
            continue
        facts.append(SemanticFact(
            fact_id="pending",
            kind="call_contract",
            subject=site.callee,
            predicate=(
                f"inputs={callee.summary.input_variables};"
                f"outputs={callee.summary.output_variables}"
            ),
            expression=node.expression,
            payload={
                "callee": site.callee,
                "inputs": list(callee.summary.input_variables),
                "outputs": list(callee.summary.output_variables),
            },
            function_name=node.function_name,
            file=node.file,
            line=node.line,
            dependency_node_ids=(node.node_id,),
            source_text=node.expression,
            provenance="dependency",
            confidence="summary",
        ))
    return facts


def _call_effect_facts(
    node: SemanticDependencyNode,
    dependency_set: BugRelevantSemanticDependencySet,
    sdg: SDG,
) -> list[SemanticFact]:
    relevant = set(dependency_set.variables_for_function(node.function_name))
    facts: list[SemanticFact] = []
    for variable in node.variables:
        if not relevant or not any(_matches(variable, item) for item in relevant):
            continue
        facts.append(SemanticFact(
            fact_id="pending",
            kind="memory_effect",
            subject=variable,
            predicate=f"may_write({variable})",
            expression=node.expression,
            payload={
                "callee": node.expression,
                "effect": "may_write_through_call",
            },
            function_name=node.function_name,
            file=node.file,
            line=node.line,
            dependency_node_ids=(node.node_id,),
            source_text=node.expression,
            provenance="dependency",
            confidence="syntactic",
        ))
    return facts


def _deduplicate_facts(facts: Iterable[SemanticFact]) -> list[SemanticFact]:
    result: list[SemanticFact] = []
    seen: set[tuple[str, str, str, int]] = set()
    index = 1
    for fact in facts:
        key = (fact.kind, fact.subject, fact.predicate, fact.line)
        if key in seen:
            continue
        seen.add(key)
        result.append(SemanticFact(
            fact_id=f"SF{index}",
            kind=fact.kind,
            subject=fact.subject,
            predicate=fact.predicate,
            expression=fact.expression,
            condition=fact.condition,
            modality=fact.modality,
            payload=fact.payload,
            function_name=fact.function_name,
            file=fact.file,
            line=fact.line,
            dependency_node_ids=fact.dependency_node_ids,
            source_text=fact.source_text,
            provenance=fact.provenance,
            confidence=fact.confidence,
            temporal_index=fact.temporal_index,
        ))
        index += 1
    return result


def _matches(left: str, right: str) -> bool:
    a = re.sub(r"\s+", "", left or "")
    b = re.sub(r"\s+", "", right or "")
    return bool(
        a and b and (
            a == b
            or a.endswith("." + b)
            or a.endswith("->" + b)
            or b.endswith("." + a)
            or b.endswith("->" + a)
        )
    )


__all__ = [
    "SemanticConstraint",
    "SemanticFact",
    "SemanticFactSet",
    "facts_from_dependency_set",
    "lower_semantic_facts",
]
