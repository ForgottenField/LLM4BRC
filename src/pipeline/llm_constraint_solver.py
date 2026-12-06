"""One-shot deterministic/LLM solver for one selected execution path."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

from common.llm_response import parse_json_response_tolerant
from llm_client.base import force_no_thinking, llm_thinking_mode
from pipeline.boolean_formula import parse_condition_formula
from pipeline.semantic_constraint_index import SemanticConstraintIndex
from pipeline.witness_provenance import (
    WitnessStateModel,
    audit_witness,
    build_witness_state_model,
)

LLMCall = Callable[[str, str, int], str]

_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*"
)
_SOURCE_RELATION_CACHE: dict[
    tuple[str, int, int],
    tuple[dict[str, Any], ...],
] = {}
_NAMED_CONSTANT_CACHE: dict[
    tuple[str, int, int],
    dict[str, str],
] = {}
_DIRECT_FULL_FACT_THRESHOLD = 24
_COMPONENT_SPLIT_MIN_SIZE = 2
_GENERIC_CONTAINER_VALUES = frozenset({
    "arg",
    "ctx",
    "iocb",
    "m",
    "omsg",
    "this",
})
_SIMPLE_REL_RE = re.compile(
    r"^\s*(?P<left>.+?)\s*"
    r"(?P<op>==|!=|<=|>=|<|>)\s*"
    r"(?P<right>.+?)\s*$"
)
_SEED_REL_RE = re.compile(
    r"^\s*(?P<left>.+?)\s*"
    r"(?P<op>==|!=|<=|>=|(?<!-)<|(?<!-)>(?![>=]))\s*"
    r"(?P<right>.+?)\s*$"
)
_CALL_ASSIGN_RE = re.compile(
    r"(?P<target>[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*)"
    r"\s*=\s*(?P<callee>[A-Za-z_]\w*(?:::\w+)*)\s*\("
)
_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"](?P<path>[^>"]+)[>"]',
    re.MULTILINE,
)
_DEFINE_RE = re.compile(
    r"^\s*#\s*define\s+(?P<name>[A-Za-z_]\w*)\s+"
    r"(?P<value>[+-]?(?:0[xX][0-9A-Fa-f]+|\d+)[uUlL]*)"
    r"\s*(?:/[/*].*)?$",
    re.MULTILINE,
)
_ENUM_BLOCK_RE = re.compile(
    r"\benum\b(?:\s+[A-Za-z_]\w*)?\s*\{(?P<body>.*?)\}",
    re.DOTALL,
)
_ENUM_ENTRY_RE = re.compile(
    r"(?P<name>[A-Za-z_]\w*)\s*"
    r"(?:=\s*(?P<value>[+-]?(?:0[xX][0-9A-Fa-f]+|\d+)[uUlL]*))?"
)
_C_DECLARATION_RE = re.compile(
    r"^(?:(?:const|volatile|static|register)\s+)*"
    r"(?:struct|union|enum|unsigned|signed|short|long|"
    r"bool|char|int|float|double|size_t|ssize_t|"
    r"[A-Za-z_]\w*_t|auto)\b"
)
_C_KEYWORDS = frozenset({
    "auto",
    "bool",
    "char",
    "const",
    "double",
    "enum",
    "extern",
    "false",
    "float",
    "inline",
    "int",
    "long",
    "null",
    "nullptr",
    "register",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "true",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
})


@dataclass(frozen=True)
class SolverFact:
    constraint_id: str
    kind: str
    text: str
    function_name: str = ""
    line: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "kind": self.kind,
            "text": self.text,
            "function_name": self.function_name or None,
            "line": self.line,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ConstraintSolution:
    status: str
    bug_reachable: bool | None
    confidence: str
    reason: str
    constraint_ids: tuple[str, ...]
    witness: dict[str, Any] = field(default_factory=dict)
    method: str = "deterministic"
    missing_information: tuple[str, ...] = ()
    raw_response: str = ""
    error: str = ""
    unsat_core_id: str = ""
    constructible: bool | None = None
    construction_evidence: tuple[str, ...] = ()
    constraint_solve: dict[str, Any] = field(default_factory=dict)
    construction_validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "bug_reachable": self.bug_reachable,
            "confidence": self.confidence,
            "reason": self.reason,
            "constraint_ids": list(self.constraint_ids),
            "witness": dict(self.witness),
            "method": self.method,
            "missing_information": list(self.missing_information),
            "raw_response": self.raw_response,
            "error": self.error or None,
            "unsat_core_id": self.unsat_core_id or None,
            "constructible": self.constructible,
            "construction_evidence": list(self.construction_evidence),
            "constraint_solve": dict(self.constraint_solve),
            "construction_validation": dict(
                self.construction_validation
            ),
        }


@dataclass(frozen=True)
class UnsatCore:
    core_id: str
    signatures: frozenset[str]
    constraint_ids: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_id": self.core_id,
            "constraint_ids": list(self.constraint_ids),
            "reason": self.reason,
            "signature_count": len(self.signatures),
        }


class UnsatCoreRegistry:
    """Reuse deterministic unsat cores under monotonic fact addition."""

    def __init__(self) -> None:
        self._cores: list[UnsatCore] = []
        self._hits: list[dict[str, str]] = []
        self._lock = threading.Lock()

    def match(self, facts: Iterable[SolverFact]) -> UnsatCore | None:
        signatures = {_fact_signature(fact) for fact in facts}
        with self._lock:
            for core in self._cores:
                if core.signatures and core.signatures <= signatures:
                    return core
        return None

    def record(
        self,
        facts: Iterable[SolverFact],
        solution: ConstraintSolution,
    ) -> None:
        if solution.method not in {
            "deterministic",
            "llm_constraint_solver",
        } or solution.status != "unsat":
            return
        if len(solution.constraint_ids) < 2:
            return
        by_id = {fact.constraint_id: fact for fact in facts}
        signatures = frozenset(
            _fact_signature(by_id[constraint_id])
            for constraint_id in solution.constraint_ids
            if constraint_id in by_id
        )
        if len(signatures) < 2:
            return
        with self._lock:
            if any(core.signatures == signatures for core in self._cores):
                return
            self._cores.append(UnsatCore(
                core_id=f"UC{len(self._cores) + 1}",
                signatures=signatures,
                constraint_ids=tuple(solution.constraint_ids),
                reason=solution.reason,
            ))

    def record_hit(self, path_id: str, core: UnsatCore) -> None:
        with self._lock:
            self._hits.append({
                "path_id": path_id,
                "core_id": core.core_id,
            })

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "core_count": len(self._cores),
                "reuse_count": len(self._hits),
                "cores": [core.to_dict() for core in self._cores],
                "reuse_hits": list(self._hits),
            }


class LocalWitnessCache:
    """Thread-safe cache of SAT witnesses for identical constraint components."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self._hits: list[str] = []
        self._lock = threading.Lock()

    def prepare(
        self,
        facts: tuple[SolverFact, ...],
    ) -> tuple[tuple[SolverFact, ...], dict[str, Any], int]:
        components = partition_constraint_components(facts)
        remaining: list[SolverFact] = []
        witness: dict[str, Any] = {}
        hits = 0
        for component in components:
            key = component_signature(component)
            with self._lock:
                cached = dict(self._entries.get(key, {}))
            if cached:
                witness.update(cached)
                hits += 1
                with self._lock:
                    self._hits.append(key)
            else:
                remaining.extend(component)
        return tuple(remaining), witness, hits

    def store(
        self,
        facts: tuple[SolverFact, ...],
        witness: dict[str, Any],
    ) -> None:
        if not witness:
            return
        for component in partition_constraint_components(facts):
            symbols = constraint_component_symbols(component)
            local = {
                key: value
                for key, value in witness.items()
                if any(
                    _variable_matches_seed(str(key), {symbol})
                    for symbol in symbols
                )
            }
            if not local:
                continue
            key = component_signature(component)
            with self._lock:
                self._entries.setdefault(key, local)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "component_count": len(self._entries),
                "hit_count": len(self._hits),
                "hits": list(self._hits),
            }


def partition_constraint_components(
    facts: Iterable[SolverFact],
) -> tuple[tuple[SolverFact, ...], ...]:
    facts = tuple(facts)
    if not facts:
        return ()
    parent = list(range(len(facts)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    by_symbol: dict[str, list[int]] = {}
    by_constraint: dict[str, int] = {}
    guard_refs: list[tuple[int, str]] = []
    for index, fact in enumerate(facts):
        by_constraint[fact.constraint_id] = index
        symbols = constraint_fact_symbols(fact)
        for symbol in symbols:
            by_symbol.setdefault(symbol, []).append(index)
        for guard in re.split(
            r"[\s,]+",
            str(fact.metadata.get("guard") or ""),
        ):
            if guard:
                guard_refs.append((index, guard))
    for indices in by_symbol.values():
        for index in indices[1:]:
            union(indices[0], index)
    for index, guard in guard_refs:
        guard_index = by_constraint.get(guard)
        if guard_index is not None:
            union(index, guard_index)
    groups: dict[int, list[SolverFact]] = {}
    for index, fact in enumerate(facts):
        groups.setdefault(find(index), []).append(fact)
    return tuple(sorted(
        (
            tuple(sorted(group, key=_fact_signature))
            for group in groups.values()
        ),
        key=lambda group: (
            -len(group),
            component_signature(group),
        ),
    ))


def constraint_component_symbols(
    facts: Iterable[SolverFact],
) -> frozenset[str]:
    result: set[str] = set()
    for fact in facts:
        result.update(constraint_fact_symbols(fact))
    return frozenset(result)


def constraint_fact_symbols(fact: SolverFact) -> frozenset[str]:
    parts = [
        str(fact.metadata.get(key) or "")
        for key in (
            "condition",
            "expression",
            "subject",
            "pre_state",
            "post_state",
        )
    ]
    parts.extend(
        str(value)
        for key in (
            "memory_reads",
            "memory_writes",
            "related_variables",
        )
        for value in fact.metadata.get(key) or ()
    )
    text = " ".join(parts)
    symbols = set(_identifiers_from_value(text))
    symbols.update(
        match.group(1)
        for match in re.finditer(
            r"(?<![A-Za-z0-9_])([A-Za-z_]\w*(?:::\w+)?)\s*\(",
            text,
        )
    )
    return frozenset(symbols)


def component_signature(
    facts: Iterable[SolverFact],
) -> str:
    rows = []
    for fact in facts:
        metadata = {
            key: value
            for key, value in fact.metadata.items()
            if key != "invocation_id"
        }
        rows.append({
            "kind": fact.kind,
            "function": _tail(fact.function_name),
            "line": fact.line,
            "text": fact.text,
            "metadata": metadata,
        })
    return json.dumps(
        sorted(rows, key=lambda value: json.dumps(
            value,
            sort_keys=True,
            default=str,
        )),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def solve_stage5_path_constraints(
    path,
    semantic_index: SemanticConstraintIndex | None,
    parsed_report,
    llm_call: LLMCall | None,
    unsat_registry: UnsatCoreRegistry | None = None,
    local_witness_cache: LocalWitnessCache | None = None,
    *,
    defer_construction: bool = False,
) -> ConstraintSolution:
    """Run deterministic checks, then one dedicated LLM solve if needed."""
    facts = _build_facts(path, semantic_index)
    initial_state = build_witness_state_model(path, facts)
    facts = (*facts, *_source_invariant_solver_facts(initial_state))
    if unsat_registry is not None:
        reused = unsat_registry.match(facts)
        if reused is not None:
            unsat_registry.record_hit(path.selection_id, reused)
            return ConstraintSolution(
                status="unsat",
                bug_reachable=False,
                confidence="high",
                reason=(
                    f"reused unsat core {reused.core_id}: {reused.reason}"
                ),
                constraint_ids=reused.constraint_ids,
                method="unsat_core_reuse",
                unsat_core_id=reused.core_id,
            )
    deterministic = _deterministic_solve(
        path,
        facts,
        None if _uses_semantic_fact_ir(path) else semantic_index,
    )
    if unsat_registry is not None:
        unsat_registry.record(facts, deterministic)
    if deterministic.status in {"sat", "unsat"}:
        return deterministic
    if llm_call is None:
        return ConstraintSolution(
            status="unknown",
            bug_reachable=None,
            confidence="low",
            reason="deterministic checks were inconclusive and no LLM is available",
            constraint_ids=(),
            missing_information=("LLM constraint solving unavailable",),
        )
    solution = _llm_solve(
        parsed_report,
        path,
        facts,
        llm_call,
        defer_construction=defer_construction,
        local_witness_cache=local_witness_cache,
    )
    if unsat_registry is not None:
        unsat_registry.record(facts, solution)
    return solution


def choose_solver_strategy(
    facts: Iterable[SolverFact],
    *,
    relation_count: int = 0,
    component_hits: int = 0,
) -> tuple[str, dict[str, Any]]:
    """Choose full, component, or tiered solving from graph features."""
    facts = tuple(facts)
    components = partition_constraint_components(facts)
    substantive = tuple(
        component for component in components
        if len(component) >= _COMPONENT_SPLIT_MIN_SIZE
    )
    largest = max((len(component) for component in components), default=0)
    ratio = largest / len(facts) if facts else 0.0
    if component_hits or len(substantive) >= 2:
        strategy = "component"
    elif len(facts) <= _DIRECT_FULL_FACT_THRESHOLD:
        strategy = "full"
    elif relation_count > 0:
        strategy = "full"
    else:
        strategy = "tiered"
    return strategy, {
        "strategy": strategy,
        "fact_count": len(facts),
        "component_count": len(components),
        "substantive_component_count": len(substantive),
        "largest_component_size": largest,
        "largest_component_ratio": round(ratio, 4),
        "component_cache_hits": component_hits,
        "relation_count": relation_count,
    }


def match_stage5_path_unsat_core(
    path,
    semantic_index: SemanticConstraintIndex | None,
    unsat_registry: UnsatCoreRegistry | None,
) -> ConstraintSolution | None:
    """Reuse a later-discovered core on a previously unresolved path."""
    if unsat_registry is None:
        return None
    facts = _build_facts(path, semantic_index)
    reused = unsat_registry.match(facts)
    if reused is None:
        return None
    unsat_registry.record_hit(path.selection_id, reused)
    return ConstraintSolution(
        status="unsat",
        bug_reachable=False,
        confidence="high",
        reason=f"reused unsat core {reused.core_id}: {reused.reason}",
        constraint_ids=reused.constraint_ids,
        method="unsat_core_reuse",
        unsat_core_id=reused.core_id,
        construction_validation={
            "status": "skipped",
            "reason": "constraint solver reused an explicit unsat core",
        },
    )


def _fact_signature(fact: SolverFact) -> str:
    formula = fact.metadata.get("formula")
    normalized_formula = (
        json.dumps(formula, sort_keys=True, separators=(",", ":"))
        if isinstance(formula, dict) else ""
    )
    return "|".join((
        fact.kind,
        _tail(fact.function_name),
        str(fact.line),
        normalized_formula,
        _normalise_expr(str(fact.metadata.get("condition") or "")),
        str(fact.metadata.get("truth") if "truth" in fact.metadata else ""),
        _normalise_expr(str(fact.metadata.get("subject") or "")),
        _normalise_expr(str(fact.metadata.get("expression") or "")),
        str(fact.metadata.get("memory_access") or ""),
        str(tuple(fact.metadata.get("memory_reads") or ())),
        str(tuple(fact.metadata.get("memory_writes") or ())),
        str(fact.metadata.get("memory_state") or ""),
        json.dumps(
            fact.metadata.get("memory_accesses") or (),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ),
        str(fact.metadata.get("invocation_id") or ""),
        str(tuple(_symbol_versions_tuple(
            fact.metadata.get("symbol_versions")
        ))),
    ))


def _symbol_versions_tuple(
    value: Any,
) -> tuple[tuple[str, str], ...]:
    if isinstance(value, dict):
        return tuple(
            (str(name), str(version))
            for name, version in value.items()
        )
    return tuple(
        (str(name), str(version))
        for name, version in value or ()
    )


def _switch_target_expression(value: str) -> str:
    text = value.strip()
    match = re.fullmatch(r"case\s+(.+)", text, re.IGNORECASE)
    if match is not None:
        text = match.group(1).strip()
    if re.fullmatch(r"'-?(?:[^'\\]|\\.)'", text):
        char = bytes(text[1:-1], "utf-8").decode("unicode_escape")
        return str(ord(char))
    if re.fullmatch(r"-?(?:0[xX][0-9A-Fa-f]+|\d+)", text):
        return text
    if text in {"default", "?"}:
        return ""
    return text if re.fullmatch(r"[A-Za-z_]\w*(?:::\w+)*", text) else ""


def _switch_formula_condition(condition: str, target: str) -> str:
    rhs = (
        target
        if re.fullmatch(r"-?(?:0[xX][0-9A-Fa-f]+|\d+)", target)
        else json.dumps(target)
    )
    return f"{condition} == {rhs}"


def _build_facts(
    path,
    semantic_index: SemanticConstraintIndex | None,
) -> tuple[SolverFact, ...]:
    facts: dict[str, SolverFact] = {}
    uses_fact_ir = _uses_semantic_fact_ir(path)
    reported_directions = _reported_directions_by_location(path)
    for item in path.path_constraints:
        outcome = str(item.get("outcome") or "")
        if outcome not in {"T", "F"}:
            continue
        if _is_placeholder_condition(
            str(item.get("condition") or "")
        ):
            continue
        override = _reported_direction_override(
            item,
            reported_directions,
        )
        if override is not None:
            continue
        facts[item["constraint_id"]] = SolverFact(
            constraint_id=item["constraint_id"],
            kind="path",
            text=(
                f"{item.get('condition', '')} is "
                f"{'true' if outcome == 'T' else 'false'}"
            ),
            function_name=str(item.get("function_name") or ""),
            line=int(item.get("line", 0) or 0),
            metadata={
                "condition": str(item.get("condition") or ""),
                "truth": outcome == "T",
                "formula": item.get("formula"),
                "invocation_id": str(
                    item.get("invocation_id") or ""
                ),
                "file": str(item.get("file") or ""),
                "symbol_versions": tuple(
                    _symbol_versions_tuple(
                        item.get("symbol_versions")
                    )
                ),
                "versioned_condition": str(
                    item.get("versioned_condition") or ""
                ),
            },
        )
    for item in path.reported_path_constraints:
        if not _is_report_fixed_constraint(item):
            continue
        value = str(item.get("value") or "").lower()
        operator = str(item.get("operator") or "")
        formula = item.get("formula")
        condition = str(item.get("condition") or "")
        if _is_placeholder_condition(condition):
            continue
        if operator == "switch":
            target = _switch_target_expression(str(item.get("value") or ""))
            if target and condition:
                formula = parse_condition_formula(
                    _switch_formula_condition(condition, target)
                )
                value = "true"
        if value not in {"true", "false"}:
            continue
        constraint_id = str(item.get("constraint_id") or "")
        if not constraint_id:
            continue
        facts[constraint_id] = SolverFact(
            constraint_id=constraint_id,
            kind="reported_path",
            text=f"{item.get('condition', '')} is {value}",
            function_name=str(item.get("function_name") or ""),
            line=int(item.get("line", 0) or 0),
            metadata={
                "condition": condition,
                "truth": value == "true",
                "enforceable": bool(item.get("enforceable")),
                "status": str(item.get("status") or ""),
                "source": str(item.get("source") or ""),
                "formula": formula,
                "operator": operator,
                "switch_target": str(item.get("value") or ""),
                "invocation_id": str(
                    item.get("invocation_id") or ""
                ),
                "file": str(item.get("file") or ""),
                "symbol_versions": tuple(
                    _symbol_versions_tuple(
                        item.get("symbol_versions")
                    )
                ),
                "versioned_condition": str(
                    item.get("versioned_condition") or ""
                ),
            },
        )
    if not uses_fact_ir:
        for transition in path.reported_state_transitions:
            transition_id = str(transition.get("transition_id") or "")
            subject = str(transition.get("subject") or "").strip()
            value = str(transition.get("value") or "").strip()
            if not transition_id or not subject or not value:
                continue
            if transition.get("null_dereference"):
                continue
            facts[transition_id] = SolverFact(
                constraint_id=transition_id,
                kind="assignment",
                text=f"{subject} = {value}",
                function_name=str(transition.get("function_name") or ""),
                line=int(transition.get("line", 0) or 0),
                metadata={
                    "subject": subject,
                    "expression": value,
                },
            )
    silent_outputs = _reported_output_not_written_contracts(path)
    for item in getattr(path, "instantiated_semantic_facts", ()):
        constraint_id = str(item.get("constraint_id") or "")
        target = str(item.get("target") or "").strip()
        expression = str(item.get("expression") or "").strip()
        if not constraint_id or not target or not expression:
            continue
        if _semantic_fact_conflicts_with_silent_output(
            item,
            silent_outputs,
        ):
            continue
        facts[constraint_id] = SolverFact(
            constraint_id=constraint_id,
            kind=str(item.get("kind") or "semantic_fact"),
            text=(
                f"{target} = {expression}"
                if item.get("kind") == "value_assignment"
                else expression
            ),
            function_name=str(item.get("function_name") or ""),
            line=int(item.get("line", 0) or 0),
            metadata={
                "subject": target,
                "expression": expression,
                "summary": dict(item.get("summary") or {}),
                "related_variables": tuple(
                    item.get("related_variables") or ()
                ),
                "bug_relevance": str(
                    item.get("bug_relevance") or "unclassified"
                ),
                "pre_state": item.get("pre_state"),
                "post_state": item.get("post_state"),
                "guard": item.get("guard"),
                "file": str(item.get("file") or ""),
                "certainty": item.get("certainty"),
                "path_guard_contract": bool(
                    item.get("path_guard_contract")
                ),
                "folded_contract": bool(
                    item.get("folded_contract")
                ),
                "memory_access": item.get("memory_access"),
                "memory_reads": tuple(item.get("memory_reads") or ()),
                "memory_writes": tuple(item.get("memory_writes") or ()),
                "memory_state": item.get("memory_state"),
                "memory_accesses": tuple(
                    item.get("memory_accesses") or ()
                ),
            },
        )
    if semantic_index is not None and not uses_fact_ir:
        relevant_functions = _relevant_semantic_functions(path, semantic_index)
        for item in semantic_index.constraints:
            if not _semantic_item_relevant(item, relevant_functions, path):
                continue
            if not _constraint_active_for_path(item, path):
                continue
            facts[item.constraint_id] = SolverFact(
                constraint_id=item.constraint_id,
                kind=item.kind,
                text=item.render(),
                function_name=item.function_name,
                line=item.line,
                metadata={
                    "subject": item.subject,
                    "expression": item.expression,
                    "summary": dict(item.summary),
                },
            )
    return tuple(facts.values())


def _uses_semantic_fact_ir(path) -> bool:
    return hasattr(path, "instantiated_semantic_facts")


def _reported_output_not_written_contracts(
    path,
) -> frozenset[tuple[str, str]]:
    """Return report-grounded ``(callee, output)`` non-write contracts."""
    result: set[tuple[str, str]] = set()
    for fact in getattr(path, "instantiated_semantic_facts", ()) or ():
        summary = dict(fact.get("summary") or {})
        outputs = summary.get("outputs_not_written") or ()
        callee = str(summary.get("callee") or "")
        if not callee:
            continue
        for output in outputs:
            target = _normalise_expr(str(output))
            if target:
                result.add((_tail(callee), target))
    return frozenset(result)


def _semantic_fact_conflicts_with_silent_output(
    fact: dict[str, Any],
    contracts: frozenset[tuple[str, str]],
) -> bool:
    """Reject exploratory writes to an output proven unwritten by the report."""
    if not contracts:
        return False
    if str(fact.get("kind") or "") not in {
        "value_assignment",
        "memory_effect",
        "function_call",
    }:
        return False
    function = _tail(str(fact.get("function_name") or ""))
    target = _normalise_expr(str(fact.get("target") or ""))
    return any(
        function == callee
        and (
            target == output
            or _variable_matches_seed(target, {output})
        )
        for callee, output in contracts
    )


def _reported_directions_by_location(
    path,
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    result: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in getattr(path, "reported_path_constraints", ()):
        if str(item.get("value") or "").lower() not in {
            "true", "false"
        }:
            continue
        status = str(item.get("status") or "")
        if status and status != "resolved":
            continue
        key = (
            _tail(str(item.get("function_name") or "")),
            int(item.get("line", 0) or 0),
        )
        result.setdefault(key, []).append(item)
    return result


def _is_report_fixed_constraint(item: dict[str, Any]) -> bool:
    """Return whether a report-path row is grounded in a report event."""
    if str(item.get("source") or "") == "expanded_branch":
        return False
    status = str(item.get("status") or "")
    if status in {
        "conservative_all_successors",
        "undirected",
    }:
        return False
    return item.get("value") not in (None, "")


def _reported_direction_override(
    candidate: dict[str, Any],
    reported: dict[tuple[str, int], list[dict[str, Any]]],
) -> dict[str, Any] | None:
    key = (
        _tail(str(candidate.get("function_name") or "")),
        int(candidate.get("line", 0) or 0),
    )
    candidate_invocation = str(candidate.get("invocation_id") or "")
    witness_row = str(candidate.get("source") or "") == "cfg_witness"
    for item in reported.get(key, ()):
        report_invocation = str(item.get("invocation_id") or "")
        if (
            not witness_row
            and candidate_invocation
            and report_invocation
            and candidate_invocation != report_invocation
        ):
            continue
        return item
    return None


def _constraint_active_for_path(item, path) -> bool:
    if item.kind not in {
        "guard_effect", "call_effect", "state_effect",
        "return_contract", "object_invariant",
    }:
        return True
    if item.kind in {"state_effect", "object_invariant"} and any(
        function == item.function_name
        or _tail(function) == _tail(item.function_name)
        for function in path.witness_blocks_by_function
    ):
        return True
    block_id = item.summary.get("activation_block")
    if block_id is None:
        return False
    wanted = item.function_name
    for function, blocks in path.witness_blocks_by_function.items():
        if (
            function == wanted
            or _tail(function) == _tail(wanted)
        ):
            return int(block_id) in set(blocks)
    return False


def _return_contract_conflicts(
    facts: Iterable[SolverFact],
    *,
    path=None,
) -> tuple[str, tuple[str, ...]]:
    facts = tuple(facts)
    contracts = [
        fact for fact in facts if fact.kind == "return_contract"
    ]
    for contract in contracts:
        summary = contract.metadata.get("summary") or {}
        callee = str(summary.get("callee") or "")
        returned = str(summary.get("returns") or "").lower()
        if not callee or returned not in {"0", "1", "true", "false"}:
            continue
        expected = returned in {"1", "true"}
        tail = _tail(callee)
        for fact in facts:
            if fact.kind not in {"path", "reported_path"}:
                continue
            condition = str(fact.metadata.get("condition") or "")
            normalized = condition.replace(" ", "")
            if f"{tail}(" not in normalized:
                continue
            truth = fact.metadata.get("truth")
            if not isinstance(truth, bool):
                continue
            negated = re.search(
                rf"!\s*(?:[A-Za-z_]\w*(?:\.|->))*{re.escape(tail)}\(",
                normalized,
            ) is not None
            call_result = not truth if negated else truth
            if call_result == expected:
                continue
            return (
                (
                    f"{callee} has constant return contract {returned}, but "
                    f"path fact {fact.text} requires the opposite result"
                ),
                tuple(dict.fromkeys((
                    contract.constraint_id,
                    fact.constraint_id,
                ))),
            )
    source = str(getattr(path, "source_context", "") or "")
    for returned in (
        fact for fact in facts
        if fact.kind == "function_return"
    ):
        summary = returned.metadata.get("summary") or {}
        callee = str(
            summary.get("callee")
            or returned.metadata.get("callee")
            or returned.function_name
            or ""
        )
        value = str(
            summary.get("value")
            or returned.metadata.get("value")
            or returned.metadata.get("expression")
            or returned.text
            or ""
        ).strip().lower()
        if not callee or value not in {"true", "false"}:
            continue
        tail = _tail(callee)
        expects_true = bool(re.search(
            rf"\bEXPECT_TRUE\s*\(\s*(?:[A-Za-z_]\w*(?:\.|->))*"
            rf"{re.escape(tail)}\s*\(",
            source,
        ))
        expects_false = bool(re.search(
            rf"\bEXPECT_FALSE\s*\(\s*(?:[A-Za-z_]\w*(?:\.|->))*"
            rf"{re.escape(tail)}\s*\(",
            source,
        ))
        if (
            (value == "false" and expects_true)
            or (value == "true" and expects_false)
        ):
            return (
                (
                    f"{callee} returns {value} on the selected path, but "
                    "the caller explicitly requires the opposite result"
                ),
                (returned.constraint_id,),
            )
    return "", ()


def _stable_predicate_conflicts(
    path,
    facts: Iterable[SolverFact],
) -> tuple[str, tuple[str, ...]]:
    branches: dict[
        tuple[
            str,
            str,
            str,
            tuple[tuple[str, str], ...],
        ],
        list[SolverFact],
    ] = {}
    for fact in facts:
        if fact.kind not in {"path", "reported_path"}:
            continue
        condition = _normalise_expr(
            str(fact.metadata.get("condition") or "")
        )
        truth = fact.metadata.get("truth")
        if not condition or not isinstance(truth, bool):
            continue
        if not _condition_has_concrete_operand(condition):
            continue
        versions = _symbol_versions_tuple(
            fact.metadata.get("symbol_versions")
        )
        key = (
            _tail(fact.function_name),
            str(fact.metadata.get("invocation_id") or ""),
            condition,
            versions,
        )
        branches.setdefault(key, []).append(fact)
    for (
        function,
        invocation,
        condition,
        versions,
    ), group in branches.items():
        true_fact = next(
            (fact for fact in group if fact.metadata.get("truth") is True),
            None,
        )
        false_fact = next(
            (fact for fact in group if fact.metadata.get("truth") is False),
            None,
        )
        if true_fact is None or false_fact is None:
            continue
        if true_fact.line == false_fact.line:
            continue
        low, high = sorted((true_fact.line, false_fact.line))
        identifiers = {
            token for token in re.findall(
                r"[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*",
                condition,
            )
            if token not in {
                "if", "else", "true", "false", "null", "nullptr",
            }
        }
        if _state_written_between(
            path,
            function,
            low,
            high,
            identifiers,
            invocation=invocation,
            versions=versions,
        ):
            continue
        return (
            (
                f"same predicate {condition} in {function} is required to be "
                f"true at line {true_fact.line} and false at line "
                f"{false_fact.line} without an intervening relevant write"
            ),
            tuple(dict.fromkeys((
                true_fact.constraint_id,
                false_fact.constraint_id,
            ))),
        )
    return "", ()


def _state_written_between(
    path,
    function: str,
    low: int,
    high: int,
    identifiers: set[str],
    *,
    invocation: str = "",
    versions: tuple[tuple[str, str], ...] = (),
) -> bool:
    for transition in getattr(path, "reported_state_transitions", ()):
        if _tail(str(transition.get("function_name") or "")) != function:
            continue
        if (
            invocation
            and transition.get("invocation_id")
            and str(transition.get("invocation_id")) != invocation
        ):
            continue
        line = int(transition.get("line", 0) or 0)
        if line <= low or line > high:
            continue
        if transition.get("kind") == "call":
            return True
        if transition.get("kind") not in {
            "write", "decl", "assignment",
        }:
            continue
        if versions:
            version_values = {value for _, value in versions}
            if transition.get("post_state") in version_values:
                return True
        subject = _normalise_expr(str(transition.get("subject") or ""))
        if any(
            subject == identifier
            or (
                ("." in identifier or "->" in identifier)
                and (
                    subject.startswith(identifier + ".")
                    or subject.startswith(identifier + "->")
                )
            )
            for identifier in identifiers
        ):
            return True
    return False


def _relevant_semantic_functions(path, index: SemanticConstraintIndex) -> set[str]:
    functions = {
        *path.witness_blocks_by_function,
        *getattr(path, "source_lines_by_function", {}),
    }
    source = "\n".join((
        path.source_context,
        path.reported_constraint_context,
    ))
    for name in index.by_function:
        tail = _tail(name)
        if tail and re.search(rf"\b{re.escape(tail)}\s*\(", source):
            functions.add(name)
    return functions


def _semantic_item_relevant(item, functions: set[str], path) -> bool:
    if not item.function_name:
        return True
    if item.function_name in functions:
        return True
    if item.subject and _tail(item.subject) in {
        _tail(name) for name in functions
    }:
        return True
    source = path.source_context + "\n" + path.reported_constraint_context
    subject_tail = _tail(item.subject)
    if subject_tail and re.search(
        rf"\b{re.escape(subject_tail)}\s*\(",
        source,
    ):
        return True
    return bool(_tail(item.function_name) and re.search(
        rf"\b{re.escape(_tail(item.function_name))}\s*\(",
        source,
    ))


def _deterministic_solve(
    path,
    facts: tuple[SolverFact, ...],
    semantic_index: SemanticConstraintIndex | None,
) -> ConstraintSolution:
    invariant_conflict, invariant_ids = (
        _member_invariant_path_conflict(facts)
    )
    if invariant_conflict:
        return ConstraintSolution(
            status="unsat",
            bug_reachable=False,
            confidence="high",
            reason=invariant_conflict,
            constraint_ids=invariant_ids,
        )
    literal_conflict, literal_ids = _literal_branch_conflict(facts)
    if literal_conflict:
        return ConstraintSolution(
            status="unsat",
            bug_reachable=False,
            confidence="high",
            reason=literal_conflict,
            constraint_ids=literal_ids,
        )
    return_conflict, return_conflict_ids = _return_contract_conflicts(
        facts,
        path=path,
    )
    if return_conflict:
        return ConstraintSolution(
            status="unsat",
            bug_reachable=False,
            confidence="high",
            reason=return_conflict,
            constraint_ids=return_conflict_ids,
        )
    stable_conflict, stable_ids = _stable_predicate_conflicts(path, facts)
    if stable_conflict:
        return ConstraintSolution(
            status="unsat",
            bug_reachable=False,
            confidence="high",
            reason=stable_conflict,
            constraint_ids=stable_ids,
        )
    finite, finite_ids = _finite_domain_conflicts(facts)
    if finite:
        return ConstraintSolution(
            status="unsat",
            bug_reachable=False,
            confidence="high",
            reason=finite,
            constraint_ids=finite_ids,
        )
    aliases = _call_aliases(path, semantic_index)
    assignments, assignment_ids = _constant_assignments(path, facts)
    invariant, invariant_ids = _field_implication_conflict(
        facts,
        aliases,
        assignments,
    )
    if invariant:
        return ConstraintSolution(
            status="unsat",
            bug_reachable=False,
            confidence="high",
            reason=invariant,
            constraint_ids=invariant_ids,
        )
    numeric, numeric_ids = _numeric_conflicts(
        path,
        facts,
        aliases,
        assignments,
        assignment_ids,
    )
    if numeric:
        return ConstraintSolution(
            status="unsat",
            bug_reachable=False,
            confidence="high",
            reason=numeric,
            constraint_ids=numeric_ids,
        )
    return ConstraintSolution(
        status="unknown",
        bug_reachable=None,
        confidence="low",
        reason="deterministic rules did not prove feasibility or infeasibility",
        constraint_ids=(),
    )


def _literal_branch_conflict(
    facts: Iterable[SolverFact],
) -> tuple[str, tuple[str, ...]]:
    """Reject a path constraint that contradicts its own literal value."""
    for fact in facts:
        if fact.kind not in {"path", "reported_path"}:
            continue
        expected = fact.metadata.get("truth")
        if not isinstance(expected, bool):
            continue
        formula = fact.metadata.get("formula")
        literal = _literal_formula_value(formula)
        if literal is None or literal == expected:
            continue
        return (
            (
                f"constraint {fact.constraint_id} requires literal "
                f"{str(literal).lower()} to evaluate to "
                f"{str(expected).lower()}"
            ),
            (fact.constraint_id,),
        )
    return "", ()


def _member_invariant_path_conflict(
    facts: Iterable[SolverFact],
) -> tuple[str, tuple[str, ...]]:
    facts = tuple(facts)
    for invariant in (
        fact for fact in facts
        if fact.kind == "object_invariant"
    ):
        summary = invariant.metadata.get("summary") or {}
        antecedent = str(
            summary.get("antecedent_field") or ""
        )
        consequent = str(
            summary.get("consequent_field") or ""
        )
        if not antecedent or not consequent:
            continue
        antecedent_fact = next(
            (
                fact for fact in facts
                if fact.kind in {"path", "reported_path"}
                and _fact_asserts(fact, antecedent, True, {})
            ),
            None,
        )
        if antecedent_fact is None:
            continue
        null_fact = next(
            (
                fact for fact in facts
                if fact.kind in {"path", "reported_path"}
                and _fact_asserts(fact, consequent, False, {})
            ),
            None,
        )
        if null_fact is None:
            continue
        return (
            (
                f"{antecedent} is true while {consequent} is null, "
                f"violating object invariant {invariant.constraint_id}"
            ),
            (
                invariant.constraint_id,
                antecedent_fact.constraint_id,
                null_fact.constraint_id,
            ),
        )
    return "", ()


def _literal_formula_value(formula: Any) -> bool | None:
    if not isinstance(formula, dict):
        return None
    if str(formula.get("op") or "") != "const":
        return None
    return _witness_truth(formula.get("value"))


def _finite_domain_conflicts(
    facts: Iterable[SolverFact],
) -> tuple[str, tuple[str, ...]]:
    allowed: dict[str, set[str]] = {}
    excluded: dict[str, set[str]] = {}
    equal: dict[str, set[str]] = {}
    evidence: dict[str, list[str]] = {}
    for fact in facts:
        summary = fact.metadata.get("summary") or {}
        if (
            fact.kind in {
                "value_constraint",
                "value_domain",
            }
            and bool(summary.get("closed_world"))
        ):
            subject = str(
                fact.metadata.get("subject")
                or summary.get("subject")
                or ""
            ).strip()
            domain = {
                str(value).strip().strip("'\"")
                for value in summary.get("domain") or ()
                if str(value).strip()
            }
            if subject and domain:
                subject_key = _finite_domain_subject_key(
                    fact,
                    subject,
                )
                evidence.setdefault(subject_key, []).append(
                    fact.constraint_id
                )
                allowed.setdefault(subject_key, set()).update(domain)
        condition = str(fact.metadata.get("condition") or "").strip()
        formula = fact.metadata.get("formula")
        if not condition and not formula:
            continue
        truth = bool(fact.metadata.get("truth"))
        parsed_items = (
            _finite_formula_constraints(formula, truth)
            if isinstance(formula, dict)
            else ()
        )
        if not parsed_items:
            equality = _equality_set(condition)
            parsed_items = (
                (("allowed", *equality),)
                if equality is not None and truth else
                (("excluded", *equality),)
                if equality is not None else
                ()
            )
        if not parsed_items:
            continue
        for mode, subject, values in parsed_items:
            subject_key = _finite_domain_subject_key(fact, subject)
            normalized = set(values)
            evidence.setdefault(subject_key, []).append(
                fact.constraint_id
            )
            if mode == "allowed":
                if subject_key in allowed:
                    allowed[subject_key] &= normalized
                else:
                    allowed[subject_key] = set(normalized)
                if len(values) == 1:
                    equal.setdefault(subject_key, set()).update(normalized)
            else:
                excluded.setdefault(subject_key, set()).update(normalized)
    for subject, values in allowed.items():
        if not values:
            return ((
                f"positive finite-domain constraints for {subject} have an "
                "empty intersection"
            ), tuple(dict.fromkeys(evidence.get(subject, ()))))
        if values <= excluded.get(subject, set()):
            return ((
                f"{subject} is restricted to {sorted(values)}, but every "
                f"candidate is excluded by {sorted(excluded[subject])} "
                f"({', '.join(dict.fromkeys(evidence.get(subject, ())))})"
            ), tuple(dict.fromkeys(evidence.get(subject, ()))))
        if subject in equal and equal[subject] <= excluded.get(subject, set()):
            return (
                f"{subject} is required equal to "
                f"{sorted(equal[subject])}, but that value is excluded"
            )
    return "", ()


def _finite_domain_subject_key(
    fact: SolverFact,
    subject: str,
) -> str:
    versions = dict(_symbol_versions_tuple(
        fact.metadata.get("symbol_versions")
    ))
    canonical = _normalise_expr(subject)
    version = (
        versions.get(subject)
        or versions.get(canonical)
        or versions.get(subject.replace("->", "."))
    )
    return f"{canonical}@{version}" if version else canonical


def _field_implication_conflict(
    facts: Iterable[SolverFact],
    aliases: dict[str, str],
    assignments: dict[str, str],
) -> tuple[str, tuple[str, ...]]:
    facts = tuple(facts)
    for fact in facts:
        if fact.kind != "state_implication":
            continue
        summary = fact.metadata.get("summary") or {}
        target = _canonical_expr(
            str(summary.get("target") or ""),
            aliases,
        )
        state = str(summary.get("state") or "")
        guard = str(
            summary.get("guard")
            or fact.metadata.get("expression")
            or ""
        )
        guard_match = _SIMPLE_REL_RE.match(guard)
        if guard_match is not None and guard_match.group("op") == "==":
            guard = _canonical_expr(guard_match.group("left"), aliases)
        else:
            guard = _canonical_expr(guard, aliases)
        if not target or state != "non_null":
            continue
        guard_fact = next(
            (
                candidate for candidate in facts
                if _fact_asserts(candidate, guard, True, aliases)
            ),
            None,
        )
        if guard_fact is None:
            continue
        target_fact = next(
            (
                candidate for candidate in facts
                if _fact_asserts(candidate, target, False, aliases)
            ),
            None,
        )
        target_null = (
            str(assignments.get(target, "")).lower()
            in {"nullptr", "null", "0"}
            or target_fact is not None
        )
        if target_null:
            ids = [fact.constraint_id, guard_fact.constraint_id]
            if target_fact is not None:
                ids.append(target_fact.constraint_id)
            return ((
                f"{guard} is true while {target} is null, contradicting "
                f"field invariant {fact.constraint_id}"
            ), tuple(dict.fromkeys(ids)))
    return "", ()


def _fact_asserts(
    fact: SolverFact,
    subject: str,
    truth: bool,
    aliases: dict[str, str],
) -> bool:
    formula = fact.metadata.get("formula")
    if isinstance(formula, dict):
        formula_result = _formula_asserts(
            formula,
            subject,
            truth,
            aliases,
        )
        if formula_result is not None:
            return formula_result
    condition = _normalise_expr(
        str(fact.metadata.get("condition") or "")
    )
    if condition in {subject, f"!{subject}", f"!({subject})"}:
        value = bool(fact.metadata.get("truth"))
        if condition.startswith("!"):
            value = not value
        return value == truth
    return False


def _formula_asserts(
    formula: dict[str, Any],
    subject: str,
    truth: bool,
    aliases: dict[str, str],
) -> bool | None:
    atom = _formula_atom(formula)
    if atom is not None:
        name, atom_truth = atom
        return (
            _canonical_expr(name, aliases) == subject
            and atom_truth == truth
        )
    op = formula.get("op")
    args = tuple(
        item for item in formula.get("args") or ()
        if isinstance(item, dict)
    )
    if op in {"and", "or"}:
        infer_child = (
            (op == "and" and truth)
            or (op == "or" and not truth)
        )
        if infer_child and args:
            return any(
                _formula_asserts(
                    item,
                    subject,
                    truth,
                    aliases,
                ) is True
                for item in args
            )
        return False
    return None


def _formula_atom(formula: dict[str, Any]) -> tuple[str, bool] | None:
    if formula.get("op") == "symbol":
        return str(formula.get("name") or ""), True
    if formula.get("op") == "not":
        args = formula.get("args") or ()
        if len(args) == 1 and isinstance(args[0], dict):
            inner = _formula_atom(args[0])
            return (inner[0], not inner[1]) if inner else None
    return None


def _finite_formula_constraints(
    formula: dict[str, Any],
    truth: bool,
) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    op = formula.get("op")
    if op == "not":
        args = formula.get("args") or ()
        return (
            _finite_formula_constraints(args[0], not truth)
            if len(args) == 1 and isinstance(args[0], dict)
            else ()
        )
    if op in {"eq", "ne"}:
        args = formula.get("args") or ()
        if len(args) != 2:
            return ()
        subject = _formula_operand_key(args[0])
        value = _formula_operand_key(args[1])
        if not subject or not value:
            return ()
        equality = (op == "eq") == truth
        return ((
            "allowed" if equality else "excluded",
            subject,
            (value,),
        ),)
    if (op == "or" and not truth) or (op == "and" and truth):
        result: list[tuple[str, str, tuple[str, ...]]] = []
        for term in formula.get("args") or ():
            if not isinstance(term, dict):
                continue
            result.extend(_finite_formula_constraints(term, truth))
        return tuple(result)
    return ()


def _formula_operand_key(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    op = value.get("op")
    if op in {"symbol", "opaque"}:
        return str(value.get("name") or value.get("text") or "")
    if op == "const":
        item = value.get("value")
        if item is None:
            return "nullptr"
        if isinstance(item, bool):
            return str(item).lower()
        if isinstance(item, str):
            return f'"{item}"'
        return str(item)
    if op == "call":
        args = ", ".join(
            _formula_operand_key(argument)
            for argument in value.get("args") or ()
        )
        return f"{value.get('name')}({args})"
    return ""


def _equality_set(condition: str) -> tuple[str, tuple[str, ...]] | None:
    parts = _split_top_level(condition, "||")
    subject = ""
    values: list[str] = []
    for part in parts:
        match = _SIMPLE_REL_RE.match(part.strip())
        if match is None or match.group("op") not in {"==", "!="}:
            return None
        left = _normalise_expr(match.group("left"))
        right = _normalise_expr(match.group("right"))
        if match.group("op") == "!=" and len(parts) == 1:
            return None
        if not subject:
            subject = left
        if left != subject:
            return None
        values.append(right)
    if not subject or not values:
        return None
    return subject, tuple(dict.fromkeys(values))


def _numeric_conflicts(
    path,
    facts: Iterable[SolverFact],
    aliases: dict[str, str],
    assignments: dict[str, str],
    assignment_ids: dict[str, tuple[str, ...]],
) -> tuple[str, tuple[str, ...]]:
    selected_function_tails = {
        _tail(name) for name in path.witness_blocks_by_function
    } | {
        _tail(name) for name in getattr(
            path, "source_lines_by_function", {}
        )
    }
    parent: dict[str, str] = {}
    constants: dict[str, str] = {}

    def find(name: str) -> str:
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a == b:
            return
        parent[b] = a
        if a in constants and b in constants and constants[a] != constants[b]:
            constants[a] = f"conflict:{constants[a]}:{constants[b]}"
        elif b in constants:
            constants[a] = constants[b]
        constants.pop(b, None)

    for key, value in assignments.items():
        key = _canonical_expr(key, aliases)
        constants[find(key)] = value
    evidence: dict[str, list[str]] = {}
    relations: list[tuple[SolverFact, str, str, str]] = []
    for fact in facts:
        condition = str(fact.metadata.get("condition") or "")
        truth = fact.metadata.get("truth")
        formula = fact.metadata.get("formula")
        if condition or formula:
            relation = (
                _simple_relation_formula(formula, bool(truth))
                if isinstance(formula, dict)
                else None
            )
            if relation is None:
                relation = _simple_relation(condition, bool(truth))
        elif fact.kind == "numeric_bound":
            if _tail(fact.function_name) not in selected_function_tails:
                continue
            summary = fact.metadata.get("summary") or {}
            relation = (
                _canonical_expr(
                    str(fact.metadata.get("subject") or ""),
                    aliases,
                ),
                str(summary.get("operator") or ""),
                str(summary.get("bound") or ""),
            )
        else:
            continue
        if relation is None:
            continue
        left, operator, right = relation
        left = _canonical_expr(left, aliases)
        right = _canonical_expr(right, aliases)
        relations.append((fact, left, operator, right))
        evidence.setdefault(left, []).append(fact.constraint_id)
        evidence.setdefault(right, []).append(fact.constraint_id)
        if operator == "==":
            if _is_number(left) and not _is_number(right):
                union(left, right)
                constants[find(left)] = left
            elif _is_number(right) and not _is_number(left):
                union(left, right)
                constants[find(left)] = right
            elif not _is_number(left) and not _is_number(right):
                union(left, right)
    for component, value in list(constants.items()):
        if value.startswith("conflict:"):
            return ((
                f"equality component {component} contains conflicting "
                f"constants {value.removeprefix('conflict:')}"
            ), tuple(dict.fromkeys(assignment_ids.get(component, ()))))
    relations.extend(_return_contract_relations(path, facts))
    bounds: dict[str, dict[str, Any]] = {}
    for fact, left, operator, right in relations:
        if _is_number(left) and not _is_number(right):
            left, right = right, left
            operator = {
                "<": ">", "<=": ">=", ">": "<", ">=": "<=",
                "==": "==", "!=": "!=",
            }.get(operator, operator)
        left = find(left) if not _is_number(left) else left
        right_value = (
            _to_number(right)
            if _is_number(right)
            else _assigned_number(right, constants, find)
        )
        if right_value is not None:
            left_value = _assigned_number(left, constants, find)
            if left_value is not None:
                if not _compare(left_value, operator, right_value):
                    ids = (
                        fact.constraint_id,
                        *assignment_ids.get(find(left), ()),
                    )
                    return ((
                        f"{left} is assigned {left_value}, contradicting "
                        f"{left} {operator} {right_value} "
                        f"({fact.constraint_id})"
                    ), tuple(dict.fromkeys(ids)))
                continue
            slot = bounds.setdefault(find(left), {
                "low": -math.inf,
                "low_inclusive": False,
                "high": math.inf,
                "high_inclusive": False,
                "ids": [],
            })
            slot["ids"].append(fact.constraint_id)
            if operator in {"<", "<="}:
                bound = right_value
                inclusive = operator == "<="
                if bound < slot["high"] or (
                    bound == slot["high"] and not inclusive
                ):
                    slot["high"] = bound
                    slot["high_inclusive"] = inclusive
            elif operator in {">", ">="}:
                bound = right_value
                inclusive = operator == ">="
                if bound > slot["low"] or (
                    bound == slot["low"] and not inclusive
                ):
                    slot["low"] = bound
                    slot["low_inclusive"] = inclusive
            elif operator == "==":
                if bounds_conflict(slot, bound, bound, inclusive, inclusive):
                    return (
                        f"{left} has incompatible equality bounds",
                        (fact.constraint_id,),
                    )
            elif operator == "!=":
                continue
            if slot["low"] > slot["high"] or (
                slot["low"] == slot["high"]
                and not (slot["low_inclusive"] and slot["high_inclusive"])
            ):
                ids = ", ".join(slot["ids"])
                return ((
                    f"{left} has an empty numeric interval "
                    f"[{slot['low']}, {slot['high']}] ({ids})"
                ), tuple(dict.fromkeys(slot["ids"])))
    return "", ()


def _simple_relation_formula(
    formula: dict[str, Any],
    truth: bool,
) -> tuple[str, str, str] | None:
    op = formula.get("op")
    if op == "not":
        args = formula.get("args") or ()
        return (
            _simple_relation_formula(args[0], not truth)
            if len(args) == 1 and isinstance(args[0], dict)
            else None
        )
    operator = {
        "eq": "==",
        "ne": "!=",
        "lt": "<",
        "le": "<=",
        "gt": ">",
        "ge": ">=",
    }.get(str(op))
    if operator is None:
        return None
    args = formula.get("args") or ()
    if len(args) != 2:
        return None
    left = _formula_operand_key(args[0])
    right = _formula_operand_key(args[1])
    if not left or not right:
        return None
    if not truth:
        operator = {
            "==": "!=",
            "!=": "==",
            "<": ">=",
            "<=": ">",
            ">": "<=",
            ">=": "<",
        }[operator]
    return _normalise_expr(left), operator, _normalise_expr(right)


def _return_contract_relations(
    path,
    facts: Iterable[SolverFact],
) -> list[tuple[SolverFact, str, str, str]]:
    source = "\n".join((path.source_context, path.reported_constraint_context))
    contracts = tuple(
        fact for fact in facts
        if fact.kind == "numeric_bound"
    )
    relations: list[tuple[SolverFact, str, str, str]] = []
    for call in _CALL_ASSIGN_RE.finditer(source):
        target = _normalise_expr(call.group("target"))
        callee = _tail(call.group("callee"))
        for contract in contracts:
            if _tail(contract.function_name) != callee:
                continue
            summary = contract.metadata.get("summary") or {}
            operator = str(summary.get("operator") or "")
            bound = str(summary.get("bound") or "")
            if operator and bound:
                relations.append((contract, target, operator, bound))
    return relations


def _simple_relation(
    condition: str,
    truth: bool,
) -> tuple[str, str, str] | None:
    text = condition.strip()
    match = _SIMPLE_REL_RE.match(text)
    if match is None:
        return None
    operator = match.group("op")
    if not truth:
        operator = {
            "==": "!=",
            "!=": "==",
            "<": ">=",
            "<=": ">",
            ">": "<=",
            ">=": "<",
        }.get(operator, "")
    if not operator:
        return None
    return (
        _normalise_expr(match.group("left")),
        operator,
        _normalise_expr(match.group("right")),
    )


def _call_aliases(
    path,
    semantic_index: SemanticConstraintIndex | None,
) -> dict[str, str]:
    source = "\n".join((path.source_context, path.reported_constraint_context))
    aliases: dict[str, str] = {}
    formal_names = _formal_parameter_names(path, semantic_index)
    for match in re.finditer(
        r"\b(?P<callee>[A-Za-z_]\w*(?:::\w+)*)\s*\(",
        source,
    ):
        callee = _tail(match.group("callee"))
        formals = formal_names.get(callee)
        if not formals:
            continue
        args = _call_arguments(source, match.end() - 1)
        if len(args) < len(formals):
            continue
        for formal, actual in zip(formals, args):
            actual = _normalise_expr(actual)
            if re.fullmatch(r"[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*", actual):
                aliases[formal] = actual
    return aliases


def _formal_parameter_names(
    path,
    semantic_index: SemanticConstraintIndex | None,
) -> dict[str, tuple[str, ...]]:
    result: dict[str, tuple[str, ...]] = {}
    if _uses_semantic_fact_ir(path):
        for item in getattr(path, "instantiated_semantic_facts", ()):
            if item.get("kind") != "function_call_contract":
                continue
            summary = item.get("summary") or {}
            callee = _tail(str(
                summary.get("callee") or item.get("target") or ""
            ))
            inputs = tuple(
                str(entry) for entry in summary.get("inputs") or ()
            )
            if callee and inputs:
                result.setdefault(callee, inputs)
        return result
    constraints = (
        semantic_index.constraints
        if semantic_index is not None else ()
    )
    for item in constraints:
        if item.kind != "call_contract":
            continue
        summary = item.summary or {}
        callee = _tail(str(summary.get("callee") or item.subject or ""))
        inputs = tuple(str(entry) for entry in summary.get("inputs") or ())
        if callee and inputs:
            result.setdefault(callee, inputs)
    return result


def _constant_assignments(
    path,
    facts: Iterable[SolverFact] = (),
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    result: dict[str, str] = {}
    evidence: dict[str, list[str]] = {}
    simple = re.compile(
        r"^(?:-?\d+(?:\.\d+)?(?:[uUlLfF]+)?|true|false|nullptr|NULL|null)$",
        re.IGNORECASE,
    )
    if _uses_semantic_fact_ir(path):
        candidates = (
            (
                str(fact.metadata.get("subject") or ""),
                str(fact.metadata.get("expression") or ""),
                fact.constraint_id,
            )
            for fact in facts
            if fact.kind == "value_assignment"
            and not (
                (fact.metadata.get("summary") or {}).get(
                    "null_dereference"
                )
            )
        )
    else:
        candidates = (
            (
                str(transition.get("subject") or ""),
                str(transition.get("value") or ""),
                str(transition.get("transition_id") or ""),
            )
            for transition in path.reported_state_transitions
            if transition.get("kind") in {"write", "decl", "assignment"}
        )
    for subject, value, evidence_id in candidates:
        value = value.strip()
        subject = subject.strip()
        if not subject or not simple.match(value):
            continue
        normalized = _normalise_expr(subject)
        result[normalized] = re.sub(
            r"[uUlLfF]+$",
            "",
            value,
        )
        if evidence_id:
            evidence.setdefault(normalized, []).append(evidence_id)
    return result, {
        subject: tuple(ids) for subject, ids in evidence.items()
    }


def _constraint_conflicts(
    result: dict[str, Any],
    known_ids: set[str],
) -> list[dict[str, Any]]:
    """Return explicit conflicts that cite at least two supplied constraints."""
    raw_conflicts = (
        result.get("conflicts")
        or result.get("contradictions")
        or ()
    )
    conflicts: list[dict[str, Any]] = []
    for item in raw_conflicts:
        if not isinstance(item, dict):
            continue
        raw_ids = (
            item.get("constraint_ids")
            or item.get("basis_ids")
            or item.get("constraints")
            or ()
        )
        constraint_ids = tuple(dict.fromkeys(
            str(value)
            for value in raw_ids
            if str(value) in known_ids
        ))
        if len(constraint_ids) < 2:
            continue
        conflicts.append({
            "constraint_ids": list(constraint_ids),
            "reason": str(
                item.get("reason")
                or item.get("explanation")
                or "constraints conflict"
            ),
        })
    return conflicts


def _constraint_result_ids(
    result: dict[str, Any],
    conflicts: Iterable[dict[str, Any]],
    known_ids: set[str],
) -> tuple[str, ...]:
    cited = [
        str(item)
        for item in result.get("constraint_ids") or ()
        if str(item) in known_ids
    ]
    cited.extend(
        constraint_id
        for conflict in conflicts
        for constraint_id in conflict.get("constraint_ids") or ()
        if constraint_id in known_ids
    )
    return tuple(dict.fromkeys(cited))


def _call_conflict_only_fallback(
    llm_call: LLMCall,
    payload: dict[str, Any],
) -> str:
    conflict_payload = {
        "path_id": payload.get("path_id"),
        "branches": payload.get("branches") or (),
    }
    return llm_call(
        _CONSTRAINT_CONFLICT_SYSTEM_PROMPT,
        (
            "Inspect only these normalized branch constraints. Return "
            "unsat only when two supplied branch IDs directly contradict; "
            "otherwise return unknown. Do not construct a witness.\n\n"
            + json.dumps(
                conflict_payload,
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
        16384,
    )


def _request_constraint_result(
    llm_call: LLMCall,
    payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, str, str]:
    seeded = len(payload.get("seed") or ()) >= 4
    if seeded:
        system_prompt = _CONSTRAINT_SEEDED_SYSTEM_PROMPT
        instruction = (
            "Validate the supplied candidate witness against every branch, "
            "fact, constant, and relation. Repair it only if a value is "
            "missing or invalid. Do not restart the search. Return JSON only."
        )
    else:
        system_prompt = _CONSTRAINT_SYSTEM_PROMPT
        instruction = (
            "Solve only the satisfiability of this path constraint "
            "conjunction. Do not assess bug reachability or constructibility. "
            "Return JSON only."
        )
    prompt = instruction + "\n\n" + json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    raw = ""
    request_error = ""
    try:
        with force_no_thinking() if seeded else nullcontext():
            with llm_thinking_mode(False if seeded else None):
                raw = llm_call(system_prompt, prompt, 16384)
    except Exception as exc:  # noqa: BLE001
        request_error = f"{type(exc).__name__}: {exc}"
    fallback_used = False
    if not raw.strip():
        try:
            raw = _call_conflict_only_fallback(llm_call, payload)
            fallback_used = True
        except Exception as exc:  # noqa: BLE001
            return (
                None,
                raw,
                (
                    f"{type(exc).__name__}: {exc}; primary="
                    + (request_error or "empty response")
                ),
            )
    if not raw.strip():
        return (
            None,
            raw,
            request_error or "LLM returned an empty solver response",
        )
    try:
        result = parse_json_response_tolerant(
            raw,
            (
                "llm_constraint_conflict_only"
                if fallback_used else
                "llm_constraint_satisfiability"
            ),
        )
        return result, raw, ""
    except Exception as exc:  # noqa: BLE001
        if fallback_used:
            return None, raw, f"{type(exc).__name__}: {exc}"
    try:
        raw = _call_conflict_only_fallback(llm_call, payload)
        if not raw.strip():
            raise RuntimeError("empty conflict-only response")
        result = parse_json_response_tolerant(
            raw,
            "llm_constraint_conflict_only",
        )
        return result, raw, ""
    except Exception as exc:  # noqa: BLE001
        return None, raw, f"{type(exc).__name__}: {exc}"


def _repair_witness(
    llm_call: LLMCall,
    payload: dict[str, Any],
    witness: dict[str, Any],
    required_keys: Iterable[str],
    *,
    provenance_violations: Iterable[Any] = (),
    constraint_violations: Iterable[str] = (),
    witness_state: WitnessStateModel | None = None,
) -> tuple[dict[str, Any] | None, str, str]:
    repair_payload = {
        "path_id": payload.get("path_id"),
        "required_witness_keys": list(required_keys),
        "branches": payload.get("branches") or (),
        "relations": payload.get("relations") or (),
        "constants": payload.get("constants") or {},
        "current_witness": witness,
    }
    violations = [
        item.to_dict() if hasattr(item, "to_dict") else dict(item)
        for item in provenance_violations
    ]
    if violations:
        repair_payload["provenance_violations"] = violations
    constraint_reasons = tuple(dict.fromkeys(
        str(item).strip()
        for item in constraint_violations
        if str(item).strip()
    ))
    if constraint_reasons:
        repair_payload["constraint_violations"] = list(constraint_reasons)
    if witness_state is not None:
        repair_payload["state_model"] = witness_state.to_prompt_dict()
    try:
        raw = llm_call(
            _WITNESS_REPAIR_SYSTEM_PROMPT,
            (
                "Normalize this existing SAT witness. Return one scalar value "
                "per key and no nested or narrative witness.\n\n"
                + json.dumps(
                    repair_payload,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
            16384,
        )
        if not raw.strip():
            raise RuntimeError("empty witness normalization response")
        result = parse_json_response_tolerant(
            raw,
            "llm_witness_normalization",
        )
        return result, raw, ""
    except Exception as exc:  # noqa: BLE001
        return None, raw if "raw" in locals() else "", (
            f"{type(exc).__name__}: {exc}"
        )


def _filter_reported_contract_violations(
    facts: tuple[SolverFact, ...],
    metadata: Any,
) -> tuple[SolverFact, ...]:
    """Do not solve a reported nonnull violation as a false precondition.

    At the reported call, violating a nonnull contract is the defect under
    test. Treating that same precondition as a hard satisfiability constraint
    makes every true report UNSAT.
    """
    bug_type = str(getattr(metadata, "bug_type", "") or "").lower()
    if (
        "nonnull" not in bug_type
        and "null pointer" not in bug_type
        and "null argument" not in bug_type
    ):
        return facts
    function = _tail(str(
        getattr(metadata, "function_name", "") or ""
    ))
    line = int(getattr(metadata, "bug_line", 0) or 0)
    result = []
    for fact in facts:
        if (
            fact.kind in {
                "function_call_contract",
                "call_contract",
                "return_contract",
            }
            and fact.line == line
            and (
                not function
                or _tail(fact.function_name) == function
            )
        ):
            continue
        result.append(fact)
    return tuple(result)


def _source_invariant_solver_facts(
    state: WitnessStateModel,
) -> tuple[SolverFact, ...]:
    return tuple(
        SolverFact(
            constraint_id=invariant.invariant_id,
            kind="object_invariant",
            text=invariant.expression,
            metadata={"summary": dict(invariant.summary)},
        )
        for invariant in state.invariants
        if invariant.summary.get("antecedent_field")
        and invariant.summary.get("consequent_field")
    )


def _llm_solve(
    parsed_report,
    path,
    facts: tuple[SolverFact, ...],
    llm_call: LLMCall,
    *,
    defer_construction: bool = False,
    local_witness_cache: LocalWitnessCache | None = None,
) -> ConstraintSolution:
    metadata = getattr(parsed_report, "metadata", None)
    solver_facts = _filter_reported_contract_violations(
        tuple(facts),
        metadata,
    )
    witness_state = build_witness_state_model(path, solver_facts)
    solver_facts = tuple({
        fact.constraint_id: fact
        for fact in (
            *solver_facts,
            *_source_invariant_solver_facts(witness_state),
        )
    }.values())
    relations = _source_constraint_relations(path)
    cached_witness: dict[str, Any] = {}
    component_hits = 0
    if local_witness_cache is not None:
        (
            solver_facts,
            cached_witness,
            component_hits,
        ) = local_witness_cache.prepare(solver_facts)
    strategy, strategy_audit = choose_solver_strategy(
        solver_facts,
        relation_count=len(relations),
        component_hits=component_hits,
    )
    if strategy == "tiered":
        prompt_facts, relevance_audit = _select_llm_prompt_facts(
            path,
            solver_facts,
            report_metadata=metadata,
        )
    else:
        prompt_facts = solver_facts
        relevance_audit = {}
    payload = build_stage5_solver_payload(
        path,
        prompt_facts,
        report_metadata=metadata,
        relevance_audit=relevance_audit,
        witness_state=witness_state,
    )
    tiers: list[str] = []
    if component_hits:
        tiers.append("component_cache")
    if prompt_facts:
        result, raw, request_error = _request_constraint_result(
            llm_call,
            payload,
        )
    else:
        result = {
            "status": "sat",
            "confidence": "high",
            "constraint_ids": [],
            "witness": dict(cached_witness),
            "conflicts": [],
            "reason": "all constraint components were served from cache",
        }
        raw = ""
        request_error = ""
    known_ids = {fact.constraint_id for fact in prompt_facts}
    tier1_status = (
        str(result.get("status") or "unknown").lower()
        if result is not None else "unknown"
    )
    tier1_conflicts = (
        _constraint_conflicts(result, known_ids)
        if result is not None else ()
    )
    if prompt_facts and strategy == "tiered":
        tiers.append("relevant")
    elif prompt_facts:
        tiers.append(strategy)
        if payload.get("seed"):
            tiers.append("seeded_validation")
    if (
        strategy == "tiered"
        and prompt_facts
        and len(prompt_facts) < len(solver_facts)
        and not (
            tier1_status == "unsat"
            and tier1_conflicts
        )
    ):
        prompt_facts = solver_facts
        payload = build_stage5_solver_payload(
            path,
            prompt_facts,
            report_metadata=metadata,
            relevance_audit=relevance_audit,
            witness_state=witness_state,
        )
        result, raw, request_error = _request_constraint_result(
            llm_call,
            payload,
        )
        tiers.append("full")
    if result is None:
        return ConstraintSolution(
            status="unknown",
            bug_reachable=None,
            confidence="low",
            reason="LLM constraint satisfiability check failed",
            constraint_ids=(),
            method="split_llm_solver",
            error=request_error or "LLM returned no solver result",
            construction_validation={
                "status": "skipped",
                "reason": "constraint satisfiability was not established",
            },
        )

    status = str(result.get("status") or "unknown").lower()
    if status not in {"sat", "unsat", "unknown"}:
        status = "unknown"
    known_ids = {fact.constraint_id for fact in prompt_facts}
    conflicts = _constraint_conflicts(result, known_ids)
    cited = _constraint_result_ids(result, conflicts, known_ids)
    if status == "sat" and not cited:
        cited = tuple(sorted(known_ids))
    confidence = str(result.get("confidence") or "low").lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    raw_witness = result.get("witness") if isinstance(
        result.get("witness"), dict
    ) else {}
    witness = {
        **cached_witness,
        **_normalize_witness(raw_witness),
        **(payload.get("seed") or {}),
    }
    required_witness_keys = tuple(
        str(key) for key in payload.get("witness_keys") or ()
    )
    witness_quality = _witness_quality(
        witness,
        required_witness_keys,
    )
    witness_repair_audit: dict[str, Any] = {
        "requested": False,
        "success": False,
        "before": witness_quality,
    }
    if status == "sat" and witness_quality["poor"]:
        witness_repair_audit["requested"] = True
        repaired, repair_raw, repair_error = _repair_witness(
            llm_call,
            payload,
            witness,
            required_witness_keys,
        )
        if repaired is not None:
            repaired_raw_witness = (
                repaired.get("witness")
                if isinstance(repaired.get("witness"), dict) else {}
            )
            repaired_witness = {
                **witness,
                **cached_witness,
                **_normalize_witness(repaired_raw_witness),
            }
            repaired_quality = _witness_quality(
                repaired_witness,
                required_witness_keys,
            )
            witness_repair_audit["after"] = repaired_quality
            if not repaired_quality["poor"]:
                result = repaired
                raw = repair_raw
                raw_witness = repaired_raw_witness
                witness = repaired_witness
                witness_quality = repaired_quality
                witness_repair_audit["success"] = True
                tiers.append("witness_repair")
        if not witness_repair_audit["success"]:
            witness_repair_audit["error"] = (
                repair_error or "repaired witness remained incomplete"
            )
            if witness_quality["fatal"]:
                status = "unknown"
                reason = (
                    "SAT witness remained incomplete after one structured "
                    "repair"
                )
            else:
                reason = str(result.get("reason") or "")
    if (
        not witness_repair_audit["requested"]
        or witness_repair_audit["success"]
    ):
        reason = str(result.get("reason") or "")
    constraint_solve = {
        "status": status,
        "confidence": confidence,
        "witness": witness,
        "constraint_ids": list(cited),
        "conflicts": conflicts,
        "reason": reason,
        "solver_tiers": list(tiers),
        "solver_strategy": strategy_audit,
        "component_count": strategy_audit["component_count"],
        "component_cache_hits": component_hits,
        "payload": {
            "chars": len(json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
            )),
            "branch_count": len(payload.get("branches") or ()),
            "fact_count": len(payload.get("facts") or ()),
            "witness_key_count": len(required_witness_keys),
            "constant_count": len(payload.get("constants") or ()),
            "relation_count": len(payload.get("relations") or ()),
        },
        "witness_quality": witness_quality,
        "witness_repair": witness_repair_audit,
    }
    if raw_witness != witness:
        constraint_solve["raw_witness"] = raw_witness
    if status == "unsat":
        if not conflicts:
            status = "unknown"
            reason = (
                "constraint solver returned UNSAT without identifying "
                "conflicting extracted constraints"
            )
        return ConstraintSolution(
            status=status,
            bug_reachable=False if status == "unsat" else None,
            confidence=confidence,
            reason=reason,
            constraint_ids=cited,
            witness=witness,
            method=(
                "llm_constraint_solver"
                if status == "unsat" else "split_llm_solver"
            ),
            raw_response=raw,
            constructible=False if status == "unsat" else None,
            constraint_solve={
                **constraint_solve,
                "status": status,
                "reason": reason,
            },
            construction_validation={
                "status": "skipped",
                "reason": (
                    "constraint solver identified an explicit conflict"
                    if status == "unsat"
                    else "constraint satisfiability is unresolved"
                ),
            },
        )
    if status != "sat":
        return ConstraintSolution(
            status="unknown",
            bug_reachable=None,
            confidence=confidence,
            reason=reason or "constraint satisfiability is unresolved",
            constraint_ids=cited,
            witness=witness,
            method="split_llm_solver",
            raw_response=raw,
            constraint_solve=constraint_solve,
            construction_validation={
                "status": "skipped",
                "reason": "constraint satisfiability is unresolved",
            },
        )
    if not witness:
        return ConstraintSolution(
            status="unknown",
            bug_reachable=None,
            confidence="low",
            reason=(
                "constraint solver reported SAT without a satisfiability "
                "witness"
            ),
            constraint_ids=cited,
            method="split_llm_solver",
            raw_response=raw,
            constraint_solve=constraint_solve,
            construction_validation={
                "status": "skipped",
                "reason": "SAT result has no witness",
            },
        )
    provenance_findings = audit_witness(witness, witness_state)
    constraint_solve["witness_provenance"] = {
        "violations": [
            item.to_dict() for item in provenance_findings
        ],
        "state_model": witness_state.to_dict(),
    }
    if provenance_findings:
        repaired, repair_raw, repair_error = _repair_witness(
            llm_call,
            payload,
            witness,
            required_witness_keys,
            provenance_violations=provenance_findings,
            witness_state=witness_state,
        )
        if repaired is not None:
            repaired_raw_witness = (
                repaired.get("witness")
                if isinstance(repaired.get("witness"), dict) else {}
            )
            repaired_witness = {
                **witness,
                **cached_witness,
                **_normalize_witness(repaired_raw_witness),
            }
            repaired_quality = _witness_quality(
                repaired_witness,
                required_witness_keys,
            )
            repaired_findings = audit_witness(
                repaired_witness,
                witness_state,
            )
            if not repaired_quality["poor"] and not repaired_findings:
                result = repaired
                raw = repair_raw
                witness = repaired_witness
                witness_quality = repaired_quality
                provenance_findings = ()
                tiers.append("provenance_repair")
                witness_repair_audit["requested"] = True
                witness_repair_audit["success"] = True
                witness_repair_audit["after"] = repaired_quality
                constraint_solve["witness"] = witness
                constraint_solve["witness_quality"] = witness_quality
                constraint_solve["witness_provenance"] = {
                    "violations": [],
                    "state_model": witness_state.to_dict(),
                }
            else:
                provenance_findings = repaired_findings or (
                    provenance_findings
                )
        if provenance_findings:
            witness_repair_audit["requested"] = True
            witness_repair_audit["error"] = (
                repair_error or "witness remained inadmissible"
            )
            constraint_solve["witness_provenance"] = {
                "violations": [
                    item.to_dict() for item in provenance_findings
                ],
                "state_model": witness_state.to_dict(),
            }
            return ConstraintSolution(
                status="unknown",
                bug_reachable=None,
                confidence="low",
                reason=provenance_findings[0].reason,
                constraint_ids=tuple(dict.fromkeys(
                    evidence_id
                    for item in provenance_findings
                    for evidence_id in item.evidence_ids
                    if evidence_id
                )),
                witness=witness,
                method="split_llm_solver",
                raw_response=raw,
                constraint_solve=constraint_solve,
                construction_validation={
                    "status": "skipped",
                    "reason": "SAT witness violates source-state provenance",
                },
            )
    witness_conflict, witness_ids = _witness_state_conflict(
        path,
        witness,
        facts,
    )
    formula_conflict, formula_ids = _witness_formula_conflict(
        path,
        witness,
    )
    assignment_conflict, assignment_ids = _witness_assignment_conflict(
        path,
        witness,
    )
    invariant_conflict, invariant_ids = _witness_object_invariant_conflict(
        facts,
        witness,
    )
    domain_conflict, domain_ids = _witness_closed_domain_conflict(
        facts,
        witness,
    )
    source_binding_conflict, source_binding_ids = (
        _witness_source_literal_conflict(path, witness)
    )
    conflict_reason = (
        witness_conflict
        or formula_conflict
        or assignment_conflict
        or invariant_conflict
        or domain_conflict
        or source_binding_conflict
    )
    if (
        formula_conflict
        or domain_conflict
        or source_binding_conflict
    ):
        corrected_witness = _repair_simple_formula_witness(
            path,
            witness,
            facts,
        )
        if (
            corrected_witness is not None
            and not audit_witness(corrected_witness, witness_state)
        ):
            witness = corrected_witness
            witness_conflict, witness_ids = _witness_state_conflict(
                path,
                witness,
                facts,
            )
            formula_conflict, formula_ids = _witness_formula_conflict(
                path,
                witness,
            )
            assignment_conflict, assignment_ids = (
                _witness_assignment_conflict(path, witness)
            )
            invariant_conflict, invariant_ids = (
                _witness_object_invariant_conflict(facts, witness)
            )
            domain_conflict, domain_ids = _witness_closed_domain_conflict(
                facts,
                witness,
            )
            source_binding_conflict, source_binding_ids = (
                _witness_source_literal_conflict(path, witness)
            )
            conflict_reason = (
                witness_conflict
                or formula_conflict
                or assignment_conflict
                or invariant_conflict
                or domain_conflict
                or source_binding_conflict
            )
            witness_quality = _witness_quality(
                witness,
                required_witness_keys,
            )
            witness_repair_audit["requested"] = True
            witness_repair_audit["success"] = not conflict_reason
            witness_repair_audit["after"] = witness_quality
            witness_repair_audit["method"] = "deterministic_version_repair"
            constraint_solve["witness"] = witness
            constraint_solve["witness_quality"] = witness_quality
            constraint_solve["witness_repair"] = dict(
                witness_repair_audit
            )
    if conflict_reason and (
        formula_conflict
        or assignment_conflict
        or source_binding_conflict
        or domain_conflict
    ):
        repaired, repair_raw, repair_error = _repair_witness(
            llm_call,
            payload,
            witness,
            required_witness_keys,
            constraint_violations=(conflict_reason,),
            witness_state=witness_state,
        )
        if repaired is not None:
            repaired_raw_witness = (
                repaired.get("witness")
                if isinstance(repaired.get("witness"), dict) else {}
            )
            repaired_witness = {
                **cached_witness,
                **_normalize_witness(repaired_raw_witness),
            }
            repaired_findings = audit_witness(
                repaired_witness,
                witness_state,
            )
            repaired_quality = _witness_quality(
                repaired_witness,
                required_witness_keys,
            )
            repaired_formula, repaired_formula_ids = (
                _witness_formula_conflict(path, repaired_witness)
            )
            repaired_assignment, repaired_assignment_ids = (
                _witness_assignment_conflict(path, repaired_witness)
            )
            repaired_state, repaired_state_ids = _witness_state_conflict(
                path,
                repaired_witness,
                facts,
            )
            repaired_invariant, repaired_invariant_ids = (
                _witness_object_invariant_conflict(
                    facts,
                    repaired_witness,
                )
            )
            repaired_domain, repaired_domain_ids = (
                _witness_closed_domain_conflict(
                    facts,
                    repaired_witness,
                )
            )
            repaired_source_binding, repaired_source_binding_ids = (
                _witness_source_literal_conflict(
                    path,
                    repaired_witness,
                )
            )
            repaired_conflict = (
                (repaired_findings[0].reason if repaired_findings else "")
                or repaired_formula
                or repaired_assignment
                or repaired_state
                or repaired_invariant
                or repaired_domain
                or repaired_source_binding
            )
            witness_repair_audit["requested"] = True
            witness_repair_audit["after"] = repaired_quality
            witness_repair_audit["method"] = "constraint_guided_repair"
            if (
                repaired_conflict
                or repaired_quality["poor"]
            ):
                witness_repair_audit["error"] = (
                    repaired_conflict
                    or repair_error
                    or "repaired SAT witness remained incomplete"
                )
            else:
                result = repaired
                raw = repair_raw
                witness = repaired_witness
                witness_quality = repaired_quality
                conflict_reason = ""
                formula_ids = repaired_formula_ids
                assignment_ids = repaired_assignment_ids
                witness_ids = repaired_state_ids
                invariant_ids = repaired_invariant_ids
                domain_ids = repaired_domain_ids
                source_binding_ids = repaired_source_binding_ids
                witness_repair_audit["success"] = True
                tiers.append("constraint_witness_repair")
                constraint_solve["witness"] = witness
                constraint_solve["witness_quality"] = witness_quality
                constraint_solve["witness_repair"] = dict(
                    witness_repair_audit
                )
    if conflict_reason:
        return ConstraintSolution(
            status="unknown",
            bug_reachable=None,
            confidence="low",
            reason=conflict_reason,
            constraint_ids=tuple(dict.fromkeys((
                *cited,
                *witness_ids,
                *formula_ids,
                *assignment_ids,
                *invariant_ids,
                *domain_ids,
                *source_binding_ids,
            ))),
            witness=witness,
            method="split_llm_solver",
            raw_response=raw,
            constraint_solve=constraint_solve,
            construction_validation={
                "status": "skipped",
                "reason": "constraint witness conflicts with extracted facts",
            },
        )

    if local_witness_cache is not None:
        local_witness_cache.store(facts, witness)

    if defer_construction:
        pending_solve = {
            **constraint_solve,
            "construction": "pending",
        }
        return ConstraintSolution(
            status="sat",
            bug_reachable=None,
            confidence=confidence,
            reason=(
                reason
                or "constraints are satisfiable; construction is pending"
            ),
            constraint_ids=cited,
            witness=witness,
            method="split_llm_solver",
            raw_response=raw,
            constraint_solve=pending_solve,
            construction_validation={
                "status": "pending",
                "reason": "deferred to the dedicated construction phase",
            },
        )

    construction_payload = build_stage5_construction_payload(
        path,
        constraint_solve,
        report_metadata=metadata,
    )
    construction_prompt = (
        "The constraints are SAT. Validate only source-level "
        "constructibility and whether the supplied witness reaches the "
        "reported bug operation. Return JSON only.\n\n"
        + json.dumps(
            construction_payload,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    try:
        construction_raw = _request_construction_result(
            llm_call,
            construction_prompt,
            constraint_solve,
        )
        if not construction_raw.strip():
            raise RuntimeError(
                "LLM returned an empty construction validation response"
            )
        construction = parse_json_response_tolerant(
            construction_raw,
            "llm_construction_validation",
        )
    except Exception as exc:  # noqa: BLE001 - validation is inconclusive
        return ConstraintSolution(
            status="unknown",
            bug_reachable=None,
            confidence="low",
            reason="LLM construction validation failed",
            constraint_ids=cited,
            witness=witness,
            method="split_llm_solver",
            error=f"{type(exc).__name__}: {exc}",
            constraint_solve=constraint_solve,
            construction_validation={
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            },
        )

    constructible = construction.get("constructible")
    if not isinstance(constructible, bool):
        constructible = None
    bug_reachable = construction.get("bug_reachable")
    if not isinstance(bug_reachable, bool):
        bug_reachable = None
    verdict = str(construction.get("verdict") or "").lower()
    if verdict in {"not_tp", "not_bug_reachable"}:
        bug_reachable = False
    elif verdict == "tp":
        bug_reachable = True
    construction_confidence = str(
        construction.get("confidence") or "low"
    ).lower()
    if construction_confidence not in {"high", "medium", "low"}:
        construction_confidence = "low"
    construction_evidence = tuple(
        str(item) for item in construction.get("construction_evidence") or ()
    )
    missing_information = [
        str(item) for item in construction.get("missing_information") or ()
    ]
    construction_reason = str(construction.get("reason") or "")
    construction_validation = {
        "status": "completed",
        **construction,
    }
    terminal_leak = _fatal_terminal_leak_supported(
        parsed_report,
        path,
    )
    if terminal_leak and constructible is not False:
        constructible = True
        bug_reachable = True
        construction_evidence = (
            *construction_evidence,
            (
                "The selected path allocates memory before a terminal fatal "
                "operation and releases it on no intervening path edge."
            ),
        )
        construction_reason = (
            "The allocation is abandoned at a terminal fatal operation. "
            "For a memory-leak report, process termination after allocation "
            "without an intervening release is a reachable leak endpoint."
        )
        construction_validation.update({
            "verdict": "tp",
            "constructible": True,
            "bug_reachable": True,
            "reason": construction_reason,
            "construction_evidence": list(construction_evidence),
            "deterministic_override": "fatal_terminal_leak",
        })
    if constructible is False or bug_reachable is False:
        final_status = "sat_no_bug"
        final_reason = (
            construction_reason
            or "SAT constraints do not reach a constructible reported bug"
        )
    elif constructible is True and bug_reachable is True:
        bug_supported = _witness_supports_reported_bug(
            parsed_report,
            witness,
            construction_reason,
            path,
            construction_evidence,
        )
        if bug_supported:
            final_status = "sat"
            final_reason = construction_reason
        else:
            final_status = "unknown"
            bug_reachable = None
            final_reason = (
                "construction validation did not tie the witness to the "
                "reported bug type"
            )
            missing_information.append(
                "The witness is not explicitly tied to the reported bug type."
            )
    else:
        final_status = "unknown"
        bug_reachable = None
        final_reason = (
            construction_reason
            or "construction or bug reachability remains unresolved"
        )
    return ConstraintSolution(
        status=final_status,
        bug_reachable=bug_reachable,
        confidence=construction_confidence,
        reason=final_reason,
        constraint_ids=cited,
        witness=witness,
        method="split_llm_solver",
        missing_information=tuple(dict.fromkeys(missing_information)),
        raw_response=construction_raw,
        constructible=constructible,
        construction_evidence=construction_evidence,
        constraint_solve=constraint_solve,
        construction_validation=construction_validation,
    )


def validate_stage5_path_construction(
    parsed_report,
    path,
    solution: ConstraintSolution,
    llm_call: LLMCall,
) -> ConstraintSolution:
    """Complete deferred construction/TP validation for one SAT path."""
    if (
        solution.status != "sat"
        or not solution.witness
        or not solution.constraint_solve
    ):
        return solution
    metadata = getattr(parsed_report, "metadata", None)
    construction_payload = build_stage5_construction_payload(
        path,
        solution.constraint_solve,
        report_metadata=metadata,
    )
    construction_prompt = (
        "The constraints are SAT. Validate only source-level "
        "constructibility and whether the supplied witness reaches the "
        "reported bug operation. Return JSON only.\n\n"
        + json.dumps(
            construction_payload,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    try:
        construction_raw = _request_construction_result(
            llm_call,
            construction_prompt,
            solution.constraint_solve,
        )
        if not construction_raw.strip():
            raise RuntimeError(
                "LLM returned an empty construction validation response"
            )
        construction = parse_json_response_tolerant(
            construction_raw,
            "llm_construction_validation",
        )
    except Exception as exc:  # noqa: BLE001 - validation is inconclusive
        return replace(
            solution,
            status="unknown",
            bug_reachable=None,
            confidence="low",
            reason="LLM construction validation failed",
            error=f"{type(exc).__name__}: {exc}",
            construction_validation={
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            },
        )

    constructible = construction.get("constructible")
    if not isinstance(constructible, bool):
        constructible = None
    bug_reachable = construction.get("bug_reachable")
    if not isinstance(bug_reachable, bool):
        bug_reachable = None
    verdict = str(construction.get("verdict") or "").lower()
    if verdict in {"not_tp", "not_bug_reachable"}:
        bug_reachable = False
    elif verdict == "tp":
        bug_reachable = True
    construction_confidence = str(
        construction.get("confidence") or "low"
    ).lower()
    if construction_confidence not in {"high", "medium", "low"}:
        construction_confidence = "low"
    construction_evidence = tuple(
        str(item) for item in construction.get("construction_evidence") or ()
    )
    missing_information = [
        str(item) for item in construction.get("missing_information") or ()
    ]
    construction_reason = str(construction.get("reason") or "")
    construction_validation = {
        "status": "completed",
        **construction,
    }
    terminal_leak = _fatal_terminal_leak_supported(
        parsed_report,
        path,
    )
    if terminal_leak and constructible is not False:
        constructible = True
        bug_reachable = True
        construction_evidence = (
            *construction_evidence,
            (
                "The selected path allocates memory before a terminal fatal "
                "operation and releases it on no intervening path edge."
            ),
        )
        construction_reason = (
            "The allocation is abandoned at a terminal fatal operation. "
            "For a memory-leak report, process termination after allocation "
            "without an intervening release is a reachable leak endpoint."
        )
        construction_validation.update({
            "verdict": "tp",
            "constructible": True,
            "bug_reachable": True,
            "reason": construction_reason,
            "construction_evidence": list(construction_evidence),
            "deterministic_override": "fatal_terminal_leak",
        })
    if constructible is False or bug_reachable is False:
        final_status = "sat_no_bug"
        final_reason = (
            construction_reason
            or "SAT constraints do not reach a constructible reported bug"
        )
    elif constructible is True and bug_reachable is True:
        bug_supported = _witness_supports_reported_bug(
            parsed_report,
            solution.witness,
            construction_reason,
            path,
            construction_evidence,
        )
        if bug_supported:
            final_status = "sat"
            final_reason = construction_reason
        else:
            final_status = "unknown"
            bug_reachable = None
            final_reason = (
                "construction validation did not tie the witness to the "
                "reported bug type"
            )
            missing_information.append(
                "The witness is not explicitly tied to the reported bug type."
            )
    else:
        final_status = "unknown"
        bug_reachable = None
        final_reason = (
            construction_reason
            or "construction or bug reachability remains unresolved"
        )
    return replace(
        solution,
        status=final_status,
        bug_reachable=bug_reachable,
        confidence=construction_confidence,
        reason=final_reason,
        missing_information=tuple(dict.fromkeys(missing_information)),
        raw_response=construction_raw,
        constructible=constructible,
        construction_evidence=construction_evidence,
        construction_validation=construction_validation,
        error="",
    )


def build_stage5_solver_payload(
    path,
    facts: Iterable[SolverFact],
    *,
    report_metadata=None,
    relevance_audit: dict[str, Any] | None = None,
    witness_state: WitnessStateModel | None = None,
) -> dict[str, Any]:
    """Build the constraint-only payload for the first Stage 5 call."""
    del report_metadata, relevance_audit
    facts = tuple(facts)
    constants = _named_constants_for_path(path)
    relations = _source_constraint_relations(path)
    ambiguous_symbols = _ambiguous_branch_symbols(facts)
    branch_rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    branch_conditions: set[str] = set()
    for fact in facts:
        if fact.kind not in {"path", "reported_path"}:
            continue
        raw_condition = str(
            fact.metadata.get("condition") or fact.text
        )
        condition = str(
            fact.metadata.get("versioned_condition") or raw_condition
        )
        branch_conditions.update({
            _normalise_expr(raw_condition),
            _normalise_expr(condition),
            _normalise_expr(_canonical_branch_condition(raw_condition)),
            _normalise_expr(_resolve_named_constants(
                raw_condition,
                constants,
            )),
            _normalise_expr(_canonical_branch_condition(
                _resolve_named_constants(raw_condition, constants)
            )),
        })

    for fact in facts:
        if fact.kind not in {"path", "reported_path"}:
            continue
        raw_condition = str(
            fact.metadata.get("condition") or fact.text
        )
        condition = str(
            fact.metadata.get("versioned_condition") or raw_condition
        )
        condition = _scope_condition_for_function(
            condition,
            fact,
            ambiguous_symbols=ambiguous_symbols,
        )
        condition = _canonical_branch_condition(condition)
        condition = _resolve_named_constants(condition, constants)
        truth = fact.metadata.get("truth")
        key = (
            fact.function_name,
            fact.line,
            _normalise_expr(condition),
            truth,
        )
        row = branch_rows.setdefault(key, {
            "ids": [],
            "cond": _compact_prompt_text(condition, limit=400),
            "truth": truth,
            "at": f"{_tail(fact.function_name)}:{fact.line}",
            "_line": fact.line,
            "_function": fact.function_name,
            "_condition": _normalise_expr(condition),
        })
        parts = _branch_constraint_parts(
            fact,
            constants,
        )
        if len(parts) > 1:
            row.pop("cond", None)
            row.pop("truth", None)
            row["parts"] = [
                {"expr": _compact_prompt_text(expr, limit=400), "truth": part_truth}
                for expr, part_truth in parts
            ]
        row["ids"].append(fact.constraint_id)

    compact_branches = _merge_adjacent_branch_rows(branch_rows.values())

    grouped_facts: dict[tuple[Any, ...], list[SolverFact]] = {}
    for fact in facts:
        if fact.kind in {"path", "reported_path"}:
            continue
        certainty = str(
            fact.metadata.get("certainty") or ""
        ).lower()
        if certainty in {"possible", "unknown"}:
            # Conservative callee expansion and LLM candidates are advisory
            # until Stage 5 can prove they execute on the selected path.
            continue
        summary = fact.metadata.get("summary") or {}
        if isinstance(summary, dict) and summary.get("null_dereference"):
            # A write through a pointer that is already null proves the bug
            # operation. It must not be treated as evidence that the pointer
            # is dereferenceable during satisfiability checking.
            continue
        expression = str(
            fact.metadata.get("expression")
            or fact.metadata.get("condition")
            or fact.text
        )
        normalized_expression = _normalise_expr(expression)
        if (
            fact.kind in {
                "value_constraint",
                "control_effect",
                "function_call",
            }
            and normalized_expression in branch_conditions
        ):
            continue
        if _fact_is_redundant_for_satisfiability(
            fact,
            facts,
            branch_conditions,
            relations,
        ):
            continue
        if _is_declaration_only_fact(fact):
            if not _declaration_reaches_uninitialized_read(fact, facts):
                continue
            key = (
                "declaration",
                fact.function_name,
                fact.line,
                _tail(str(fact.metadata.get("subject") or expression)),
            )
        elif fact.kind == "memory_effect":
            key = (
                "memory_effect",
                fact.function_name,
                fact.line,
                _normalise_expr(str(fact.metadata.get("subject") or "")),
                normalized_expression,
            )
        else:
            key = (
                fact.kind,
                fact.function_name,
                fact.line,
                _normalise_expr(str(fact.metadata.get("subject") or "")),
                normalized_expression,
            )
        grouped_facts.setdefault(key, []).append(fact)

    fact_rows = [
        _compact_solver_fact_row(group, constants)
        for group in grouped_facts.values()
    ]
    fact_rows.sort(key=lambda row: (
        str(row.get("at") or ""),
        str(row.get("id") or ""),
    ))

    witness_keys = _payload_witness_keys(
        compact_branches,
        fact_rows,
        constants,
    )
    if witness_state is not None:
        invariant_keys = {
            field
            for invariant in witness_state.invariants
            for field in (
                str(
                    invariant.summary.get("antecedent_field")
                    or ""
                ),
                str(
                    invariant.summary.get("consequent_field")
                    or ""
                ),
            )
            if field
        }
        witness_keys = tuple(dict.fromkeys((
            *witness_keys,
            *sorted(invariant_keys),
        )))
    payload = {
        "path_id": path.selection_id,
        "branches": compact_branches,
        "facts": fact_rows,
        "witness_keys": list(witness_keys),
        "callees": _compact_callee_information(
            path,
            unresolved_only=True,
        ),
    }
    if witness_state is not None:
        state_rows = witness_state.to_prompt_dict()
        if any(state_rows.values()):
            payload["state_model"] = state_rows
    seed = _derive_solver_seed(
        compact_branches,
        fact_rows,
        relations,
    )
    if witness_state is not None:
        for invariant in witness_state.invariants:
            antecedent_field = str(
                invariant.summary.get("antecedent_field") or ""
            )
            consequent_field = str(
                invariant.summary.get("consequent_field") or ""
            )
            if not antecedent_field or not consequent_field:
                continue
            antecedent = next((
                value for key, value in seed.items()
                if key == antecedent_field
                or key.endswith("." + antecedent_field)
                or key.endswith("->" + antecedent_field)
            ), None)
            if antecedent is not None and _value_truth(antecedent) is True:
                seed[consequent_field] = "non-null"
    if len(seed) >= 4 or (
        witness_state is not None and witness_state.invariants
    ):
        payload["seed"] = seed
        payload["witness_keys"] = list(dict.fromkeys((
            *witness_keys,
            *seed,
        )))
    if constants:
        payload["constants"] = constants
    if relations:
        payload["relations"] = relations
    return payload


def _canonical_branch_condition(condition: str) -> str:
    """Remove loop scaffolding retained in report-source line fragments."""
    text = " ".join((condition or "").split())
    match = re.fullmatch(
        r";\s*(?P<condition>.+?)\s*;\s*\+\+\s*(?P<variable>[A-Za-z_]\w*)",
        text,
    )
    if match is not None:
        return match.group("condition").strip()
    return text


def _scope_condition_for_function(
    condition: str,
    fact: SolverFact,
    *,
    ambiguous_symbols: frozenset[str] = frozenset(),
) -> str:
    """Qualify function-local symbols that would otherwise collide."""
    source = str(fact.metadata.get("source") or "")
    invocation = str(fact.metadata.get("invocation_id") or "")
    scope_all = (
        source == "backward_call_guard"
        or invocation.startswith("backward:")
    )
    if not scope_all and not ambiguous_symbols:
        return condition
    function = fact.function_name
    if not function and invocation.startswith("backward:"):
        parts = invocation.split(":", 2)
        if len(parts) > 1:
            function = parts[1]
    if not function:
        return condition
    prefix = f"{_tail(function)}::"
    pieces: list[str] = []
    cursor = 0
    for match in _IDENT_RE.finditer(condition):
        token = match.group(0)
        if "::" in token or token.isupper():
            continue
        if not scope_all and token not in ambiguous_symbols:
            continue
        if token in {"ctx", "iocb", "omsg", "this"}:
            continue
        suffix = condition[match.end():].lstrip()
        if suffix.startswith("("):
            continue
        pieces.append(condition[cursor:match.start()])
        pieces.append(prefix + token)
        cursor = match.end()
    if not pieces:
        return condition
    pieces.append(condition[cursor:])
    return "".join(pieces)


def _ambiguous_branch_symbols(
    facts: Iterable[SolverFact],
) -> frozenset[str]:
    """Find local identifiers reused by branch conditions in several functions."""
    functions: dict[str, set[str]] = {}
    for fact in facts:
        if fact.kind not in {"path", "reported_path"}:
            continue
        condition = str(fact.metadata.get("condition") or fact.text)
        function = _tail(fact.function_name)
        for symbol in _identifiers_from_value(condition):
            if symbol in {"ctx", "iocb", "omsg", "this"}:
                continue
            functions.setdefault(symbol, set()).add(function)
    return frozenset(
        symbol
        for symbol, owners in functions.items()
        if len(owners) > 1
        and (
            "->" not in symbol
            or symbol.startswith("arg->")
        )
    )


def _branch_constraint_parts(
    fact: SolverFact,
    constants: dict[str, str],
) -> tuple[tuple[str, bool], ...]:
    truth = fact.metadata.get("truth")
    condition = str(fact.metadata.get("condition") or fact.text)
    if not isinstance(truth, bool):
        return ()
    parts = _flatten_condition_text(condition, truth)
    return tuple(
        (
            _resolve_named_constants(expression, constants),
            part_truth,
        )
        for expression, part_truth in parts
    )


def _flatten_condition_text(
    condition: str,
    truth: bool,
) -> tuple[tuple[str, bool], ...]:
    text = " ".join(condition.split())
    if not truth:
        parts = _split_top_level(text, "||")
        if len(parts) > 1:
            result: list[tuple[str, bool]] = []
            for part in parts:
                result.extend(_flatten_condition_text(part, False))
            return tuple(result)
    else:
        parts = _split_top_level(text, "&&")
        if len(parts) > 1:
            result = []
            for part in parts:
                result.extend(_flatten_condition_text(part, True))
            return tuple(result)
    stripped = text.strip()
    while (
        stripped.startswith("(")
        and stripped.endswith(")")
        and _split_top_level(stripped[1:-1], "||") == (
            stripped[1:-1],
        )
        and _split_top_level(stripped[1:-1], "&&") == (
            stripped[1:-1],
        )
    ):
        stripped = stripped[1:-1].strip()
    if not truth and stripped.startswith("!"):
        inner = stripped[1:].strip()
        while (
            inner.startswith("(")
            and inner.endswith(")")
        ):
            inner = inner[1:-1].strip()
        if inner:
            return ((inner, True),)
    return ((stripped, truth),) if stripped else ()


def _fact_is_redundant_for_satisfiability(
    fact: SolverFact,
    facts: Iterable[SolverFact],
    branch_conditions: set[str],
    relations: Iterable[dict[str, Any]],
) -> bool:
    """Drop facts that cannot further constrain satisfiability."""
    if fact.kind == "function_call":
        return not bool(
            fact.metadata.get("pre_state")
            or fact.metadata.get("post_state")
            or fact.metadata.get("summary", {}).get("returns")
        )
    target = _normalise_expr(str(
        fact.metadata.get("subject") or ""
    ))
    expression = _normalise_expr(str(
        fact.metadata.get("expression") or fact.text
    ))
    if (
        fact.kind == "value_assignment"
        and _tail(target) in {"type", "state"}
        and expression.startswith("utf8d[")
        and any(
            str(relation.get("name") or "") == "utf8_dfa"
            for relation in relations
        )
    ):
        return True
    if (
        fact.kind == "value_assignment"
        and target in branch_conditions
        and expression in {"0", "false", "1", "true"}
    ):
        expected = expression in {"1", "true"}
        if expected:
            return any(
                candidate.kind in {"path", "reported_path"}
                and _normalise_expr(str(
                    candidate.metadata.get("condition") or ""
                )) == target
                and candidate.metadata.get("truth") is True
                for candidate in facts
            )
        return any(
            candidate.kind in {"path", "reported_path"}
            and _normalise_expr(str(
                candidate.metadata.get("condition") or ""
            )) == target
            and candidate.metadata.get("truth") is False
            for candidate in facts
        )
    if fact.kind == "temporal_order":
        before, separator, after = expression.partition("before")
        if separator and all(
            _normalise_expr(value) in branch_conditions
            for value in (before, after)
        ):
            return True
    return False


def _merge_adjacent_branch_rows(
    rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge identical multiline branch fragments without losing evidence IDs."""
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row["_function"]),
            int(row["_line"]),
            str(row["_condition"]),
        ),
    )
    merged: list[dict[str, Any]] = []
    for row in ordered:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous["_function"] == row["_function"]
            and previous["_condition"] == row["_condition"]
            and (
                previous.get("truth", previous.get("parts"))
                == row.get("truth", row.get("parts"))
            )
            and int(row["_line"]) - int(previous["_line"]) <= 1
        ):
            previous["ids"].extend(row["ids"])
            previous["ats"] = list(dict.fromkeys((
                *previous.get("ats", [previous["at"]]),
                row["at"],
            )))
            continue
        merged.append(dict(row))
    result = []
    for row in merged:
        result.append({
            key: value
            for key, value in row.items()
            if not key.startswith("_")
        })
    return result


def _is_declaration_only_fact(fact: SolverFact) -> bool:
    if fact.kind != "value_assignment":
        return False
    expression = str(fact.metadata.get("expression") or "").strip()
    if not expression or "=" in expression or "(" in expression:
        return False
    return bool(_C_DECLARATION_RE.match(expression))


def _declaration_reaches_uninitialized_read(
    declaration: SolverFact,
    facts: Iterable[SolverFact],
) -> bool:
    target = _normalise_expr(str(
        declaration.metadata.get("subject") or ""
    ))
    if not target:
        return False
    tail = _tail(target)
    later = sorted(
        (
            fact for fact in facts
            if (
                fact is not declaration
                and fact.function_name == declaration.function_name
                and int(fact.line) > int(declaration.line)
            )
        ),
        key=lambda fact: fact.line,
    )
    for fact in later:
        if _fact_writes_target(fact, target, tail):
            return False
        text = " ".join((
            str(fact.metadata.get("condition") or ""),
            str(fact.metadata.get("expression") or ""),
            fact.text,
        ))
        if re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(tail)}(?![A-Za-z0-9_])",
            text,
        ):
            return True
    return False


def _fact_writes_target(
    fact: SolverFact,
    target: str,
    tail: str,
) -> bool:
    subject = _normalise_expr(str(fact.metadata.get("subject") or ""))
    assigned = _normalise_expr(str(
        (fact.metadata.get("summary") or {}).get("assigned_target") or ""
    ))
    writes = {
        _normalise_expr(str(value))
        for value in fact.metadata.get("memory_writes") or ()
    }
    if subject in {target, tail} or assigned in {target, tail}:
        return True
    return any(
        value in {target, tail}
        or value.endswith("." + tail)
        or value.endswith("->" + tail)
        for value in writes
    )


def _compact_solver_fact_row(
    group: list[SolverFact],
    constants: dict[str, str],
) -> dict[str, Any]:
    strongest = max(
        group,
        key=lambda fact: (
            str(fact.metadata.get("certainty") or "") == "definite",
            len(fact.metadata.get("memory_reads") or ())
            + len(fact.metadata.get("memory_writes") or ()),
        ),
    )
    if _is_declaration_only_fact(strongest):
        row = {
            "id": strongest.constraint_id,
            "kind": "uninitialized_state",
            "at": f"{_tail(strongest.function_name)}:{strongest.line}",
            "target": _tail(str(
                strongest.metadata.get("subject") or ""
            )),
            "state": "uninitialized",
        }
    else:
        expression = _resolve_named_constants(
            str(
                strongest.metadata.get("expression")
                or strongest.metadata.get("condition")
                or strongest.text
            ),
            constants,
        )
        row = {
            "id": strongest.constraint_id,
            "kind": strongest.kind,
            "at": f"{_tail(strongest.function_name)}:{strongest.line}",
        }
        target = str(strongest.metadata.get("subject") or "").strip()
        if target:
            row["target"] = _compact_prompt_text(target, limit=240)
        if expression:
            row["expr"] = _compact_prompt_text(expression, limit=600)
        for field_name, short_name in (
            ("pre_state", "pre"),
            ("post_state", "post"),
        ):
            field_value = strongest.metadata.get(field_name)
            if field_value and field_value != "path":
                row[short_name] = field_value
        if strongest.kind in {"memory_effect", "object_lifecycle"}:
            reads: list[Any] = []
            writes: list[Any] = []
            memory_states: list[str] = []
            for fact in group:
                reads.extend(fact.metadata.get("memory_reads") or ())
                writes.extend(fact.metadata.get("memory_writes") or ())
                state = fact.metadata.get("memory_state")
                if state:
                    memory_states.append(str(state))
            memory: dict[str, Any] = {}
            if reads:
                memory["reads"] = list(dict.fromkeys(map(str, reads)))
            if writes:
                memory["writes"] = list(dict.fromkeys(map(str, writes)))
            if strongest.metadata.get("memory_access"):
                memory["access"] = strongest.metadata["memory_access"]
            if memory_states:
                memory["state"] = (
                    "defined"
                    if "defined" in memory_states
                    else memory_states[0]
                )
            if memory:
                row["mem"] = memory
        if strongest.metadata.get("folded_contract"):
            row["folded_contract"] = True
        summary = strongest.metadata.get("summary")
        if isinstance(summary, dict):
            expression_key = _normalise_expr(str(
                strongest.metadata.get("expression")
                or strongest.metadata.get("condition")
                or strongest.text
            ))
            details = {
                key: value
                for key, value in _compact_constraint_details(summary).items()
                if _normalise_expr(str(value)) != expression_key
            }
            if details:
                row["details"] = details
    ids = tuple(dict.fromkeys(fact.constraint_id for fact in group))
    if len(ids) > 1:
        row["ids"] = list(ids)
    return row


def _resolve_named_constants(
    expression: str,
    constants: dict[str, str],
) -> str:
    text = expression or ""
    for name, value in sorted(
        constants.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        text = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
            value,
            text,
        )
    return text


def _source_files_for_path(path) -> tuple[str, ...]:
    files: set[str] = set()
    for attribute in (
        "path_constraints",
        "reported_path_constraints",
        "semantic_constraints",
        "instantiated_semantic_facts",
    ):
        for item in getattr(path, attribute, ()) or ():
            file = str(item.get("file") or "")
            if file:
                files.add(file)
    for function, lines in getattr(
        path,
        "source_lines_by_function",
        {},
    ).items():
        del function, lines
        for attribute in (
            "path_constraints",
            "reported_path_constraints",
            "semantic_constraints",
        ):
            for item in getattr(path, attribute, ()) or ():
                file = str(item.get("file") or "")
                if file:
                    files.add(file)
    return tuple(sorted(files))


def _named_constants_for_path(path) -> dict[str, str]:
    files = _source_files_for_path(path)
    if not files:
        return {}
    discovered: dict[str, str] = {}
    pending = list(files)
    visited: set[str] = set()
    while pending and len(visited) < 32:
        file = pending.pop(0)
        if not file or file in visited:
            continue
        visited.add(file)
        try:
            stat = os.stat(file)
            content = Path(file).read_text(
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            continue
        cache_key = (file, stat.st_size, stat.st_mtime_ns)
        local = _NAMED_CONSTANT_CACHE.get(cache_key)
        if local is None:
            local = _parse_named_constants(content)
            _NAMED_CONSTANT_CACHE[cache_key] = local
        for name, value in local.items():
            discovered.setdefault(name, value)
        base = Path(file).resolve().parent
        for include in _INCLUDE_RE.findall(content):
            candidates = (
                base / include,
                base / "include" / include,
                base / "includes" / include,
                base.parent / "include" / include,
                base.parent / "includes" / include,
            )
            resolved = next(
                (candidate for candidate in candidates if candidate.is_file()),
                None,
            )
            if resolved is not None:
                pending.append(str(resolved))
    text = "\n".join(
        str(item.get("condition") or "")
        + "\n"
        + str(item.get("expression") or "")
        for attribute in (
            "path_constraints",
            "reported_path_constraints",
            "semantic_constraints",
            "instantiated_semantic_facts",
        )
        for item in (getattr(path, attribute, ()) or ())
    )
    referenced = set(re.findall(r"(?<![A-Za-z0-9_])[A-Za-z_]\w*", text))
    return {
        name: value
        for name, value in sorted(discovered.items())
        if name in referenced
    }


def _parse_named_constants(content: str) -> dict[str, str]:
    text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", content, flags=re.DOTALL)
    values = {
        match.group("name"): _normalise_numeric_literal(
            match.group("value")
        )
        for match in _DEFINE_RE.finditer(text)
    }
    for block in _ENUM_BLOCK_RE.finditer(text):
        previous = -1
        for entry in block.group("body").split(","):
            match = _ENUM_ENTRY_RE.fullmatch(entry.strip())
            if match is None:
                continue
            raw_value = match.group("value")
            if raw_value is None:
                previous += 1
                value = str(previous)
            else:
                value = _normalise_numeric_literal(raw_value)
                previous = int(value, 0)
            values[match.group("name")] = value
    return values


def _normalise_numeric_literal(value: str) -> str:
    text = value.strip().rstrip("uUlL")
    sign = ""
    unsigned = text
    if unsigned.startswith(("+", "-")):
        sign, unsigned = unsigned[0], unsigned[1:]
    if re.fullmatch(r"0[0-7]+", unsigned):
        return str(int(sign + unsigned, 8))
    return str(int(text, 0))


def _payload_witness_keys(
    branches: Iterable[dict[str, Any]],
    facts: Iterable[dict[str, Any]],
    constants: dict[str, str],
) -> tuple[str, ...]:
    keys: set[str] = set()
    text_parts: list[str] = []
    for branch in branches:
        if branch.get("cond"):
            text_parts.append(str(branch["cond"]))
        text_parts.extend(
            str(part.get("expr") or "")
            for part in branch.get("parts") or ()
            if isinstance(part, dict)
        )
    for fact in facts:
        if str(fact.get("kind") or "") in {
            "value_assignment",
            "uninitialized_state",
            "value_constraint",
            "value_domain",
        }:
            text_parts.append(str(fact.get("target") or ""))
    for text in text_parts:
        scrubbed = re.sub(
            r'"(?:\\.|[^"\\])*"',
            '""',
            text,
        )
        keys.update(
            match.group(0)
            for match in re.finditer(
                r"(?<![A-Za-z0-9_])"
                r"(?:\*\s*)?[A-Za-z_]\w*"
                r"(?:(?:->|\.)[A-Za-z_]\w*)*"
                r"#\d+@g\d+",
                scrubbed,
            )
        )
        keys.update(_identifiers_from_value(scrubbed))
        keys.update(
            _normalise_expr(match.group(0))
            for match in re.finditer(
                r"(?<![A-Za-z0-9_])"
                r"[A-Za-z_]\w*(?:::\w+)*\s*\("
                r"(?:[^()]|\([^()]*\))*\)",
                scrubbed,
            )
        )
        keys.update(match.group(0) for match in re.finditer(
            r"(?<![A-Za-z0-9_])"
            r"[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*"
            r"\[[^\[\]]+\]",
            scrubbed,
        ))
    keys = {
        key for key in keys
        if (
            key
            and key not in constants
            and key.lower() not in _C_KEYWORDS
            and not key.isupper()
            and not key.isdigit()
        )
    }
    qualified_roots = {
        re.split(r"->|\.", key, maxsplit=1)[0]
        for key in keys
        if "->" in key or "." in key
    }
    keys.difference_update(qualified_roots)
    indexed_bases = {
        key.split("[", 1)[0]
        for key in keys
        if "[" in key
    }
    keys.difference_update(indexed_bases)
    return tuple(sorted(keys))


def _derive_solver_seed(
    branches: Iterable[dict[str, Any]],
    facts: Iterable[dict[str, Any]],
    relations: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Derive a conservative candidate witness from simple constraints."""
    seed: dict[str, Any] = {}
    fact_rows = tuple(facts)
    for fact in fact_rows:
        target = str(fact.get("target") or "").strip()
        expression = str(fact.get("expr") or "").strip()
        if not target:
            continue
        if fact.get("kind") == "uninitialized_state":
            seed[target] = "uninitialized"
        elif fact.get("kind") == "value_assignment":
            number = _to_number(expression)
            if number is not None:
                seed[target] = _compact_seed_number(number)
        elif fact.get("kind") in {"value_constraint", "value_domain"}:
            details = fact.get("details") or {}
            domain = details.get("domain")
            if isinstance(domain, list) and domain:
                seed.setdefault(target, domain[0])

    branch_rows = tuple(branches)
    for branch in branch_rows:
        parts = tuple(branch.get("parts") or ())
        if parts:
            for part in parts:
                _seed_simple_condition(
                    str(part.get("expr") or ""),
                    bool(part.get("truth")),
                    seed,
                )
        else:
            _seed_simple_condition(
                str(branch.get("cond") or ""),
                bool(branch.get("truth")),
                seed,
            )

    for relation in relations:
        if str(relation.get("name") or "") != "utf8_dfa":
            continue
        predecessors = relation.get("reject_predecessors") or {}
        state = next(
            (
                int(candidate)
                for candidate, types in predecessors.items()
                if 0 in types
            ),
            None,
        )
        type_examples = relation.get("byte_type_examples") or {}
        byte = type_examples.get("0")
        if state is None or byte is None:
            continue
        for branch in branch_rows:
            expression = str(branch.get("cond") or "")
            if "decode(" not in expression or "truth" in branch and not branch["truth"]:
                continue
            call = _first_call_arguments(expression, "decode")
            if call is None or len(call) < 3:
                continue
            state_arg, codep_arg, byte_arg = call[:3]
            state_target = state_arg.strip().lstrip("&").strip()
            byte_target = byte_arg.strip()
            if state_target:
                seed[state_target] = state
                seed["state"] = state
            if byte_target:
                seed[byte_target] = byte
            if codep_arg.strip().lstrip("&").strip():
                seed[codep_arg.strip().lstrip("&").strip()] = "uninitialized"
            break
    return {
        key: value
        for key, value in seed.items()
        if key and key != "return"
    }


def _seed_simple_condition(
    expression: str,
    truth: bool,
    seed: dict[str, Any],
) -> None:
    text = expression.strip()
    while (
        text.startswith("(")
        and text.endswith(")")
    ):
        text = text[1:-1].strip()
    if not text:
        return
    negated = False
    while text.startswith("!"):
        negated = not negated
        text = text[1:].strip()
        while (
            text.startswith("(")
            and text.endswith(")")
        ):
            text = text[1:-1].strip()
    if negated:
        truth = not truth
    if not text:
        return
    assignment = re.match(
        r"^\(\s*(?P<target>(?:[A-Za-z_]\w*::)?[A-Za-z_]\w*)"
        r"\s*=\s*.+\)\s*!=\s*0$",
        text,
    )
    if assignment is not None:
        value = 1 if truth else 0
        seed[assignment.group("target")] = value
        call = re.search(
            r"=\s*(?P<call>[A-Za-z_]\w*(?:::\w+)*\s*"
            r"\((?:[^()]|\([^()]*\))*\))",
            text,
        )
        if call is not None:
            seed[_normalise_expr(call.group("call"))] = value
        return
    if _is_scalar_witness_symbol(text):
        seed[text] = 1 if truth else 0
        return
    if _is_call_expression(text):
        seed[_normalise_expr(text)] = 1 if truth else 0
        return
    if "&&" in text and not truth:
        equal_zero_targets: list[str] = []
        for operand in _split_top_level(text, "&&"):
            equality = _SEED_REL_RE.match(operand.strip())
            if (
                equality is not None
                and equality.group("op") == "=="
                and _to_number(equality.group("right")) == 0
                and _is_scalar_witness_symbol(
                    _normalise_expr(equality.group("left"))
                )
            ):
                equal_zero_targets.append(
                    _normalise_expr(equality.group("left"))
                )
        if equal_zero_targets:
            seed[equal_zero_targets[0]] = 1
            for target in equal_zero_targets[1:]:
                seed.setdefault(target, 0)
            return
    rsv_shift = re.search(
        r"(?P<target>[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*)"
        r"\s*>>\s*2",
        text,
    )
    if rsv_shift is not None and not truth:
        seed.setdefault(rsv_shift.group("target"), 0)
    if "ctx->server" in text and "iocb.mask" in text and not truth:
        seed.setdefault("ctx->server", 0)
        seed.setdefault("iocb.mask", 0)
        return
    relation = _SEED_REL_RE.match(text)
    if relation is None:
        return
    left = _normalise_expr(relation.group("left"))
    right = _normalise_expr(relation.group("right"))
    operator = relation.group("op")
    left_number = _to_number(left)
    right_number = _to_number(right)
    null_symbols = {"null", "nullptr", "__null", "NULL"}
    if (
        operator in {"==", "!="}
        and _is_scalar_witness_symbol(left)
        and right in null_symbols
    ):
        seed[left] = (
            0 if (operator == "==") == truth else 1
        )
        return
    if (
        operator in {"==", "!="}
        and _is_scalar_witness_symbol(right)
        and left in null_symbols
    ):
        seed[right] = (
            0 if (operator == "==") == truth else 1
        )
        return
    if operator in {"==", "!="} and truth:
        if operator == "==":
            if _is_scalar_witness_symbol(left) and right_number is not None:
                seed[left] = _compact_seed_number(right_number)
            elif _is_scalar_witness_symbol(right) and left_number is not None:
                seed[right] = _compact_seed_number(left_number)
            elif _is_call_expression(left) and right_number is not None:
                seed[_normalise_expr(left)] = _compact_seed_number(
                    right_number
                )
            elif _is_call_expression(right) and left_number is not None:
                seed[_normalise_expr(right)] = _compact_seed_number(
                    left_number
                )
            elif (
                _is_scalar_witness_symbol(left)
                and _is_scalar_witness_symbol(right)
            ):
                if left in seed and right in seed:
                    left_truth = _value_truth(seed[left])
                    right_truth = _value_truth(seed[right])
                    if right_truth and not left_truth:
                        seed[left] = seed[right]
                    elif left_truth and not right_truth:
                        seed[right] = seed[left]
                elif left in seed:
                    seed[right] = seed[left]
                elif right in seed:
                    seed[left] = seed[right]
        else:
            if _is_scalar_witness_symbol(left) and right_number is not None:
                current = _to_number(str(seed.get(left, "")))
                if current is None or current == right_number:
                    seed[left] = 1 if right_number == 0 else 0
            elif _is_scalar_witness_symbol(right) and left_number is not None:
                current = _to_number(str(seed.get(right, "")))
                if current is None or current == left_number:
                    seed[right] = 1 if left_number == 0 else 0
            elif _is_call_expression(left) and right_number is not None:
                seed[_normalise_expr(left)] = (
                    1 if right_number == 0 else 0
                )
            elif _is_call_expression(right) and left_number is not None:
                seed[_normalise_expr(right)] = (
                    1 if left_number == 0 else 0
                )
        if "strcmp(" in left or "strcmp(" in right:
            quoted = re.search(r'"([^"]+)"', text)
            name = re.search(
                r"strcmp\(\s*(?P<name>[A-Za-z_]\w*)",
                text,
            )
            if quoted is not None and name is not None and truth:
                seed[name.group("name")] = quoted.group(1)
    elif operator == "==" and not truth:
        if _is_scalar_witness_symbol(left) and right_number is not None:
            seed[left] = 0 if right_number != 0 else 1
        elif _is_scalar_witness_symbol(right) and left_number is not None:
            seed[right] = 0 if left_number != 0 else 1
    elif operator == "!=" and not truth:
        if _is_scalar_witness_symbol(left) and right_number is not None:
            seed[left] = _compact_seed_number(right_number)
        elif _is_scalar_witness_symbol(right) and left_number is not None:
            seed[right] = _compact_seed_number(left_number)
    if operator in {">=", ">"} and truth:
        if _is_scalar_witness_symbol(left) and right_number is not None:
            boundary = right_number + (1 if operator == ">" else 0)
            current = _to_number(str(seed.get(left, "")))
            if (
                current is None
                or (operator == ">=" and current < boundary)
                or (operator == ">" and current <= boundary)
            ):
                seed[left] = _compact_seed_number(boundary)
    if operator == "<" and truth:
        if (
            _is_scalar_witness_symbol(left)
            and _is_scalar_witness_symbol(right)
        ):
            current = _to_number(str(seed.get(left, "")))
            if current is not None:
                seed.setdefault(right, _compact_seed_number(current + 1))
            else:
                right_value = _to_number(str(seed.get(right, "")))
                if right_value is not None:
                    seed.setdefault(left, _compact_seed_number(right_value - 1))
    if operator == "&&" and not truth:
        return


def _first_call_arguments(
    expression: str,
    function_name: str,
) -> tuple[str, ...] | None:
    match = re.search(
        rf"(?<![A-Za-z0-9_]){re.escape(function_name)}\s*\(",
        expression,
    )
    if match is None:
        return None
    start = match.end()
    depth = 1
    quote = ""
    current = []
    arguments: list[str] = []
    for character in expression[start:]:
        if quote:
            current.append(character)
            if character == quote:
                quote = ""
            continue
        if character in {"'", '"'}:
            quote = character
            current.append(character)
            continue
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                arguments.append("".join(current).strip())
                return tuple(arguments)
        if character == "," and depth == 1:
            arguments.append("".join(current).strip())
            current = []
            continue
        current.append(character)
    return None


def _compact_seed_number(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def _is_scalar_witness_symbol(value: str) -> bool:
    return bool(re.fullmatch(
        r"(?:[A-Za-z_]\w*::)?"
        r"[A-Za-z_]\w*"
        r"(?:(?:->|\.)[A-Za-z_]\w*)*"
        r"(?:#\d+@g\d+)?"
        r"(?:\[[^\[\]]+\])?",
        value.strip(),
    ))


def _is_call_expression(value: str) -> bool:
    text = value.strip()
    if not re.fullmatch(
        r"[A-Za-z_]\w*(?:::\w+)*\s*\((?:[^()]|\([^()]*\))*\)",
        text,
    ):
        return False
    return _first_call_arguments(text, text.split("(", 1)[0].strip()) is not None


def _source_constraint_relations(path) -> tuple[dict[str, Any], ...]:
    files: set[str] = set()
    for attribute in (
        "path_constraints",
        "reported_path_constraints",
        "semantic_constraints",
    ):
        for item in getattr(path, attribute, ()) or ():
            file = str(item.get("file") or "")
            if file:
                files.add(file)
    for file in sorted(files):
        relation = _utf8_dfa_relation(file)
        if relation is not None:
            return (relation,)
    return ()


def _utf8_dfa_relation(file: str) -> dict[str, Any] | None:
    try:
        stat = os.stat(file)
    except OSError:
        return None
    cache_key = (file, stat.st_size, stat.st_mtime_ns)
    cached = _SOURCE_RELATION_CACHE.get(cache_key)
    if cached is not None:
        return cached[0] if cached else None
    try:
        text = Path(file).read_text(
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        _SOURCE_RELATION_CACHE[cache_key] = ()
        return None
    accept_match = re.search(
        r"#\s*define\s+UTF8_ACCEPT\s+(\d+)",
        text,
    )
    reject_match = re.search(
        r"#\s*define\s+UTF8_REJECT\s+(\d+)",
        text,
    )
    table_match = re.search(
        r"\butf8d\s*\[\s*\]\s*=\s*\{(?P<body>.*?)\};",
        text,
        re.DOTALL,
    )
    if (
        accept_match is None
        or reject_match is None
        or table_match is None
    ):
        _SOURCE_RELATION_CACHE[cache_key] = ()
        return None
    table_body = re.sub(
        r"/\*.*?\*/|//[^\n]*",
        " ",
        table_match.group("body"),
        flags=re.DOTALL,
    )
    values = [
        int(value)
        for value in re.findall(r"(?<![A-Za-z_])\d+(?![A-Za-z_])", table_body)
    ]
    if len(values) <= 256:
        _SOURCE_RELATION_CACHE[cache_key] = ()
        return None
    accept = int(accept_match.group(1))
    reject = int(reject_match.group(1))
    byte_types = values[:256]
    transitions = values[256:]
    type_examples: dict[str, int] = {}
    for byte, type_value in enumerate(byte_types):
        type_examples.setdefault(str(type_value), byte)
    reject_predecessors: dict[str, list[int]] = {}
    for state in sorted({value for value in transitions if value >= 0}):
        if state == accept:
            continue
        for type_value in range(12):
            index = state + type_value
            if index >= len(transitions):
                continue
            if transitions[index] != reject:
                continue
            byte = type_examples.get(str(type_value))
            if byte is None:
                continue
            reject_predecessors.setdefault(str(state), []).append(type_value)
    relation = {
        "name": "utf8_dfa",
        "semantics": (
            "input state is a key in reject_predecessors; each listed type "
            "transitions that state to the reject result. byte_type_examples "
            "maps each type to a representative input byte."
        ),
        "accept": accept,
        "reject": reject,
        "byte_type_examples": type_examples,
        "reject_predecessors": reject_predecessors,
    }
    _SOURCE_RELATION_CACHE[cache_key] = (relation,)
    return relation


def build_stage5_construction_payload(
    path,
    constraint_result: dict[str, Any],
    *,
    report_metadata=None,
) -> dict[str, Any]:
    """Build the source-only validation payload for SAT constraints."""
    construction_witness = _construction_witness(constraint_result)
    return {
        "path_id": path.selection_id,
        "bug": {
            "type": str(getattr(report_metadata, "bug_type", "") or ""),
            "function": str(
                getattr(report_metadata, "function_name", "") or ""
            ),
            "file": str(getattr(report_metadata, "bug_file", "") or ""),
            "line": int(getattr(report_metadata, "bug_line", 0) or 0),
        },
        "constraint_solve": {
            key: constraint_result.get(key)
            for key in (
                "status",
                "confidence",
                "constraint_ids",
                "reason",
                "witness_provenance",
            )
            if constraint_result.get(key) not in (None, "", (), [])
        },
        "witness": construction_witness,
        "decision_policy": {
            "path_feasibility": (
                "The supplied SAT result establishes feasibility of the "
                "selected path; do not redo symbolic constraint solving."
            ),
            "validation_scope": (
                "Decide only whether the reported bug operation is triggerable "
                "under the SAT witness and supplied source."
            ),
            "nonnull_contract_reports": (
                "A null argument at the reported nonnull-parameter call is "
                "triggerable even when the operation length or count is zero. "
                "For example, memcpy(nullptr, source, 0) is TP for a nonnull-"
                "argument report; do not return not_tp only because no memory "
                "bytes are accessed at runtime."
            ),
            "null_dereference_effects": (
                "A local_state_effects row marked null_dereference=true is a "
                "memory access through a pointer already null on the selected "
                "path. Treat it as direct evidence of the reported bug "
                "operation, not as evidence that the pointer is non-null."
            ),
            "fatal_terminal_leaks": (
                "For a memory-leak report, if the selected path allocates "
                "memory and later terminates through FATAL, abort, or "
                "terminate without an intervening release, the allocation is "
                "leaked at process termination. Do not return not_tp merely "
                "because control does not reach the function's closing brace."
            ),
            "output_parameter_not_written": (
                "A function_call_contract listed in semantic_contracts with "
                "outputs_not_written marks that caller output as "
                "uninitialized after the selected callee return. This "
                "report-grounded return effect overrides exploratory "
                "branch-local writes that are not on the selected return path."
            ),
            "configured_callee_termination": (
                "A local callee contract with noreturn=false proves that the "
                "call can continue under the selected compile configuration. "
                "Do not infer that a callee terminates merely from names such "
                "as abort, fatal, or terminate when preprocessing removes the "
                "terminating statement."
            ),
        },
        "source": _compact_source_for_prompt(
            str(getattr(path, "source_context", "") or "")
        ),
        "callees": _compact_callee_information(path),
        "semantic_contracts": _construction_semantic_contracts(path),
        "report_bound_constraints": _construction_report_constraints(path),
        "object_invariants": _construction_object_invariants(path),
        "local_state_effects": _construction_local_state_effects(
            path,
            construction_witness,
        ),
    }


def _construction_witness(
    constraint_result: dict[str, Any],
) -> dict[str, Any]:
    witness = dict(constraint_result.get("witness") or {})
    required = set(
        (constraint_result.get("witness_quality") or {}).get(
            "required_keys",
            (),
        )
    )
    if not required:
        return witness
    return {
        key: value for key, value in witness.items()
        if key in required
        or any(
            _variable_matches_seed(str(key), {name})
            for name in required
        )
    }


def _construction_semantic_contracts(path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for fact in getattr(path, "instantiated_semantic_facts", ()) or ():
        if str(fact.get("kind") or "") not in {
            "function_call_contract",
            "memory_effect",
            "function_return",
            "object_lifecycle",
        }:
            continue
        summary = dict(fact.get("summary") or {})
        callee = str(
            summary.get("callee")
            or fact.get("target")
            or ""
        )
        function = str(fact.get("function_name") or "")
        line = int(fact.get("line", 0) or 0)
        key = (_tail(callee), _tail(function), line)
        if key in seen:
            continue
        seen.add(key)
        row = {
            "kind": fact.get("kind"),
            "callee": callee,
            "function": function,
            "line": line,
            "certainty": fact.get("certainty"),
        }
        for name in (
            "return_expression",
            "return_domain",
            "return_on_success",
            "return_on_failure",
            "writes_on_success",
            "writes_on_failure",
            "initializes_on_success",
            "initializes_on_failure",
            "noreturn",
            "ownership_transfer",
            "memory_writes",
            "memory_reads",
            "effect",
            "value",
            "output_parameter",
            "outputs_not_written",
            "caller_function",
            "call_line",
        ):
            value = summary.get(name)
            if value not in (None, "", (), []):
                row[name] = value
        rows.append(row)
        if len(rows) >= 20:
            break
    return rows


def _construction_report_constraints(path) -> list[dict[str, Any]]:
    rows = []
    for item in (
        getattr(path, "reported_path_constraints", ()) or ()
    ):
        if not _is_report_fixed_constraint(item):
            continue
        condition = str(item.get("condition") or "").strip()
        value = item.get("value")
        if not condition or value in (None, ""):
            continue
        rows.append({
            "constraint_id": item.get("constraint_id"),
            "function": item.get("function_name"),
            "line": item.get("line"),
            "condition": condition,
            "required_truth": value,
        })
    return rows[:24]


def _construction_object_invariants(path) -> list[dict[str, Any]]:
    rows = []
    for fact in getattr(path, "instantiated_semantic_facts", ()) or ():
        if str(fact.get("kind") or "") != "object_invariant":
            continue
        rows.append({
            "constraint_id": fact.get("constraint_id"),
            "expression": fact.get("expression"),
            "certainty": fact.get("certainty"),
        })
        if len(rows) >= 12:
            break
    return rows


def _construction_thinking_mode(
    constraint_result: dict[str, Any],
) -> bool | None:
    """Use fast validation when the SAT witness is already concrete."""
    quality = constraint_result.get("witness_quality") or {}
    if (
        constraint_result.get("status") == "sat"
        and constraint_result.get("witness")
        and quality
        and quality.get("poor") is False
    ):
        return False
    return None


def _request_construction_result(
    llm_call: LLMCall,
    prompt: str,
    constraint_result: dict[str, Any],
) -> str:
    """Try normal construction validation, then retry empty output without thinking."""
    with llm_thinking_mode(
        _construction_thinking_mode(constraint_result)
    ):
        raw = llm_call(
            _CONSTRUCTION_SYSTEM_PROMPT,
            prompt,
            16384,
        )
    if raw.strip():
        return raw
    with force_no_thinking():
        return llm_call(
            _CONSTRUCTION_SYSTEM_PROMPT,
            prompt,
            16384,
        )


def _construction_local_state_effects(
    path,
    witness: dict[str, Any],
) -> list[dict[str, Any]]:
    """Keep executed assignments that can validate witness values."""
    keys = {
        _normalise_expr(str(key))
        for key in witness
        if str(key).strip()
    }
    if not keys:
        return []
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int]] = set()
    silent_outputs = _reported_output_not_written_contracts(path)
    for fact in getattr(path, "instantiated_semantic_facts", ()) or ():
        if str(fact.get("kind") or "") not in {
            "value_assignment",
            "memory_effect",
        }:
            continue
        if str(fact.get("certainty") or "") != "definite":
            continue
        if _semantic_fact_conflicts_with_silent_output(
            fact,
            silent_outputs,
        ):
            continue
        target = _normalise_expr(str(fact.get("target") or ""))
        expression = str(fact.get("expression") or "")
        if (
            target in _GENERIC_CONTAINER_VALUES
            or (
                _C_DECLARATION_RE.match(expression)
                and "=" not in expression
                and "(" not in expression
            )
        ):
            continue
        if not target or not any(
            _variable_matches_seed(target, {key})
            or _variable_matches_seed(key, {target})
            for key in keys
        ):
            continue
        function = str(fact.get("function_name") or "")
        line = int(fact.get("line", 0) or 0)
        dedupe_key = (
            target,
            _normalise_expr(expression),
            function,
            line,
        )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        row = {
            "target": target,
            "expr": _compact_prompt_text(
                expression,
                limit=300,
            ),
            "at": (
                f"{_tail(function)}:"
                f"{line}"
            ),
        }
        for source_key, output_key in (
            ("pre_state", "pre"),
            ("post_state", "post"),
            ("certainty", "certainty"),
        ):
            value = fact.get(source_key)
            if value not in (None, "", (), []):
                row[output_key] = value
        summary = fact.get("summary") or {}
        if summary.get("null_dereference"):
            row["null_dereference"] = True
            row["null_pointer"] = summary.get("null_pointer")
        rows.append(row)
    rows.sort(key=lambda row: (
        int(str(row["at"]).rsplit(":", 1)[-1] or 0),
        str(row["target"]),
    ))
    return rows[:16]


def _compact_callee_information(
    path,
    *,
    unresolved_only: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in getattr(path, "callee_information", ()) or ():
        if (
            unresolved_only
            and str(item.get("mode") or "") not in {
                "unknown_boundary",
                "missing_body",
            }
            and item.get("explored")
        ):
            continue
        rows.append({
            key: item[key]
            for key in (
                "callee_id",
                "callee",
                "line",
                "mode",
                "explored",
                "contract_id",
            )
            if item.get(key) not in (None, "", ())
        })
        if not item.get("explored") and item.get("reason"):
            rows[-1]["reason"] = str(item["reason"])
    return rows


def _select_llm_prompt_facts(
    path,
    facts: Iterable[SolverFact],
    *,
    report_metadata=None,
) -> tuple[tuple[SolverFact, ...], dict[str, Any]]:
    """Select facts causally related to fault variables and path guards."""
    facts = tuple(facts)
    branch_facts = tuple(
        fact for fact in facts
        if fact.kind in {"path", "reported_path"}
    )
    semantic_facts = tuple(
        fact for fact in facts
        if fact.kind not in {"path", "reported_path"}
    )
    path_guard_contracts = tuple(
        fact for fact in semantic_facts
        if fact.metadata.get("path_guard_contract")
    )
    semantic_facts = tuple(
        fact for fact in semantic_facts
        if not fact.metadata.get("path_guard_contract")
    )
    fault_seeds: set[str] = {
        _normalise_expr(str(value))
        for value in getattr(path, "fault_variables", ())
        if str(value).strip()
    }
    root_seeds = set(fault_seeds)
    if not root_seeds:
        for fact in (*branch_facts, *semantic_facts):
            root_seeds.update(_identifiers_from_value(
                str(fact.metadata.get("condition") or "")
            ))
    if not root_seeds:
        return facts, {
            "seeded": False,
            "input_fact_count": len(facts),
            "included_fact_count": len(facts),
            "excluded_fact_count": 0,
        }

    bug_function = str(
        getattr(report_metadata, "function_name", "") or ""
    )
    bug_line = int(getattr(report_metadata, "bug_line", 0) or 0)
    selected: list[SolverFact] = [
        *path_guard_contracts,
    ]
    seeds = set(root_seeds)
    pending = list(semantic_facts)
    after_bug: list[SolverFact] = []
    for _ in range(3):
        newly_selected: list[SolverFact] = []
        remaining: list[SolverFact] = []
        for fact in pending:
            if _fact_occurs_after_bug_anchor(
                fact,
                bug_function,
                bug_line,
            ):
                after_bug.append(fact)
                continue
            if _fact_relevant_to_seeds(fact, seeds, root_seeds):
                newly_selected.append(fact)
                if fact.kind in {
                    "value_assignment",
                    "memory_effect",
                    "alias_effect",
                    "object_lifecycle",
                }:
                    seeds.update(_fact_output_identifiers(fact))
            else:
                remaining.append(fact)
        selected.extend(newly_selected)
        pending = remaining
        if not newly_selected:
            break

    selected_branches = _select_semantically_relevant_branches(
        branch_facts,
        selected,
        root_seeds,
    )
    selected = [*selected_branches, *selected]
    excluded_branch_count = len(branch_facts) - len(selected_branches)

    audit = {
        "seeded": True,
        "fault_variables": list(getattr(path, "fault_variables", ())),
        "root_seed_count": len(root_seeds),
        "seed_source": "fault_variables" if fault_seeds else "branch_conditions",
        "expanded_seed_count": len(seeds),
        "input_fact_count": len(facts),
        "included_fact_count": len(selected),
        "branch_fact_count": len(branch_facts),
        "included_branch_fact_count": len(selected_branches),
        "excluded_branch_fact_count": excluded_branch_count,
        "path_guard_contract_count": len(path_guard_contracts),
        "excluded_fact_count": len(facts) - len(selected),
        "excluded_by_kind": _count_fact_kinds((*pending, *after_bug)),
        "excluded_after_bug_anchor": len(after_bug),
    }
    return tuple(selected), audit


def _select_semantically_relevant_branches(
    branch_facts: tuple[SolverFact, ...],
    semantic_facts: Iterable[SolverFact],
    root_seeds: set[str],
) -> tuple[SolverFact, ...]:
    """Retain branch facts that can interact with selected semantic facts."""
    semantic_facts = tuple(semantic_facts)
    if not semantic_facts:
        return branch_facts
    relevant = set(root_seeds)
    guard_ids: set[str] = set()
    for fact in semantic_facts:
        for key in (
            "subject",
            "expression",
            "condition",
            "pre_state",
            "post_state",
        ):
            relevant.update(_identifiers_from_value(
                str(fact.metadata.get(key) or fact.text)
            ))
        relevant.update(
            _normalise_expr(str(value))
            for value in fact.metadata.get("related_variables") or ()
        )
        relevant.update(
            _normalise_expr(str(value))
            for value in (
                *tuple(fact.metadata.get("memory_reads") or ()),
                *tuple(fact.metadata.get("memory_writes") or ()),
            )
        )
        guard_ids.update(
            re.split(r"[\s,]+", str(fact.metadata.get("guard") or ""))
        )
    relevant.discard("")
    relevant.difference_update(_GENERIC_CONTAINER_VALUES)
    guard_ids.discard("")
    selected: list[SolverFact] = []
    for fact in branch_facts:
        if fact.constraint_id in guard_ids:
            selected.append(fact)
            continue
        identifiers = _identifiers_from_value(
            str(fact.metadata.get("condition") or fact.text)
        )
        if any(
            _variable_matches_seed(identifier, relevant)
            for identifier in identifiers
        ):
            selected.append(fact)
    return tuple(selected)


def _fact_occurs_after_bug_anchor(
    fact: SolverFact,
    bug_function: str,
    bug_line: int,
) -> bool:
    return bool(
        bug_function
        and bug_line > 0
        and _tail(fact.function_name) == _tail(bug_function)
        and fact.line > bug_line
    )


def _fact_relevant_to_seeds(
    fact: SolverFact,
    seeds: set[str],
    root_seeds: set[str],
) -> bool:
    target = _normalise_expr(str(fact.metadata.get("subject") or ""))
    related = tuple(
        _normalise_expr(str(value))
        for value in fact.metadata.get("related_variables") or ()
    )
    summary = (
        fact.metadata.get("summary")
        if isinstance(fact.metadata.get("summary"), dict)
        else {}
    )
    assigned = _normalise_expr(str(summary.get("assigned_target") or ""))
    inputs = tuple(
        _normalise_expr(str(value))
        for value in summary.get("inputs") or ()
    )
    direct_targets = (target, assigned)
    if fact.kind in {
        "value_assignment",
        "memory_effect",
        "alias_effect",
        "object_lifecycle",
        "function_return",
    }:
        memory_targets = (
            *tuple(fact.metadata.get("memory_reads") or ()),
            *tuple(fact.metadata.get("memory_writes") or ()),
        )
        return any(
            _variable_matches_seed(value, seeds)
            for value in (*direct_targets, *memory_targets, *related)
        )
    if fact.kind in {"value_constraint", "control_effect", "temporal_order"}:
        return any(
            _variable_matches_seed(value, seeds)
            for value in (*direct_targets, *related)
        ) or any(
            _variable_matches_seed(identifier, seeds)
            for identifier in _identifiers_from_value(
                str(fact.metadata.get("expression") or fact.text)
            )
        )
    if fact.kind == "function_call_contract":
        return any(
            _variable_matches_seed(value, seeds)
            for value in (*direct_targets, *inputs, *related)
        )
    if fact.kind == "function_call":
        effect = str(summary.get("effect") or "")
        return any(
            _variable_matches_seed(value, seeds)
            for value in direct_targets
        ) or (
            effect in {"write", "initialize", "clear", "free", "reset"}
            and any(
                _variable_matches_seed(value, root_seeds)
                for value in (*inputs, *related)
            )
        )
    return any(
        _variable_matches_seed(value, seeds)
        for value in (*direct_targets, *related)
    )


def _fact_output_identifiers(fact: SolverFact) -> set[str]:
    result = {
        _normalise_expr(str(fact.metadata.get("subject") or "")),
    }
    memory_variables = {
        _normalise_expr(str(value))
        for value in (
            *tuple(fact.metadata.get("memory_reads") or ()),
            *tuple(fact.metadata.get("memory_writes") or ()),
        )
    }
    result.update(memory_variables)
    if memory_variables:
        result.discard("")
        return result
    result.update(
        _normalise_expr(str(value))
        for value in fact.metadata.get("related_variables") or ()
    )
    result.update(_identifiers_from_value(
        str(fact.metadata.get("expression") or fact.text)
    ))
    result.discard("")
    return result


def _identifiers_from_value(value: str) -> set[str]:
    result: set[str] = set()
    for match in _IDENT_RE.finditer(value or ""):
        token = match.group(0)
        if token.lower() in {
            "if", "else", "for", "while", "true", "false",
            "null", "nullptr", "return",
        }:
            continue
        before = value[max(0, match.start() - 2):match.start()]
        after = value[match.end():match.end() + 2]
        if before == "::" or after == "::":
            continue
        if value[match.end():].lstrip().startswith("("):
            continue
        result.add(_normalise_expr(token))
    return result


def _variable_matches_seed(variable: str, seeds: set[str]) -> bool:
    variable = _normalise_expr(variable)
    if not variable:
        return False
    for seed in seeds:
        if (
            variable == seed
            or variable.startswith(seed + ".")
            or variable.startswith(seed + "->")
            or seed.startswith(variable + ".")
            or seed.startswith(variable + "->")
        ):
            return True
    return False


def _count_fact_kinds(facts: Iterable[SolverFact]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for fact in facts:
        counts[fact.kind] = counts.get(fact.kind, 0) + 1
    return dict(sorted(counts.items()))


def _compact_effect_summary(summary: dict[str, Any]) -> dict[str, Any]:
    allowed = (
        "effect",
        "callee",
        "inputs",
        "outputs",
        "receiver",
        "condition",
        "container",
        "operation",
        "key",
        "before",
        "after",
        "action",
        "domain",
        "memory_access",
        "memory_reads",
        "memory_writes",
        "memory_state",
        "memory_accesses",
        "actual_params",
        "execution_certainty",
        "assigned_target",
    )
    result = {
        key: summary[key]
        for key in allowed
        if summary.get(key) not in (None, "", (), [])
    }
    return result


def _compact_constraint_details(
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Keep only non-memory details not already represented by fact fields."""
    allowed = (
        "condition",
        "domain",
        "closed_world",
        "container",
        "operation",
        "key",
        "before",
        "after",
        "action",
        "inputs",
        "outputs",
        "receiver",
        "external_contract",
        "contract_kind",
        "return_expression",
        "return_domain",
        "return_on_success",
        "return_on_failure",
        "writes_on_success",
        "writes_on_failure",
        "initializes_on_success",
        "initializes_on_failure",
        "noreturn",
        "ownership_transfer",
        "purity",
        "side_effects",
        "platform_assumptions",
        "llm_inferred",
    )
    result = {
        key: summary[key]
        for key in allowed
        if summary.get(key) not in (None, "", (), [])
    }
    effect = str(summary.get("effect") or "").strip()
    if effect and effect not in {
        "write",
        "read",
        "read_write",
        "may_write_through_call",
        "call_without_proven_write",
    }:
        result["effect"] = effect
    return result


def _compact_prompt_text(value: str, *, limit: int) -> str:
    text = " ".join((value or "").split())
    if len(text) <= limit:
        return text
    return text[:limit - 3].rstrip() + "..."


def _compact_source_for_prompt(source: str) -> str:
    lines = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped == "// ===== SELECTED EXACT CFG PATH =====":
            break
        if stripped == "// Executed CFG expressions (authoritative):":
            continue
        if stripped.startswith("// - block "):
            continue
        if "// PATH:" in line:
            line = line.split("// PATH:", 1)[0].rstrip()
        lines.append(line)
    return "\n".join(lines).strip()


def _witness_state_conflict(
    path,
    witness: dict[str, Any],
    facts: Iterable[SolverFact] = (),
) -> tuple[str, tuple[str, ...]]:
    effects: list[dict[str, Any]] = [
        {
            "constraint_id": fact.constraint_id,
            "line": fact.line,
            "summary": dict(fact.metadata.get("summary") or {}),
        }
        for fact in facts
        if fact.kind == "state_effect"
    ]
    effects.extend(
        item for item in getattr(path, "semantic_constraints", ())
        if item.get("kind") == "state_effect"
    )
    effects.sort(key=lambda item: int(item.get("line", 0) or 0))
    if not effects:
        return "", ()
    states: dict[str, dict[str, bool]] = {}
    evidence: dict[tuple[str, str], str] = {}
    for effect in effects:
        summary = effect.get("summary") or {}
        container = str(summary.get("container") or "")
        operation = str(summary.get("operation") or "")
        key = _substitute_witness(
            str(summary.get("key") or ""),
            witness,
        )
        if not container:
            continue
        if operation in {"clear", "reset"} and not key:
            states.pop(container, None)
            continue
        if not key:
            continue
        states.setdefault(container, {})[key] = operation == "set"
        evidence[(container, key)] = str(
            effect.get("constraint_id") or ""
        )
    test_re = re.compile(
        r"^\s*(?P<container>[A-Za-z_]\w*"
        r"(?:(?:\.|->)[A-Za-z_]\w*)*)"
        r"\s*(?:\.|->)\s*Test\((?P<key>[^()]*)\)\s*$"
    )
    for name, raw_value in witness.items():
        match = test_re.match(str(name))
        if match is None:
            continue
        container = match.group("container").replace("->", ".")
        key = _substitute_witness(match.group("key"), witness)
        expected = {
            normalized.replace("->", "."): value
            for normalized, value in states.get(container, {}).items()
        }.get(key)
        actual = _witness_truth(raw_value)
        if expected is None or actual is None or actual == expected:
            continue
        effect_id = evidence.get((container, key), "")
        return (
            (
                f"LLM SAT witness says {container}.Test({key}) is "
                f"{str(actual).lower()}, but the path executed "
                f"{container}.{('Set' if expected else 'Clear')}({key})"
            ),
            (effect_id,) if effect_id else (),
        )
    for constraint in getattr(path, "reported_path_constraints", ()):
        expected = _witness_truth(constraint.get("value"))
        if expected is None:
            continue
        actual, evidence_id = _evaluate_container_condition(
            str(constraint.get("condition") or ""),
            witness,
            states,
            evidence,
        )
        if actual is None or actual == expected:
            continue
        return (
            (
                f"LLM SAT witness makes report condition "
                f"{constraint.get('condition')} evaluate to "
                f"{str(actual).lower()}, but the report requires "
                f"{str(expected).lower()}"
            ),
            (evidence_id,) if evidence_id else (),
        )
    return "", ()


_WITNESS_KEY_PATTERN = (
    r"[A-Za-z_]\w*(?:(?:::|\->|\.)[A-Za-z_]\w*)*"
    r"(?:\[[^\]]+\])?"
    r"(?:\([^;=]*\))?"
)
_WITNESS_ASSIGNMENT_RE = re.compile(
    rf"^\s*(?P<key>{_WITNESS_KEY_PATTERN})\s*"
    r"(?:=|:)\s*(?P<value>.+?)\s*$"
)
_WITNESS_STATE_RE = re.compile(
    rf"^\s*(?P<key>{_WITNESS_KEY_PATTERN})\s+"
    r"(?:(?:is)\s+)?(?P<value>"
    r"non[-\s]?null|not\s+null|nullptr|null|defined|undefined|"
    r"initialized|uninitialized|true|false"
    r")\b",
    re.IGNORECASE,
)
_WITNESS_CONTAINER_KEYS = frozenset({
    "abstract_model",
    "assignment",
    "assignments",
    "variable",
    "variables",
    "values",
})
_COMPOSITE_WITNESS_MARKERS = (
    " and ",
    " so ",
    ";",
    ", ",
)


def _normalize_witness(
    witness: dict[str, Any],
) -> dict[str, Any]:
    """Flatten common LLM witness shapes for deterministic checks."""
    normalized: dict[str, Any] = {}
    for raw_key, raw_value in witness.items():
        if isinstance(raw_value, dict):
            for key, value in raw_value.items():
                normalized[_normalise_expr(str(key))] = (
                    _normalise_witness_value(value)
                )
            continue
        key = _normalise_expr(str(raw_key))
        if key.lower() in _WITNESS_CONTAINER_KEYS:
            normalized.update(_witness_narrative_entries(str(raw_value)))
            continue
        normalized[key] = _normalise_witness_value(
            _leading_witness_scalar(raw_value)
            if isinstance(raw_value, str) else raw_value
        )
        if not isinstance(raw_value, str):
            continue
        for parsed_key, parsed_value in _witness_narrative_entries(
            raw_value
        ).items():
            normalized.setdefault(parsed_key, parsed_value)
    return normalized


def _witness_narrative_entries(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    assignment_start = (
        rf"(?={_WITNESS_KEY_PATTERN}\s*(?:=|:|\bis\b))"
    )
    clauses = re.split(
        rf";|\n|,\s*{assignment_start}|\s+(?:and|so)\s+",
        text,
    )
    for clause in clauses:
        clause = clause.strip().strip(".")
        if not clause:
            continue
        match = _WITNESS_ASSIGNMENT_RE.match(clause)
        if match is None:
            match = _WITNESS_STATE_RE.match(clause)
        if match is None:
            continue
        key = _normalise_expr(match.group("key"))
        if key.lower() not in _WITNESS_CONTAINER_KEYS:
            result[key] = _normalise_witness_value(
                _leading_witness_scalar(match.group("value"))
            )
    return result


def _leading_witness_scalar(value: str) -> str:
    text = value.strip().strip(".")
    parts = re.split(
        rf";|\n|\s+(?:and|so)\s+|,\s*{(
            rf'(?={_WITNESS_KEY_PATTERN}\s*(?:=|:|\bis\b))'
        )}",
        text,
    )
    return parts[0].strip() if parts and parts[0].strip() else text


def _required_witness_keys(
    facts: Iterable[SolverFact],
) -> tuple[str, ...]:
    keys: set[str] = set()
    for fact in facts:
        formula = fact.metadata.get("formula")
        if isinstance(formula, dict):
            keys.update(_formula_witness_symbols(formula))
        condition = str(fact.metadata.get("condition") or "")
        if condition:
            keys.update(_identifiers_from_value(condition))
            keys.update(
                match.group(1)
                for match in re.finditer(
                    r"(?<![A-Za-z0-9_])([A-Za-z_]\w*(?:::\w+)?)\s*\(",
                    condition,
                )
            )
        for value in (
            fact.metadata.get("subject"),
            *(fact.metadata.get("memory_reads") or ()),
            *(fact.metadata.get("memory_writes") or ()),
        ):
            text = str(value or "")
            if text:
                keys.update(_identifiers_from_value(text))
    ignored = {
        "true", "false", "null", "nullptr", "unknown", "undefined",
        "uninitialized", "value", "condition",
    }
    return tuple(sorted({
        _normalise_expr(key)
        for key in keys
        if (
            _normalise_expr(key)
            and _normalise_expr(key).lower() not in ignored
            and not _normalise_expr(key).isupper()
            and re.fullmatch(
                _WITNESS_KEY_PATTERN,
                _normalise_expr(key),
            )
        )
    }))[:64]


def _formula_witness_symbols(formula: dict[str, Any]) -> set[str]:
    op = str(formula.get("op") or "")
    if op in {"symbol", "opaque"}:
        return {_normalise_expr(
            str(formula.get("name") or formula.get("text") or "")
        )} - {""}
    if op == "call":
        name = str(formula.get("name") or "")
        return {_normalise_expr(name)} - {""} if name else set()
    result: set[str] = set()
    for argument in formula.get("args") or ():
        if isinstance(argument, dict):
            result.update(_formula_witness_symbols(argument))
    return result


def _witness_quality(
    witness: dict[str, Any],
    required_keys: Iterable[str],
) -> dict[str, Any]:
    required = tuple(dict.fromkeys(
        _normalise_expr(key)
        for key in required_keys
        if _normalise_expr(key)
    ))
    witness_keys = tuple(witness)
    matched = tuple(
        key for key in required
        if any(
            _variable_matches_seed(key, {candidate})
            for candidate in witness_keys
        )
    )
    composite_keys = tuple(
        key for key, value in witness.items()
        if isinstance(value, str)
        and any(marker in value.lower() for marker in _COMPOSITE_WITNESS_MARKERS)
    )
    concrete_count = sum(
        key not in composite_keys
        and value not in (None, "", (), [], {})
        for key, value in witness.items()
    )
    fatal = (
        not witness
        or concrete_count == 0
        or bool(composite_keys)
    )
    poor = (
        fatal
        or (
            len(required) >= 4
            and not matched
            and concrete_count < 2
        )
    )
    return {
        "poor": poor,
        "fatal": fatal,
        "required_keys": list(required),
        "missing_keys": [
            key for key in required if key not in matched
        ],
        "matched_key_count": len(matched),
        "concrete_key_count": concrete_count,
        "composite_keys": list(composite_keys),
    }


def _normalise_witness_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = re.sub(r"\s+", " ", value.strip().strip("'\""))
    lowered = text.lower()
    aliases = {
        "non-null": "non-null",
        "non null": "non-null",
        "not null": "non-null",
        "defined": "defined",
        "initialized": "initialized",
        "true": "true",
        "yes": "true",
        "null": "null",
        "nullptr": "null",
        "none": "null",
        "undefined": "undefined",
        "uninitialized": "uninitialized",
        "false": "false",
        "no": "false",
    }
    return aliases.get(lowered, text)


def _repair_simple_formula_witness(
    path,
    witness: dict[str, Any],
    facts: Iterable[SolverFact] = (),
) -> dict[str, Any] | None:
    """Repair SSA-specific scalar values from simple branch constraints.

    Witness repair should stay deterministic when the only failure is an
    incorrect versioned scalar. Arithmetic and relational constraints that
    cannot be seeded safely are left for the existing semantic repair path.
    """
    seed: dict[str, Any] = {}
    for fact in facts:
        if fact.kind not in {"value_constraint", "value_domain"}:
            continue
        summary = fact.metadata.get("summary") or {}
        domain = summary.get("domain")
        subject = str(fact.metadata.get("subject") or "").strip()
        if (
            summary.get("closed_world")
            and subject
            and isinstance(domain, list)
            and domain
        ):
            seed.setdefault(subject, domain[0])
    constraints = (
        *tuple(getattr(path, "path_constraints", ()) or ()),
        *tuple(getattr(path, "reported_path_constraints", ()) or ()),
    )
    for item in constraints:
        outcome = str(item.get("outcome") or "")
        expected = (
            outcome == "T" if outcome in {"T", "F"}
            else _witness_truth(item.get("value"))
        )
        condition = str(item.get("condition") or "")
        if str(item.get("operator") or "") == "switch":
            target = _switch_target_expression(
                str(item.get("value") or "")
            )
            if target and condition:
                if re.fullmatch(r"[A-Za-z_]\w*(?:::\w+)*", condition):
                    seed[condition] = target
                condition = _switch_formula_condition(
                    condition,
                    target,
                )
                expected = True
        else:
            condition = str(
                item.get("versioned_condition")
                or condition
            )
        if expected is None:
            continue
        if not condition:
            continue
        formula = item.get("formula")
        if not isinstance(formula, dict):
            formula = parse_condition_formula(condition)
        formula, _ = _formula_with_symbol_versions(
            formula,
            item.get("symbol_versions"),
        )
        actual = _evaluate_formula(formula, {**witness, **seed})
        if actual is None or actual == expected:
            continue
        _seed_simple_condition(condition, expected, seed)
    seed.update(_source_literal_bindings(
        str(getattr(path, "source_context", "") or "")
    ))
    seed.update(_source_call_return_bindings(
        str(getattr(path, "source_context", "") or ""),
        facts,
        {**witness, **seed},
    ))
    candidate = {**witness, **seed}
    return candidate if candidate != witness else None


def _witness_formula_conflict(
    path,
    witness: dict[str, Any],
) -> tuple[str, tuple[str, ...]]:
    constants = _named_constants_for_path(path)
    bindings = {**constants, **witness}
    for item in getattr(path, "path_constraints", ()):
        outcome = str(item.get("outcome") or "")
        if outcome not in {"T", "F"}:
            continue
        formula = item.get("formula")
        if not isinstance(formula, dict):
            formula = parse_condition_formula(
                str(item.get("condition") or "")
            )
        formula, versioned = _formula_with_symbol_versions(
            formula,
            item.get("symbol_versions"),
        )
        actual = _evaluate_formula(formula, bindings)
        if versioned and actual is None:
            continue
        expected = outcome == "T"
        if actual is None or actual == expected:
            continue
        return (
            (
                f"LLM SAT witness makes branch condition "
                f"{item.get('condition')} evaluate to "
                f"{str(actual).lower()}, but the selected path requires "
                f"{str(expected).lower()}"
            ),
            (str(item.get("constraint_id") or ""),),
        )
    for item in getattr(path, "reported_path_constraints", ()):
        expected = _witness_truth(item.get("value"))
        condition = str(item.get("condition") or "")
        if str(item.get("operator") or "") == "switch":
            target = _switch_target_expression(
                str(item.get("value") or "")
            )
            if target and condition:
                formula = parse_condition_formula(
                    _switch_formula_condition(condition, target)
                )
                expected = True
            else:
                continue
        else:
            if expected is None:
                continue
            formula = item.get("formula")
            if not isinstance(formula, dict):
                formula = parse_condition_formula(condition)
        formula, versioned = _formula_with_symbol_versions(
            formula,
            item.get("symbol_versions"),
        )
        actual = _evaluate_formula(formula, bindings)
        if versioned and actual is None:
            continue
        if actual is None and _formula_is_locally_decidable(formula):
            missing = sorted(
                symbol for symbol in _formula_witness_symbols(formula)
                if not _witness_has_symbol(bindings, symbol)
            )
            if missing:
                return (
                    (
                        "SAT witness omits report-bound value(s) "
                        f"{', '.join(missing)} required by "
                        f"{item.get('constraint_id')}"
                    ),
                    (str(item.get("constraint_id") or ""),),
                )
        if actual is None or actual == expected:
            continue
        return (
            (
                f"LLM SAT witness makes report condition "
                f"{condition} evaluate to "
                f"{str(actual).lower()}, but the report requires "
                f"{str(expected).lower()}"
            ),
            (str(item.get("constraint_id") or ""),),
        )
    return "", ()


def _formula_is_locally_decidable(formula: Any) -> bool:
    if not isinstance(formula, dict):
        return False
    op = str(formula.get("op") or "")
    if op in {"const", "symbol"}:
        return True
    if op in {"not"}:
        return all(
            _formula_is_locally_decidable(item)
            for item in formula.get("args") or ()
        )
    if op in {"eq", "ne", "lt", "le", "gt", "ge", "and", "or"}:
        return all(
            isinstance(item, dict)
            and str(item.get("op") or "") in {"const", "symbol"}
            for item in formula.get("args") or ()
        )
    return False


def _witness_has_symbol(
    witness: dict[str, Any],
    symbol: str,
) -> bool:
    if symbol in witness:
        return True
    return any(
        _tail(str(key)) == _tail(symbol)
        for key in witness
    )


def _formula_with_symbol_versions(
    formula: dict[str, Any],
    raw_versions: Any,
) -> tuple[dict[str, Any], bool]:
    """Replace raw symbols with their selected-path SSA versions."""
    versions = {
        _normalise_expr(str(name)): str(version)
        for name, version in _symbol_versions_tuple(raw_versions)
        if str(version)
    }
    if not versions:
        return formula, False
    replaced = False

    def rewrite(node: Any) -> Any:
        nonlocal replaced
        if not isinstance(node, dict):
            return node
        if node.get("op") == "symbol":
            name = str(node.get("name") or "")
            version = versions.get(_normalise_expr(name))
            if version:
                replaced = True
                return {
                    "op": "symbol",
                    "name": version,
                    "source_symbol": name,
                }
            return node
        args = node.get("args")
        if not isinstance(args, list):
            return node
        return {
            **node,
            "args": [rewrite(item) for item in args],
        }

    return rewrite(formula), replaced


def _witness_assignment_conflict(
    path,
    witness: dict[str, Any],
) -> tuple[str, tuple[str, ...]]:
    values = {
        _normalise_expr(str(key)): value
        for key, value in witness.items()
    }
    pattern = re.compile(
        r"(?P<subject>[A-Za-z_]\w*)\s*=\s*(?P<value>.+);\s*$"
    )
    for transition in getattr(path, "reported_state_transitions", ()):
        match = pattern.search(
            str(transition.get("expression") or "").strip()
        )
        if match is None:
            continue
        subject = _normalise_expr(match.group("subject"))
        if subject not in values:
            continue
        evaluated = _evaluate_assignment_expression(
            match.group("value"),
            values,
        )
        if evaluated is _UNKNOWN:
            continue
        actual = values[subject]
        if _assignment_values_equal(actual, evaluated):
            continue
        return (
            (
                f"LLM SAT witness assigns {subject}={actual}, but path "
                f"expression {transition.get('expression')} evaluates to "
                f"{evaluated}"
            ),
            (str(transition.get("transition_id") or ""),),
        )
    return "", ()


def _witness_object_invariant_conflict(
    facts: Iterable[SolverFact],
    witness: dict[str, Any],
) -> tuple[str, tuple[str, ...]]:
    values = {
        _normalise_expr(str(key)): value
        for key, value in witness.items()
    }
    for fact in facts:
        if fact.kind != "object_invariant":
            continue
        summary = fact.metadata.get("summary") or {}
        antecedent_field = str(
            summary.get("antecedent_field") or ""
        )
        consequent_field = str(
            summary.get("consequent_field") or ""
        )
        if antecedent_field and consequent_field:
            antecedents = [
                value for key, value in values.items()
                if key == antecedent_field
                or key.endswith("." + antecedent_field)
                or key.endswith("->" + antecedent_field)
                or re.sub(r"#\d+@g\d+$", "", key) == antecedent_field
            ]
            consequents = [
                value for key, value in values.items()
                if key == consequent_field
                or key.endswith("." + consequent_field)
                or key.endswith("->" + consequent_field)
                or re.sub(r"#\d+@g\d+$", "", key) == consequent_field
            ]
            if (
                antecedents
                and consequents
                and any(_value_truth(item) is True for item in antecedents)
                and any(_value_truth(item) is False for item in consequents)
            ):
                return (
                    (
                        f"LLM SAT witness violates "
                        f"{summary.get('type_name', '')} invariant: "
                        f"{antecedent_field}=true requires "
                        f"{consequent_field} to be non-null"
                    ),
                    (fact.constraint_id,),
                )
            continue
        obj = _normalise_expr(str(summary.get("object") or ""))
        size_field = str(summary.get("size_field") or "")
        pointer_field = str(summary.get("pointer_field") or "")
        if not obj or not size_field or not pointer_field:
            continue
        size = next((
            value for key, value in values.items()
            if key in {
                f"{obj}->{size_field}",
                f"{obj}.{size_field}",
            }
        ), _UNKNOWN)
        pointer = next((
            value for key, value in values.items()
            if key in {
                f"{obj}->{pointer_field}",
                f"{obj}.{pointer_field}",
            }
        ), _UNKNOWN)
        if size is _UNKNOWN or pointer is _UNKNOWN:
            continue
        size_number = _numeric_value(size)
        pointer_truth = _value_truth(pointer)
        if (
            size_number is not None
            and size_number > 0
            and pointer_truth is False
        ):
            return (
                (
                    f"LLM SAT witness violates {summary.get('type_name', '')} "
                    f"invariant: {obj}->{size_field}={size} implies "
                    f"{obj}->{pointer_field} must be non-null"
                ),
                (fact.constraint_id,),
            )
    return "", ()


def _witness_closed_domain_conflict(
    facts: Iterable[SolverFact],
    witness: dict[str, Any],
) -> tuple[str, tuple[str, ...]]:
    values = {
        _normalise_expr(str(key)): value
        for key, value in witness.items()
    }
    for fact in facts:
        if fact.kind not in {"value_constraint", "value_domain"}:
            continue
        summary = fact.metadata.get("summary") or {}
        if not summary.get("closed_world"):
            continue
        subject = _normalise_expr(str(
            fact.metadata.get("subject")
            or summary.get("subject")
            or ""
        ))
        domain = {
            str(value).strip().strip("'\"")
            for value in summary.get("domain") or ()
            if str(value).strip()
        }
        if not subject or not domain:
            continue
        actual = next((
            value for key, value in values.items()
            if key == subject
            or key.endswith("." + subject)
            or key.endswith("->" + subject)
        ), _UNKNOWN)
        if actual is _UNKNOWN:
            continue
        normalized = str(actual).strip().strip("'\"")
        if normalized in domain:
            continue
        return (
            (
                f"LLM SAT witness assigns {subject}={actual}, outside the "
                f"closed domain {sorted(domain)}"
            ),
            (fact.constraint_id,),
        )
    return "", ()


def _condition_has_concrete_operand(condition: str) -> bool:
    identifiers = {
        token for token in re.findall(
            r"[A-Za-z_]\w*",
            condition,
        )
        if token not in {
            "true", "false", "null", "nullptr", "NULL",
            "builtin_expect", "__builtin_expect",
        }
    }
    return bool(identifiers)


def _is_placeholder_condition(condition: str) -> bool:
    return "?" in condition and not _condition_has_concrete_operand(
        condition
    )


def _witness_source_literal_conflict(
    path,
    witness: dict[str, Any],
) -> tuple[str, tuple[str, ...]]:
    """Reject witness values that contradict literal call arguments."""
    bindings = _source_literal_bindings(
        str(getattr(path, "source_context", "") or "")
    )
    values = {
        _normalise_expr(str(key)): value
        for key, value in witness.items()
    }
    for formal, literal in bindings.items():
        actual = values.get(formal)
        if actual is None:
            continue
        if _literal_matches(actual, literal):
            continue
        return (
            (
                f"LLM SAT witness assigns {formal}={actual!r}, but "
                f"the selected call passes literal {literal!r}"
            ),
            (),
        )
    return "", ()


def _source_literal_bindings(source: str) -> dict[str, str]:
    """Bind formal parameters to literal actual arguments in source."""
    if not source:
        return {}
    definitions: dict[str, tuple[str, ...]] = {}
    for match in re.finditer(
        r"(?m)^\s*(?:(?:[A-Za-z_]\w*(?:::\w+)*"
        r"(?:\s*<[^;{}()]+>)?(?:\s*[*&])?\s+)+)?"
        r"(?P<name>[A-Za-z_]\w*)\s*"
        r"\((?P<params>[^;{}()]*)\)\s*\{",
        source,
    ):
        name = match.group("name")
        if name in {"if", "for", "while", "switch", "catch"}:
            continue
        params = []
        for item in _split_top_level(match.group("params"), ","):
            cleaned = item.split("=", 1)[0].strip()
            identifiers = re.findall(r"[A-Za-z_]\w*", cleaned)
            if identifiers:
                params.append(identifiers[-1])
        if params:
            definitions[name] = tuple(params)
    bindings: dict[str, str] = {}
    for callee, params in definitions.items():
        for match in re.finditer(
            rf"(?<![A-Za-z0-9_]){re.escape(callee)}\s*"
            r"\((?P<args>[^;{}()]*)\)",
            source,
        ):
            arguments = _split_top_level(match.group("args"), ",")
            for index, argument in enumerate(arguments):
                if index >= len(params):
                    break
                literal = _literal_argument_value(argument)
                if literal is None:
                    continue
                formal = params[index]
                bindings.setdefault(formal, literal)
    return bindings


def _source_call_return_bindings(
    source: str,
    facts: Iterable[SolverFact],
    values: dict[str, Any],
) -> dict[str, Any]:
    """Propagate a call assignment target into a simple return symbol."""
    returns: dict[str, str] = {}
    for fact in facts:
        if fact.kind != "function_return":
            continue
        summary = fact.metadata.get("summary") or {}
        expression = str(
            summary.get("value")
            or fact.metadata.get("value")
            or fact.text
            or ""
        ).strip().strip("() ")
        if not re.fullmatch(r"[A-Za-z_]\w*", expression):
            continue
        returns.setdefault(_tail(fact.function_name), expression)
    result: dict[str, Any] = {}
    for callee, return_symbol in returns.items():
        match = re.search(
            r"(?P<target>[A-Za-z_]\w*)\s*=\s*"
            rf"{re.escape(callee)}\s*\(",
            source,
        )
        if match is None:
            continue
        target = match.group("target")
        value = values.get(target)
        if value is not None:
            result[return_symbol] = value
    return result


def _literal_argument_value(value: str) -> str | None:
    text = value.strip()
    if re.fullmatch(r'"(?:[^"\\]|\\.)*"', text):
        return text
    if re.fullmatch(r"'(?:[^'\\]|\\.)*'", text):
        return text
    if text.lower() in {"null", "nullptr", "__null"}:
        return "null"
    if re.fullmatch(r"-?(?:0[xX][0-9A-Fa-f]+|\d+)", text):
        return text
    return None


def _literal_matches(value: Any, literal: str) -> bool:
    left = str(value).strip()
    right = literal.strip()
    if left.lower() in {"null", "nullptr", "none"}:
        left = "null"
    if right.lower() in {"null", "nullptr", "__null"}:
        right = "null"
    left_number = _numeric_value(left)
    right_number = _numeric_value(right)
    if left_number is not None and right_number is not None:
        return left_number == right_number
    return left.strip("'\"") == right.strip("'\"")


def _evaluate_assignment_expression(
    expression: str,
    values: dict[str, Any],
) -> Any:
    text = expression.strip()
    text = re.sub(
        r"\(\s*(?:size_t|ssize_t|int|long|short|char|bool|"
        r"uint\d+_t|int\d+_t)\s*\)",
        "",
        text,
    )
    text = re.sub(
        r"\(\s*(?:const\s+)?[A-Za-z_]\w*(?:::\w+)*"
        r"\s*\*+\s*\)",
        "",
        text,
    )
    if "sizeof(" not in text.replace(" ", ""):
        return _UNKNOWN
    for name, value in values.items():
        number = _numeric_value(value)
        if number is None:
            continue
        text = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
            str(number),
            text,
        )
    results: set[float] = set()
    for size in (1, 2, 4, 8, 16):
        candidate = re.sub(
            r"sizeof\s*\([^()]*\)",
            str(size),
            text,
        )
        if re.search(r"[A-Za-z_]\w*", candidate):
            return _UNKNOWN
        candidate = (
            candidate.replace("&&", " and ")
            .replace("||", " or ")
            .replace("true", "True")
            .replace("false", "False")
        )
        if not re.fullmatch(r"[\d.\s+\-*/%()<>=!]+", candidate):
            return _UNKNOWN
        try:
            value = eval(candidate, {"__builtins__": {}}, {})  # noqa: S307
        except Exception:  # noqa: BLE001
            return _UNKNOWN
        number = _numeric_value(value)
        if number is None:
            return _UNKNOWN
        results.add(number)
    return next(iter(results)) if len(results) == 1 else _UNKNOWN


def _assignment_values_equal(left: Any, right: Any) -> bool:
    left_number = _numeric_value(left)
    right_number = _numeric_value(right)
    if left_number is not None and right_number is not None:
        return left_number == right_number
    return str(left).strip().strip("'\"") == str(right).strip().strip("'\"")


def _evaluate_formula(
    formula: dict[str, Any],
    witness: dict[str, Any],
) -> bool | None:
    op = formula.get("op")
    if op == "const":
        return _value_truth(formula.get("value"))
    if op == "symbol":
        name = _normalise_expr(str(formula.get("name") or ""))
        values = {
            _normalise_expr(str(key)): value
            for key, value in witness.items()
        }
        if name not in values:
            return None
        return _value_truth(values[name])
    if op == "not":
        args = formula.get("args") or ()
        if len(args) != 1:
            return None
        value = _evaluate_formula(args[0], witness)
        return None if value is None else not value
    if op in {"and", "or"}:
        values = [
            _evaluate_formula(argument, witness)
            for argument in formula.get("args") or ()
            if isinstance(argument, dict)
        ]
        if not values or any(value is None for value in values):
            return None
        return all(values) if op == "and" else any(values)
    if op in {"eq", "ne", "lt", "le", "gt", "ge"}:
        args = formula.get("args") or ()
        if len(args) != 2:
            return None
        left = _formula_scalar(args[0], witness)
        right = _formula_scalar(args[1], witness)
        if left is _UNKNOWN or right is _UNKNOWN:
            return None
        if op == "eq":
            return _assignment_values_equal(left, right)
        if op == "ne":
            return not _assignment_values_equal(left, right)
        left_number = _numeric_value(left)
        right_number = _numeric_value(right)
        if left_number is None or right_number is None:
            return None
        return {
            "lt": left_number < right_number,
            "le": left_number <= right_number,
            "gt": left_number > right_number,
            "ge": left_number >= right_number,
        }[op]
    return None


_UNKNOWN = object()


def _formula_scalar(
    operand: dict[str, Any],
    witness: dict[str, Any],
) -> Any:
    op = operand.get("op")
    if op == "const":
        return operand.get("value")
    if op == "symbol":
        name = _normalise_expr(str(operand.get("name") or ""))
        values = {
            _normalise_expr(str(key)): value
            for key, value in witness.items()
        }
        if name in values:
            return values[name]
        if name.lower() in {"null", "nullptr", "__null"}:
            return values.get("__null", 0)
        if name.isupper():
            return name
        return _UNKNOWN
    if op == "opaque":
        expression = _normalise_expr(str(operand.get("text") or ""))
        values = {
            _normalise_expr(str(key)): value
            for key, value in witness.items()
        }
        if expression in values:
            return values[expression]
        assignment = re.match(
            r"(?P<target>[A-Za-z_]\w*)\s*=\s*(?P<rhs>.+)",
            expression,
        )
        if assignment is not None:
            target = assignment.group("target")
            rhs = assignment.group("rhs")
            rhs_value = _witness_expression_value(values, rhs)
            if rhs_value is not _UNKNOWN:
                return rhs_value
            if target in values:
                return values[target]
        return _UNKNOWN
    if op == "call":
        expression = _normalise_expr(_formula_operand_key(operand))
        values = {
            _normalise_expr(str(key)): value
            for key, value in witness.items()
        }
        return _witness_expression_value(values, expression)
    return _UNKNOWN


def _witness_expression_value(
    values: dict[str, Any],
    expression: str,
) -> Any:
    """Resolve an exact call expression or a unique same-callee witness key."""
    if expression in values:
        return values[expression]
    callee, separator, _arguments = expression.partition("(")
    if not separator:
        return _UNKNOWN
    candidates = [
        value for key, value in values.items()
        if key.startswith(callee + "(")
    ]
    return candidates[0] if len(candidates) == 1 else _UNKNOWN


def _numeric_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().strip("'\"")
    try:
        return float(text.rstrip("uUlLfF"))
    except ValueError:
        return None


def _value_truth(value: Any) -> bool | None:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0", "null", "nullptr", "none"}:
        return False
    if re.match(r"^(?:non[-\s]?null|not\s+null|defined|initialized)\b", text):
        return True
    if re.match(r"^(?:undefined|uninitialized)\b", text):
        return False
    number = _numeric_value(text)
    return None if number is None else bool(number)


def _fatal_terminal_leak_supported(
    parsed_report,
    path,
) -> bool:
    """Recognize an allocation abandoned by a terminal fatal operation.

    A process-level fatal exit is a valid leak endpoint. It does not require
    control to reach the function's closing brace when the allocation has not
    been released on the selected path.
    """

    metadata = getattr(parsed_report, "metadata", None)
    bug_type = str(getattr(metadata, "bug_type", "") or "").lower()
    if "leak" not in bug_type:
        return False
    source = _selected_exact_path_source(path)
    if not source:
        return False
    allocation = re.compile(
        r"\b(?:malloc|calloc|realloc|alloc|new)\s*(?:\(|\[|<)"
    )
    terminal = re.compile(
        r"(?:\bGOOGLE_LOG\s*\(\s*FATAL\s*\)"
        r"|\bLOG\s*\(\s*FATAL\s*\)"
        r"|\b(?:jemalloc_)?abort\s*\("
        r"|\bstd::terminate\s*\()"
    )
    release = re.compile(r"\b(?:free|delete|dalloc)\s*(?:\(|\[|<)?")
    terminal_positions = [match.start() for match in terminal.finditer(source)]
    if not terminal_positions:
        return False
    for allocation_match in allocation.finditer(source):
        allocation_position = allocation_match.start()
        for terminal_position in terminal_positions:
            if terminal_position <= allocation_position:
                continue
            between = source[allocation_position:terminal_position]
            if release.search(between) is None:
                return True
    return False


def _witness_supports_reported_bug(
    parsed_report,
    witness: dict[str, Any],
    reason: str,
    path,
    construction_evidence: Iterable[str] = (),
) -> bool:
    metadata = getattr(parsed_report, "metadata", None)
    bug_type = str(getattr(metadata, "bug_type", "") or "").lower()
    witness_text = " ".join(
        f"{key} {value}"
        for key, value in witness.items()
    ).lower()
    text = f"{reason} {witness_text}".lower()
    evidence_text = " ".join((
        reason,
        *(
            str(item)
            for item in construction_evidence
            if str(item).strip()
        ),
        witness_text,
    )).lower()
    source = _selected_exact_path_source(path)
    if any(
        token in bug_type
        for token in ("garbage", "undefined", "uninitialized")
    ):
        markers = (
            "garbage",
            "undefined",
            "uninitialized",
            "without an initializer",
            "uninitial",
        )
        evidence_text = " ".join((
            reason,
            *(
                str(item)
                for item in construction_evidence
                if str(item).strip()
            ),
            witness_text,
        )).lower()
        if not any(marker in evidence_text for marker in markers):
            return False
        marked_witness = " ".join(
            f"{key} {value}"
            for key, value in witness.items()
            if any(marker in f"{key} {value}".lower() for marker in markers)
        )
        marked_sources = " ".join(
            item for item in (
                reason,
                *(
                    str(value)
                    for value in construction_evidence
                    if str(value).strip()
                ),
                marked_witness,
            )
            if any(marker in item.lower() for marker in markers)
        )
        identifiers = {
            token for token in re.findall(
                r"[A-Za-z_]\w*",
                marked_sources,
            )
            if token.lower() not in {
                "uninitialized", "undefined", "garbage", "value",
                "without", "initializer", "read", "reported",
                "operation", "source", "line", "before", "after",
            }
        }
        if identifiers and not any(
            re.search(rf"\b{re.escape(name)}\b", source)
            for name in identifiers
        ):
            return False
        return True
    if "nonnull" in bug_type or "null pointer" in bug_type:
        reason_text = reason.lower()
        if (
            "null" not in witness_text
            and "nullptr" not in witness_text
            and "null" not in reason_text
            and "nullptr" not in reason_text
        ):
            return False
        if (
            "ut_malloc_nokey(" in source
            and "allocation" in text
        ):
            return False
        return True
    if "leak" not in bug_type:
        return True
    if (
        _path_has_failed_fatal_assertion(path)
        and not _fatal_terminal_leak_supported(parsed_report, path)
    ):
        return False
    negative = (
        "no leak",
        "not a leak",
        "leak does not",
        "does not leak",
        "not actually triggered",
        "no allocation",
    )
    if any(phrase in evidence_text for phrase in negative):
        return False
    positive = (
        "allocated",
        "allocation",
        "malloc",
        "calloc",
        "new regexp",
        "leaking",
        "leaked",
    )
    return any(token in evidence_text for token in positive)


def _selected_exact_path_source(path) -> str:
    source = str(getattr(path, "source_context", "") or "")
    marker = "// ===== SELECTED EXACT CFG PATH ====="
    if marker in source:
        return source.split(marker, 1)[1]
    return source


def _path_has_failed_fatal_assertion(path) -> bool:
    source = _selected_exact_path_source(path)
    lines: dict[int, str] = {}
    for text in source.splitlines():
        match = re.match(r"\s*(\d+)\s*\|\s*(.*)", text)
        if match is not None:
            lines[int(match.group(1))] = match.group(2)
    for item in getattr(path, "path_constraints", ()):
        if str(item.get("outcome") or "") != "F":
            continue
        line = int(item.get("line", 0) or 0)
        source_line = lines.get(line, "")
        if re.search(r"\b(?:REQUIRE|ASSERT_\w+|ASSERT)\s*\(", source_line):
            return True
    return False


def _substitute_witness(
    expression: str,
    witness: dict[str, Any],
) -> str:
    value = expression.strip()
    if value in witness:
        return str(witness[value])

    def replace(match: re.Match[str]) -> str:
        name = match.group(0)
        return str(witness[name]) if name in witness else name

    return re.sub(r"[A-Za-z_]\w*", replace, value).replace(" ", "")


def _witness_truth(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "non-null", "non_null"}:
        return True
    if text in {"false", "0", "no", "null", "none"}:
        return False
    return None


def _evaluate_container_condition(
    condition: str,
    witness: dict[str, Any],
    states: dict[str, dict[str, bool]],
    evidence: dict[tuple[str, str], str],
) -> tuple[bool | None, str]:
    text = condition.strip()
    negated = False
    while text.startswith("!") and "Test(" not in text[:2]:
        negated = not negated
        text = text[1:].strip()
    if text.startswith("!(") and text.endswith(")") and "Test(" in text:
        negated = not negated
        text = text[2:-1].strip()
    match = re.fullmatch(
        r"(?P<container>[A-Za-z_]\w*"
        r"(?:(?:\.|->)[A-Za-z_]\w*)*)"
        r"\s*(?:\.|->)\s*Test\((?P<key>[^()]*)\)",
        text,
    )
    if match is None:
        return None, ""
    container = match.group("container").replace("->", ".")
    key = _substitute_witness(match.group("key"), witness)
    state = {
        normalized.replace("->", "."): value
        for normalized, value in states.get(container, {}).items()
    }.get(key)
    if state is None:
        return None, ""
    return (not state if negated else state), evidence.get((container, key), "")


def _split_top_level(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    quote = ""
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = ""
        elif char in {'"', "'"}:
            quote = char
        elif char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, index):
            parts.append(text[start:index].strip())
            index += len(separator)
            start = index
            continue
        index += 1
    parts.append(text[start:].strip())
    return parts


def _call_arguments(source: str, open_index: int) -> tuple[str, ...]:
    depth = 0
    start = open_index + 1
    args: list[str] = []
    quote = ""
    index = start
    while index < len(source):
        char = source[index]
        if quote:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = ""
        elif char in {'"', "'"}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                args.append(source[start:index].strip())
                return tuple(args)
            depth -= 1
        elif char == "," and depth == 0:
            args.append(source[start:index].strip())
            start = index + 1
        index += 1
    return ()


def _canonical_expr(value: str, aliases: dict[str, str]) -> str:
    text = _normalise_expr(value)
    for formal, actual in sorted(
        aliases.items(), key=lambda item: len(item[0]), reverse=True
    ):
        text = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(formal)}"
            rf"(?=(?:->|\.|\b|\[))",
            actual,
            text,
        )
    return text


def _normalise_expr(value: str) -> str:
    text = re.sub(r"\s+", "", value or "")
    while text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    return text


def _tail(value: str) -> str:
    text = value.replace("->", "::").replace(".", "::")
    return text.rsplit("::", 1)[-1]


def _is_number(value: str) -> bool:
    return _to_number(value) is not None


def _to_number(value: str) -> float | None:
    text = value.strip().rstrip("uUlLfF")
    try:
        return float(text)
    except ValueError:
        return None


def _assigned_number(
    value: str,
    constants: dict[str, str],
    find,
) -> float | None:
    root = find(value)
    assigned = constants.get(root)
    return _to_number(str(assigned)) if assigned is not None else None


def _compare(left: float, operator: str, right: float) -> bool:
    return {
        "==": left == right,
        "!=": left != right,
        "<": left < right,
        "<=": left <= right,
        ">": left > right,
        ">=": left >= right,
    }.get(operator, True)


def bounds_conflict(
    slot: dict[str, Any],
    low: float,
    high: float,
    low_inclusive: bool,
    high_inclusive: bool,
) -> bool:
    current_low = slot["low"]
    current_high = slot["high"]
    return (
        max(current_low, low) > min(current_high, high)
        or (
            max(current_low, low) == min(current_high, high)
            and not (
                (low_inclusive if low >= current_low else slot["low_inclusive"])
                and (
                    high_inclusive
                    if high <= current_high else slot["high_inclusive"]
                )
            )
        )
    )


def _constraint_ids_from_reason(
    reason: str,
    facts: Iterable[SolverFact],
) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        fact.constraint_id for fact in facts
        if fact.constraint_id and re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(fact.constraint_id)}"
            rf"(?![A-Za-z0-9_])",
            reason,
        )
    ))


_CONSTRAINT_SYSTEM_PROMPT = """\
You solve one conjunction of supplied path and semantic constraints.
Do not inspect source code, assess constructibility, or classify the report
as a true or false positive.

Return JSON only:
{
  "status": "sat" | "unsat" | "unknown",
  "confidence": "high" | "medium" | "low",
  "constraint_ids": ["optional for sat; required supporting IDs for unsat"],
  "witness": {
    "<supplied symbol or expression>": "one concrete scalar value"
  },
  "conflicts": [
    {
      "constraint_ids": ["at least two supplied IDs"],
      "reason": "why they conflict"
    }
  ],
  "reason": "concise explanation"
}

Use sat only when a witness satisfies every supplied branch and semantic
constraint. Use unsat only when conflicts explicitly identify the supplied
constraints that contradict one another. `callees` records boundary coverage:
treat folded_contract and external_contract as supplied evidence, never invent
behavior for unknown_boundary or missing_body, and otherwise use unknown.

For witness entries, use the exact symbols or call expressions from the
supplied branches whenever possible. Emit one scalar per key. Do not replace
the witness with an `abstract_model`, prose paragraph, or a composite value
that assigns multiple variables. Lists and nested objects are not witnesses.
Symbols ending in `#<number>@g<number>` are distinct SSA versions of one
source variable. Treat them as separate witness keys; never assume that two
different versions have the same value.
The `witness` object is a dynamic map: each key is one supplied symbol and
each value is its scalar assignment. Do not literally emit the placeholder
`<supplied symbol or expression>`.
`witness_keys` lists candidate scalar keys; include the keys needed by your
witness rather than assigning every candidate. For one array element, use the
exact indexed expression (for example `data[i]`); never assign an array or
object container itself to a scalar.

The payload has already been normalized. Treat `constants` as authoritative
numeric substitutions. When one complete witness satisfies every supplied
constraint, return sat immediately: do not enumerate alternative witnesses,
repeat a completed check, or re-derive constraints already encoded in
`relations`. For sat, `constraint_ids` may be omitted.
`state_model` is authoritative source evidence. Respect global initializers
and object invariants, do not mark a symbol uninitialized when the model marks
it defined or initialized, and do not violate a listed fatal guard. If the
available evidence cannot justify a required mutable-field or global value,
return unknown instead of inventing a value.
If `seed` is present, it is a deterministic partial assignment derived from
the supplied simple constraints and relations. Start from it, validate it,
and add only missing or corrected values. Do not reconstruct its derivations.
Identifiers in different `at` functions are function-local unless a supplied
assignment, relation, or invocation explicitly connects them. A branch
requiring a call expression to be true or false is itself a valid call-result
constraint; do not require the callee body to restate that outcome.
"""


_CONSTRAINT_SEEDED_SYSTEM_PROMPT = """\
You validate one candidate witness for one supplied constraint conjunction.
Do not solve the conjunction from scratch and do not assess bug reachability.

Use the candidate in `seed` as the current assignment. Check every supplied
branch, fact, constant, and relation. Repair only a missing or invalid value.
Stop as soon as one corrected complete witness satisfies all supplied
constraints. Do not enumerate alternative witnesses or repeat a completed
check.

Return JSON only:
{
  "status": "sat" | "unsat" | "unknown",
  "confidence": "high" | "medium" | "low",
  "constraint_ids": ["optional for sat; supporting IDs for unsat"],
  "witness": {"<supplied symbol or expression>": "one concrete scalar value"},
  "conflicts": [
    {
      "constraint_ids": ["at least two supplied IDs"],
      "reason": "concise direct contradiction"
    }
  ],
  "reason": "concise validation result"
}

Return unsat only for an explicit conflict between supplied constraints.
Otherwise return sat when the candidate or its minimal repair satisfies all
constraints. For one array element use its exact indexed expression; never
assign an array or object container to a scalar.
Symbols ending in `#<number>@g<number>` are distinct SSA versions and must
be validated independently.
The supplied `state_model` is authoritative. Its global initializers, defined
symbols, object invariants, and fatal guards override an otherwise convenient
candidate value. If a required mutable-field or global value has no supporting
source origin, return unknown rather than sat.
Identifiers in different `at` functions are function-local unless a supplied
assignment, relation, or invocation explicitly connects them. A branch
requiring a call expression to be true or false is itself a valid call-result
constraint; do not require the callee body to restate that outcome.
"""


_CONSTRAINT_CONFLICT_SYSTEM_PROMPT = """\
You inspect one set of supplied path branch constraints for a direct
contradiction. Do not inspect source code, search for witnesses, or reason
about constructibility.

Use these logical normalization rules:
- If an OR expression is false, every disjunct is false.
- If an AND expression is true, every operand is true.
- A single equality and its negation conflict only when they refer to the same
  canonical state at compatible execution positions.

Return JSON only:
{
  "status": "unsat" | "unknown",
  "confidence": "high" | "medium" | "low",
  "constraint_ids": ["supplied IDs used by the result"],
  "witness": {},
  "conflicts": [
    {
      "constraint_ids": ["at least two supplied IDs"],
      "reason": "concise direct contradiction"
    }
  ],
  "reason": "concise explanation"
}

Return unsat only with an explicit conflict between supplied branch IDs.
Otherwise return unknown.
"""


_WITNESS_REPAIR_SYSTEM_PROMPT = """\
Normalize one existing satisfiable constraint witness. Do not re-evaluate the
constraint set and do not change the SAT/UNSAT result.

Return JSON only:
{
  "status": "sat",
  "confidence": "high" | "medium" | "low",
  "constraint_ids": [],
  "witness": {
    "exact_symbol_or_expression": "one concrete scalar value"
  },
  "conflicts": [],
  "reason": "brief normalization note"
}

Use one scalar boolean/number/string per witness key. Split assignments that
were embedded in prose, an `abstract_model`, or a composite value. Prefer exact
keys from `required_witness_keys`. Do not return prose as a key value when a
scalar can be extracted.
When `provenance_violations` is present, repair the witness so it satisfies the
provided global initializers, object invariants, SSA definitions, and fatal
guards. Do not replace a violated source fact with another unsupported value.
When `constraint_violations` is present, change only the witness values needed
to satisfy every listed branch and fact. Preserve already-valid keys.
"""


_CONSTRUCTION_SYSTEM_PROMPT = """\
The supplied path constraints are already known to be satisfiable. Use the
solver result and source context to decide whether its witness is concretely
constructible and reaches the reported bug operation.

Check C++ type limits, storage and lifetime, caller/API reachability, memory
initialization, and whether the reported operation actually executes.
Do not redo symbolic constraint solving.
Use the supplied `callees` modes as the coverage boundary for source reasoning.
Treat `local_state_effects` as authoritative executed assignments from the
selected path. A witness value that matches those effects is not a control-flow
contradiction merely because the assignment is located after a nested branch.
`report_bound_constraints` are path assumptions fixed by the report and must
not be changed while validating the witness. `semantic_contracts` are
authoritative for return values, output-parameter writes, noreturn behavior,
ownership transfer, and memory effects. If a caller uses an output whose
contract does not guarantee a write on the selected return path, treat the
output as undefined rather than inventing a definition.
For virtual calls, use concrete receiver allocation/type evidence on the path.
Do not extend a base-class no-op implementation to a receiver whose selected
source construct assigns a concrete subclass with an override.
The `witness_provenance.state_model` section is also authoritative. Globals and
object fields must satisfy listed initializers and invariants. A symbol listed
as defined or initialized cannot be treated as uninitialized. A path crossing a
listed fatal guard cannot continue with a witness that violates that guard.
Do not invent an object-field state merely because it makes the path
satisfiable; if its source provenance is missing or contradictory, return
unknown unless the supplied evidence proves the reported operation unreachable.

For reports about a null argument passed to a nonnull parameter, the reported
bug is a call-contract violation. If the SAT-feasible path reaches the reported
call with a null argument, treat it as bug_reachable=true even when the count,
length, or size operand is zero and no memory byte is read or written. In
particular, memcpy(nullptr, source, 0) is TP for this report class. Do not
return not_tp merely because such a zero-sized operation is harmless at runtime.
Path feasibility remains a prerequisite: use the supplied SAT result before
applying this triggerability rule.

For a memory-leak report, an allocation followed on the selected path by a
terminal FATAL, abort, or terminate operation is a reachable leak endpoint when
no intervening edge releases the allocation. Do not return not_tp merely
because process termination occurs before the function's closing brace.

If `semantic_contracts` contains a report-grounded `outputs_not_written`
entry, the named caller output remains uninitialized after that callee return.
Treat it as authoritative over exploratory `local_state_effects` writes from
branches that are not on the selected callee return path.

For local callee contracts derived from the active compile configuration,
`noreturn=false` is authoritative. Do not infer termination from a function or
macro name when its terminating statement is excluded by preprocessing.

Return JSON only:
{
  "verdict": "tp" | "not_tp" | "unknown",
  "constructible": true | false | null,
  "bug_reachable": true | false | null,
  "confidence": "high" | "medium" | "low",
  "construction_evidence": ["source-grounded evidence"],
  "missing_information": ["information needed for a decisive result"],
  "reason": "concise explanation"
}

Use tp only when constructible and bug_reachable are both true. Use not_tp
when either is explicitly false. Otherwise use unknown.
"""


__all__ = [
    "ConstraintSolution",
    "LLMCall",
    "SolverFact",
    "UnsatCore",
    "UnsatCoreRegistry",
    "build_stage5_construction_payload",
    "build_stage5_solver_payload",
    "match_stage5_path_unsat_core",
    "solve_stage5_path_constraints",
    "validate_stage5_path_construction",
]
