"""One-shot deterministic/LLM solver for one selected execution path."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from common.llm_response import parse_json_response_tolerant
from pipeline.boolean_formula import parse_condition_formula
from pipeline.semantic_constraint_index import SemanticConstraintIndex

LLMCall = Callable[[str, str, int], str]

_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*"
)
_SIMPLE_REL_RE = re.compile(
    r"^\s*(?P<left>.+?)\s*"
    r"(?P<op>==|!=|<=|>=|<|>)\s*"
    r"(?P<right>.+?)\s*$"
)
_CALL_ASSIGN_RE = re.compile(
    r"(?P<target>[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*)"
    r"\s*=\s*(?P<callee>[A-Za-z_]\w*(?:::\w+)*)\s*\("
)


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

    def match(self, facts: Iterable[SolverFact]) -> UnsatCore | None:
        signatures = {_fact_signature(fact) for fact in facts}
        for core in self._cores:
            if core.signatures and core.signatures <= signatures:
                return core
        return None

    def record(
        self,
        facts: Iterable[SolverFact],
        solution: ConstraintSolution,
    ) -> None:
        if solution.method != "deterministic" or solution.status != "unsat":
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
        if any(core.signatures == signatures for core in self._cores):
            return
        self._cores.append(UnsatCore(
            core_id=f"UC{len(self._cores) + 1}",
            signatures=signatures,
            constraint_ids=tuple(solution.constraint_ids),
            reason=solution.reason,
        ))

    def record_hit(self, path_id: str, core: UnsatCore) -> None:
        self._hits.append({"path_id": path_id, "core_id": core.core_id})

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_count": len(self._cores),
            "reuse_count": len(self._hits),
            "cores": [core.to_dict() for core in self._cores],
            "reuse_hits": list(self._hits),
        }


def solve_stage7_path_constraints(
    path,
    semantic_index: SemanticConstraintIndex | None,
    parsed_report,
    llm_call: LLMCall | None,
    unsat_registry: UnsatCoreRegistry | None = None,
) -> ConstraintSolution:
    """Run deterministic checks, then one dedicated LLM solve if needed."""
    facts = _build_facts(path, semantic_index)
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
    deterministic = _deterministic_solve(path, facts, semantic_index)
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
    return _llm_solve(parsed_report, path, facts, llm_call)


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
        str(fact.metadata.get("invocation_id") or ""),
    ))


def _build_facts(
    path,
    semantic_index: SemanticConstraintIndex | None,
) -> tuple[SolverFact, ...]:
    facts: dict[str, SolverFact] = {}
    reported_directions = _reported_directions_by_location(path)
    for item in path.path_constraints:
        outcome = str(item.get("outcome") or "")
        if outcome not in {"T", "F"}:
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
            },
        )
    for item in path.reported_path_constraints:
        value = str(item.get("value") or "").lower()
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
                "condition": str(item.get("condition") or ""),
                "truth": value == "true",
                "enforceable": bool(item.get("enforceable")),
                "status": str(item.get("status") or ""),
                "formula": item.get("formula"),
                "invocation_id": str(
                    item.get("invocation_id") or ""
                ),
            },
        )
    for transition in path.reported_state_transitions:
        transition_id = str(transition.get("transition_id") or "")
        subject = str(transition.get("subject") or "").strip()
        value = str(transition.get("value") or "").strip()
        if not transition_id or not subject or not value:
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
    if semantic_index is not None:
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
    return "", ()


def _stable_predicate_conflicts(
    path,
    facts: Iterable[SolverFact],
) -> tuple[str, tuple[str, ...]]:
    branches: dict[tuple[str, str], list[SolverFact]] = {}
    for fact in facts:
        if fact.kind not in {"path", "reported_path"}:
            continue
        condition = _normalise_expr(
            str(fact.metadata.get("condition") or "")
        )
        truth = fact.metadata.get("truth")
        if not condition or not isinstance(truth, bool):
            continue
        key = (_tail(fact.function_name), condition)
        branches.setdefault(key, []).append(fact)
    for (function, condition), group in branches.items():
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
        if _state_written_between(path, function, low, high, identifiers):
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
) -> bool:
    for transition in getattr(path, "reported_state_transitions", ()):
        if transition.get("kind") not in {
            "write", "decl", "assignment",
        }:
            continue
        if _tail(str(transition.get("function_name") or "")) != function:
            continue
        line = int(transition.get("line", 0) or 0)
        if line <= low or line > high:
            continue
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
    return_conflict, return_conflict_ids = _return_contract_conflicts(facts)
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
    assignments, assignment_ids = _constant_assignments(path)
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


def _finite_domain_conflicts(
    facts: Iterable[SolverFact],
) -> tuple[str, tuple[str, ...]]:
    allowed: dict[str, set[str]] = {}
    excluded: dict[str, set[str]] = {}
    equal: dict[str, set[str]] = {}
    evidence: dict[str, list[str]] = {}
    for fact in facts:
        condition = str(fact.metadata.get("condition") or "").strip()
        formula = fact.metadata.get("formula")
        if not condition and not formula:
            continue
        truth = bool(fact.metadata.get("truth"))
        parsed = (
            _finite_formula_constraint(formula, truth)
            if isinstance(formula, dict)
            else None
        )
        if parsed is None:
            equality = _equality_set(condition)
            parsed = (
                ("allowed", *equality)
                if equality is not None and truth
                else ("excluded", *equality)
                if equality is not None
                else None
            )
        if parsed is None:
            continue
        mode, subject, values = parsed
        normalized = set(values)
        evidence.setdefault(subject, []).append(fact.constraint_id)
        if mode == "allowed":
            if subject in allowed:
                allowed[subject] &= normalized
            else:
                allowed[subject] = set(normalized)
            if len(values) == 1:
                equal.setdefault(subject, set()).update(normalized)
        else:
            excluded.setdefault(subject, set()).update(normalized)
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
        atom = _formula_atom(formula)
        if atom is not None:
            name, atom_truth = atom
            return (
                _canonical_expr(name, aliases) == subject
                and atom_truth == truth
            )
    condition = _normalise_expr(
        str(fact.metadata.get("condition") or "")
    )
    if condition in {subject, f"!{subject}", f"!({subject})"}:
        value = bool(fact.metadata.get("truth"))
        if condition.startswith("!"):
            value = not value
        return value == truth
    return False


def _formula_atom(formula: dict[str, Any]) -> tuple[str, bool] | None:
    if formula.get("op") == "symbol":
        return str(formula.get("name") or ""), True
    if formula.get("op") == "not":
        args = formula.get("args") or ()
        if len(args) == 1 and isinstance(args[0], dict):
            inner = _formula_atom(args[0])
            return (inner[0], not inner[1]) if inner else None
    return None


def _finite_formula_constraint(
    formula: dict[str, Any],
    truth: bool,
) -> tuple[str, str, tuple[str, ...]] | None:
    op = formula.get("op")
    if op == "not":
        args = formula.get("args") or ()
        return (
            _finite_formula_constraint(args[0], not truth)
            if len(args) == 1 and isinstance(args[0], dict)
            else None
        )
    if op in {"eq", "ne"}:
        args = formula.get("args") or ()
        if len(args) != 2:
            return None
        subject = _formula_operand_key(args[0])
        value = _formula_operand_key(args[1])
        if not subject or not value:
            return None
        equality = (op == "eq") == truth
        return ("allowed" if equality else "excluded", subject, (value,))
    if op in {"or", "and"}:
        terms = [
            _finite_formula_constraint(term, truth)
            for term in formula.get("args") or ()
            if isinstance(term, dict)
        ]
        if not terms or any(term is None for term in terms):
            return None
        subjects = {term[1] for term in terms if term is not None}
        modes = {term[0] for term in terms if term is not None}
        if len(subjects) != 1 or len(modes) != 1:
            return None
        values = tuple(
            value
            for term in terms if term is not None
            for value in term[2]
        )
        return (next(iter(modes)), next(iter(subjects)), values)
    return None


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
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    result: dict[str, str] = {}
    evidence: dict[str, list[str]] = {}
    simple = re.compile(
        r"^(?:-?\d+(?:\.\d+)?(?:[uUlLfF]+)?|true|false|nullptr|NULL|null)$",
        re.IGNORECASE,
    )
    for transition in path.reported_state_transitions:
        if transition.get("kind") not in {"write", "decl", "assignment"}:
            continue
        value = str(transition.get("value") or "").strip()
        subject = str(transition.get("subject") or "").strip()
        if subject and simple.match(value):
            normalized = _normalise_expr(subject)
            result[normalized] = re.sub(
                r"[uUlLfF]+$",
                "",
                value,
            )
            transition_id = str(transition.get("transition_id") or "")
            if transition_id:
                evidence.setdefault(normalized, []).append(transition_id)
    return result, {
        subject: tuple(ids) for subject, ids in evidence.items()
    }


def _llm_solve(
    parsed_report,
    path,
    facts: tuple[SolverFact, ...],
    llm_call: LLMCall,
) -> ConstraintSolution:
    metadata = getattr(parsed_report, "metadata", None)
    payload = {
        "report": {
            "bug_type": str(getattr(metadata, "bug_type", "") or ""),
            "file": str(getattr(metadata, "bug_file", "") or ""),
            "line": int(getattr(metadata, "bug_line", 0) or 0),
            "function": str(getattr(metadata, "function_name", "") or ""),
            "description": str(
                getattr(metadata, "bug_description", "") or ""
            ),
        },
        "path_id": path.selection_id,
        "branch_outcomes": path.witness_outcomes,
        "constraints": [fact.to_dict() for fact in facts],
        "reported_constraint_context": path.reported_constraint_context,
        "source": path.source_context,
    }
    prompt = (
        "Solve the following execution path as one constraint problem. "
        "Return JSON only.\n\n"
        + json.dumps(payload, indent=2, sort_keys=True)
    )
    try:
        raw = llm_call(_SYSTEM_PROMPT, prompt, 4096)
        result = parse_json_response_tolerant(raw, "llm_constraint_solver")
    except Exception as exc:  # noqa: BLE001 - solver failure is inconclusive
        return ConstraintSolution(
            status="unknown",
            bug_reachable=None,
            confidence="low",
            reason="dedicated LLM constraint solver failed",
            constraint_ids=(),
            method="llm",
            error=f"{type(exc).__name__}: {exc}",
        )
    known_ids = {fact.constraint_id for fact in facts}
    status = str(result.get("status") or "unknown").lower()
    if status not in {"sat", "unsat", "unknown"}:
        status = "unknown"
    cited = tuple(dict.fromkeys(
        str(item)
        for item in result.get("constraint_ids", ())
        if str(item) in known_ids
    ))
    if status == "unsat" and not cited:
        status = "unknown"
    bug_reachable = result.get("bug_reachable")
    if not isinstance(bug_reachable, bool):
        bug_reachable = None
    if status == "sat" and bug_reachable is not True:
        status = "unknown"
    confidence = str(result.get("confidence") or "low").lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"
    witness = result.get("witness") if isinstance(
        result.get("witness"), dict
    ) else {}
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
    bug_supported = _witness_supports_reported_bug(
        parsed_report,
        witness,
        str(result.get("reason") or ""),
        path,
    )
    if status == "sat" and (
        witness_conflict
        or formula_conflict
        or assignment_conflict
        or invariant_conflict
        or not bug_supported
    ):
        status = "unknown"
        bug_reachable = None
        confidence = "low"
        reason = (
            witness_conflict
            or formula_conflict
            or assignment_conflict
            or invariant_conflict
            or (
                "LLM reported SAT but the witness does not establish the "
                "reported bug type"
            )
        )
        cited = tuple(dict.fromkeys((
            *cited,
            *witness_ids,
            *formula_ids,
            *assignment_ids,
            *invariant_ids,
        )))
    else:
        reason = str(result.get("reason") or "")
    return ConstraintSolution(
        status=status,
        bug_reachable=bug_reachable,
        confidence=confidence,
        reason=reason,
        constraint_ids=cited,
        witness=witness,
        method="llm",
        missing_information=tuple(
            str(item) for item in result.get("missing_information", ())
        ),
        raw_response=raw,
    )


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


def _witness_formula_conflict(
    path,
    witness: dict[str, Any],
) -> tuple[str, tuple[str, ...]]:
    for item in getattr(path, "path_constraints", ()):
        outcome = str(item.get("outcome") or "")
        if outcome not in {"T", "F"}:
            continue
        formula = item.get("formula")
        if not isinstance(formula, dict):
            formula = parse_condition_formula(
                str(item.get("condition") or "")
            )
        actual = _evaluate_formula(formula, witness)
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
    return "", ()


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
        return _value_truth(values.get(name))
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
            return left == right
        if op == "ne":
            return left != right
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
        return values.get(name, _UNKNOWN)
    return _UNKNOWN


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
    number = _numeric_value(text)
    return None if number is None else bool(number)


def _witness_supports_reported_bug(
    parsed_report,
    witness: dict[str, Any],
    reason: str,
    path,
) -> bool:
    metadata = getattr(parsed_report, "metadata", None)
    bug_type = str(getattr(metadata, "bug_type", "") or "").lower()
    witness_text = " ".join(
        f"{key} {value}"
        for key, value in witness.items()
    ).lower()
    text = f"{reason} {witness_text}".lower()
    source = _selected_exact_path_source(path)
    if any(
        token in bug_type
        for token in ("garbage", "undefined", "uninitialized")
    ):
        markers = ("garbage", "undefined", "uninitialized")
        if not any(marker in witness_text for marker in markers):
            return False
        evidence = " ".join(
            f"{key} {value}"
            for key, value in witness.items()
            if any(marker in f"{key} {value}".lower() for marker in markers)
        )
        identifiers = {
            token for token in re.findall(r"[A-Za-z_]\w*", evidence)
            if token.lower() not in {
                "uninitialized", "undefined", "garbage", "value",
            }
        }
        if identifiers and not any(
            re.search(rf"\b{re.escape(name)}\b", source)
            for name in identifiers
        ):
            return False
        return True
    if "nonnull" in bug_type or "null pointer" in bug_type:
        if "null" not in witness_text and "nullptr" not in witness_text:
            return False
        if (
            "ut_malloc_nokey(" in source
            and "allocation" in text
        ):
            return False
        return True
    if "leak" not in bug_type:
        return True
    if _path_has_failed_fatal_assertion(path):
        return False
    negative = (
        "no leak",
        "not a leak",
        "leak does not",
        "does not leak",
        "not actually triggered",
        "no allocation",
    )
    if any(phrase in text for phrase in negative):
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
    return any(token in witness_text for token in positive)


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


_SYSTEM_PROMPT = """\
You are the dedicated constraint solver for one concrete execution path.
Treat all supplied branch outcomes and state facts as one conjunction.
Determine whether there exists at least one program state satisfying all
enforced constraints. External behavior may be used only when supplied as a
contract or invariant.

Return JSON only:
{
  "status": "sat" | "unsat" | "unknown",
  "bug_reachable": true | false | null,
  "confidence": "high" | "medium" | "low",
  "constraint_ids": ["constraint IDs proving the result"],
  "witness": {"variable": "value"},
  "reason": "concise explanation",
  "missing_information": []
}

An unsat result must cite at least one supplied constraint. A sat result must
provide a concrete witness and may set bug_reachable=true only when the witness
also reaches the reported bug state. Do not infer unsupported object invariants.
"""


__all__ = [
    "ConstraintSolution",
    "LLMCall",
    "SolverFact",
    "UnsatCore",
    "UnsatCoreRegistry",
    "solve_stage7_path_constraints",
]
