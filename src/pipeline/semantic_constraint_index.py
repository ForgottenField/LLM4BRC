"""Classified index for path and global semantic constraints."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from pipeline.semantic_dependencies import BugRelevantSemanticDependencySet
from pipeline.semantic_facts import SemanticConstraint, SemanticFact
from pipeline.trace_path import TraceExecution

_IDENT_RE = re.compile(r"\b[A-Za-z_]\w*\b")
_KEYWORDS = frozenset({
    "if", "else", "for", "while", "switch", "return", "true", "false",
    "null", "nullptr", "NULL", "and", "or", "not",
})

SCOPE_REPORT_PATH = "report_path"
SCOPE_PATH_DEPENDENCY = "path_dependency"
SCOPE_INTERPROCEDURAL = "interprocedural_context"
SCOPE_GLOBAL = "global"
SCOPE_CANDIDATE = "candidate"


@dataclass(frozen=True)
class ClassifiedSemanticConstraint:
    """Scope metadata attached to one semantic constraint."""

    constraint_id: str
    primary_scope: str
    scopes: tuple[str, ...]
    applicability: str
    function_name: str
    line: int
    variables: tuple[str, ...]
    fact_ids: tuple[str, ...]
    priority: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "primary_scope": self.primary_scope,
            "scopes": list(self.scopes),
            "applicability": self.applicability,
            "function_name": self.function_name or None,
            "line": self.line,
            "variables": list(self.variables),
            "fact_ids": list(self.fact_ids),
            "priority": self.priority,
        }


@dataclass(frozen=True)
class SemanticConstraintIndex:
    """Lookup structure consumed by later path enumeration and solving."""

    constraints: tuple[SemanticConstraint, ...]
    classifications: tuple[ClassifiedSemanticConstraint, ...]
    by_scope: dict[str, tuple[str, ...]]
    by_function: dict[str, tuple[str, ...]]
    by_variable: dict[str, tuple[str, ...]]
    by_kind: dict[str, tuple[str, ...]]
    path_lines_by_function: dict[str, tuple[int, ...]]

    def _constraints_by_ids(
        self,
        constraint_ids: Iterable[str],
    ) -> tuple[SemanticConstraint, ...]:
        wanted = set(constraint_ids)
        return tuple(
            constraint for constraint in self.constraints
            if constraint.constraint_id in wanted
        )

    def constraints_by_ids(
        self,
        constraint_ids: Iterable[str],
    ) -> tuple[SemanticConstraint, ...]:
        """Return constraints in index order for the requested IDs."""
        return self._constraints_by_ids(constraint_ids)

    def get_scope(
        self,
        scope: str,
    ) -> tuple[SemanticConstraint, ...]:
        return self._constraints_by_ids(self.by_scope.get(scope, ()))

    def get_function(
        self,
        function_name: str,
    ) -> tuple[SemanticConstraint, ...]:
        return self._constraints_by_ids(
            self.by_function.get(function_name, ())
        )

    def get_variable(
        self,
        variable: str,
    ) -> tuple[SemanticConstraint, ...]:
        return self._constraints_by_ids(
            self.by_variable.get(variable, ())
        )

    def get_kind(
        self,
        kind: str,
    ) -> tuple[SemanticConstraint, ...]:
        return self._constraints_by_ids(self.by_kind.get(kind, ()))

    def global_constraints(self) -> tuple[SemanticConstraint, ...]:
        return self.get_scope(SCOPE_GLOBAL)

    def constraints_for_path(
        self,
        function_lines: Mapping[str, Iterable[int]] | None = None,
        *,
        include_path_dependencies: bool = True,
        include_context: bool = False,
        include_candidates: bool = False,
    ) -> tuple[SemanticConstraint, ...]:
        """Return constraints applicable to one selected path.

        ``function_lines`` can be the selected CFG path expressed as
        ``{function_name: selected_source_lines}``. When it is omitted, all
        recorded report-path constraints and all global constraints are
        returned.
        """
        selected_functions = {
            function: set(lines)
            for function, lines in (function_lines or {}).items()
        }
        ids: list[str] = []
        for classification in self.classifications:
            if classification.primary_scope == SCOPE_CANDIDATE:
                if include_candidates:
                    ids.append(classification.constraint_id)
                continue
            if SCOPE_GLOBAL in classification.scopes:
                ids.append(classification.constraint_id)
            if classification.primary_scope == SCOPE_REPORT_PATH:
                if selected_functions and (
                    classification.function_name not in selected_functions
                    or (
                        selected_functions[
                            classification.function_name
                        ]
                        and classification.line
                        not in selected_functions[
                            classification.function_name
                        ]
                    )
                ):
                    continue
                ids.append(classification.constraint_id)
            elif (
                classification.primary_scope == SCOPE_PATH_DEPENDENCY
                and include_path_dependencies
                and (
                    not selected_functions
                    or classification.function_name in selected_functions
                )
            ):
                ids.append(classification.constraint_id)
            elif (
                classification.primary_scope == SCOPE_INTERPROCEDURAL
                and include_context
            ):
                ids.append(classification.constraint_id)
        return self._constraints_by_ids(dict.fromkeys(ids))

    def to_dict(self) -> dict[str, Any]:
        scope_counts = {
            scope: len(ids) for scope, ids in self.by_scope.items()
        }
        return {
            "constraint_count": len(self.constraints),
            "scope_counts": dict(sorted(scope_counts.items())),
            "kind_counts": {
                kind: len(ids) for kind, ids in sorted(self.by_kind.items())
            },
            "function_count": len(self.by_function),
            "variable_count": len(self.by_variable),
            "by_scope": {
                scope: list(ids)
                for scope, ids in sorted(self.by_scope.items())
            },
            "by_function": {
                function: list(ids)
                for function, ids in sorted(self.by_function.items())
            },
            "by_variable": {
                variable: list(ids)
                for variable, ids in sorted(self.by_variable.items())
            },
            "by_kind": {
                kind: list(ids)
                for kind, ids in sorted(self.by_kind.items())
            },
            "path_lines_by_function": {
                function: list(lines)
                for function, lines in sorted(
                    self.path_lines_by_function.items()
                )
            },
            "classifications": [
                item.to_dict() for item in self.classifications
            ],
        }


def build_semantic_constraint_index(
    constraints: Iterable[SemanticConstraint],
    facts: Iterable[SemanticFact],
    trace: TraceExecution | None,
    dependency_set: BugRelevantSemanticDependencySet,
    *,
    path_lines_by_function: Mapping[str, Iterable[int]] | None = None,
) -> SemanticConstraintIndex:
    """Build the final Stage 5 path/global constraint lookup index."""
    constraints = tuple(constraints)
    facts_by_id = {fact.fact_id: fact for fact in facts}
    path_lines = (
        {
            function: set(lines)
            for function, lines in path_lines_by_function.items()
        }
        if path_lines_by_function is not None
        else _path_lines(trace)
    )
    path_functions = set(path_lines)
    dependency_functions = set(dependency_set.functions)
    classifications: list[ClassifiedSemanticConstraint] = []
    by_scope: dict[str, list[str]] = defaultdict(list)
    by_function: dict[str, list[str]] = defaultdict(list)
    by_variable: dict[str, list[str]] = defaultdict(list)
    by_kind: dict[str, list[str]] = defaultdict(list)

    for constraint in constraints:
        fact = next(
            (
                facts_by_id[fact_id]
                for fact_id in constraint.fact_ids
                if fact_id in facts_by_id
            ),
            None,
        )
        variables = _constraint_variables(constraint, fact)
        scopes = _constraint_scopes(
            constraint,
            path_functions,
            path_lines,
            dependency_functions,
        )
        primary = _primary_scope(scopes)
        applicability = _applicability(fact, constraint)
        priority = _priority(primary, constraint)
        classification = ClassifiedSemanticConstraint(
            constraint_id=constraint.constraint_id,
            primary_scope=primary,
            scopes=scopes,
            applicability=applicability,
            function_name=constraint.function_name,
            line=constraint.line,
            variables=variables,
            fact_ids=constraint.fact_ids,
            priority=priority,
        )
        classifications.append(classification)
        for scope in scopes:
            by_scope[scope].append(constraint.constraint_id)
        if constraint.function_name:
            by_function[constraint.function_name].append(
                constraint.constraint_id
            )
        for variable in variables:
            by_variable[variable].append(constraint.constraint_id)
        by_kind[constraint.kind].append(constraint.constraint_id)

    return SemanticConstraintIndex(
        constraints=constraints,
        classifications=tuple(classifications),
        by_scope={
            scope: tuple(dict.fromkeys(ids))
            for scope, ids in by_scope.items()
        },
        by_function={
            function: tuple(dict.fromkeys(ids))
            for function, ids in by_function.items()
        },
        by_variable={
            variable: tuple(dict.fromkeys(ids))
            for variable, ids in by_variable.items()
        },
        by_kind={
            kind: tuple(dict.fromkeys(ids))
            for kind, ids in by_kind.items()
        },
        path_lines_by_function={
            function: tuple(sorted(lines))
            for function, lines in path_lines.items()
        },
    )


def _path_lines(trace: TraceExecution | None) -> dict[str, set[int]]:
    result: dict[str, set[int]] = defaultdict(set)
    if trace is None:
        return result
    for region in trace.regions:
        result[region.function_name].update(region.reachable_lines)
    return result


def _constraint_scopes(
    constraint: SemanticConstraint,
    path_functions: set[str],
    path_lines: Mapping[str, set[int]],
    dependency_functions: set[str],
) -> tuple[str, ...]:
    scopes: list[str] = []
    if constraint.provenance == "llm_candidate":
        scopes.append(SCOPE_CANDIDATE)
    if constraint.kind in {"finite_domain", "call_contract"}:
        scopes.append(SCOPE_GLOBAL)
    if constraint.path_related or constraint.line in path_lines.get(
        constraint.function_name, set(),
    ):
        scopes.append(SCOPE_REPORT_PATH)
    elif constraint.function_name in path_functions:
        scopes.append(SCOPE_PATH_DEPENDENCY)
    elif (
        constraint.function_name in dependency_functions
        or constraint.function_name
    ):
        scopes.append(SCOPE_INTERPROCEDURAL)
    if constraint.kind == "call_contract" and SCOPE_GLOBAL not in scopes:
        scopes.append(SCOPE_GLOBAL)
    if not scopes:
        scopes.append(SCOPE_GLOBAL)
    return tuple(dict.fromkeys(scopes))


def _primary_scope(scopes: tuple[str, ...]) -> str:
    for scope in (
        SCOPE_CANDIDATE,
        SCOPE_REPORT_PATH,
        SCOPE_PATH_DEPENDENCY,
        SCOPE_INTERPROCEDURAL,
        SCOPE_GLOBAL,
    ):
        if scope in scopes:
            return scope
    return SCOPE_GLOBAL


def _applicability(
    fact: SemanticFact | None,
    constraint: SemanticConstraint,
) -> str:
    if constraint.kind in {
        "nullability", "numeric_bound", "state_implication",
    }:
        return "conditional"
    if fact is not None and fact.condition:
        return "conditional"
    if constraint.kind in {"finite_domain", "call_contract"}:
        return "unconditional"
    if constraint.kind in {
        "alias", "object_lifecycle", "function_side_effect",
        "temporal_order",
    }:
        return "event_specific"
    return "unknown"


def _priority(primary: str, constraint: SemanticConstraint) -> int:
    scope_priority = {
        SCOPE_CANDIDATE: 90,
        SCOPE_REPORT_PATH: 100,
        SCOPE_PATH_DEPENDENCY: 80,
        SCOPE_INTERPROCEDURAL: 50,
        SCOPE_GLOBAL: 70,
    }
    kind_priority = {
        "state_implication": 8,
        "nullability": 7,
        "finite_domain": 6,
        "numeric_bound": 5,
        "object_lifecycle": 4,
        "alias": 3,
        "function_side_effect": 2,
        "call_contract": 1,
        "temporal_order": 1,
    }
    return scope_priority.get(primary, 0) + kind_priority.get(
        constraint.kind, 0
    )


def _constraint_variables(
    constraint: SemanticConstraint,
    fact: SemanticFact | None,
) -> tuple[str, ...]:
    values = [constraint.subject]
    if fact is not None:
        values.extend(_idents(fact.condition))
        values.extend(_idents(fact.expression))
        target = fact.payload.get("target")
        if target:
            values.append(str(target))
        for name in fact.payload.get("inputs", ()):
            values.append(str(name))
        for name in fact.payload.get("outputs", ()):
            values.append(str(name))
    return tuple(dict.fromkeys(
        value
        for value in (_normalise(name) for name in values)
        if value and value not in _KEYWORDS
    ))


def _idents(value: str) -> list[str]:
    return [
        match.group(0)
        for match in _IDENT_RE.finditer(value or "")
        if match.group(0) not in _KEYWORDS
    ]


def _normalise(value: str) -> str:
    return re.sub(r"\s+", "", value or "").strip(";,(){}[]")


__all__ = [
    "ClassifiedSemanticConstraint",
    "SemanticConstraintIndex",
    "build_semantic_constraint_index",
    "SCOPE_CANDIDATE",
    "SCOPE_GLOBAL",
    "SCOPE_INTERPROCEDURAL",
    "SCOPE_PATH_DEPENDENCY",
    "SCOPE_REPORT_PATH",
]
