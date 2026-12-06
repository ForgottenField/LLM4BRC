"""Stage 4 semantic-constraint recovery.

Report-path extraction recovers constraints that are explicit on the reported execution path.
Those constraints do not include every fact a function body establishes. A
dispatch variable may have a finite domain, a guard may establish pointer
nullability, or two branches may imply a field-state relationship.

This module builds function summaries over the fine-grained
``BugRelevantSemanticDependencySet`` selected by the execution trace and
dependency graph, then projects the summaries into typed semantic constraints
for later path selection and simulation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

from graph.pdg.models import SDG
from pipeline.critical_branches import CriticalBranchAnalysis
from pipeline.path_constraint_ir import PathConstraintIRSet
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.object_invariants import OBJECT_INVARIANTS
from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
    build_bug_relevant_semantic_dependency_set,
)
from pipeline.semantic_facts import (
    SemanticConstraint,
    SemanticFact,
    SemanticFactSet,
    facts_from_dependency_set,
    lower_semantic_facts,
)
from pipeline.semantic_fact_normalization import normalize_semantic_facts
from pipeline.field_invariant_recovery import recover_field_implication_facts
from pipeline.semantic_constraint_index import (
    SemanticConstraintIndex,
    build_semantic_constraint_index,
)
from pipeline.trace_path import ExecutedCodeRegion, TraceExecution
from semantic.domain_facts import domain_facts_from_lines

_NULL_VALUES = frozenset({"nullptr", "NULL", "0", "null"})
_NULL_COMPARE_RE = re.compile(
    r"(?P<left>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*(?P<op>==|!=)\s*(?P<right>nullptr|NULL|null)\b"
)
_NULL_COMPARE_REVERSED_RE = re.compile(
    r"\b(?P<right>nullptr|NULL|null)\s*"
    r"(?P<op>==|!=)\s*"
    r"(?P<left>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
)
_NUMERIC_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<var>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*(?P<op><=|>=|<|>)\s*"
    r"(?P<bound>-?(?:0[xX][0-9a-fA-F]+|\d+)(?:[uUlL]+)?)"
)
_SWITCH_RE = re.compile(
    r"\bswitch\s*\(\s*(?P<expr>[^()]+?)\s*\)"
)
_CASE_RE = re.compile(r"\bcase\s+(?P<label>[^:]+)\s*:")
_ASSIGN_RE = re.compile(
    r"(?P<target>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*=\s*(?P<value>[^;]+);"
)
_CONTAINER_STATE_RE = re.compile(
    r"(?P<object>[A-Za-z_]\w*(?:(?:\.|->)[A-Za-z_]\w*)*)"
    r"\s*(?:\.|->)\s*"
    r"(?P<method>Set|Clear|Reset)\s*"
    r"\((?P<arg>[^()]*)\)"
)
_SIMPLE_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<callee>[A-Za-z_]\w*(?:::\w+)*)"
    r"\s*\("
)
_IF_ELSE_RE = re.compile(
    r"\bif\s*\((?P<condition>[^)]*)\)\s*"
    r"\{(?P<then_body>[^{}]*)\}\s*"
    r"else\s*\{(?P<else_body>[^{}]*)\}",
    re.DOTALL,
)
_ALLOC_PREFIXES = ("new ", "new(", "malloc(", "calloc(", "realloc(", "&")


def _normalise_subject(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def _normalise_expression(value: str) -> str:
    return " ".join((value or "").split())


def _variable_matches(left: str, right: str) -> bool:
    a = _normalise_subject(left)
    b = _normalise_subject(right)
    return bool(
        a and b and (
            a == b
            or a.endswith("." + b)
            or a.endswith("->" + b)
            or b.endswith("." + a)
            or b.endswith("->" + a)
        )
    )


def _last_name(value: str) -> str:
    text = re.sub(r"(?:#L\d+|@L?\d+)$", "", (value or "").strip())
    text = text.replace("->", "::").replace(".", "::")
    return text.rsplit("::", 1)[-1].strip()


@dataclass(frozen=True)
class FunctionScopeEntry:
    """One function selected for semantic summarisation."""

    function_name: str
    function_id: str = ""
    file: str = ""
    roles: tuple[str, ...] = ("dependency",)
    call_depth: int = 0
    caller: str = ""
    call_line: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name,
            "function_id": self.function_id or None,
            "file": self.file,
            "roles": list(self.roles),
            "call_depth": self.call_depth,
            "caller": self.caller or None,
            "call_line": self.call_line or None,
        }


@dataclass(frozen=True)
class FunctionSemanticSummary:
    """Bounded semantic summary for one function."""

    function_name: str
    function_id: str
    file: str
    start_line: int
    end_line: int
    roles: tuple[str, ...]
    facts: tuple[SemanticFact, ...] = ()
    constraints: tuple[SemanticConstraint, ...] = ()
    calls: tuple[dict[str, Any], ...] = ()
    dependency_node_ids: tuple[str, ...] = ()
    relevant_variables: tuple[str, ...] = ()
    path_lines: tuple[int, ...] = ()
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for constraint in self.constraints:
            counts[constraint.kind] = counts.get(constraint.kind, 0) + 1
        return {
            "function_name": self.function_name,
            "function_id": self.function_id or None,
            "file": self.file,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "roles": list(self.roles),
            "constraint_counts": dict(sorted(counts.items())),
            "fact_count": len(self.facts),
            "facts": [fact.to_dict() for fact in self.facts],
            "constraints": [
                constraint.to_dict() for constraint in self.constraints
            ],
            "calls": list(self.calls),
            "dependency_node_ids": list(self.dependency_node_ids),
            "relevant_variables": list(self.relevant_variables),
            "path_lines": list(self.path_lines),
            "diagnostics": list(self.diagnostics),
        }

    def render(self) -> str:
        location = f"{self.file}:{self.start_line}-{self.end_line}"
        roles = ", ".join(self.roles)
        lines = [
            f"### {self.function_name} ({roles}; {location})",
        ]
        if not self.constraints:
            lines.append("- no semantic constraints recovered")
        for constraint in self.constraints:
            marker = "path" if constraint.path_related else "dependency"
            lines.append(
                f"- [{constraint.kind}; {marker}; L{constraint.line}] "
                f"{constraint.render()}"
            )
        for call in self.calls[:6]:
            resolved = call.get("callee") or "unknown"
            lines.append(
                f"- call L{call.get('line', 0)}: {resolved}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class SemanticConstraintRecovery:
    """Stage 5 result: function scope, summaries, and typed constraints."""

    scope: tuple[FunctionScopeEntry, ...]
    summaries: tuple[FunctionSemanticSummary, ...]
    fact_set: SemanticFactSet
    constraints: tuple[SemanticConstraint, ...]
    prompt_text: str
    dependency_set: BugRelevantSemanticDependencySet
    diagnostics: tuple[str, ...] = ()
    compact: dict[str, Any] = field(default_factory=dict)
    constraint_index: SemanticConstraintIndex | None = None

    def constraint_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for constraint in self.constraints:
            counts[constraint.kind] = counts.get(constraint.kind, 0) + 1
        return dict(sorted(counts.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_dependency_set": self.dependency_set.to_dict(),
            "semantic_facts": self.fact_set.to_dict(),
            "scope": [item.to_dict() for item in self.scope],
            "summary_count": len(self.summaries),
            "summaries": [item.to_dict() for item in self.summaries],
            "constraint_count": len(self.constraints),
            "constraint_counts": self.constraint_counts(),
            "constraints": [item.to_dict() for item in self.constraints],
            "compact_constraints": dict(self.compact),
            "constraint_index": (
                self.constraint_index.to_dict()
                if self.constraint_index is not None else None
            ),
            "diagnostics": list(self.diagnostics),
        }

    def with_additional_facts(
        self,
        facts: Iterable[SemanticFact],
        *,
        sdg: SDG | None = None,
    ) -> "SemanticConstraintRecovery":
        """Merge candidate facts and lower them without changing the dependency graph."""
        extra_facts = tuple(
            fact for fact in facts
            if fact.provenance == "llm_candidate"
        )
        if not extra_facts:
            return self
        combined_fact_set = normalize_semantic_facts(
            (*self.fact_set.facts, *extra_facts),
            self.dependency_set,
            sdg=sdg,
        )
        facts_by_function: dict[str, list[SemanticFact]] = {}
        global_facts: list[SemanticFact] = []
        for fact in combined_fact_set.facts:
            if fact.function_name:
                facts_by_function.setdefault(
                    fact.function_name, []
                ).append(fact)
            else:
                global_facts.append(fact)
        summaries: list[FunctionSemanticSummary] = []
        constraints: list[SemanticConstraint] = []
        for summary in self.summaries:
            function_facts = tuple(
                facts_by_function.get(summary.function_name, ())
            )
            function_constraints = tuple(lower_semantic_facts(
                function_facts,
                constraint_offset=len(constraints),
                path_lines=set(summary.path_lines),
            ))
            summaries.append(replace(
                summary,
                facts=function_facts,
                constraints=function_constraints,
            ))
            constraints.extend(function_constraints)
        summarized_functions = {
            summary.function_name for summary in summaries
        }
        global_facts.extend(
            fact for fact in combined_fact_set.facts
            if fact.function_name
            and fact.function_name not in summarized_functions
        )
        constraints.extend(lower_semantic_facts(
            global_facts,
            constraint_offset=len(constraints),
        ))
        constraints = _deduplicate_constraints(constraints)
        compact = _compact_constraints(constraints)
        constraint_index = build_semantic_constraint_index(
            constraints,
            combined_fact_set.facts,
            None,
            self.dependency_set,
            path_lines_by_function=(
                self.constraint_index.path_lines_by_function
                if self.constraint_index is not None else None
            ),
        )
        return SemanticConstraintRecovery(
            scope=self.scope,
            summaries=tuple(summaries),
            fact_set=combined_fact_set,
            constraints=tuple(constraints),
            prompt_text=_render_compact_prompt(compact),
            dependency_set=self.dependency_set,
            diagnostics=self.diagnostics,
            compact=compact,
            constraint_index=constraint_index,
        )


def recover_semantic_constraints(
    parsed_report,
    source_root: str | Path,
    *,
    trace_execution: TraceExecution | None,
    critical_analysis: CriticalBranchAnalysis | None,
    path_constraint_ir: PathConstraintIRSet | None,
    function_catalog: FunctionCatalog | None,
    sdg: SDG | None,
    code_model=None,
) -> SemanticConstraintRecovery:
    """Recover function summaries and typed semantic constraints."""
    dependency_set = build_bug_relevant_semantic_dependency_set(
        parsed_report,
        trace_execution,
        critical_analysis,
        path_constraint_ir,
        function_catalog,
        sdg,
    )
    scope = _collect_function_scope(
        parsed_report,
        trace_execution,
        dependency_set,
    )
    scope = _merge_scope_entries(scope, function_catalog, sdg)
    dependency_fact_set = facts_from_dependency_set(dependency_set, sdg)
    dependency_facts_by_function: dict[str, list[SemanticFact]] = {}
    for fact in dependency_fact_set.facts:
        if fact.function_name:
            dependency_facts_by_function.setdefault(
                fact.function_name, []
            ).append(fact)
    diagnostics: list[str] = []
    summaries: list[FunctionSemanticSummary] = []
    all_facts: list[SemanticFact] = list(dependency_fact_set.facts)
    all_facts.extend(recover_field_implication_facts(sdg))
    constraints: list[SemanticConstraint] = []
    for entry in scope:
        summary = _summarize_function(
            entry,
            source_root=source_root,
            trace_execution=trace_execution,
            function_catalog=function_catalog,
            sdg=sdg,
            code_model=code_model,
            constraint_offset=len(constraints),
            dependency_set=dependency_set,
            dependency_facts=dependency_facts_by_function.get(
                entry.function_name, ()
            ),
        )
        summaries.append(summary)
        all_facts.extend(summary.facts)
        constraints.extend(summary.constraints)
        diagnostics.extend(summary.diagnostics)
    fact_set = normalize_semantic_facts(
        all_facts,
        dependency_set,
        sdg=sdg,
    )
    facts_by_function: dict[str, list[SemanticFact]] = {}
    global_facts: list[SemanticFact] = []
    for fact in fact_set.facts:
        if fact.function_name:
            facts_by_function.setdefault(fact.function_name, []).append(fact)
        else:
            global_facts.append(fact)
    constraints: list[SemanticConstraint] = []
    normalized_summaries: list[FunctionSemanticSummary] = []
    for summary in summaries:
        summary_facts = tuple(facts_by_function.get(
            summary.function_name, ()
        ))
        summary_constraints = lower_semantic_facts(
            summary_facts,
            constraint_offset=len(constraints),
            path_lines=set(summary.path_lines),
        )
        normalized_summaries.append(replace(
            summary,
            facts=summary_facts,
            constraints=tuple(summary_constraints),
        ))
        constraints.extend(summary_constraints)
    constraints.extend(lower_semantic_facts(
        global_facts,
        constraint_offset=len(constraints),
    ))
    constraints = _deduplicate_constraints(constraints)
    fact_set = replace(
        fact_set,
        diagnostics=tuple(dict.fromkeys((
            *fact_set.diagnostics,
            *diagnostics,
        ))),
    )
    summaries = normalized_summaries
    compact = _compact_constraints(constraints)
    constraint_index = build_semantic_constraint_index(
        constraints,
        fact_set.facts,
        trace_execution,
        dependency_set,
    )
    prompt_text = _render_compact_prompt(compact)
    return SemanticConstraintRecovery(
        scope=tuple(scope),
        summaries=tuple(summaries),
        fact_set=fact_set,
        constraints=tuple(constraints),
        prompt_text=prompt_text,
        dependency_set=dependency_set,
        diagnostics=fact_set.diagnostics,
        compact=compact,
        constraint_index=constraint_index,
    )


def _collect_function_scope(
    parsed_report,
    trace: TraceExecution | None,
    dependency_set: BugRelevantSemanticDependencySet,
) -> list[FunctionScopeEntry]:
    path_functions = set()
    callsite_metadata: dict[str, tuple[int, str, int]] = {}
    if trace is not None:
        for region in trace.regions:
            path_functions.add(region.function_name)
            callsite_metadata.setdefault(
                region.function_name,
                (region.call_depth, region.caller_function, region.call_line),
            )
        for anchor in trace.anchors:
            if anchor.event_kind in {"control", "report"}:
                path_functions.add(anchor.function_name)

    roles_by_function: dict[str, set[str]] = {}
    for node in dependency_set.nodes:
        function_name = node.function_name
        if not function_name:
            continue
        role = (
            "path"
            if function_name in path_functions
            or node.kind in {
                "anchor", "path_branch", "critical_branch",
            }
            else "dependency"
        )
        roles_by_function.setdefault(function_name, set()).add(role)
        roles_by_function[function_name].add(node.kind)
    for variable in dependency_set.variables:
        for function_name in variable.functions:
            roles_by_function.setdefault(function_name, set()).add(
                "dependency"
            )
    entry_fn = str(
        getattr(getattr(parsed_report, "metadata", None), "function_name", "")
        or ""
    )
    if entry_fn:
        roles_by_function.setdefault(entry_fn, set()).add("report_entry")
    if not roles_by_function:
        return []
    role_priority = {
        "report_entry": 0,
        "path": 1,
        "anchor": 2,
        "path_branch": 3,
        "critical_branch": 4,
        "dependency_branch": 5,
        "path_constraint": 6,
        "dependency": 7,
        "definition": 8,
        "call": 9,
        "lifecycle": 10,
        "parameter": 11,
        "statement": 12,
    }
    result = []
    for function_name, roles in roles_by_function.items():
        depth, caller, call_line = callsite_metadata.get(
            function_name, (0, "", 0)
        )
        result.append(FunctionScopeEntry(
            function_name=function_name,
            file=next(
                (
                    node.file for node in dependency_set.nodes
                    if node.function_name == function_name and node.file
                ),
                "",
            ),
            roles=tuple(sorted(
                roles,
                key=lambda role: (role_priority.get(role, 99), role),
            )),
            call_depth=depth,
            caller=caller,
            call_line=call_line,
        ))
    result.sort(key=lambda entry: (
        min(role_priority.get(role, 99) for role in entry.roles),
        entry.call_depth,
        entry.function_name,
    ))
    return result


def _merge_scope_entries(
    scope: list[FunctionScopeEntry],
    catalog: FunctionCatalog | None,
    sdg: SDG | None,
) -> list[FunctionScopeEntry]:
    """Collapse qualified-name, bare-name, and line-suffixed aliases."""
    merged: dict[tuple[str, ...], dict[str, Any]] = {}
    order: list[tuple[str, ...]] = []
    for entry in scope:
        target = _resolve_target(entry, catalog)
        pdg = sdg.get_pdg(entry.function_name) if sdg is not None else None
        if target is not None:
            key = ("target", target.function_id)
            canonical_name = target.qualified_name
            file = target.local_file
        elif pdg is not None:
            key = (
                "pdg",
                str(getattr(pdg, "source_file", "") or entry.file),
                str(getattr(pdg, "function_name", "") or entry.function_name),
            )
            canonical_name = str(pdg.function_name or entry.function_name)
            file = str(getattr(pdg, "source_file", "") or entry.file)
        else:
            key = ("name", entry.file, _last_name(entry.function_name))
            canonical_name = entry.function_name
            file = entry.file
        current = merged.get(key)
        if current is None:
            merged[key] = {
                "entry": FunctionScopeEntry(
                    function_name=canonical_name,
                    function_id=(
                        target.function_id if target is not None
                        else entry.function_id
                    ),
                    file=file,
                    roles=entry.roles,
                    call_depth=entry.call_depth,
                    caller=entry.caller,
                    call_line=entry.call_line,
                ),
                "roles": set(entry.roles),
            }
            order.append(key)
            continue
        current["roles"].update(entry.roles)
        previous = current["entry"]
        current["entry"] = FunctionScopeEntry(
            function_name=previous.function_name,
            function_id=previous.function_id or entry.function_id,
            file=previous.file or file,
            roles=previous.roles,
            call_depth=min(previous.call_depth, entry.call_depth),
            caller=previous.caller or entry.caller,
            call_line=previous.call_line or entry.call_line,
        )
    role_priority = {
        "report_entry": 0,
        "path": 1,
        "anchor": 2,
        "path_branch": 3,
        "critical_branch": 4,
        "dependency_branch": 5,
        "path_constraint": 6,
        "dependency": 7,
        "definition": 8,
        "call": 9,
        "lifecycle": 10,
        "parameter": 11,
        "statement": 12,
    }
    result = []
    for key in order:
        entry = merged[key]["entry"]
        roles = tuple(sorted(
            merged[key]["roles"],
            key=lambda role: (role_priority.get(role, 99), role),
        ))
        result.append(FunctionScopeEntry(
            function_name=entry.function_name,
            function_id=entry.function_id,
            file=entry.file,
            roles=roles,
            call_depth=entry.call_depth,
            caller=entry.caller,
            call_line=entry.call_line,
        ))
    return result


def _summarize_function(
    entry: FunctionScopeEntry,
    *,
    source_root: str | Path,
    trace_execution: TraceExecution | None,
    function_catalog: FunctionCatalog | None,
    sdg: SDG | None,
    code_model,
    constraint_offset: int,
    dependency_set: BugRelevantSemanticDependencySet,
    dependency_facts: Iterable[SemanticFact] = (),
) -> FunctionSemanticSummary:
    target = _resolve_target(entry, function_catalog)
    pdg = sdg.get_pdg(entry.function_name) if sdg is not None else None
    file, start_line, end_line, source = _function_source(
        entry,
        target,
        pdg,
        source_root,
        code_model,
    )
    path_lines = _path_lines_for_function(
        trace_execution,
        entry,
    )
    dependency_nodes = dependency_set.nodes_for_function(
        entry.function_name
    )
    dependency_lines = {
        node.line for node in dependency_nodes if node.line > 0
    }
    dependency_node_ids = tuple(
        node.node_id for node in dependency_nodes
    )
    coarse_dependency_scope = bool(dependency_nodes) and all(
        node.kind == "function_scope" for node in dependency_nodes
    )
    relevant_variables = dependency_set.variables_for_function(
        entry.function_name
    )
    diagnostics: list[str] = []
    if not source:
        diagnostics.append(
            f"{entry.function_name}: source unavailable for semantic summary"
        )
        return FunctionSemanticSummary(
            function_name=entry.function_name,
            function_id=entry.function_id,
            file=file,
            start_line=start_line,
            end_line=end_line,
            roles=entry.roles,
            dependency_node_ids=dependency_node_ids,
            relevant_variables=relevant_variables,
            path_lines=tuple(sorted(path_lines)),
            diagnostics=tuple(diagnostics),
        )

    raw_facts: list[SemanticFact] = []

    def append_fact(
        kind: str,
        subject: str,
        predicate: str,
        expression: str,
        payload: dict[str, Any],
        line: int,
        condition: str = "",
    ) -> None:
        raw_facts.append(SemanticFact(
            fact_id=(
                f"PF:{entry.function_name}:{line}:{len(raw_facts) + 1}"
            ),
            kind=kind,
            subject=subject,
            predicate=predicate,
            expression=_normalise_expression(expression),
            condition=_normalise_expression(condition),
            payload=payload,
            function_name=entry.function_name,
            file=file,
            line=line,
            dependency_node_ids=tuple(
                node.node_id for node in dependency_nodes
                if node.line == line
            ),
            source_text=source.get(line, ""),
            provenance="source",
            confidence="syntactic",
        ))

    for fact in domain_facts_from_lines(
        source,
        function_name=entry.function_name,
        limit=None,
    ):
        append_fact(
            "value_domain",
            fact.variable,
            f"in_domain({fact.variable})",
            " || ".join(fact.values),
            {
                "domain": list(fact.values),
                "folded": list(fact.folded),
                "source": "guards",
            },
            fact.source_lines[0] if fact.source_lines else start_line,
        )

    for subject, labels, line, expression, closed_world in _switch_domains(
        source,
        start_line,
    ):
        append_fact(
            "value_domain",
            subject,
            f"in_domain({subject})",
            expression,
            {
                "domain": labels,
                "folded": labels,
                "source": "switch",
                "closed_world": closed_world,
            },
            line,
        )

    for subject, operator, bound, line in _numeric_bounds(
        source,
        start_line,
        excluded_variables=_pointer_variables(source),
    ):
        append_fact(
            "numeric_relation",
            subject,
            f"{subject} {operator} {bound}",
            f"{subject} {operator} {bound}",
            {"operator": operator, "bound": bound},
            line,
        )

    for subject, expression, true_state, line in _nullability_guards(
        source,
        start_line,
    ):
        append_fact(
            "nullability",
            subject,
            expression,
            expression,
            {
                "true_state": true_state,
                "false_state": (
                    "non_null" if true_state == "null" else "null"
                ),
                "certainty": "possible",
            },
            line,
            condition=expression,
        )

    for (
        subject,
        condition,
        continuation_truth,
        block_id,
        line,
    ) in _early_exit_guards(target, source):
        append_fact(
            "guard_effect",
            subject,
            (
                f"continue_when({condition}, "
                f"{str(continuation_truth).lower()})"
            ),
            condition,
            {
                "condition": condition,
                "continuation_truth": continuation_truth,
                "activation_block": block_id,
                "continuation": "after_guard",
            },
            line,
            condition=condition,
        )

    for (
        subject,
        expression,
        call_expression,
        payload,
        line,
    ) in _simple_call_effects(
        source,
        function_catalog,
        caller_target=target,
        sdg=sdg,
        source_root=source_root,
        code_model=code_model,
    ):
        append_fact(
            "call_effect",
            subject,
            f"after_call_assign({subject})",
            expression,
            {
                **payload,
                "call_expression": call_expression,
            },
            line,
            condition=subject,
        )

    for (
        subject,
        expression,
        payload,
        line,
    ) in _object_invariant_facts(
        target,
        source,
        function_name=entry.function_name,
    ):
        append_fact(
            "object_invariant",
            subject,
            payload["relation"],
            expression,
            payload,
            line,
            condition=expression,
        )

    for (
        subject,
        expression,
        payload,
        line,
    ) in _constant_return_contracts(
        source,
        target,
        function_catalog,
        sdg=sdg,
        source_root=source_root,
        code_model=code_model,
    ):
        append_fact(
            "return_contract",
            subject,
            f"returns({payload['returns']})",
            expression,
            payload,
            line,
            condition=subject,
        )

    for (
        subject,
        expression,
        payload,
        line,
    ) in _container_state_effects(source, target):
        append_fact(
            "state_effect",
            subject,
            f"container_state({subject})",
            expression,
            payload,
            line,
            condition=subject,
        )

    for target_name, condition, state, line in _state_implications(
        source,
        start_line,
    ):
        append_fact(
            "implication",
            target_name,
            f"{condition} -> {target_name} {state}",
            condition,
            {
                "when": condition,
                "state": state,
                "target": target_name,
            },
            line,
            condition=condition,
        )

    facts = [
        fact
        for fact in (*raw_facts, *tuple(dependency_facts))
        if (
            coarse_dependency_scope
            or fact.line in dependency_lines
            or fact.subject in relevant_variables
            or any(
                _variable_matches(fact.subject, variable)
                for variable in relevant_variables
            )
            or any(
                _variable_matches(variable, relevant)
                for variable in _condition_variables(
                    fact.condition or fact.expression
                )
                for relevant in relevant_variables
            )
        )
    ]
    facts = _deduplicate_facts(facts)
    constraints = lower_semantic_facts(
        facts,
        constraint_offset=constraint_offset,
        path_lines=set(path_lines),
        relevant_variables=relevant_variables,
    )
    calls = _function_calls(
        pdg,
        function_name=entry.function_name,
        source_file=file,
        relevant_lines=dependency_lines,
    )
    return FunctionSemanticSummary(
        function_name=entry.function_name,
        function_id=entry.function_id,
        file=file,
        start_line=start_line,
        end_line=end_line,
        roles=entry.roles,
        facts=tuple(facts),
        constraints=tuple(constraints),
        calls=tuple(calls),
        dependency_node_ids=dependency_node_ids,
        relevant_variables=relevant_variables,
        path_lines=tuple(sorted(path_lines)),
        diagnostics=tuple(diagnostics),
    )


def _resolve_target(
    entry: FunctionScopeEntry,
    catalog: FunctionCatalog | None,
) -> FunctionTarget | None:
    if catalog is None:
        return None
    if entry.function_id:
        target = catalog.target(entry.function_id)
        if target is not None:
            return target
    wanted = _last_name(entry.function_name)
    matches = [
        target for target in catalog.targets.values()
        if (
            _last_name(target.qualified_name) == wanted
            or _last_name(target.raw_function_name) == wanted
            or _last_name(target.pdg_function_name) == wanted
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _function_source(
    entry: FunctionScopeEntry,
    target: FunctionTarget | None,
    pdg,
    source_root: str | Path,
    code_model,
) -> tuple[str, int, int, dict[int, str]]:
    if target is not None and target.source_lines:
        start_line = int(target.start_line or 1)
        return (
            target.local_file,
            start_line,
            int(target.end_line or (start_line + len(target.source_lines) - 1)),
            {
                start_line + index: text
                for index, text in enumerate(target.source_lines)
            },
        )

    file = (
        (target.local_file if target is not None else "")
        or (getattr(pdg, "source_file", "") if pdg is not None else "")
        or entry.file
    )
    if not file:
        return "", 0, 0, {}
    lines = _read_lines(file, source_root, code_model)
    if not lines:
        return file, 0, 0, {}
    if target is not None:
        start_line = int(target.start_line or 1)
        end_line = int(target.end_line or len(lines))
    elif pdg is not None and getattr(pdg, "nodes", None):
        pdg_lines = [
            int(node.source_line)
            for node in pdg.nodes.values()
            if int(getattr(node, "source_line", 0) or 0) > 0
        ]
        start_line = min(pdg_lines) if pdg_lines else 1
        end_line = max(pdg_lines) if pdg_lines else len(lines)
    else:
        start_line, end_line = 1, len(lines)
    start_line = max(1, start_line)
    end_line = min(len(lines), max(start_line, end_line))
    return (
        file,
        start_line,
        end_line,
        {
            line: lines[line - 1]
            for line in range(start_line, end_line + 1)
        },
    )


def _read_lines(file: str, source_root: str | Path, code_model) -> list[str]:
    if code_model is not None:
        try:
            local = code_model.resolve_strong(file)
        except Exception:  # noqa: BLE001 - Stage 5 summary is best effort
            local = None
        if local is not None:
            try:
                lines = code_model.lines(local)
            except Exception:  # noqa: BLE001 - summary fails closed
                lines = []
            if lines:
                return list(lines)
    path = Path(file)
    if not path.is_absolute():
        path = Path(source_root) / path
    try:
        return path.read_text(
            encoding="utf-8", errors="replace",
        ).splitlines()
    except OSError:
        return []


def _path_lines_for_function(
    trace: TraceExecution | None,
    entry: FunctionScopeEntry,
) -> set[int]:
    if trace is None:
        return set()
    lines: set[int] = set()
    for region in trace.regions:
        if not _same_function(region, entry):
            continue
        lines.update(region.reachable_lines)
    return lines


def _same_function(
    region: ExecutedCodeRegion,
    entry: FunctionScopeEntry,
) -> bool:
    if entry.function_id and region.function_id:
        return entry.function_id == region.function_id
    return _last_name(region.function_name) == _last_name(
        entry.function_name
    )


def _switch_domains(
    source: dict[int, str],
    start_line: int,
) -> list[tuple[str, list[str], int, str, bool]]:
    lines = [source[line] for line in sorted(source)]
    text = "\n".join(lines)
    result: list[tuple[str, list[str], int, str, bool]] = []
    for match in _SWITCH_RE.finditer(text):
        subject = _normalise_subject(match.group("expr"))
        if not subject:
            continue
        segment = _switch_body(text, match.end())
        if not segment:
            continue
        labels = []
        has_default = False
        for case in _CASE_RE.finditer(segment):
            label = _normalise_expression(case.group("label"))
            if label == "default":
                has_default = True
            elif label and label not in labels:
                labels.append(label)
        closed_world = bool(
            labels
            and not has_default
            and (
                len(labels) >= 2
                or re.search(r"(?:->|\.)type$", subject)
            )
        )
        if len(labels) < 2 and not closed_world:
            continue
        line = start_line + text.count("\n", 0, match.start())
        result.append((
            subject,
            labels,
            line,
            f"switch ({subject})",
            closed_world,
        ))
    return result


def _switch_body(text: str, start: int) -> str:
    brace = text.find("{", start)
    if brace < 0:
        return ""
    depth = 0
    for index in range(brace, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1:index]
    return ""


def _numeric_bounds(
    source: dict[int, str],
    start_line: int,
    *,
    excluded_variables: set[str] | None = None,
) -> list[tuple[str, str, str, int]]:
    del start_line
    excluded_variables = excluded_variables or set()
    result: list[tuple[str, str, str, int]] = []
    seen: set[tuple[str, str, str, int]] = set()
    for line, text in sorted(source.items()):
        for match in _NUMERIC_RE.finditer(text):
            item = (
                _normalise_subject(match.group("var")),
                match.group("op"),
                match.group("bound").rstrip("uUlL"),
                line,
            )
            if (
                all(item)
                and item[0] not in excluded_variables
                and item not in seen
            ):
                seen.add(item)
                result.append(item)
    return result


def _pointer_variables(source: dict[int, str]) -> set[str]:
    result: set[str] = set()
    declaration = re.compile(
        r"\b(?:const\s+)?(?:struct\s+|class\s+)?"
        r"[A-Za-z_]\w*(?:::\w+)*"
        r"(?:\s*<[^;{}()]+>)?\s*\*+\s*"
        r"(?P<name>[A-Za-z_]\w*)"
    )
    additional = re.compile(r",\s*\*+\s*(?P<name>[A-Za-z_]\w*)")
    for text in source.values():
        for match in declaration.finditer(text):
            result.add(_normalise_subject(match.group("name")))
        for match in additional.finditer(text):
            result.add(_normalise_subject(match.group("name")))
    return result


def _nullability_guards(
    source: dict[int, str],
    start_line: int,
) -> list[tuple[str, str, str, int]]:
    del start_line
    result: list[tuple[str, str, str, int]] = []
    seen: set[tuple[str, str, int]] = set()
    for line, text in sorted(source.items()):
        matches: list[tuple[str, str, str]] = []
        for match in _NULL_COMPARE_RE.finditer(text):
            matches.append((
                _normalise_subject(match.group("left")),
                match.group("op"),
                match.group(0),
            ))
        for match in _NULL_COMPARE_REVERSED_RE.finditer(text):
            matches.append((
                _normalise_subject(match.group("left")),
                match.group("op"),
                match.group(0),
            ))
        for subject, operator, expression in matches:
            if not subject:
                continue
            true_state = "null" if operator == "==" else "non_null"
            key = (subject, true_state, line)
            if key in seen:
                continue
            seen.add(key)
            result.append((
                subject,
                _normalise_expression(expression),
                true_state,
                line,
            ))
    return result


def _state_implications(
    source: dict[int, str],
    start_line: int,
) -> list[tuple[str, str, str, int]]:
    text = "\n".join(source[line] for line in sorted(source))
    result: list[tuple[str, str, str, int]] = []
    for match in _IF_ELSE_RE.finditer(text):
        condition = _normalise_expression(match.group("condition"))
        then_assignments = _assignments(match.group("then_body"))
        else_assignments = _assignments(match.group("else_body"))
        for target_name, then_value in then_assignments.items():
            else_value = else_assignments.get(target_name)
            if else_value is None:
                continue
            then_state = _pointer_assignment_state(then_value)
            else_state = _pointer_assignment_state(else_value)
            if not then_state or not else_state or then_state == else_state:
                continue
            effective_condition = (
                condition if then_state == "non_null"
                else f"!({condition})"
            )
            line = start_line + text.count("\n", 0, match.start())
            result.append((
                target_name,
                _normalise_expression(effective_condition),
                "non_null",
                line,
            ))
    return result


def _early_exit_guards(
    target: FunctionTarget | None,
    source: dict[int, str],
) -> list[tuple[str, str, bool, int, int]]:
    """Recover guard directions whose successor unconditionally returns."""

    graph = target.graph if target is not None else None
    if graph is None:
        return []
    nodes_by_block: dict[int, list[Any]] = {}
    for node in graph.nodes:
        nodes_by_block.setdefault(node.block_id, []).append(node)
    outgoing: dict[int, list[int]] = {}
    branch_targets: dict[int, dict[str, list[int]]] = {}
    for edge in graph.cfg_edges:
        outgoing.setdefault(edge.source_block, []).append(
            edge.target_block
        )
        if edge.kind in {"true", "false"}:
            branch_targets.setdefault(edge.source_block, {}).setdefault(
                edge.kind,
                [],
            ).append(edge.target_block)

    def returns(block_id: int, seen: set[int]) -> bool:
        if block_id in seen:
            return False
        seen.add(block_id)
        nodes = nodes_by_block.get(block_id, ())
        if any(
            re.match(r"\s*(?:return|throw)\b", node.text or "")
            for node in nodes
        ):
            return True
        successors = outgoing.get(block_id, ())
        return bool(successors) and all(
            returns(successor, set(seen))
            for successor in successors
        )

    result: list[tuple[str, str, bool, int, int]] = []
    for node in graph.nodes:
        if node.kind != "control" or not node.text:
            continue
        targets = branch_targets.get(node.block_id)
        if not targets:
            continue
        true_blocks = tuple(targets.get("true", ()))
        false_blocks = tuple(targets.get("false", ()))
        true_returns = bool(true_blocks) and all(
            returns(block, set()) for block in true_blocks
        )
        false_returns = bool(false_blocks) and all(
            returns(block, set()) for block in false_blocks
        )
        if true_returns == false_returns:
            continue
        condition = _normalise_expression(node.text)
        variables = _condition_variables(condition)
        if not variables:
            continue
        result.append((
            ",".join(variables),
            condition,
            false_returns,
            node.block_id,
            node.line,
        ))
    return result


def _condition_variables(value: str) -> list[str]:
    excluded = {
        "if", "else", "return", "true", "false", "null", "nullptr",
        "sizeof", "void",
    }
    result: list[str] = []
    for match in re.finditer(
        r"[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*",
        value or "",
    ):
        item = match.group(0)
        tail = _last_name(item)
        if tail in excluded or item in result:
            continue
        result.append(item)
    return result


def _simple_call_effects(
    source: dict[int, str],
    function_catalog: FunctionCatalog | None,
    *,
    caller_target: FunctionTarget | None = None,
    sdg: SDG | None = None,
    source_root: str | Path = "",
    code_model=None,
) -> list[tuple[str, str, str, dict[str, Any], int]]:
    """Summarize simple pointer-field writes performed by direct callees."""

    result: list[tuple[str, str, str, dict[str, Any], int]] = []
    call_re = re.compile(
        r"(?P<callee>[A-Za-z_]\w*)\s*\((?P<args>[^;{}()]*)\)\s*;"
    )
    for line, text in sorted(source.items()):
        for match in call_re.finditer(text):
            callee_name = match.group("callee")
            callee = _resolve_callee(
                callee_name,
                function_catalog,
            ) if function_catalog is not None else None
            effective = _resolve_callee_source(
                callee_name,
                callee,
                sdg,
                source_root,
                code_model,
            )
            if effective is None:
                continue
            callee_name_effective, callee_source, start_line, end_line = (
                effective
            )
            parameters = _callee_parameters_from_source(
                callee_source,
                start_line,
                end_line,
            )
            if not parameters:
                continue
            arguments = tuple(
                _normalise_expression(item)
                for item in _split_arguments(match.group("args"))
            )
            if len(arguments) != len(parameters):
                continue
            parameter_index = {
                name: index for index, (name, _) in enumerate(parameters)
            }
            for effect_line in range(start_line, end_line + 1):
                assignment = re.fullmatch(
                    r"\s*(?P<base>[A-Za-z_]\w*)\s*->\s*"
                    r"(?P<field>[A-Za-z_]\w*)\s*=\s*"
                    r"(?P<value>"
                    r"[A-Za-z_]\w*|"
                    r"0[xX][0-9a-fA-F]+[uUlL]*|"
                    r"\d+[uUlL]*"
                    r")\s*;\s*",
                    callee_source.get(effect_line, ""),
                )
                if assignment is None:
                    continue
                base = assignment.group("base")
                value = assignment.group("value")
                if base not in parameter_index:
                    continue
                base_index = parameter_index[base]
                if not parameters[base_index][1]:
                    continue
                actual_base = arguments[base_index]
                if value in parameter_index:
                    actual_value = arguments[parameter_index[value]]
                elif re.fullmatch(
                    r"(?:0|NULL|nullptr|0[xX][0-9a-fA-F]+[uUlL]*"
                    r"|\d+[uUlL]*)",
                    value,
                ):
                    actual_value = value
                else:
                    continue
                subject = f"{actual_base}->{assignment.group('field')}"
                expression = f"{subject} = {actual_value}"
                activation_block = next(
                    (
                        node.block_id
                        for node in (
                            caller_target.graph.nodes
                            if caller_target is not None
                            and caller_target.graph is not None else ()
                        )
                        if node.line <= line <= node.end_line
                    ),
                    None,
                )
                result.append((
                    subject,
                    expression,
                    _normalise_expression(match.group(0)),
                    {
                        "callee": callee_name_effective,
                        "field": assignment.group("field"),
                        "value": actual_value,
                        "actual_arguments": list(arguments),
                        "activation_block": activation_block,
                    },
                    line,
                ))
    return result


def _container_state_effects(
    source: dict[int, str],
    target: FunctionTarget | None,
) -> list[tuple[str, str, dict[str, Any], int]]:
    result: list[tuple[str, str, dict[str, Any], int]] = []
    for line, text in sorted(source.items()):
        for match in _CONTAINER_STATE_RE.finditer(text):
            operation = match.group("method").lower()
            key = _normalise_expression(match.group("arg"))
            activation_block = next(
                (
                    node.block_id
                    for node in (
                        target.graph.nodes
                        if target is not None and target.graph is not None
                        else ()
                    )
                    if node.line <= line <= node.end_line
                ),
                None,
            )
            subject = _normalise_subject(match.group("object"))
            result.append((
                subject,
                _normalise_expression(match.group(0)),
                {
                    "container": subject,
                    "operation": operation,
                    "key": key,
                    "activation_block": activation_block,
                },
                line,
            ))
    return result


def _object_invariant_facts(
    target: FunctionTarget | None,
    source: dict[int, str],
    *,
    function_name: str = "",
) -> list[tuple[str, str, dict[str, Any], int]]:
    text = " ".join(source.get(line, "") for line in sorted(source))
    qualified_name = (
        target.qualified_name if target is not None
        else function_name
    )
    function_parts = qualified_name.replace("->", "::").split("::")
    owner = function_parts[-2] if len(function_parts) >= 2 else ""
    result: list[tuple[str, str, dict[str, Any], int]] = []
    for type_name, invariant in OBJECT_INVARIANTS.items():
        if invariant.get("kind") == "member_implication":
            antecedent = str(invariant.get("antecedent_field") or "")
            consequent = str(invariant.get("consequent_field") or "")
            owner_matches = any(
                type_name in str(name or "")
                for name in (
                    qualified_name,
                    target.raw_function_name if target is not None else "",
                    target.pdg_function_name if target is not None else "",
                )
            ) or type_name == owner
            if (
                not owner_matches
                or not antecedent
                or not consequent
            ):
                continue
            expression = (
                f"{antecedent} -> {consequent} != NULL"
            )
            result.append((
                type_name,
                expression,
                {
                    **invariant,
                    "object": "this",
                    "type_name": type_name,
                },
                target.start_line if target is not None else (
                    min(source, default=0)
                ),
            ))
            continue
        if target is None:
            continue
        parameter = re.search(
            rf"\b{re.escape(type_name)}\s*\*\s*"
            r"(?P<name>[A-Za-z_]\w*)",
            text,
        )
        if parameter is None:
            continue
        subject = parameter.group("name")
        size_field = str(invariant["size_field"])
        pointer_field = str(invariant["pointer_field"])
        if (
            f"{subject}->{size_field}" not in text
            or f"{subject}->{pointer_field}" not in text
        ):
            continue
        expression = (
            f"{subject}->{size_field} > 0 -> "
            f"{subject}->{pointer_field} != NULL"
        )
        result.append((
            subject,
            expression,
            {
                **invariant,
                "object": subject,
                "type_name": type_name,
            },
            target.start_line,
        ))
    return result


def _constant_return_contracts(
    source: dict[int, str],
    caller_target: FunctionTarget | None,
    function_catalog: FunctionCatalog | None,
    *,
    sdg: SDG | None,
    source_root: str | Path,
    code_model,
) -> list[tuple[str, str, dict[str, Any], int]]:
    result: list[tuple[str, str, dict[str, Any], int]] = []
    if function_catalog is None and sdg is None:
        return result
    for line, text in sorted(source.items()):
        for match in _SIMPLE_CALL_RE.finditer(text):
            callee_name = match.group("callee")
            if callee_name in {
                "if", "for", "while", "switch", "sizeof", "return",
            }:
                continue
            target = (
                _resolve_callee(callee_name, function_catalog)
                if function_catalog is not None else None
            )
            effective = _resolve_callee_source(
                callee_name,
                target,
                sdg,
                source_root,
                code_model,
            )
            if effective is None:
                continue
            qualified, callee_source, start, end = effective
            body = " ".join(
                callee_source.get(index, "")
                for index in range(start, end + 1)
            )
            returns = re.findall(r"\breturn\s+([^;]+)\s*;", body)
            if not returns:
                continue
            normalized = {
                value.strip().rstrip("uUlL")
                for value in returns
            }
            if len(normalized) != 1:
                continue
            value = next(iter(normalized))
            if value not in {"0", "1", "true", "false"}:
                continue
            activation_block = next(
                (
                    node.block_id
                    for node in (
                        caller_target.graph.nodes
                        if caller_target is not None
                        and caller_target.graph is not None else ()
                    )
                    if node.line <= line <= node.end_line
                ),
                None,
            )
            call_text = _normalise_expression(match.group(0))
            result.append((
                qualified,
                f"{qualified} always returns {value}",
                {
                    "callee": qualified,
                    "returns": value,
                    "call_expression": call_text,
                    "activation_block": activation_block,
                },
                line,
            ))
    return result


def _resolve_callee(
    name: str,
    catalog: FunctionCatalog,
) -> FunctionTarget | None:
    if name in catalog.targets:
        return catalog.targets[name]
    matches = [
        target for target in catalog.targets.values()
        if _last_name(target.qualified_name) == name
    ]
    return matches[0] if len(matches) == 1 else None


def _resolve_callee_source(
    name: str,
    target: FunctionTarget | None,
    sdg: SDG | None,
    source_root: str | Path,
    code_model,
) -> tuple[str, dict[int, str], int, int] | None:
    pdg = sdg.get_pdg(name) if sdg is not None else None
    if target is None and pdg is None:
        return None
    entry = FunctionScopeEntry(
        function_name=name,
        file=getattr(pdg, "source_file", "") if pdg is not None else "",
    )
    _file, start_line, end_line, source = _function_source(
        entry,
        target,
        pdg,
        source_root,
        code_model,
    )
    if not source:
        return None
    qualified = target.qualified_name if target is not None else name
    return qualified, source, start_line, end_line


def _callee_parameters_from_source(
    source: dict[int, str],
    start_line: int,
    end_line: int,
) -> list[tuple[str, bool]]:
    signature = " ".join(
        source.get(line, "")
        for line in range(start_line, end_line + 1)
    )
    end = signature.find(")")
    start = signature.find("(")
    if start < 0 or end <= start:
        return []
    parameters: list[tuple[str, bool]] = []
    for raw in _split_arguments(signature[start + 1:end]):
        parameter = raw.strip()
        match = re.search(r"(?P<name>[A-Za-z_]\w*)\s*$", parameter)
        if match is None:
            continue
        name = match.group("name")
        prefix = parameter[:match.start()]
        parameters.append((name, "*" in prefix))
    return parameters


def _split_arguments(value: str) -> tuple[str, ...]:
    result: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(value):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            result.append(value[start:index].strip())
            start = index + 1
    tail = value[start:].strip()
    if tail:
        result.append(tail)
    return tuple(result)


def _assignments(body: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for match in _ASSIGN_RE.finditer(body):
        result[_normalise_subject(match.group("target"))] = (
            match.group("value").strip()
        )
    return result


def _pointer_assignment_state(value: str) -> str:
    text = _normalise_expression(value)
    if text in _NULL_VALUES:
        return "null"
    if text.startswith(_ALLOC_PREFIXES):
        return "non_null"
    return ""


def _function_calls(
    pdg,
    *,
    function_name: str,
    source_file: str,
    relevant_lines: set[int] | None = None,
) -> list[dict[str, Any]]:
    if pdg is None:
        return []
    calls: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for node in sorted(
        pdg.nodes.values(),
        key=lambda item: (item.source_line, item.source_col, item.id),
    ):
        names = list(node.callees) if getattr(node, "callees", None) else []
        if getattr(node, "callee", ""):
            names.append(node.callee)
        for callee in dict.fromkeys(names):
            key = (callee, int(node.source_line))
            if not callee or key in seen:
                continue
        if (
            relevant_lines
            and int(node.source_line) not in relevant_lines
        ):
            continue
            seen.add(key)
            calls.append({
                "caller": function_name,
                "callee": callee,
                "file": source_file,
                "line": int(node.source_line),
            })
    return calls


def _deduplicate_constraints(
    constraints: Iterable[SemanticConstraint],
) -> list[SemanticConstraint]:
    result: list[SemanticConstraint] = []
    seen: set[tuple[str, str, str, int]] = set()
    for constraint in constraints:
        key = (
            constraint.kind,
            constraint.subject,
            str(constraint.summary),
            constraint.line,
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(constraint)
    return result


def _deduplicate_facts(
    facts: Iterable[SemanticFact],
) -> list[SemanticFact]:
    result: list[SemanticFact] = []
    seen: set[tuple[str, str, str, int, str]] = set()
    for fact in facts:
        key = (
            fact.kind,
            fact.subject,
            fact.predicate,
            fact.line,
            fact.provenance,
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(fact)
    return result


def _compact_constraints(
    constraints: Iterable[SemanticConstraint],
) -> dict[str, Any]:
    """Build a low-redundancy prompt view without discarding stored facts."""
    constraints = list(constraints)
    functions: dict[str, dict[str, Any]] = {}
    contracts: dict[str, dict[str, Any]] = {}
    for constraint in constraints:
        function = constraint.function_name or "<global>"
        slot = functions.setdefault(function, {
            "values": [],
            "aliases": [],
            "lifecycle": {},
            "effects": {},
            "temporal": {},
            "candidates": [],
        })
        if constraint.kind in {
            "finite_domain", "numeric_bound", "nullability",
            "state_implication", "guard_effect", "call_effect",
            "state_effect", "return_contract", "object_invariant",
        }:
            rendered = constraint.render()
            if rendered not in slot["values"]:
                slot["values"].append(rendered)
        elif constraint.kind == "alias":
            rendered = constraint.render()
            if rendered not in slot["aliases"]:
                slot["aliases"].append(rendered)
        elif constraint.kind == "object_lifecycle":
            subject = constraint.subject
            slot["lifecycle"].setdefault(subject, []).append({
                "action": constraint.summary.get("action", "unknown"),
                "line": constraint.line,
            })
        elif constraint.kind == "function_side_effect":
            effect = slot["effects"].setdefault(
                constraint.subject,
                {"calls": set(), "count": 0},
            )
            effect["count"] += 1
            callee = str(constraint.summary.get("callee") or "")
            if callee:
                effect["calls"].add(callee)
        elif constraint.kind == "temporal_order":
            sequence = constraint.summary.get("sequence") or ()
            slot["temporal"][constraint.subject] = {
                "operations": len(sequence),
                "line": constraint.line,
            }
        elif constraint.kind == "call_contract":
            callee = str(
                constraint.summary.get("callee")
                or constraint.subject
                or ""
            )
            if not callee:
                continue
            contract = contracts.setdefault(callee, {
                "inputs": [],
                "outputs": [],
                "occurrences": 0,
            })
            contract["occurrences"] += 1
            for name in constraint.summary.get("inputs", ()):
                if name not in contract["inputs"]:
                    contract["inputs"].append(name)
            for name in constraint.summary.get("outputs", ()):
                if name not in contract["outputs"]:
                    contract["outputs"].append(name)
        if constraint.provenance == "llm_candidate":
            slot["candidates"].append({
                "kind": constraint.kind,
                "subject": constraint.subject,
                "expression": constraint.expression,
                "confidence": constraint.confidence,
            })
    cleaned_functions: dict[str, dict[str, Any]] = {}
    for function, slot in functions.items():
        effects = {}
        for subject, effect in slot["effects"].items():
            effects[subject] = {
                "count": effect["count"],
                "calls": sorted(effect["calls"]),
            }
        lifecycle = {
            subject: sorted(
                actions,
                key=lambda item: (
                    item["line"],
                    item["action"],
                ),
            )
            for subject, actions in slot["lifecycle"].items()
        }
        if (
            slot["values"] or slot["aliases"] or lifecycle
            or effects or slot["temporal"] or slot["candidates"]
        ):
            cleaned_functions[function] = {
                **slot,
                "lifecycle": lifecycle,
                "effects": effects,
            }
    return {
        "raw_constraint_count": len(constraints),
        "functions": cleaned_functions,
        "call_contracts": dict(sorted(contracts.items())),
        "compact_entry_count": (
            sum(
                len(slot["values"])
                + len(slot["aliases"])
                + len(slot["lifecycle"])
                + len(slot["effects"])
                + len(slot["temporal"])
                + len(slot["candidates"])
                for slot in cleaned_functions.values()
            )
            + len(contracts)
        ),
    }


def _render_compact_prompt(compact: dict[str, Any]) -> str:
    functions = compact.get("functions") or {}
    contracts = compact.get("call_contracts") or {}
    if not functions and not contracts:
        return ""
    lines = [
        "## Recovered Semantic Constraints (normalized and compacted)",
        "Full facts and constraints are retained in result JSON. This view "
        "deduplicates repeated call effects and compresses temporal chains.",
        "",
    ]
    for function, slot in functions.items():
        lines.append(f"### {function}")
        for value in slot["values"]:
            lines.append(f"- value/pointer: {value}")
        for alias in slot["aliases"]:
            lines.append(f"- alias: {alias}")
        for subject, actions in slot["lifecycle"].items():
            chain = " -> ".join(
                f"{item['action']}@L{item['line']}" for item in actions
            )
            lines.append(f"- lifecycle {subject}: {chain}")
        for subject, effect in slot["effects"].items():
            calls = ", ".join(effect["calls"]) or "unknown call"
            lines.append(
                f"- side effects: {subject} may be modified by "
                f"{effect['count']} call(s) [{calls}]"
            )
        for subject, temporal in slot["temporal"].items():
            lines.append(
                f"- temporal {subject}: {temporal['operations']} ordered "
                "operations"
            )
        for candidate in slot["candidates"]:
            lines.append(
                f"- candidate {candidate['kind']} "
                f"{candidate['subject']}: {candidate['expression']} "
                f"({candidate['confidence']})"
            )
        lines.append("")
    useful_contracts = {
        callee: contract for callee, contract in contracts.items()
        if contract["inputs"] or contract["outputs"]
    }
    if useful_contracts:
        lines.append("### Deduplicated Call Contracts")
        for callee, contract in useful_contracts.items():
            lines.append(
                f"- {callee}({', '.join(contract['inputs'])}) -> "
                f"outputs [{', '.join(contract['outputs'])}] "
                f"({contract['occurrences']} occurrence(s))"
            )
    return "\n".join(lines).strip()


__all__ = [
    "FunctionScopeEntry",
    "FunctionSemanticSummary",
    "SemanticConstraint",
    "SemanticConstraintRecovery",
    "recover_semantic_constraints",
]
