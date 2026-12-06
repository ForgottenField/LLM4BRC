"""SSA-oriented semantic facts shared by constraint extraction and solving."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from pipeline.execution_constraints import (
    ConstraintRepresentation,
    extract_execution_transitions,
)
from pipeline.path_constraint_ir import PathConstraintIRSet
from pipeline.semantic_constraints import SemanticConstraintRecovery

if TYPE_CHECKING:
    from pipeline.trace_path import TraceExecution


EFFECT_TYPES = frozenset({
    "value_assignment",
    "value_constraint",
    "memory_effect",
    "alias_effect",
    "object_lifecycle",
    "function_call",
    "function_call_contract",
    "function_return",
    "control_effect",
    "temporal_order",
    "object_invariant",
})

MEMORY_ACCESS_OPERATIONS = frozenset({
    "read",
    "write",
    "read_write",
    "initialize",
    "release",
})

MEMORY_STATES = frozenset({
    "uninitialized",
    "undefined",
    "defined",
    "possibly_defined",
    "partially_defined",
    "released",
    "unchanged",
    "unknown",
})


@dataclass(frozen=True)
class MemoryAccess:
    """One concrete memory access implied by a semantic fact."""

    operation: str
    target: str
    expression: str = ""
    source: str = ""
    length: str = ""
    certainty: str = "definite"

    def to_dict(self) -> dict[str, str]:
        return {
            "operation": self.operation,
            "target": self.target,
            "expression": self.expression,
            "source": self.source,
            "length": self.length,
            "certainty": self.certainty,
        }


@dataclass(frozen=True)
class SemanticFactIR:
    """One reusable, path-instantiable semantic fact."""

    id: str
    effect_type: str
    target: str
    expression: str
    pre_state: str | None
    post_state: str | None
    guard: str
    scope: str
    source_location: str
    evidence_type: str
    certainty: str
    validation_status: str
    related_variables: tuple[str, ...] = ()
    bug_relevance: str = "unclassified"
    function_name: str = ""
    line: int = 0
    call_depth: int = 0
    source_fact_ids: tuple[str, ...] = ()
    memory_state: str | None = None
    memory_accesses: tuple[MemoryAccess, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def memory_access(self) -> str:
        operations = {
            access.operation for access in self.memory_accesses
        }
        if not operations:
            return "none"
        has_reads = bool(operations & {"read", "read_write"})
        has_writes = bool(operations & {"write", "read_write"})
        if has_reads and has_writes:
            return "read_write"
        if has_writes:
            return "write"
        if has_reads:
            return "read"
        if "initialize" in operations:
            return "initialize"
        if "release" in operations:
            return "release"
        return "none"

    @property
    def memory_reads(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(
            access.target
            for access in self.memory_accesses
            if access.operation in {"read", "read_write"}
        ))

    @property
    def memory_writes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(
            access.target
            for access in self.memory_accesses
            if access.operation in {"write", "read_write", "initialize"}
        ))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "effect_type": self.effect_type,
            "target": self.target,
            "expression": self.expression,
            "pre_state": self.pre_state,
            "post_state": self.post_state,
            "guard": self.guard,
            "scope": self.scope,
            "source_location": self.source_location,
            "evidence_type": self.evidence_type,
            "certainty": self.certainty,
            "validation_status": self.validation_status,
            "related_variables": list(self.related_variables),
            "bug_relevance": self.bug_relevance,
            "function_name": self.function_name or None,
            "line": self.line,
            "call_depth": self.call_depth,
            "source_fact_ids": list(self.source_fact_ids),
            "memory_access": self.memory_access,
            "memory_reads": list(self.memory_reads),
            "memory_writes": list(self.memory_writes),
            "memory_state": self.memory_state,
            "memory_accesses": [
                access.to_dict() for access in self.memory_accesses
            ],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SemanticFactIRSet:
    facts: tuple[SemanticFactIR, ...] = ()
    rejected: tuple[dict[str, Any], ...] = ()
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_count": len(self.facts),
            "effect_counts": self.effect_counts(),
            "memory_access_counts": self.memory_access_counts(),
            "memory_state_counts": self.memory_state_counts(),
            "facts": [fact.to_dict() for fact in self.facts],
            "rejected": list(self.rejected),
            "diagnostics": list(self.diagnostics),
        }

    def effect_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for fact in self.facts:
            counts[fact.effect_type] = counts.get(fact.effect_type, 0) + 1
        return dict(sorted(counts.items()))

    def memory_access_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for fact in self.facts:
            if fact.memory_access == "none":
                continue
            counts[fact.memory_access] = (
                counts.get(fact.memory_access, 0) + 1
            )
        return dict(sorted(counts.items()))

    def memory_state_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for fact in self.facts:
            if not fact.memory_state:
                continue
            counts[fact.memory_state] = (
                counts.get(fact.memory_state, 0) + 1
            )
        return dict(sorted(counts.items()))


def build_semantic_fact_ir(
    representation: ConstraintRepresentation | None,
    recovery: SemanticConstraintRecovery | None,
    *,
    trace: TraceExecution | None = None,
    path_constraint_ir: PathConstraintIRSet | None = None,
    critical_analysis=None,
    sdg=None,
    function_catalog=None,
    compile_commands=None,
    semantic_context=None,
) -> SemanticFactIRSet:
    """Build normalized SSA facts from path effects and semantic recovery."""
    raw: list[SemanticFactIR] = []
    if path_constraint_ir is not None:
        if trace is None:
            raise ValueError(
                "trace is required when building facts from PathConstraintIRSet"
            )
        transitions = extract_execution_transitions(
            trace,
            path_constraint_ir,
            critical_analysis=critical_analysis,
            sdg=sdg,
            function_catalog=function_catalog,
        )
        path_constraints = path_constraint_ir.path_constraints
    else:
        if representation is None:
            raise ValueError(
                "representation or path_constraint_ir is required"
            )
        transitions = representation.state_transitions
        path_constraints = representation.path_constraints
    transition_facts, execution_rejections = _facts_from_state_transitions(
        transitions,
        path_constraints,
        recovery,
        trace=trace,
    )
    raw.extend(transition_facts)
    raw.extend(_facts_from_reported_output_returns(trace))
    raw.extend(_facts_from_configured_callees(
        trace,
        function_catalog,
        compile_commands,
    ))
    if recovery is not None:
        raw.extend(_facts_from_recovery(recovery))
    folded_facts, folded_diagnostics = _facts_from_folded_contracts(
        trace,
        path_constraints,
        semantic_context,
    )
    raw.extend(folded_facts)
    normalized, normalization_rejections, diagnostics = _normalize_facts(raw)
    diagnostics.extend(folded_diagnostics)
    return SemanticFactIRSet(
        facts=tuple(normalized),
        rejected=(
            *execution_rejections,
            *normalization_rejections,
        ),
        diagnostics=tuple(diagnostics),
    )


def _facts_from_reported_output_returns(
    trace: TraceExecution | None,
) -> list[SemanticFactIR]:
    """Project explicit report return-without-write events into facts."""
    if trace is None:
        return []
    anchors = tuple(trace.anchors)
    facts: list[SemanticFactIR] = []
    for index, anchor in enumerate(anchors):
        match = re.search(
            r"returning without writing to\s+['\"]([^'\"]+)['\"]",
            anchor.description,
            re.IGNORECASE,
        )
        if match is None:
            continue
        output = match.group(1).strip()
        if not output:
            continue
        calls = [
            previous for previous in reversed(anchors[:index])
            if previous.event_kind == "call" and previous.callee
        ]
        call = next(
            (
                previous for previous in calls
                if _tail(previous.callee) == _tail(anchor.function_name)
            ),
            calls[0] if calls else None,
        )
        if call is None:
            continue
        callee = call.callee
        facts.append(SemanticFactIR(
            id="pending",
            effect_type="function_call_contract",
            target=output,
            expression=f"{callee} returns without writing {output}",
            pre_state=None,
            post_state=None,
            guard="report_path",
            scope="local",
            source_location=(
                f"{anchor.local_file or anchor.file}:{anchor.line}"
            ),
            evidence_type="report_return_without_write",
            certainty="definite",
            validation_status="verified",
            related_variables=tuple(dict.fromkeys((
                output,
                callee,
                anchor.function_name,
            ))),
            bug_relevance="direct",
            function_name=callee,
            line=anchor.line,
            call_depth=max(0, index - anchors.index(call)),
            source_fact_ids=(
                f"report-return-without-write:"
                f"{anchor.function_name}:{call.line}:{output}",
            ),
            metadata={
                "callee": callee,
                "caller_function": anchor.function_name,
                "call_line": call.line,
                "output_parameter": output,
                "outputs_not_written": [output],
                "report_event_number": anchor.event_number,
            },
        ))
    return facts


def _facts_from_configured_callees(
    trace: TraceExecution | None,
    function_catalog,
    compile_commands,
) -> list[SemanticFactIR]:
    """Infer local callee termination behavior under active compile defines."""
    if trace is None or function_catalog is None:
        return []
    targets_by_tail: dict[str, list[Any]] = {}
    for target in function_catalog.targets.values():
        if target.source_lines:
            targets_by_tail.setdefault(
                _tail(target.qualified_name),
                [],
            ).append(target)
    facts: list[SemanticFactIR] = []
    seen: set[tuple[str, int, str]] = set()
    for region in trace.regions:
        for line_number in region.reachable_lines:
            text = region.code.get(int(line_number), "")
            match = re.search(
                r"(?<![A-Za-z0-9_])([A-Za-z_]\w*)\s*\(",
                text,
            )
            if match is None:
                continue
            callee = match.group(1)
            if callee in {
                "if", "for", "while", "switch", "return", "sizeof",
            }:
                continue
            candidates = targets_by_tail.get(callee, ())
            target = candidates[0] if len(candidates) == 1 else None
            source_file = ""
            source_lines: tuple[str, ...] = ()
            start_line = 0
            if target is not None:
                source_file = target.local_file
                source_lines = target.source_lines
                start_line = target.start_line
                if not source_lines:
                    source_lines, start_line = _read_function_source(
                        source_file,
                        callee,
                    )
            else:
                source_file, source_lines, start_line = (
                    _find_local_function_source(
                        callee,
                        region.file,
                    )
                )
            if not source_file or not source_lines:
                continue
            key = (region.function_name, int(line_number), callee)
            if key in seen:
                continue
            seen.add(key)
            defines, undefines = _compile_defines_for_file(
                compile_commands,
                region.file,
            )
            active = "\n".join(_preprocessed_active_lines(
                source_lines,
                defines,
                undefines,
            ))
            if not active:
                continue
            noreturn = bool(re.search(
                r"\b(?:abort|exit|_Exit|terminate|__builtin_trap)"
                r"\s*\(",
                active,
            ))
            facts.append(SemanticFactIR(
                id="pending",
                effect_type="function_call_contract",
                target=callee,
                expression=(
                    f"{callee} never returns"
                    if noreturn else
                    f"{callee} returns under the active compile configuration"
                ),
                pre_state=None,
                post_state=None,
                guard="path",
                scope="local",
                source_location=(
                    f"{source_file}:{start_line}"
                ),
                evidence_type="configured_local_callee_contract",
                certainty="definite",
                validation_status="verified",
                related_variables=(callee,),
                bug_relevance="context",
                function_name=region.function_name,
                line=int(line_number),
                source_fact_ids=(
                    f"configured-callee:{region.function_name}:"
                    f"{line_number}:{callee}",
                ),
                metadata={
                    "callee": callee,
                    "noreturn": noreturn,
                    "active_defines": sorted(defines),
                    "active_undefines": sorted(undefines),
                    "configuration_source": (
                        str(compile_commands)
                        if compile_commands else ""
                    ),
                },
            ))
    return facts


def _read_function_source(
    file: str,
    callee: str,
) -> tuple[tuple[str, ...], int]:
    path = Path(file)
    try:
        lines = tuple(path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines())
    except OSError:
        return (), 0
    start = _function_definition_line(lines, callee)
    if start <= 0:
        return lines, 1
    end = _function_definition_end(lines, start)
    return lines[start - 1:end], start


def _find_local_function_source(
    callee: str,
    caller_file: str,
) -> tuple[str, tuple[str, ...], int]:
    caller = Path(caller_file)
    roots = [caller.parent]
    for parent in caller.parents:
        if parent.name == "include":
            roots.insert(0, parent)
            break
    visited = 0
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.h"):
            visited += 1
            if visited > 4000:
                break
            try:
                if path.stat().st_size > 2_000_000:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            lines = tuple(text.splitlines())
            start = _function_definition_line(lines, callee)
            if start <= 0:
                continue
            end = _function_definition_end(lines, start)
            return str(path), lines[start - 1:end], start
    return "", (), 0


def _function_definition_line(lines: Iterable[str], callee: str) -> int:
    lines = tuple(lines)
    pattern = re.compile(
        rf"\b{re.escape(callee)}\s*\([^;{{}}]*\)\s*\{{"
    )
    for index, line in enumerate(lines):
        if pattern.search(line):
            return index + 1
    return 0


def _function_definition_end(lines: Iterable[str], start: int) -> int:
    lines = tuple(lines)
    depth = 0
    opened = False
    for index in range(max(0, start - 1), len(lines)):
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", lines[index])
        depth += code.count("{")
        opened = opened or "{" in code
        depth -= code.count("}")
        if opened and depth <= 0:
            return index + 1
    return len(lines)


def _compile_defines_for_file(
    compile_commands,
    source_file: str,
) -> tuple[frozenset[str], frozenset[str]]:
    if not compile_commands:
        return frozenset(), frozenset()
    path = Path(str(compile_commands))
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return frozenset(), frozenset()
    wanted = str(Path(source_file).resolve())
    entry = next(
        (
            item for item in entries
            if str(Path(str(item.get("file") or "")).resolve()) == wanted
        ),
        None,
    )
    if entry is None:
        return frozenset(), frozenset()
    arguments = entry.get("arguments")
    if not isinstance(arguments, list):
        try:
            arguments = shlex.split(str(entry.get("command") or ""))
        except ValueError:
            arguments = []
    defines: set[str] = set()
    undefines: set[str] = set()
    index = 0
    while index < len(arguments):
        argument = str(arguments[index])
        value = ""
        if argument == "-D" and index + 1 < len(arguments):
            index += 1
            value = str(arguments[index])
        elif argument.startswith("-D") and len(argument) > 2:
            value = argument[2:]
        if value:
            defines.add(value.split("=", 1)[0])
            index += 1
            continue
        if argument == "-U" and index + 1 < len(arguments):
            index += 1
            undefines.add(str(arguments[index]))
        elif argument.startswith("-U") and len(argument) > 2:
            undefines.add(argument[2:])
        index += 1
    return frozenset(defines - undefines), frozenset(undefines)


def _preprocessed_active_lines(
    lines: Iterable[str],
    defines: Iterable[str],
    undefines: Iterable[str] = (),
) -> tuple[str, ...]:
    defined = set(defines) - set(undefines)
    stack: list[tuple[bool, bool]] = []
    active = True
    result: list[str] = []
    for line in lines:
        directive = re.match(r"\s*#\s*(\w+)(.*)", line)
        if directive is not None:
            name = directive.group(1)
            argument = directive.group(2).strip()
            if name in {"ifdef", "ifndef"}:
                condition = argument.split()[0] in defined
                if name == "ifndef":
                    condition = not condition
                stack.append((active, condition))
                active = active and condition
            elif name == "if":
                macro = re.fullmatch(r"defined\s*\(?\s*(\w+)\s*\)?", argument)
                condition = bool(macro and macro.group(1) in defined)
                stack.append((active, condition))
                active = active and condition
            elif name == "else" and stack:
                parent, condition = stack[-1]
                stack[-1] = (parent, not condition)
                active = parent and not condition
            elif name == "endif" and stack:
                parent, _condition = stack.pop()
                active = parent
            continue
        if active:
            result.append(line)
    return tuple(result)


def instantiate_semantic_facts_for_path(
    facts: Iterable[SemanticFactIR],
    *,
    selection_id: str,
    witness_blocks_by_function: dict[str, tuple[int, ...]],
    witness_outcomes: dict[str, str],
    report_guards: dict[str, str] | None = None,
    context_functions: Iterable[str] = (),
    witness_lines_by_function: dict[str, tuple[int, ...]] | None = None,
    witness_line_status_by_function: (
        dict[str, dict[int, bool]] | None
    ) = None,
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Instantiate reusable facts for one selected path."""
    selected_functions = {
        _tail(function): function
        for function in (
            *witness_blocks_by_function,
            *tuple(context_functions),
        )
    }
    selected_guards = {
        **(report_guards or {}),
        **witness_outcomes,
    }
    active: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for index, fact in enumerate(facts, 1):
        reason = _inactive_reason(
            fact,
            selected_functions,
            selected_guards,
            witness_lines_by_function or {},
            witness_line_status_by_function or {},
        )
        row = {
            "constraint_id": f"{selection_id}:SF{index:03d}",
            "fact_id": fact.id,
            "kind": fact.effect_type,
            "scope": fact.scope,
            "function_name": fact.function_name,
            "file": fact.source_location.rsplit(":", 1)[0],
            "line": fact.line,
            "expression": fact.expression,
            "target": fact.target,
            "pre_state": fact.pre_state,
            "post_state": fact.post_state,
            "guard": fact.guard,
            "certainty": fact.certainty,
            "validation_status": fact.validation_status,
            "related_variables": list(fact.related_variables),
            "bug_relevance": fact.bug_relevance,
            "path_guard_contract": bool(
                fact.metadata.get("path_guard_contract")
            ),
            "folded_contract": bool(
                fact.metadata.get("folded_contract")
            ),
            "memory_access": fact.memory_access,
            "memory_reads": list(fact.memory_reads),
            "memory_writes": list(fact.memory_writes),
            "memory_state": fact.memory_state,
            "memory_accesses": [
                access.to_dict() for access in fact.memory_accesses
            ],
            "summary": {
                "effect_type": fact.effect_type,
                "source_fact_ids": list(fact.source_fact_ids),
                "memory_access": fact.memory_access,
                "memory_reads": list(fact.memory_reads),
                "memory_writes": list(fact.memory_writes),
                "memory_state": fact.memory_state,
                "memory_accesses": [
                    access.to_dict() for access in fact.memory_accesses
                ],
                **dict(fact.metadata),
            },
            "confidence": (
                "candidate"
                if fact.certainty == "possible"
                else "unknown"
                if fact.certainty == "unknown"
                else "definite"
            ),
            "path_related": True,
        }
        if reason:
            rejected.append({
                "fact_id": fact.id,
                "reason": reason,
            })
        else:
            active.append(row)
    return tuple(active), tuple(rejected)


def _facts_from_state_transitions(
    transitions: Iterable,
    path_constraints: Iterable,
    recovery: SemanticConstraintRecovery | None,
    *,
    trace: TraceExecution | None = None,
) -> tuple[list[SemanticFactIR], list[dict[str, Any]]]:
    relevant = set()
    if recovery is not None:
        relevant.update(
            _normalise(variable.variable)
            for variable in recovery.dependency_set.variables
        )
    path_constraint_rows = tuple(path_constraints)
    branch_constraints = {
        (
            transition.function_name,
            transition.line,
            transition.region_index,
        ): transition
        for transition in path_constraint_rows
        if transition.condition
    }
    branch_constraints_by_location: dict[
        tuple[str, int], list[Any],
    ] = {}
    for constraint in path_constraint_rows:
        if constraint.condition:
            branch_constraints_by_location.setdefault(
                (constraint.function_name, constraint.line),
                [],
            ).append(constraint)
    execution_scope = _execution_prefix_scope(trace)
    result: list[SemanticFactIR] = []
    rejected: list[dict[str, Any]] = []
    for transition in transitions:
        inactive_reason = _transition_prefix_rejection(
            transition,
            execution_scope,
        )
        if inactive_reason:
            rejected.append({
                "fact_id": transition.transition_id,
                "reason": inactive_reason,
                "function_name": transition.function_name,
                "line": transition.line,
            })
            continue
        expression = transition.expression or transition.value
        effect_type = {
            "write": "value_assignment",
            "call": "function_call",
            "return": "function_return",
        }.get(transition.kind, "value_assignment")
        target = transition.subject
        metadata: dict[str, Any] = {
            "branch_induced": transition.branch_induced,
            "value": transition.value,
            "region_index": transition.region_index,
            "report_event_number": transition.report_event_number,
            "block_position": transition.block_position,
            "node_position": transition.node_position,
            "caller_function": transition.caller_function,
            "call_line": transition.call_line,
            "source_expression": transition.expression,
            "invocation_id": transition.invocation_id,
            "pre_state": transition.pre_state,
            "post_state": transition.post_state,
            "subject_version": transition.subject_version,
            "null_dereference": transition.null_dereference,
            "null_pointer": transition.null_pointer,
            "null_pointer_version": transition.null_pointer_version,
            "sequence_index": transition.sequence_index,
        }
        evidence_type = (
            "pdg_assignment"
            if transition.kind == "write" else
            "pdg_call"
            if transition.kind == "call" else
            "pdg_return"
        )
        branch_constraint = branch_constraints.get((
            transition.function_name,
            transition.line,
            transition.region_index,
        ))
        if branch_constraint is None:
            candidates = branch_constraints_by_location.get((
                transition.function_name,
                transition.line,
            ), ())
            if len(candidates) == 1:
                branch_constraint = candidates[0]
        if (
            transition.kind == "call"
            and _looks_like_constructor_initializer(
                transition.function_name,
                transition.subject,
                expression,
            )
        ):
            effect_type = "value_assignment"
            evidence_type = "ast_constructor_initializer"
            target = f"this.{transition.subject}"
            expression = _constructor_initializer_value(
                transition.subject,
                expression,
            )
        elif (
            transition.kind == "call"
            and branch_constraint is not None
            and _looks_like_predicate(branch_constraint.condition)
        ):
            effect_type = "value_constraint"
            evidence_type = "pdg_control_predicate"
            target = _predicate_target(branch_constraint.condition)
            expression = branch_constraint.condition
            metadata.update({
                "branch_condition": branch_constraint.condition,
                "branch_constraint_id": branch_constraint.constraint_id,
            })
        elif transition.kind == "call":
            call = _call_shape(expression)
            candidate = _accepted_call_candidate(
                execution_scope,
                transition,
            )
            if candidate is not None:
                actuals = tuple(
                    str(item) for item in candidate.get("actual_params") or ()
                )
                callee = str(candidate.get("callee") or "")
                if (not call or expression.strip() == ";") and callee:
                    expression = f"{callee}({', '.join(actuals)})"
                metadata.update({
                    "call_candidate_id": candidate.get("candidate_id"),
                    "execution_certainty": candidate.get(
                        "execution_certainty"
                    ),
                    "actual_params": list(actuals),
                })
            if call is not None:
                target = call["callee"]
                metadata.update(call)
        elif (
            transition.kind != "return"
            and "." not in target
            and target
            and not target.startswith("call:")
            and _is_member_style_name(target)
        ):
            target = f"this.{target}"
        if target.startswith("call:"):
            target = target.removeprefix("call:")
        transition_certainty = (
            "possible"
            if transition.confidence == "conservative"
            else "definite"
        )
        fact = SemanticFactIR(
            id="pending",
            effect_type=effect_type,
            target=target,
            expression=(
                expression
                if transition.kind == "call"
                else transition.value or expression
            ),
            pre_state=None,
            post_state=None,
            guard=(
                branch_constraint.constraint_id
                if branch_constraint is not None
                else ",".join(transition.guard_constraint_ids)
                if transition.guard_constraint_ids
                else "path"
            ),
            scope=_scope_for_target(target),
            source_location=f"{transition.file}:{transition.line}",
            evidence_type=evidence_type,
            certainty=transition_certainty,
            validation_status=(
                "verified"
                if transition_certainty == "definite"
                else "partially_verified"
            ),
            related_variables=tuple(sorted(_identifiers(
                f"{target} {expression}"
            ))),
            bug_relevance=(
                "direct"
                if any(_matches(target, variable) for variable in relevant)
                else "context"
                if relevant else "unclassified"
            ),
            function_name=transition.function_name,
            line=transition.line,
            call_depth=transition.call_depth,
            source_fact_ids=(transition.transition_id,),
            metadata=metadata,
        )
        result.append(_with_memory_semantics(fact))
    return result, rejected


def _facts_from_recovery(
    recovery: SemanticConstraintRecovery,
) -> list[SemanticFactIR]:
    result: list[SemanticFactIR] = []
    for fact in recovery.fact_set.facts:
        effect_type = {
            "value_domain": "value_constraint",
            "numeric_relation": "value_constraint",
            "nullability": "value_constraint",
            "implication": "value_constraint",
            "state_effect": "value_assignment",
            "call_effect": "memory_effect",
            "memory_effect": "memory_effect",
            "alias": "alias_effect",
            "lifecycle": "object_lifecycle",
            "call_contract": "function_call_contract",
            "guard_effect": "control_effect",
            "return_contract": "function_return",
            "temporal": "temporal_order",
            "object_invariant": "object_invariant",
        }.get(fact.kind)
        if effect_type is None:
            continue
        target = fact.subject
        expression = fact.expression or fact.predicate
        payload = dict(fact.payload)
        if fact.kind in {"call_contract", "call_effect", "memory_effect"}:
            call = _call_shape(expression)
            if call is not None:
                target = _normalize_contract_callee(
                    fact.function_name,
                    target,
                    expression,
                    call["callee"],
                )
                payload.update({
                    key: value
                    for key, value in call.items()
                    if key not in payload
                })
                payload["callee"] = target
        if (
            effect_type == "function_call_contract"
            and payload.get("external_contract")
            and payload.get("return_expression")
        ):
            expression = (
                f"{target} returns {payload['return_expression']}"
            )
        if expression.strip() == ";" and payload.get("callee"):
            inputs = tuple(
                str(item) for item in payload.get("inputs") or ()
            )
            expression = f"{payload['callee']}({', '.join(inputs)})"
        if (
            effect_type == "memory_effect"
            and payload.get("effect") == "may_write_through_call"
            and not _call_has_proven_write_argument(target, expression)
            and not _looks_like_constructor_initializer(
                fact.function_name,
                target,
                expression,
            )
        ):
            call = _call_shape(expression)
            if call is not None:
                payload["original_effect_type"] = effect_type
                payload["effect"] = "call_without_proven_write"
                effect_type = "function_call"
                target = call["callee"]
        contract_certainty = str(payload.get("certainty") or "")
        certainty = (
            "definite"
            if (
                payload.get("external_contract")
                and contract_certainty == "definite"
                and not payload.get("llm_inferred")
            )
            else "possible"
            if (
                payload.get("external_contract")
                and contract_certainty in {"definite", "possible"}
            )
            else "unknown"
            if contract_certainty == "unknown"
            else "possible"
            if contract_certainty == "possible"
            else "unknown"
            if fact.confidence in {"unknown", "candidate"}
            else "possible"
            if effect_type in {"memory_effect", "alias_effect"}
            else "definite"
        )
        fact = SemanticFactIR(
            id="pending",
            effect_type=effect_type,
            target=(
                _memory_target_from_payload(payload, target)
                if effect_type == "memory_effect" else target
            ),
            expression=expression,
            pre_state=None,
            post_state=None,
            guard=fact.condition or "path",
            scope=(
                "global" if not fact.function_name else
                _scope_for_target(target)
            ),
            source_location=f"{fact.file}:{fact.line}",
            evidence_type=f"{fact.provenance}:{fact.kind}",
            certainty=certainty,
            validation_status={
                "unknown": "unverified",
                "possible": "partially_verified",
                "definite": "verified",
            }[certainty],
            related_variables=_identifiers(
                f"{target} {expression}"
            ),
            bug_relevance="direct" if fact.line > 0 else "context",
            function_name=fact.function_name,
            line=fact.line,
            source_fact_ids=(fact.fact_id,),
            metadata=payload,
        )
        result.append(_with_memory_semantics(fact))
    return result


def _memory_target_from_payload(
    payload: dict[str, Any],
    fallback: str,
) -> str:
    for key in ("memory_writes", "memory_reads"):
        values = payload.get(key)
        if not isinstance(values, list):
            continue
        for value in values:
            target = _normalise(str(value))
            if target:
                return target
    accesses = payload.get("memory_accesses")
    if isinstance(accesses, list):
        preferred = {"write", "initialize", "release", "read_write"}
        for wanted_write in (True, False):
            for item in accesses:
                if not isinstance(item, dict):
                    continue
                operation = str(item.get("operation") or "")
                if wanted_write != (operation in preferred):
                    continue
                target = _normalise(str(item.get("target") or ""))
                if target:
                    return target
    return fallback


def _facts_from_folded_contracts(
    trace: TraceExecution | None,
    path_constraints: Iterable,
    semantic_context,
) -> tuple[list[SemanticFactIR], list[str]]:
    """Project condition-embedded folded callees into path-local facts."""
    if trace is None or semantic_context is None:
        return [], []
    expansion = trace.graph_expansion or {}
    call_sites = tuple(expansion.get("call_sites") or ())
    contracts = {
        _tail(str(_context_value(contract, "function", ""))): contract
        for contract in (
            _context_value(semantic_context, "contracts", ()) or ()
        )
    }
    constraints = tuple(path_constraints)
    facts: list[SemanticFactIR] = []
    diagnostics: list[str] = []
    seen: set[tuple[str, int, str]] = set()
    for call in call_sites:
        if str(call.get("status") or "") != "folded_contract":
            continue
        caller = str(call.get("caller") or "")
        callee = str(
            call.get("resolved_function")
            or call.get("callee")
            or ""
        )
        line = int(call.get("line", 0) or 0)
        key = (caller, line, _tail(callee))
        if not callee or key in seen:
            continue
        seen.add(key)
        contract = contracts.get(_tail(callee))
        if contract is None:
            diagnostics.append(
                f"folded contract unavailable for {callee} at {caller}:{line}"
            )
            continue
        exits = tuple(
            _context_value(contract, "exits", ()) or ()
        )
        simple_exits = [
            exit_item for exit_item in exits
            if (
                _context_value(exit_item, "exit_kind", "") == "return"
                and not _context_value(exit_item, "guard", None)
                and not _context_value(exit_item, "effects", ())
            )
        ]
        if len(simple_exits) != 1:
            diagnostics.append(
                f"folded contract for {callee} is not a simple return"
            )
            continue
        return_expr = str(
            _context_value(simple_exits[0], "return_expr", "") or ""
        ).strip()
        return_expr = re.sub(
            r"^\s*return\s+",
            "",
            return_expr,
        ).rstrip("; ")
        if not return_expr:
            diagnostics.append(
                f"folded contract for {callee} has no return expression"
            )
            continue
        evidence = tuple(
            _context_value(contract, "evidence", ()) or ()
        )
        evidence_ids = tuple(
            str(value)
            for value in (
                _context_value(contract, "evidence_ids", ()) or ()
            )
        )
        source_file = ""
        source_line = 0
        if evidence:
            source = _context_value(evidence[0], "source", {})
            source_file = str(_context_value(source, "file", "") or "")
            source_line = int(_context_value(source, "line", 0) or 0)
        guard = _call_guard_id(constraints, caller, line)
        facts.append(SemanticFactIR(
            id="pending",
            effect_type="function_return",
            target=callee,
            expression=return_expr,
            pre_state=None,
            post_state=None,
            guard=guard,
            scope="local",
            source_location=(
                f"{source_file}:{source_line}"
                if source_file and source_line else
                f"{call.get('file') or ''}:{line}"
            ),
            evidence_type="folded_condition_call_contract",
            certainty="definite",
            validation_status="verified",
            related_variables=tuple(dict.fromkeys((
                *_identifiers(callee),
                *_identifiers(return_expr),
            ))),
            bug_relevance="context",
            function_name=caller,
            line=line,
            call_depth=int(call.get("depth", 0) or 0),
            source_fact_ids=evidence_ids or (
                f"folded:{caller}:{line}:{callee}",
            ),
            metadata={
                "folded_contract": True,
                "path_guard_contract": True,
                "callee": callee,
                "caller_function": caller,
                "call_line": line,
                "contract_id": str(
                    _context_value(contract, "contract_id", "") or ""
                ),
                "callee_source_file": source_file,
                "callee_source_line": source_line,
                "execution_certainty": "condition_guarded",
            },
        ))
    return facts, diagnostics


def _call_guard_id(
    constraints: Iterable,
    function_name: str,
    line: int,
) -> str:
    for constraint in constraints:
        if (
            _same_function(str(getattr(constraint, "function_name", "") or ""),
                           function_name)
            and int(getattr(constraint, "line", 0) or 0) == line
        ):
            return str(getattr(constraint, "constraint_id", "") or "path")
    return "path"


def _context_value(value, key: str, default):
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _normalize_facts(
    facts: Iterable[SemanticFactIR],
) -> tuple[list[SemanticFactIR], list[dict[str, Any]], list[str]]:
    rejected: list[dict[str, Any]] = []
    diagnostics: list[str] = []
    definite_assignments = [
        (fact.function_name, fact.target, fact.line)
        for fact in facts
        if fact.effect_type == "value_assignment"
        and fact.certainty == "definite"
    ]
    filtered: list[SemanticFactIR] = []
    for fact in facts:
        fact = _with_memory_semantics(fact)
        if fact.effect_type not in EFFECT_TYPES:
            rejected.append({"fact_id": fact.id, "reason": "unknown effect type"})
            continue
        if not fact.target or not fact.expression:
            rejected.append({"fact_id": fact.id, "reason": "empty target/expression"})
            continue
        if (
            fact.effect_type in {
                "value_assignment",
                "memory_effect",
                "object_lifecycle",
            }
            and any(token in fact.target for token in ("{", "}", ";"))
        ):
            rejected.append({
                "fact_id": fact.id,
                "reason": "non-lvalue state target",
            })
            continue
        if fact.effect_type == "temporal_order":
            before, after = _temporal_endpoints(fact.expression)
            if before and after and _normalise(before) == _normalise(after):
                rejected.append({
                    "fact_id": fact.id,
                    "reason": "trivial temporal self ordering",
                })
                continue
        if (
            fact.effect_type == "memory_effect"
            and fact.certainty == "possible"
            and any(
                _matches(fact.target, target)
                and _normalise(fact.function_name) == _normalise(function)
                and fact.line == line
                for function, target, line in definite_assignments
            )
        ):
            rejected.append({
                "fact_id": fact.id,
                "reason": "superseded by definite assignment",
            })
            continue
        if (
            fact.effect_type == "memory_effect"
            and not fact.memory_accesses
        ):
            rejected.append({
                "fact_id": fact.id,
                "reason": "memory effect lacks explicit memory access",
            })
            continue
        filtered.append(fact)

    deduped: dict[tuple, SemanticFactIR] = {}
    for fact in filtered:
        key = (
            fact.effect_type,
            fact.function_name,
            fact.target,
            fact.expression,
            fact.guard,
            fact.line,
            tuple(
                (
                    access.operation,
                    access.target,
                    access.source,
                    access.length,
                )
                for access in fact.memory_accesses
            ),
            fact.memory_state,
        )
        existing = deduped.get(key)
        if existing is None:
            deduped[key] = fact
            continue
        deduped[key] = replace(
            existing,
            source_fact_ids=tuple(dict.fromkeys(
                (*existing.source_fact_ids, *fact.source_fact_ids)
            )),
            certainty=_stronger_certainty(
                existing.certainty,
                fact.certainty,
            ),
        )

    versioned = _assign_ssa_versions(deduped.values())
    diagnostics.append(
        f"normalized {len(versioned)} semantic fact(s); "
        f"rejected {len(rejected)}"
    )
    return versioned, rejected, diagnostics


@dataclass(frozen=True)
class _ExecutionPrefixScope:
    region_end_lines: dict[int, int]
    terminal_call_lines: dict[str, int]
    accepted_calls_by_node: dict[tuple[str, int, str], dict[str, Any]]
    accepted_calls_by_location: dict[
        tuple[str, int], tuple[dict[str, Any], ...],
    ]


def _execution_prefix_scope(
    trace: TraceExecution | None,
) -> _ExecutionPrefixScope | None:
    if trace is None:
        return None
    region_end_lines = {
        index: region.trace_end_line
        for index, region in enumerate(trace.regions)
        if region.trace_end_line > 0
    }
    terminal_calls: dict[str, int] = {}
    connectivity = trace.connectivity or {}
    links = tuple(connectivity.get("anchor_links") or ())
    accepted_calls = tuple(
        item
        for item in connectivity.get("call_candidates") or ()
        if (
            isinstance(item, dict)
            and item.get("status") == "accepted"
        )
    )
    accepted_by_node = {
        (
            _function_key(str(item.get("caller") or "")),
            int(item.get("line", 0) or 0),
            str(item.get("pdg_node_id") or ""),
        ): item
        for item in accepted_calls
        if item.get("pdg_node_id")
    }
    accepted_by_location_lists: dict[
        tuple[str, int], list[dict[str, Any]],
    ] = {}
    for item in accepted_calls:
        accepted_by_location_lists.setdefault((
            _function_key(str(item.get("caller") or "")),
            int(item.get("line", 0) or 0),
        ), []).append(item)
    for link in links:
        if not isinstance(link, dict) or link.get("kind") != "call_transition":
            continue
        caller = str(link.get("source_function") or "")
        callee = str(link.get("target_function") or "")
        target_event = int(link.get("target_event", 0) or 0)
        returned = any(
            isinstance(candidate, dict)
            and candidate.get("kind") == "return_transition"
            and _same_function(
                str(candidate.get("source_function") or ""),
                callee,
            )
            and _same_function(
                str(candidate.get("target_function") or ""),
                caller,
            )
            and int(candidate.get("source_event", 0) or 0) > target_event
            for candidate in links
        )
        if returned:
            continue
        line = int(link.get("source_line", 0) or 0)
        if caller and line > 0:
            key = _function_key(caller)
            terminal_calls[key] = min(
                terminal_calls.get(key, line),
                line,
            )
    return _ExecutionPrefixScope(
        region_end_lines=region_end_lines,
        terminal_call_lines=terminal_calls,
        accepted_calls_by_node=accepted_by_node,
        accepted_calls_by_location={
            key: tuple(values)
            for key, values in accepted_by_location_lists.items()
        },
    )


def _accepted_call_candidate(
    scope: _ExecutionPrefixScope | None,
    transition,
) -> dict[str, Any] | None:
    if scope is None:
        return None
    key = (
        _function_key(transition.function_name),
        transition.line,
        transition.node_id,
    )
    exact = scope.accepted_calls_by_node.get(key)
    if exact is not None:
        return exact
    candidates = scope.accepted_calls_by_location.get(key[:2], ())
    return candidates[0] if len(candidates) == 1 else None


def _transition_prefix_rejection(
    transition,
    scope: _ExecutionPrefixScope | None,
) -> str:
    if scope is None:
        return ""
    end_line = scope.region_end_lines.get(transition.region_index)
    if end_line is not None and transition.line > end_line:
        return "state transition is after the report trace cutoff"
    terminal_line = scope.terminal_call_lines.get(
        _function_key(transition.function_name)
    )
    if terminal_line is not None and (
        transition.line > terminal_line
        or (
            transition.kind == "return"
            and transition.line == terminal_line
        )
    ):
        return "state transition follows a call that did not return"
    return ""


def _assign_ssa_versions(
    facts: Iterable[SemanticFactIR],
) -> list[SemanticFactIR]:
    ordered = sorted(facts, key=_fact_execution_order)
    versions: dict[tuple[str, str], str | None] = {}
    counters: dict[tuple[str, str], int] = {}
    result: list[SemanticFactIR] = []
    for index, fact in enumerate(ordered, 1):
        key = (fact.function_name, fact.target)
        previous = versions.get(key)
        is_state_effect = (
            fact.effect_type in {"value_assignment", "object_lifecycle"}
            or (
                fact.effect_type == "memory_effect"
                and bool(fact.memory_writes)
            )
        )
        post = None
        if is_state_effect:
            counters[key] = counters.get(key, 0) + 1
            post = _ssa_name(fact.target, counters[key])
        result.append(replace(
            fact,
            id=f"SF_{index:03d}",
            pre_state=previous if is_state_effect else None,
            post_state=post,
        ))
        if post:
            versions[key] = post
    return result


def _fact_execution_order(fact: SemanticFactIR) -> tuple:
    sequence_index = int(
        fact.metadata.get("sequence_index", -1) or -1
    )
    return (
        sequence_index if sequence_index >= 0 else 10**9,
        fact.function_name,
        fact.line,
        fact.call_depth,
        int(fact.metadata.get("block_position", -1) or -1),
        int(fact.metadata.get("node_position", -1) or -1),
        fact.target,
        fact.id,
    )


def _ssa_name(target: str, version: int) -> str:
    return f"{target.rstrip('_')}_{version}"


def _with_memory_semantics(fact: SemanticFactIR) -> SemanticFactIR:
    """Attach explicit memory operations to a semantic fact."""
    if fact.memory_accesses:
        return replace(
            fact,
            memory_state=_canonical_memory_state(
                fact.memory_state,
                fact.memory_accesses,
            ),
        )
    accesses, state = _declared_memory_semantics(fact)
    if not accesses:
        call = _call_shape(fact.expression)
        if call is not None:
            accesses, state = _call_memory_semantics(
                call,
                fact.expression,
                fact.certainty,
            )
    if not accesses:
        accesses, state = _expression_memory_semantics(fact)
    effect_type = fact.effect_type
    target = fact.target
    if (
        effect_type == "function_call"
        and accesses
    ):
        effect_type = "memory_effect"
        writes = tuple(
            access.target
            for access in accesses
            if access.operation in {"write", "read_write", "initialize"}
        )
        reads = tuple(
            access.target
            for access in accesses
            if access.operation in {"read", "read_write"}
        )
        if writes:
            target = writes[0]
        elif reads:
            target = reads[0]
    return replace(
        fact,
        effect_type=effect_type,
        target=target,
        memory_accesses=tuple(accesses),
        memory_state=_canonical_memory_state(
            state or fact.memory_state,
            accesses,
        ),
    )


def _declared_memory_semantics(
    fact: SemanticFactIR,
) -> tuple[tuple[MemoryAccess, ...], str | None]:
    """Read explicit memory metadata emitted by recovery or the LLM."""
    payload = {
        **dict(fact.metadata),
        **(
            dict(fact.metadata.get("summary"))
            if isinstance(fact.metadata.get("summary"), dict)
            else {}
        ),
    }
    result: list[MemoryAccess] = []
    raw_accesses = payload.get("memory_accesses")
    if isinstance(raw_accesses, (list, tuple)):
        for item in raw_accesses:
            if not isinstance(item, dict):
                continue
            operation = str(item.get("operation") or "").lower()
            target = str(item.get("target") or "").strip()
            if (
                operation not in MEMORY_ACCESS_OPERATIONS
                or not target
            ):
                continue
            result.append(MemoryAccess(
                operation=operation,
                target=_normalise(target),
                expression=fact.expression,
                source=_normalise(str(item.get("source") or "")),
                length=_normalise(str(item.get("length") or "")),
                certainty=str(
                    item.get("certainty") or fact.certainty
                ),
            ))

    reads = payload.get("memory_reads")
    writes = payload.get("memory_writes")
    if isinstance(reads, (list, tuple)):
        for target in reads:
            if str(target).strip():
                result.append(MemoryAccess(
                    operation="read",
                    target=_normalise(str(target)),
                    expression=fact.expression,
                    certainty=fact.certainty,
                ))
    if isinstance(writes, (list, tuple)):
        for target in writes:
            if str(target).strip():
                result.append(MemoryAccess(
                    operation="write",
                    target=_normalise(str(target)),
                    expression=fact.expression,
                    certainty=fact.certainty,
                ))

    effect = str(payload.get("effect") or "").lower()
    if (
        not result
        and fact.target
        and (
            _is_memory_write_effect(effect)
            or (
                fact.effect_type == "memory_effect"
                and effect == "may_write_through_call"
            )
        )
    ):
        operation = (
            "initialize"
            if "initialize" in effect
            else "write"
        )
        result.append(MemoryAccess(
            operation=operation,
            target=_normalise(fact.target),
            expression=fact.expression,
            certainty=fact.certainty,
        ))
    if (
        not result
        and fact.effect_type == "object_lifecycle"
        and payload.get("action") in {"free", "delete", "release"}
    ):
        result.append(MemoryAccess(
            operation="release",
            target=_normalise(fact.target),
            expression=fact.expression,
            certainty=fact.certainty,
        ))
    state = _canonical_memory_state(
        str(payload.get("memory_state") or "").strip() or None,
        result,
    )
    if state is None and result:
        state = _memory_state_for_accesses(result)
    return tuple(_deduplicate_memory_accesses(result)), state


def _is_memory_write_effect(effect: str) -> bool:
    normalized = effect.strip().lower().replace("-", "_").replace(" ", "_")
    return normalized in {
        "write",
        "may_write",
        "must_write",
        "mutate",
        "may_mutate",
        "must_mutate",
        "initialize",
        "may_initialize",
        "clear",
        "reset",
    }


def _call_memory_semantics(
    call: dict[str, Any],
    expression: str,
    certainty: str,
) -> tuple[tuple[MemoryAccess, ...], str | None]:
    callee = _tail(str(call.get("callee") or ""))
    arguments = tuple(str(item) for item in call.get("actual_params") or ())
    if not callee:
        return (), None

    def access(
        operation: str,
        target: str,
        *,
        source: str = "",
        length: str = "",
    ) -> MemoryAccess:
        return MemoryAccess(
            operation=operation,
            target=_normalise(_memory_target(target)),
            expression=expression,
            source=_normalise(source),
            length=_normalise(length),
            certainty=certainty,
        )

    def argument(index: int) -> str:
        return arguments[index] if index < len(arguments) else ""

    if callee in {"memcpy", "memmove"}:
        return (
            access("write", argument(0), length=argument(2)),
            access("read", argument(1), length=argument(2)),
            access("read", argument(2)),
        ), "partially_defined"
    if callee == "memset":
        return (
            access("write", argument(0), length=argument(2)),
            access("read", argument(1)),
            access("read", argument(2)),
        ), "partially_defined"
    if callee == "memcmp":
        return (
            access("read", argument(0), length=argument(2)),
            access("read", argument(1), length=argument(2)),
            access("read", argument(2)),
        ), "unchanged"
    if callee == "bzero":
        return (
            access("write", argument(0), length=argument(1)),
            access("read", argument(1)),
        ), "partially_defined"
    if callee == "explicit_bzero":
        return (
            access("write", argument(0), length=argument(1)),
            access("read", argument(1)),
        ), "defined_zero"
    if callee == "bcopy":
        return (
            access("read", argument(0), length=argument(2)),
            access("write", argument(1), length=argument(2)),
            access("read", argument(2)),
        ), "partially_defined"
    if callee in {"strcpy", "strncpy"}:
        length = argument(2) if callee == "strncpy" else ""
        accesses = [
            access("write", argument(0), length=length),
            access("read", argument(1), length=length),
        ]
        if length:
            accesses.append(access("read", length))
        return tuple(accesses), "partially_defined"
    if callee in {"strcat", "strncat"}:
        length = argument(2) if callee == "strncat" else ""
        accesses = [
            access("read_write", argument(0), length=length),
            access("read", argument(1), length=length),
        ]
        if length:
            accesses.append(access("read", length))
        return tuple(accesses), "partially_defined"
    if callee in {"strlen", "strcmp", "strncmp"}:
        accesses = [access("read", argument(0))]
        if callee in {"strcmp", "strncmp"}:
            accesses.append(access("read", argument(1)))
        if callee == "strncmp":
            accesses.append(access("read", argument(2)))
        return tuple(accesses), "unchanged"
    if callee in {"free", "cfree"}:
        return (
            access("release", argument(0)),
        ), "released"
    if callee == "getifaddrs":
        accesses = [
            access("write", argument(0)),
        ]
        assigned = str(call.get("assigned_target") or "")
        if assigned:
            accesses.append(access("write", assigned))
        return tuple(accesses), "partially_defined"
    return (), None


def _expression_memory_semantics(
    fact: SemanticFactIR,
) -> tuple[tuple[MemoryAccess, ...], str | None]:
    expression = fact.expression or ""
    source_expression = str(
        fact.metadata.get("source_expression") or expression
    )
    if fact.effect_type == "value_assignment":
        if _is_uninitialized_declaration(source_expression):
            return (), "uninitialized"
        rhs = _assignment_value(source_expression)
        accesses = [
            MemoryAccess(
                operation="write",
                target=_normalise(fact.target),
                expression=source_expression,
                certainty=fact.certainty,
            ),
        ]
        accesses.extend(
            MemoryAccess(
                operation="read",
                target=variable,
                expression=source_expression,
                certainty=fact.certainty,
            )
            for variable in _memory_variable_references(rhs)
            if _normalise(variable) != _normalise(fact.target)
        )
        return tuple(accesses), "defined"
    if fact.effect_type in {
        "value_constraint",
        "control_effect",
        "function_return",
    }:
        accesses = tuple(
            MemoryAccess(
                operation="read",
                target=variable,
                expression=expression,
                certainty=fact.certainty,
            )
            for variable in _memory_variable_references(expression)
        )
        return accesses, None
    if fact.effect_type == "object_lifecycle":
        action = str(fact.metadata.get("action") or "").lower()
        operation = (
            "release"
            if action in {"free", "delete", "release"}
            else "initialize"
        )
        return (
            MemoryAccess(
                operation=operation,
                target=_normalise(fact.target),
                expression=expression,
                certainty=fact.certainty,
            ),
        ), "released" if operation == "release" else "defined"
    return (), None


def _is_uninitialized_declaration(expression: str) -> bool:
    text = (expression or "").strip().rstrip(";")
    if not text or re.search(r"(?<![=!<>])=(?!=)", text):
        return False
    return bool(
        re.fullmatch(
            r"(?:const\s+)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*"
            r"(?:\s*<[^;]+>)?(?:\s*[*&])?\s+"
            r"[A-Za-z_]\w*(?:\s*\[[^\]]+\])?",
            text,
        )
    )


def _assignment_value(expression: str) -> str:
    match = re.search(r"(?<![=!<>])=(?!=)", expression or "")
    return expression[match.end():].strip() if match is not None else ""


def _memory_variable_references(expression: str) -> tuple[str, ...]:
    result: list[str] = []
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])([A-Za-z_]\w*"
        r"(?:(?:->|\.)[A-Za-z_]\w*)*)"
    )
    for match in pattern.finditer(expression or ""):
        token = match.group(1)
        tail = expression[match.end():].lstrip()
        if tail.startswith("("):
            receiver = re.split(r"->|\.", token)[:-1]
            if not receiver:
                continue
            token = receiver[0]
        if tail.startswith("::"):
            continue
        if token.lower() in {
            "if", "else", "for", "while", "switch", "case", "return",
            "true", "false", "null", "nullptr", "const", "static_cast",
            "reinterpret_cast", "const_cast", "dynamic_cast", "sizeof",
            "decltype", "alignof", "new", "delete", "this",
        }:
            continue
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", token):
            continue
        if expression[max(0, match.start() - 2):match.start()] == "::":
            continue
        normalized = _normalise(token)
        if normalized and normalized not in result:
            result.append(normalized)
    return tuple(result)


def _memory_target(value: str) -> str:
    text = (value or "").strip()
    while text.startswith(("&", "*")):
        text = text[1:].lstrip()
    return text


def _memory_state_for_accesses(
    accesses: Iterable[MemoryAccess],
) -> str | None:
    operations = {access.operation for access in accesses}
    if "release" in operations:
        return "released"
    if operations & {"write", "read_write", "initialize"}:
        return "partially_defined"
    if "read" in operations:
        return "unchanged"
    return None


def _canonical_memory_state(
    value: Any,
    accesses: Iterable[MemoryAccess] = (),
) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text in MEMORY_STATES:
        return text
    if any(token in text for token in ("released", "freed", "deleted")):
        return "released"
    if any(token in text for token in (
        "uninitialized",
        "uninitialised",
        "undefined",
        "indeterminate",
        "garbage",
    )):
        return "uninitialized"
    if any(token in text for token in (
        "partially",
        "partial",
        "range",
        "only that",
        "only",
        "remainder",
        "bytes written",
    )):
        return "partially_defined"
    if any(token in text for token in (
        "possibly",
        "potential",
        "may contain",
        "may be",
    )):
        return "possibly_defined"
    if any(token in text for token in (
        "read-only",
        "read only",
        "unchanged",
        "does not write",
        "do not write",
        "no write",
    )):
        return "unchanged"
    if any(token in text for token in (
        "defined",
        "initialized",
        "initialised",
        "written",
        "assigned",
    )):
        return "defined"
    return _memory_state_for_accesses(accesses) or "unknown"


def _deduplicate_memory_accesses(
    accesses: Iterable[MemoryAccess],
) -> tuple[MemoryAccess, ...]:
    result: dict[tuple[str, str, str, str], MemoryAccess] = {}
    for access in accesses:
        target = _normalise(access.target)
        if not target:
            continue
        key = (
            access.operation,
            target,
            _normalise(access.source),
            _normalise(access.length),
        )
        result[key] = replace(access, target=target)
    return tuple(result.values())


def _inactive_reason(
    fact: SemanticFactIR,
    selected_functions: dict[str, str],
    selected_guards: dict[str, str],
    witness_lines_by_function: dict[str, tuple[int, ...]],
    witness_line_status_by_function: dict[str, dict[int, bool]],
) -> str:
    if fact.function_name:
        selected = selected_functions.get(_tail(fact.function_name))
        if selected is None:
            return "fact function is absent from selected path"
        line_status = witness_line_status_by_function.get(selected, {})
        if fact.line in line_status and not line_status[fact.line]:
            return "fact block is absent from selected path"
        witness_lines = set(
            witness_lines_by_function.get(selected, ())
        )
        if witness_lines and fact.line not in line_status:
            fact_lines = {
                fact.line,
                *(
                    int(item.get("line", 0) or 0)
                    for item in (
                        fact.metadata.get("callsites")
                        if isinstance(
                            fact.metadata.get("callsites"),
                            list,
                        ) else ()
                    )
                    if isinstance(item, dict)
                    and _tail(str(item.get("function_name") or ""))
                    == _tail(fact.function_name)
                ),
            }
            fact_lines.discard(0)
            if fact_lines and not witness_lines.intersection(fact_lines):
                return "fact line is absent from selected path"
    for guard_id, outcome in selected_guards.items():
        if guard_id in fact.guard:
            if outcome == "N":
                return "fact guard is not executed on selected path"
    return ""


def _stronger_certainty(left: str, right: str) -> str:
    rank = {"unknown": 0, "possible": 1, "definite": 2}
    return left if rank.get(left, -1) >= rank.get(right, -1) else right


def _looks_like_predicate(expression: str) -> bool:
    return bool(re.search(
        r"(?:==|!=|<=|>=|<|>|&&|\|\|)",
        expression or "",
    ))


def _predicate_target(expression: str) -> str:
    match = re.match(
        r"\s*(.*?)\s*(?<!-)(?:==|!=|<=|>=|<|>|&&|\|\|)",
        expression or "",
    )
    return match.group(1).strip() if match is not None else expression.strip()


def _call_shape(expression: str) -> dict[str, Any] | None:
    text = (expression or "").strip()
    pattern = re.compile(
        r"(?P<callee>[A-Za-z_]\w*(?:(?:::|->|\.)[A-Za-z_]\w*)*)\s*\("
    )
    candidates: list[tuple[int, re.Match[str]]] = []
    for match in pattern.finditer(text):
        candidates.append((_paren_depth(text, match.start()), match))
    if not candidates:
        return None
    minimum_depth = min(depth for depth, _ in candidates)
    _, selected = [
        candidate for candidate in candidates
        if candidate[0] == minimum_depth
    ][-1]
    close = _matching_parenthesis(text, selected.end() - 1)
    actual_text = (
        text[selected.end():close]
        if close is not None else ""
    )
    callee = selected.group("callee")
    declaration = re.search(
        r"(?P<type>[A-Za-z_]\w*(?:::[A-Za-z_]\w*)+)"
        rf"\s+{re.escape(callee)}\s*\(",
        text,
    )
    if declaration is not None:
        callee = declaration.group("type")
    prefix = text[:selected.start()].rstrip()
    receiver = ""
    if prefix.endswith(("->", ".")):
        receiver = _receiver_before(prefix[:-2])
    assigned_target = ""
    assignment = re.search(
        r"(?P<target>[A-Za-z_]\w*(?:(?:::|->|\.)[A-Za-z_]\w*)*)"
        r"\s*=\s*[^=]*$",
        text[:selected.start()],
    )
    if assignment is not None:
        assigned_target = assignment.group("target")
    return {
        "callee": callee,
        "receiver": receiver,
        "actual_params": _split_arguments(actual_text),
        "assigned_target": assigned_target,
    }


def _paren_depth(text: str, end: int) -> int:
    depth = 0
    for char in text[:end]:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
    return depth


def _matching_parenthesis(text: str, start: int) -> int | None:
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _split_arguments(text: str) -> list[str]:
    if not text.strip():
        return []
    result: list[str] = []
    start = 0
    depths = {"(": 0, "[": 0, "{": 0, "<": 0}
    pairs = {")": "(", "]": "[", "}": "{", ">": "<"}
    quote = ""
    escaped = False
    for index, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
        elif char in depths:
            depths[char] += 1
        elif char in pairs:
            opener = pairs[char]
            depths[opener] = max(0, depths[opener] - 1)
        elif char == "," and not any(depths.values()):
            result.append(text[start:index].strip())
            start = index + 1
    result.append(text[start:].strip())
    return [item for item in result if item]


def _receiver_before(prefix: str) -> str:
    match = re.search(
        r"([A-Za-z_]\w*(?:(?:::|->|\.)[A-Za-z_]\w*|\([^()]*\))*)$",
        prefix.strip(),
    )
    return match.group(1) if match is not None else prefix.strip()


def _normalize_contract_callee(
    function_name: str,
    target: str,
    expression: str,
    parsed_callee: str,
) -> str:
    current_owner = function_name.replace("->", "::").rsplit("::", 1)
    target_owner = target.replace("->", "::").rsplit("::", 1)
    if len(target_owner) != 2 or len(current_owner) != 2:
        return target
    if _tail(target_owner[1]) != _tail(parsed_callee):
        return target
    unqualified = re.search(
        rf"(?<![\w:]){re.escape(_tail(parsed_callee))}\s*\(",
        expression or "",
    )
    if unqualified is None:
        return target
    if not current_owner[0].startswith(target_owner[0] + "::"):
        return target
    return f"{current_owner[0]}::{_tail(parsed_callee)}"


def _call_has_proven_write_argument(target: str, expression: str) -> bool:
    call = _call_shape(expression)
    if call is None:
        return False
    wanted = _normalise(target)
    for argument in call["actual_params"]:
        normalized = _normalise(argument)
        if normalized in {wanted, f"&{wanted}", f"*{wanted}"}:
            return True
    return bool(re.search(
        rf"(?<![\w.]){re.escape(target)}\s*(?:=|->)",
        expression or "",
    ))


def _looks_like_constructor_initializer(
    function_name: str,
    target: str,
    expression: str,
) -> bool:
    classes = function_name.replace("->", "::").split("::")
    constructor = (
        len(classes) >= 2
        and classes[-1] == classes[-2]
    )
    return bool(
        constructor
        and target
        and re.match(rf"\s*{re.escape(_tail(target))}\s*\(", expression)
    )


def _constructor_initializer_value(target: str, expression: str) -> str:
    call = _call_shape(expression)
    if (
        call is not None
        and _tail(call["callee"]) == _tail(target)
        and call["actual_params"]
    ):
        return ", ".join(call["actual_params"])
    return expression


def _is_member_style_name(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_]\w*_", value))


def _scope_for_target(target: str) -> str:
    if target.startswith("this.") or "->" in target or (
        "." in target and not target.startswith("call:")
    ):
        return "object"
    return "local"


def _temporal_endpoints(expression: str) -> tuple[str, str]:
    match = re.fullmatch(r"\s*(.*?)\s+before\s+(.*?)\s*", expression or "")
    return (match.group(1), match.group(2)) if match else ("", "")


def _identifiers(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        token
        for token in re.findall(r"[A-Za-z_]\w*(?:(?:->|\.)[A-Za-z_]\w*)*", value or "")
        if token not in {"if", "else", "true", "false", "null", "nullptr"}
    ))


def _normalise(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def _matches(left: str, right: str) -> bool:
    a, b = _normalise(left), _normalise(right)
    return bool(a and b and (
        a == b or a.endswith("." + b) or a.endswith("->" + b)
        or b.endswith("." + a) or b.endswith("->" + a)
    ))


def _tail(value: str) -> str:
    text = (value or "").replace("->", "::").replace(".", "::")
    return text.rsplit("::", 1)[-1].split("<", 1)[0]


def _same_function(left: str, right: str) -> bool:
    a = _function_key(left)
    b = _function_key(right)
    if not a or not b:
        return False
    return a == b or (
        ("::" not in a or "::" not in b)
        and _tail(a) == _tail(b)
    )


def _function_key(value: str) -> str:
    return re.sub(r"\s+", "", (value or "").replace("->", "::"))


__all__ = [
    "EFFECT_TYPES",
    "MEMORY_ACCESS_OPERATIONS",
    "MEMORY_STATES",
    "MemoryAccess",
    "SemanticFactIR",
    "SemanticFactIRSet",
    "build_semantic_fact_ir",
    "instantiate_semantic_facts_for_path",
]
