"""Global consistency solver for the Stage 4 execution constraint sequence."""

from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace
from dataclasses import dataclass, field
from typing import Any

from constraints.report_bundle import (
    GlobalConstraintBundle,
    build_global_constraint_bundle,
    render_bundle,
)
from pipeline.execution_constraints import (
    ConstraintConflict,
    ConstraintRepresentation,
)
from pipeline.llm_constraint_solver import solve_stage7_path_constraints
from pipeline.trace_render import render_trace_execution
from report.models import code_model_of
from validation.entry_state import detect_fabricated_entry_state
from validation.report_consistency import detect_report_contradictions

logger = logging.getLogger(__name__)

_SIMPLE_VALUE_RE = re.compile(
    r"^\s*(?:true|false|null|nullptr|-?\d+(?:\.\d+)?|"
    r'"(?:[^"\\]|\\.)*")\s*$',
    re.IGNORECASE,
)
_SIMPLE_CONDITION_RE = re.compile(
    r"^\s*(?P<variable>[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*(?P<operator>==|!=|<=|>=|<|>)\s*(?P<value>[^&|]+?)\s*$"
)


@dataclass
class Stage4SolveResult:
    status: str = "unknown"
    contradictions: list[dict[str, Any]] = field(default_factory=list)
    derived_facts: list[dict[str, Any]] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)
    unresolved_constraint_ids: list[str] = field(default_factory=list)
    resolved_constraint_ids: list[str] = field(default_factory=list)
    reason: str = ""
    deterministic: bool = False
    bundle: dict[str, Any] | None = None
    votes: list[dict[str, Any]] = field(default_factory=list)
    vote_counts: dict[str, int] = field(default_factory=dict)
    vote_consensus: str = ""
    vote_reason: str = ""
    report_contradictions: list[Any] = field(default_factory=list)
    entry_finding: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "contradictions": list(self.contradictions),
            "derived_facts": list(self.derived_facts),
            "missing_information": list(self.missing_information),
            "unresolved_constraint_ids": list(
                self.unresolved_constraint_ids
            ),
            "resolved_constraint_ids": list(self.resolved_constraint_ids),
            "reason": self.reason,
            "deterministic": self.deterministic,
            "bundle": self.bundle,
            "votes": list(self.votes),
            "vote_counts": dict(self.vote_counts),
            "vote_consensus": self.vote_consensus,
            "vote_reason": self.vote_reason,
            "report_contradictions": [
                report_path_contradiction_payload(item)
                for item in self.report_contradictions
            ],
            "entry_finding": (
                entry_state_finding_payload(self.entry_finding)
                if self.entry_finding is not None else None
            ),
        }


def report_path_contradiction_payload(item) -> dict[str, Any]:
    """Serialize one Stage 4 report-path contradiction."""
    return {
        "decisive_fp": True,
        "reason": item.reason(),
        "condition": item.condition,
        "variables": list(item.variables),
        "first": {
            "line": item.first.line,
            "direction": item.first.direction,
            "event_number": item.first.event_number,
        },
        "second": {
            "line": item.second.line,
            "direction": item.second.direction,
            "event_number": item.second.event_number,
        },
        "function": item.first.function_name,
        "file": item.first.source_file,
    }


def entry_state_finding_payload(item) -> dict[str, Any]:
    """Serialize one Stage 4 fatal-guard entry-state finding."""
    return {
        "decisive_fp": True,
        "kind": item.kind,
        "reason": item.reason(),
        "function": item.function,
        "file": str(item.file),
        "parameter": item.parameter,
        "guard_macro": item.guard_macro,
        "guard_condition": item.guard_condition,
        "guard_line": item.guard_line,
        "guard_source": item.guard_source,
        "guard_semantics": item.guard_semantics,
        "assumption_event_number": item.assumption_event_number,
        "branch_event_number": item.branch_event_number,
        "deref_line": item.deref_line,
        "call_sites_in_project": item.call_sites,
        "call_site_samples": list(item.call_site_samples),
    }


class Stage4ConstraintSolver:
    """Check one report path as a single global constraint problem."""

    def __init__(
        self,
        analyzer,
        parsed_report,
        source_root,
        *,
        sdg=None,
        compile_commands=None,
        trace_execution=None,
        function_catalog=None,
        vote_count: int = 3,
    ) -> None:
        self.analyzer = analyzer
        self.parsed_report = parsed_report
        self.source_root = source_root
        self.sdg = sdg
        self.compile_commands = compile_commands
        self.trace_execution = trace_execution
        self.function_catalog = function_catalog
        self.vote_count = max(1, int(vote_count))

    def solve(
        self,
        representation: ConstraintRepresentation,
        *,
        project_constraints: str = "",
    ) -> Stage4SolveResult:
        bundle = build_global_constraint_bundle(
            self.parsed_report,
            self.source_root,
            sdg=self.sdg,
            compile_commands=self.compile_commands,
        )
        self.analyzer._global_constraint_bundle = bundle
        report_contradictions, entry_finding = self._run_special_checks(
            representation,
        )
        deterministic = self._deterministic_check(
            representation,
            bundle,
        )
        if deterministic.status in {"sat", "unsat"}:
            deterministic.bundle = bundle.to_dict()
            deterministic.report_contradictions = list(report_contradictions)
            deterministic.entry_finding = entry_finding
            return deterministic

        unresolved = self._unresolved_constraints(representation)
        known_ids = self._known_ids(representation, bundle)
        if self._provider_unavailable():
            return Stage4SolveResult(
                status="unknown",
                missing_information=[
                    "LLM constraint solver is unavailable",
                    *unresolved,
                ],
                unresolved_constraint_ids=unresolved,
                reason="constraint sequence was built but no solver is available",
                bundle=bundle.to_dict(),
            )

        prompt = self._prompt(
            representation,
            bundle,
            project_constraints,
            unresolved,
        )
        result = self._solve_with_votes(prompt, known_ids)
        result.bundle = bundle.to_dict()
        result.unresolved_constraint_ids = (
            unresolved if result.status == "unknown" else []
        )
        return result

    def _run_special_checks(
        self,
        representation: ConstraintRepresentation,
    ) -> tuple[list[Any], Any]:
        """Run deterministic Stage 4 checks before any LLM vote.

        The report-condition check consumes the constraint representation that
        Stage 4 already built.  The entry-state check proves that a reported
        null entry assumption cannot pass an always-compiled fatal guard.  Any
        finding is projected into ``ConstraintConflict`` so the existing global
        solver returns a deterministic ``unsat`` without calling the model.
        """
        try:
            report_contradictions = detect_report_contradictions(
                representation.path_constraints,
                self.parsed_report.path_events,
                source_root=str(self.source_root),
                model=code_model_of(
                    self.parsed_report,
                    str(self.source_root),
                ),
            )
        except Exception as exc:  # noqa: BLE001 - a check must fail closed
            logger.warning(
                "Stage 4 report-path contradiction check failed: %s",
                exc,
            )
            report_contradictions = []

        for contradiction in report_contradictions:
            basis = tuple(
                item.constraint_id
                for item in (contradiction.first, contradiction.second)
                if item.constraint_id
            )
            representation.conflicts.append(ConstraintConflict(
                subject=(
                    f"{contradiction.first.function_name}@"
                    f"{contradiction.first.line}"
                ),
                constraint_ids=basis,
                values=("true", "false"),
                reason=contradiction.reason(),
            ))

        try:
            entry_finding = detect_fabricated_entry_state(
                self.parsed_report,
                self.source_root,
            )
        except Exception as exc:  # noqa: BLE001 - a check must fail closed
            logger.warning(
                "Stage 4 entry-state check failed: %s",
                exc,
            )
            entry_finding = None

        if entry_finding is not None:
            representation.conflicts.append(ConstraintConflict(
                subject=(
                    f"entry:{entry_finding.function}:"
                    f"{entry_finding.parameter}"
                ),
                constraint_ids=(
                    f"report:event:{entry_finding.assumption_event_number}",
                    f"source:{entry_finding.file}:{entry_finding.guard_line}",
                ),
                values=("null", "requires_non_null"),
                reason=entry_finding.reason(),
            ))

        return report_contradictions, entry_finding

    def _solve_with_votes(
        self,
        prompt: str,
        known_ids: set[str],
    ) -> Stage4SolveResult:
        votes: list[Stage4SolveResult] = []
        for _index in range(self.vote_count):
            try:
                raw = self.analyzer._call_llm(
                    _SYSTEM_PROMPT,
                    prompt,
                    max_tokens=8192,
                )
                payload = self.analyzer._parse_json_response(
                    raw,
                    "stage4_constraint_solve",
                )
                votes.append(_validate_solution(payload, known_ids))
            except (RuntimeError, json.JSONDecodeError) as exc:
                votes.append(Stage4SolveResult(
                    status="unknown",
                    missing_information=[str(exc)],
                    reason="LLM constraint solve failed",
                ))
        return _merge_votes(votes)

    def _deterministic_check(
        self,
        representation: ConstraintRepresentation,
        bundle: GlobalConstraintBundle,
    ) -> Stage4SolveResult:
        contradictions: list[dict[str, Any]] = []
        for conflict in representation.conflicts:
            contradictions.append({
                "subject": conflict.subject,
                "values": list(conflict.values),
                "basis_ids": list(conflict.constraint_ids),
                "reason": conflict.reason,
            })
        contradictions.extend(_sequence_state_conflicts(representation))
        simple = self._simple_path_conflict(representation)
        if simple:
            contradictions.append(simple)
        if contradictions:
            return Stage4SolveResult(
                status="unsat",
                contradictions=contradictions,
                reason=contradictions[0]["reason"],
                deterministic=True,
            )
        if not representation.sequence:
            return Stage4SolveResult(
                status="unknown",
                missing_information=[
                    "no deterministic execution constraint sequence"
                ],
                reason="nothing to solve",
                deterministic=True,
            )
        if not bundle.facts and not bundle.effects:
            return Stage4SolveResult(
                status="unknown",
                missing_information=[
                    "no source or report facts accompany the trace sequence"
                ],
                reason="the sequence needs semantic interpretation",
                deterministic=True,
            )
        return Stage4SolveResult(
            status="unknown",
            missing_information=["semantic interpretation required"],
            reason="deterministic checks found no proof of inconsistency",
            deterministic=True,
        )

    @staticmethod
    def _simple_path_conflict(representation):
        path = SimpleNamespace(
            selection_id="stage4",
            path_constraints=(),
            reported_path_constraints=tuple(
                item.to_dict()
                for item in representation.path_constraints
            ),
            reported_state_transitions=tuple(
                item.to_dict()
                for item in representation.state_transitions
            ),
            semantic_constraints=(),
            witness_blocks_by_function={},
            source_lines_by_function={},
            source_context="",
            reported_constraint_context="",
        )
        solution = solve_stage7_path_constraints(
            path,
            None,
            None,
            None,
        )
        if solution.status != "unsat":
            return None
        return {
            "subject": "deterministic_path_formula",
            "values": ["unsat"],
            "basis_ids": list(solution.constraint_ids),
            "reason": solution.reason,
        }

    def _provider_unavailable(self) -> bool:
        return getattr(self.analyzer, "_provider", None) is None

    @staticmethod
    def _unresolved_constraints(
        representation: ConstraintRepresentation,
    ) -> list[str]:
        unresolved: list[str] = []
        for item in representation.path_constraints:
            if not item.enforceable:
                unresolved.append(item.constraint_id)
        unresolved.extend(
            representation.sequence_diagnostics
        )
        if len(representation.sequence) > 640:
            unresolved.append(
                "constraint sequence prompt was truncated at 640 steps"
            )
        return list(dict.fromkeys(unresolved))

    @staticmethod
    def _known_ids(
        representation: ConstraintRepresentation,
        bundle: GlobalConstraintBundle,
    ) -> set[str]:
        return {
            *(item.constraint_id for item in representation.path_constraints),
            *(item.transition_id for item in representation.state_transitions),
            *(item.fact_id for item in bundle.facts),
            *(item.effect_id for item in bundle.effects),
            *(item.evidence_id for item in bundle.evidence),
        }

    def _prompt(
        self,
        representation: ConstraintRepresentation,
        bundle: GlobalConstraintBundle,
        project_constraints: str,
        unresolved: list[str],
    ) -> str:
        metadata = self.parsed_report.metadata
        trace_text = _render_execution_trace(
            self.trace_execution,
            self.function_catalog,
        )
        return _PROMPT.format(
            bug_type=metadata.bug_type,
            bug_file=metadata.bug_file,
            bug_line=metadata.bug_line,
            bug_function=metadata.function_name,
            project_constraints=project_constraints
            or "(no project-wide constraints)",
            execution_trace=trace_text,
            path_conditions=_render_path_conditions(representation),
            state_constraints=_render_state_constraints(representation),
            structured_bundle=render_bundle(bundle),
            unresolved=", ".join(unresolved) or "(none)",
        )


def _sequence_state_conflicts(
    representation: ConstraintRepresentation,
) -> list[dict[str, Any]]:
    constraints = {
        item.constraint_id: item
        for item in representation.path_constraints
    }
    transitions = representation.state_transitions
    conflicts: list[dict[str, Any]] = []
    transitions_by_id = {
        item.transition_id: item for item in transitions
    }
    for step_index, step in enumerate(representation.sequence):
        constraint = constraints.get(step.step_id)
        if constraint is None or not constraint.enforceable:
            continue
        match = _SIMPLE_CONDITION_RE.match(constraint.condition)
        if match is None:
            continue
        variable = match.group("variable").replace(" ", "")
        operator = match.group("operator")
        value = match.group("value").strip()
        if constraint.value == "false":
            operator = {
                "==": "!=",
                "!=": "==",
                "<": ">=",
                "<=": ">",
                ">": "<=",
                ">=": "<",
            }.get(operator, "")
        if not operator:
            continue
        prior = [
            item for item in transitions
            if (
                item.subject == variable
                and item.region_index == constraint.region_index
                and item.block_position <= constraint.block_position
                and item.node_position < constraint.node_position
                and _SIMPLE_VALUE_RE.match(item.value)
            )
        ]
        if not prior:
            continue
        definition = max(
            prior,
            key=lambda item: (
                item.block_position,
                item.node_position,
                item.line,
            ),
        )
        definition_index = next(
            (
                index for index, sequence_step in enumerate(
                    representation.sequence
                )
                if sequence_step.step_id == definition.transition_id
            ),
            step_index,
        )
        intervening_call = any(
            (
                transition := transitions_by_id.get(
                    representation.sequence[index].step_id
                )
            ) is not None
            and transition.kind == "call"
            for index in range(definition_index + 1, step_index)
        )
        if intervening_call:
            continue
        if _literal_conflicts(definition.value, operator, value):
            conflicts.append({
                "subject": variable,
                "values": [definition.value, value],
                "basis_ids": [
                    definition.transition_id,
                    constraint.constraint_id,
                ],
                "reason": (
                    f"{variable} is assigned {definition.value} at "
                    f"{definition.file}:{definition.line}, but the next "
                    f"reported branch requires {variable} {operator} {value}"
                ),
            })
    return conflicts


def _literal_conflicts(left: str, operator: str, right: str) -> bool:
    lval = _normalise_literal(left)
    rval = _normalise_literal(right)
    if lval is None or rval is None:
        return False
    if operator == "==":
        return lval != rval
    if operator == "!=":
        return lval == rval
    try:
        lnum = float(lval)
        rnum = float(rval)
    except (TypeError, ValueError):
        return False
    return {
        "<": lnum >= rnum,
        "<=": lnum > rnum,
        ">": lnum <= rnum,
        ">=": lnum < rnum,
    }[operator]


def _normalise_literal(value: str) -> str | None:
    text = value.strip()
    if text.lower() in {"true", "false"}:
        return text.lower()
    if text.lower() in {"null", "nullptr"}:
        return "null"
    if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return text
    if text.startswith('"') and text.endswith('"'):
        return text
    return None


def _render_execution_trace(trace_execution, function_catalog) -> str:
    if trace_execution is None or function_catalog is None:
        return "(execution trace unavailable)"
    rendered = render_trace_execution(
        trace_execution,
        function_catalog,
        include_line_numbers=True,
        include_cfg_fragments=False,
        include_step_annotations=True,
    )
    if len(rendered) > 32000:
        return (
            rendered[:32000]
            + "\n// [execution trace truncated at 32000 characters]"
        )
    return rendered


def _render_path_conditions(
    representation: ConstraintRepresentation,
) -> str:
    lines = []
    for item in representation.enforceable_path_constraints():
        lines.append(
            f"- {item.constraint_id} at {item.file}:{item.line} "
            f"inside {item.function_name or '<unknown>'}: {item.render()}"
        )
    if not lines:
        return "(no enforceable report-path branch conditions)"
    lines.append("")
    lines.append(
        "These branch directions are mandatory claims of the reported path."
    )
    return "\n".join(lines)


def _render_state_constraints(
    representation: ConstraintRepresentation,
) -> str:
    lines = []
    for item in representation.state_transitions:
        if not item.branch_induced:
            continue
        lines.append(
            f"- {item.transition_id} at {item.file}:{item.line}: "
            f"{item.render()}"
        )
    return "\n".join(lines) or "(no branch-induced state updates)"


_SYSTEM_PROMPT = """You are a C++ path-consistency solver.

You receive the rendered execution trace of a Clang Static Analyzer report path,
the report's mandatory branch conditions, project constraints, and
source-grounded facts/effects. Decide whether the report path itself is
feasible.

Rules:
- Treat report branch directions as fixed path claims.
- Treat branch-induced assignments/calls/returns as state transitions.
- Treat the rendered execution trace as the primary control-flow and source
  evidence.
- Search backward from the reported fault through the listed branch conditions
  and state facts to determine whether the required inputs can coexist.
- Return unsat only when at least two supplied constraint IDs prove a
  contradiction.
- Never reject a path because information is missing; return unknown instead.
- Do not invent source behavior without supplied evidence.

Return JSON only."""


_PROMPT = """## Report
- Type: {bug_type}
- Location: {bug_file}:{bug_line}
- Function: {bug_function}

## Project Constraints
{project_constraints}

## Rendered Execution Trace
{execution_trace}

## Report-Mandatory Path Conditions
{path_conditions}

## Branch-Induced State Constraints
{state_constraints}

## Source-Grounded Facts and Effects
{structured_bundle}

## Unresolved Constraint IDs
{unresolved}

## Task
Determine whether the entire reported execution path is jointly consistent.

Output JSON:
{{
  "status": "sat | unsat | unknown",
  "contradictions": [
    {{
      "subject": "...",
      "values": ["...", "..."],
      "basis_ids": ["P1", "S..."],
      "reason": "..."
    }}
  ],
  "derived_facts": [
    {{
      "subject": "...",
      "operator": "== | != | < | <= | > | >=",
      "value": "...",
      "basis_ids": ["P1", "S..."]
    }}
  ],
  "resolved_constraint_ids": ["P1", "S..."],
  "missing_information": ["..."],
  "reason": "..."
}}
"""


def _validate_solution(
    payload: dict[str, Any],
    known_ids: set[str],
) -> Stage4SolveResult:
    status = str(payload.get("status") or "unknown").lower()
    if status not in {"sat", "unsat", "unknown"}:
        status = "unknown"
    contradictions: list[dict[str, Any]] = []
    for item in payload.get("contradictions") or ():
        if not isinstance(item, dict):
            continue
        basis = [str(value) for value in item.get("basis_ids") or ()]
        if len(set(basis)) < 2 or any(value not in known_ids for value in basis):
            continue
        if not any(value.startswith("P") for value in basis):
            continue
        path_ids = [value for value in basis if value.startswith("P")]
        if len(path_ids) < 2 and not any(
            value.startswith("S") or value.startswith("F")
            or value.startswith("E")
            for value in basis
        ):
            continue
        contradictions.append({
            "subject": str(item.get("subject") or ""),
            "values": list(item.get("values") or ()),
            "basis_ids": basis,
            "reason": str(item.get("reason") or ""),
        })
    if status == "unsat" and not contradictions:
        status = "unknown"
    return Stage4SolveResult(
        status=status,
        contradictions=contradictions,
        derived_facts=[
            item for item in payload.get("derived_facts") or ()
            if isinstance(item, dict)
        ],
        missing_information=[
            str(item) for item in payload.get("missing_information") or ()
        ],
        resolved_constraint_ids=[
            str(item) for item in payload.get("resolved_constraint_ids") or ()
            if str(item) in known_ids
        ],
        reason=str(payload.get("reason") or ""),
    )


def _merge_votes(
    votes: list[Stage4SolveResult],
) -> Stage4SolveResult:
    counts = {
        status: sum(vote.status == status for vote in votes)
        for status in ("sat", "unsat", "unknown")
    }
    threshold = len(votes) // 2 + 1
    vote_rows = [
        {
            "vote": index,
            "status": vote.status,
            "reason": vote.reason,
            "contradictions": list(vote.contradictions),
            "derived_facts": list(vote.derived_facts),
            "missing_information": list(vote.missing_information),
            "resolved_constraint_ids": list(vote.resolved_constraint_ids),
        }
        for index, vote in enumerate(votes, 1)
    ]
    if counts["unsat"] >= threshold:
        contradictions = _unique_dicts(
            item
            for vote in votes if vote.status == "unsat"
            for item in vote.contradictions
        )
        reasons = [
            vote.reason for vote in votes
            if vote.status == "unsat" and vote.reason
        ]
        reason = (
            f"{counts['unsat']}/{len(votes)} independent LLM votes concluded "
            "that the report-anchor path constraints are mutually "
            "infeasible. "
            + " ".join(dict.fromkeys(reasons))
        ).strip()
        return Stage4SolveResult(
            status="unsat",
            contradictions=contradictions,
            derived_facts=_unique_dicts(
                item
                for vote in votes if vote.status == "unsat"
                for item in vote.derived_facts
            ),
            missing_information=_unique_strings(
                item
                for vote in votes
                for item in vote.missing_information
            ),
            resolved_constraint_ids=_unique_strings(
                item
                for vote in votes
                for item in vote.resolved_constraint_ids
            ),
            reason=reason,
            votes=vote_rows,
            vote_counts=counts,
            vote_consensus="unsat-majority",
            vote_reason=reason,
        )
    if counts["sat"] >= threshold:
        reason = (
            f"{counts['sat']}/{len(votes)} independent LLM votes judged the "
            "report path feasible."
        )
        return Stage4SolveResult(
            status="sat",
            derived_facts=_unique_dicts(
                item
                for vote in votes if vote.status == "sat"
                for item in vote.derived_facts
            ),
            missing_information=_unique_strings(
                item
                for vote in votes
                for item in vote.missing_information
            ),
            resolved_constraint_ids=_unique_strings(
                item
                for vote in votes
                for item in vote.resolved_constraint_ids
            ),
            reason=reason,
            votes=vote_rows,
            vote_counts=counts,
            vote_consensus="sat-majority",
            vote_reason=reason,
        )
    reason = (
        f"No status reached a strict majority across {len(votes)} LLM votes "
        f"(counts: {counts})."
    )
    return Stage4SolveResult(
        status="unknown",
        derived_facts=_unique_dicts(
            item for vote in votes for item in vote.derived_facts
        ),
        missing_information=_unique_strings(
            item for vote in votes for item in vote.missing_information
        ),
        resolved_constraint_ids=_unique_strings(
            item for vote in votes for item in vote.resolved_constraint_ids
        ),
        reason=reason,
        votes=vote_rows,
        vote_counts=counts,
        vote_consensus="no-majority",
        vote_reason=reason,
    )


def _unique_dicts(items) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        key = json.dumps(item, sort_keys=True, separators=(",", ":"))
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(item))
    return result


def _unique_strings(items) -> list[str]:
    return list(dict.fromkeys(
        str(item) for item in items if str(item)
    ))


__all__ = [
    "Stage4ConstraintSolver",
    "Stage4SolveResult",
]
