"""Global consistency solver for the Stage 4 execution constraint sequence."""

from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace
from dataclasses import dataclass, field
from typing import Any, Iterable

from constraints.report_bundle import (
    GlobalConstraintBundle,
    build_global_constraint_bundle,
)
from pipeline.execution_constraints import (
    ConstraintConflict,
)
from pipeline.llm_constraint_solver import solve_stage5_path_constraints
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
class ReportPathSolveResult:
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


class ReportPathConstraintSolver:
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
        path_constraint_ir,
        *,
        semantic_facts=(),
        project_constraints: str = "",
        bundle: GlobalConstraintBundle | None = None,
        run_special_checks: bool = True,
    ) -> ReportPathSolveResult:
        if bundle is None:
            bundle = build_global_constraint_bundle(
                self.parsed_report,
                self.source_root,
                sdg=self.sdg,
                compile_commands=self.compile_commands,
            )
        self.analyzer._global_constraint_bundle = bundle
        if run_special_checks:
            report_contradictions, entry_finding, special_conflicts = (
                self._run_special_checks(
                    path_constraint_ir,
                )
            )
        else:
            report_contradictions, entry_finding, special_conflicts = [], None, ()
        deterministic = self._deterministic_check(
            path_constraint_ir,
            bundle,
            semantic_facts=semantic_facts,
            special_conflicts=special_conflicts,
        )
        deterministic.bundle = bundle.to_dict()
        deterministic.report_contradictions = list(report_contradictions)
        deterministic.entry_finding = entry_finding
        if deterministic.status == "unknown":
            deterministic.reason = (
                "deterministic path precheck was inconclusive; "
                "constraint solving is delegated to exact-path analysis"
            )
        return deterministic

    def _run_special_checks(
        self,
        path_constraint_ir,
    ) -> tuple[list[Any], Any, tuple[ConstraintConflict, ...]]:
        """Run deterministic Stage 4 checks before any LLM vote.

        The report-condition check consumes the constraint representation that
        Stage 4 already built.  The entry-state check proves that a reported
        null entry assumption cannot pass an always-compiled fatal guard.  Any
        finding is projected into ``ConstraintConflict`` so the existing global
        solver returns a deterministic ``unsat`` without calling the model.
        """
        try:
            report_contradictions = detect_report_contradictions(
                path_constraint_ir.path_constraints,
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

        conflicts: list[ConstraintConflict] = []
        for contradiction in report_contradictions:
            basis = tuple(
                item.constraint_id
                for item in (contradiction.first, contradiction.second)
                if item.constraint_id
            )
            conflicts.append(ConstraintConflict(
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
            conflicts.append(ConstraintConflict(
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

        return report_contradictions, entry_finding, tuple(conflicts)

    def _deterministic_check(
        self,
        path_constraint_ir,
        bundle: GlobalConstraintBundle,
        *,
        semantic_facts=(),
        special_conflicts: Iterable[ConstraintConflict] = (),
    ) -> ReportPathSolveResult:
        contradictions: list[dict[str, Any]] = []
        for conflict in (*path_constraint_ir.conflicts, *special_conflicts):
            contradictions.append({
                "subject": conflict.subject,
                "values": list(conflict.values),
                "basis_ids": list(conflict.constraint_ids),
                "reason": conflict.reason,
            })
        contradictions.extend(_sequence_state_conflicts(path_constraint_ir))
        simple = self._simple_path_conflict(
            path_constraint_ir,
            semantic_facts,
        )
        if simple:
            contradictions.append(simple)
        if contradictions:
            return ReportPathSolveResult(
                status="unsat",
                contradictions=contradictions,
                reason=contradictions[0]["reason"],
                deterministic=True,
            )
        if not bundle.facts and not bundle.effects:
            return ReportPathSolveResult(
                status="unknown",
                missing_information=[
                    "no source or report facts accompany the trace sequence"
                ],
                reason="the sequence needs semantic interpretation",
                deterministic=True,
            )
        return ReportPathSolveResult(
            status="unknown",
            missing_information=["semantic interpretation required"],
            reason="deterministic checks found no proof of inconsistency",
            deterministic=True,
        )

    @staticmethod
    def _simple_path_conflict(path_constraint_ir, semantic_facts=()):
        path = SimpleNamespace(
            selection_id="stage4",
            path_constraints=(),
            reported_path_constraints=tuple(
                item.to_dict() for item in path_constraint_ir.path_constraints
            ),
            reported_state_transitions=tuple(
                (
                    item.to_dict()
                    if hasattr(item, "to_dict") else dict(item)
                )
                for item in getattr(
                    path_constraint_ir,
                    "state_transitions",
                    (),
                )
            ),
            semantic_constraints=(),
            instantiated_semantic_facts=tuple(
                {
                    "constraint_id": fact.id,
                    "kind": fact.effect_type,
                    "target": fact.target,
                    "expression": fact.expression,
                    "function_name": fact.function_name,
                    "line": fact.line,
                    "summary": dict(fact.metadata),
                }
                for fact in semantic_facts
            ),
            witness_blocks_by_function={},
            source_lines_by_function={},
            source_context="",
            reported_constraint_context="",
        )
        solution = solve_stage5_path_constraints(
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

def _sequence_state_conflicts(
    path_constraint_ir,
) -> list[dict[str, Any]]:
    constraints = {
        item.constraint_id: item
        for item in path_constraint_ir.path_constraints
    }
    transitions = getattr(path_constraint_ir, "state_transitions", ())
    conflicts: list[dict[str, Any]] = []
    transitions_by_id = {
        item.transition_id: item for item in transitions
    }
    sequence = getattr(path_constraint_ir, "sequence", ())
    for step_index, step in enumerate(sequence):
        constraint = constraints.get(step.step_id)
        if constraint is None or not constraint.enforceable:
            continue
        match = _SIMPLE_CONDITION_RE.match(constraint.condition)
        if match is None:
            continue
        variable = match.group("variable").replace(" ", "")
        operator = match.group("operator")
        value = match.group("value").strip()
        version = dict(
            getattr(constraint, "symbol_versions", ()) or ()
        ).get(variable)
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
        if version:
            prior = [
                item for item in transitions
                if (
                    item.post_state == version
                    and _SIMPLE_VALUE_RE.match(item.value)
                    and not item.null_dereference
                )
            ]
        else:
            prior = [
                item for item in transitions
                if (
                    item.subject == variable
                    and item.region_index == constraint.region_index
                    and item.block_position <= constraint.block_position
                    and item.node_position < constraint.node_position
                    and _SIMPLE_VALUE_RE.match(item.value)
                    and not item.null_dereference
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
                    sequence
                )
                if sequence_step.step_id == definition.transition_id
            ),
            step_index,
        )
        intervening_call = any(
            (
                transition := transitions_by_id.get(
                    sequence[index].step_id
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


def _render_path_conditions(
    path_constraint_ir,
) -> str:
    lines = []
    for item in path_constraint_ir.enforceable_path_constraints():
        versions = getattr(item, "symbol_versions", ())
        version_text = (
            " [symbol_versions: "
            + ", ".join(
                f"{name}->{version}"
                for name, version in versions
            )
            + "]"
            if versions else ""
        )
        lines.append(
            f"- {item.constraint_id} at {item.file}:{item.line} "
            f"inside {item.function_name or '<unknown>'}: "
            f"{item.render()}{version_text}"
        )
    if not lines:
        return "(no enforceable report-path branch conditions)"
    lines.append("")
    lines.append(
        "These branch directions are mandatory claims of the reported path."
    )
    return "\n".join(lines)


def _render_prompt_state_constraints(
    path_constraint_ir,
    semantic_facts,
) -> str:
    lines = []
    for item in semantic_facts:
        memory = ""
        if item.memory_access != "none":
            memory = (
                f" [memory_access={item.memory_access}"
                f"; reads={','.join(item.memory_reads) or '-'}"
                f"; writes={','.join(item.memory_writes) or '-'}"
                f"; state={item.memory_state or 'unknown'}]"
            )
        lines.append(
            f"- {item.id} at {item.source_location}: "
            f"{item.effect_type} {item.target} {item.expression}{memory}"
        )
    for item in getattr(path_constraint_ir, "state_transitions", ()):
        state_versions = ""
        if item.pre_state or item.post_state:
            state_versions = (
                f" [pre_state={item.pre_state or 'unknown'}; "
                f"post_state={item.post_state or 'unknown'}]"
            )
        null_marker = (
            " [NULL-DEREFERENCE-EFFECT]"
            if item.null_dereference else ""
        )
        lines.append(
            f"- {item.transition_id} at {item.file}:{item.line}: "
            f"{item.render()}{state_versions}{null_marker}"
        )
    return "\n".join(lines) or "(no normalized execution facts)"


def _render_constraint_bundle(
    bundle: GlobalConstraintBundle,
) -> str:
    lines = ["FACTS:"]
    lines.extend(
        (
            f"- {item.fact_id}: {item.subject} {item.operator} "
            f"{item.value} [{item.provenance}; "
            f"events={list(item.event_numbers)}; "
            f"{item.source_file}:{item.source_line}]"
        )
        for item in bundle.facts
    )
    lines.extend(("", "EFFECTS:"))
    lines.extend(
        (
            f"- {item.effect_id}: {item.subject} = {item.value} "
            f"when `{item.condition}` "
            f"[{item.source_file}:{item.source_line}]"
        )
        for item in bundle.effects[:80]
    )
    return "\n".join(lines)


_SYSTEM_PROMPT = """You solve one conjunction of supplied report-path and
semantic constraints. Do not inspect source code, assess constructibility, or
classify the report as a true or false positive.

Return JSON only:
{
  "status": "sat" | "unsat" | "unknown",
  "confidence": "high" | "medium" | "low",
  "resolved_constraint_ids": ["supplied IDs"],
  "conflicts": [
    {
      "basis_ids": ["at least two supplied IDs"],
      "reason": "why the constraints conflict"
    }
  ],
  "derived_facts": [
    {
      "subject": "...",
      "operator": "== | != | < | <= | > | >=",
      "value": "...",
      "basis_ids": ["supplied IDs"]
    }
  ],
  "reason": "concise explanation"
}

Use unsat only when conflicts explicitly identify supplied constraints that
contradict one another. Otherwise use unknown.
"""


_PROMPT = """## Report
## Project Constraints
{project_constraints}

## Report-Mandatory Path Conditions
{path_conditions}

## Semantic Constraints
{state_constraints}

## Extracted Facts and Effects
{structured_bundle}

## Unresolved Constraint IDs
{unresolved}

Return the JSON object requested by the system instruction.
"""


def _validate_solution(
    payload: dict[str, Any],
    known_ids: set[str],
) -> ReportPathSolveResult:
    status = str(payload.get("status") or "unknown").lower()
    if status not in {"sat", "unsat", "unknown"}:
        status = "unknown"
    contradictions: list[dict[str, Any]] = []
    raw_conflicts = (
        payload.get("conflicts")
        or payload.get("contradictions")
        or ()
    )
    for item in raw_conflicts:
        if not isinstance(item, dict):
            continue
        basis = [str(value) for value in item.get("basis_ids") or ()]
        if len(set(basis)) < 2 or any(value not in known_ids for value in basis):
            continue
        contradictions.append({
            "subject": str(item.get("subject") or ""),
            "values": list(item.get("values") or ()),
            "basis_ids": basis,
            "reason": str(item.get("reason") or ""),
        })
    if status == "unsat" and not contradictions:
        status = "unknown"
    missing_information = [
        str(item) for item in payload.get("missing_information") or ()
    ]
    return ReportPathSolveResult(
        status=status,
        contradictions=contradictions,
        derived_facts=[
            item for item in payload.get("derived_facts") or ()
            if isinstance(item, dict)
        ],
        missing_information=list(dict.fromkeys(missing_information)),
        resolved_constraint_ids=[
            str(item) for item in payload.get("resolved_constraint_ids") or ()
            if str(item) in known_ids
        ],
        reason=str(payload.get("reason") or ""),
    )


def _merge_votes(
    votes: list[ReportPathSolveResult],
) -> ReportPathSolveResult:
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
        return ReportPathSolveResult(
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
        return ReportPathSolveResult(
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
    return ReportPathSolveResult(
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
    "ReportPathConstraintSolver",
    "ReportPathSolveResult",
]
