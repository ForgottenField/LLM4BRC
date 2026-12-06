"""Rule-based report-path feasibility checks owned by Stage 3."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from pipeline.path_constraint_ir import PathConstraintIRSet
from report.models import code_model_of
from validation.entry_state import detect_fabricated_entry_state
from validation.report_consistency import detect_report_contradictions

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PathRuleFinding:
    kind: str
    reason: str
    decisive: bool = False
    payload: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "reason": self.reason,
            "decisive": self.decisive,
            "payload": dict(self.payload or {}),
        }


@dataclass(frozen=True)
class PathRuleResult:
    findings: tuple[PathRuleFinding, ...] = ()
    diagnostics: tuple[str, ...] = ()

    @property
    def decisive(self) -> bool:
        return any(finding.decisive for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decisive": self.decisive,
            "findings": [finding.to_dict() for finding in self.findings],
            "diagnostics": list(self.diagnostics),
        }


def validate_report_path_rules(
    parsed_report,
    source_root,
    path_constraint_ir: PathConstraintIRSet,
) -> PathRuleResult:
    """Run deterministic report-path checks before semantic enrichment."""
    findings: list[PathRuleFinding] = []
    diagnostics: list[str] = []
    try:
        contradictions = detect_report_contradictions(
            path_constraint_ir.path_constraints,
            parsed_report.path_events,
            source_root=str(source_root),
            model=code_model_of(parsed_report, str(source_root)),
        )
    except Exception as exc:  # noqa: BLE001 - report rules fail closed
        logger.warning("Stage 3 report-path contradiction check failed: %s", exc)
        contradictions = []
        diagnostics.append(f"report-path contradiction check failed: {exc}")
    for item in contradictions:
        findings.append(PathRuleFinding(
            kind="report_path_contradiction",
            reason=item.reason(),
            decisive=True,
            payload={
                "condition": item.condition,
                "variables": list(item.variables),
                "first_event": item.first.event_number,
                "second_event": item.second.event_number,
                "first_line": item.first.line,
                "second_line": item.second.line,
            },
        ))
    try:
        entry_finding = detect_fabricated_entry_state(
            parsed_report,
            source_root,
        )
    except Exception as exc:  # noqa: BLE001 - report rules fail closed
        logger.warning("Stage 3 entry-state rule check failed: %s", exc)
        entry_finding = None
        diagnostics.append(f"entry-state rule check failed: {exc}")
    if entry_finding is not None:
        findings.append(PathRuleFinding(
            kind="fabricated_entry_state",
            reason=entry_finding.reason(),
            decisive=True,
            payload={
                "function": entry_finding.function,
                "parameter": entry_finding.parameter,
                "guard_line": entry_finding.guard_line,
                "deref_line": entry_finding.deref_line,
            },
        ))
    return PathRuleResult(
        findings=tuple(findings),
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "PathRuleFinding",
    "PathRuleResult",
    "validate_report_path_rules",
]
