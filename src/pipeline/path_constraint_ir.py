"""Path-only constraint IR shared by Stage 3 and Stage 5."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable


@dataclass(frozen=True)
class PathConstraintIRSet:
    """Report-path branch obligations without execution-state transitions."""

    path_constraints: tuple[Any, ...] = ()
    conflicts: tuple[Any, ...] = ()
    diagnostics: tuple[str, ...] = ()
    report_assumptions: tuple[dict[str, Any], ...] = ()
    entry_preconditions: tuple[dict[str, Any], ...] = ()
    derived_hard_constraints: tuple[str, ...] = ()
    state_transitions: tuple[Any, ...] = ()
    sequence: tuple[Any, ...] = ()
    ssa_diagnostics: tuple[str, ...] = ()

    def enforceable_path_constraints(self) -> tuple[Any, ...]:
        return tuple(
            item for item in self.path_constraints
            if item.enforceable
        )

    def hard_constraints(self) -> list[str]:
        return list(self.derived_hard_constraints)

    def cumulative_state(self) -> dict[str, str]:
        return {
            f"branch:{item.function_name}@L{item.line}": item.render()
            for item in self.enforceable_path_constraints()
        }

    def with_report_assumptions(
        self,
        assumptions: Iterable[dict[str, Any]],
    ) -> PathConstraintIRSet:
        return replace(
            self,
            report_assumptions=tuple(dict(item) for item in assumptions),
        )

    def render(self) -> str:
        lines = ["[Report Path Constraints]"]
        if not self.path_constraints:
            lines.append("<no path constraints>")
        for item in sorted(
            self.path_constraints,
            key=lambda value: (
                min(value.event_numbers) if value.event_numbers else 10**9,
                value.file,
                value.line,
                value.constraint_id,
            ),
        ):
            versioning = ""
            if getattr(item, "symbol_versions", ()):
                versioning = " [" + ", ".join(
                    f"{name}->{version}"
                    for name, version in item.symbol_versions
                ) + "]"
            lines.append(
                f"- {item.constraint_id}: {item.render()}{versioning}"
            )
        if self.conflicts:
            lines.append("CONFLICTS:")
            lines.extend(f"- {item.reason}" for item in self.conflicts)
        if self.entry_preconditions:
            lines.append("[Backward Entry Preconditions]")
            for item in self.entry_preconditions:
                lines.append(
                    f"- {item.get('caller_function', '?')}:"
                    f"{item.get('call_line', 0)} -> "
                    f"{item.get('root_function', '?')} requires "
                    f"{item.get('condition', '?')} == true"
                )
        if self.diagnostics:
            lines.append("DIAGNOSTICS:")
            lines.extend(f"- {item}" for item in self.diagnostics)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_constraints": [
                item.to_dict() for item in self.path_constraints
            ],
            "enforceable_path_count": len(
                self.enforceable_path_constraints()
            ),
            "conflicts": [item.to_dict() for item in self.conflicts],
            "diagnostics": list(self.diagnostics),
            "report_assumptions": [
                dict(item) for item in self.report_assumptions
            ],
            "entry_preconditions": [
                dict(item) for item in self.entry_preconditions
            ],
            "hard_constraints": list(self.derived_hard_constraints),
            "state_transitions": [
                (
                    item.to_dict()
                    if hasattr(item, "to_dict") else dict(item)
                )
                for item in self.state_transitions
            ],
            "sequence": [
                (
                    item.to_dict()
                    if hasattr(item, "to_dict") else dict(item)
                )
                for item in self.sequence
            ],
            "ssa_diagnostics": list(self.ssa_diagnostics),
        }


__all__ = ["PathConstraintIRSet"]
