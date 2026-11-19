"""CSA assumption feasibility checks and hard-constraint derivation."""

from __future__ import annotations

import json
import logging
import re

from common.conditions import negate_constraint
from graph.cfg.feasibility import extract_assumptions_from_events
from graph.cfg.models import AssumptionFact

logger = logging.getLogger(__name__)


class AssumptionFeasibilityService:
    """Convert report-path assumptions into constraints for path selection."""

    def __init__(self, analyzer) -> None:
        self._analyzer = analyzer

    def check(
        self,
        segments: list,
        parsed,
        global_constraints: str = "",
    ) -> tuple[list[str], dict[str, str]]:
        """Check assumptions across segments and produce hard constraints."""
        analyzer = self._analyzer
        hard_constraints: list[str] = []
        cumulative_state: dict[str, str] = {}

        for segment_index, segment in enumerate(segments):
            if parsed is None or not hasattr(parsed, "path_events"):
                continue
            facts = extract_assumptions_from_events(
                parsed.path_events,
                getattr(segment, "event_range", (0, 0)),
                segment_index=segment_index,
            )
            if not facts:
                continue

            for fact in facts:
                result = self.layer1_rule_check(fact, global_constraints)
                fact.layer1_result = result
                if result == "VIOLATED":
                    logger.info(
                        "Assumption check (Tier 1): Seg %d, Event #%d: "
                        "'%s %s %s' -> VIOLATED. Adding negation constraint.",
                        segment_index,
                        fact.event_number,
                        fact.variable,
                        fact.operator,
                        fact.value,
                    )

            uncertain = [
                fact
                for fact in facts
                if fact.layer1_result == "UNCERTAIN"
            ]
            tier2_result = None
            if uncertain:
                preceding_state = "\n".join(
                    f"  - {key}: {value}"
                    for key, value in cumulative_state.items()
                ) or "(no prior state)"
                tier2_result = self.layer2_llm_check(
                    uncertain_facts=uncertain,
                    cumulative_state=preceding_state,
                    global_constraints=global_constraints,
                    segment=segment,
                    parsed=parsed,
                )
                for binding in tier2_result.get("state_bindings", []):
                    if isinstance(binding, dict):
                        cumulative_state[
                            binding.get("var", "")
                        ] = binding.get("value", "")

            segment_constraints = self.build_hard_constraints(
                facts,
                tier2_results=tier2_result,
            )
            hard_constraints.extend(segment_constraints)
            if segment_constraints:
                logger.info(
                    "Assumption check: Seg %d -> %d hard constraint(s): %s",
                    segment_index,
                    len(segment_constraints),
                    "; ".join(segment_constraints[:3]),
                )

            for fact in facts:
                if fact.layer1_result != "VIOLATED":
                    cumulative_state[
                        f"{fact.variable}@L{fact.line_number}"
                    ] = (
                        f"{fact.variable} {fact.operator} {fact.value}"
                    )

        try:
            analyzer._global_constraint_solution = (
                analyzer.check_global_constraints(parsed)
            )
        except Exception as exc:  # noqa: BLE001 - feasibility remains available
            logger.warning("Global constraint solve failed: %s", exc)
            analyzer._global_constraint_solution = {
                "status": "unknown",
                "contradictions": [],
                "derived_facts": [],
                "missing_information": [str(exc)],
                "reason": "",
            }
        return hard_constraints, cumulative_state

    def build_hard_constraints(
        self,
        facts: list[AssumptionFact],
        tier2_results: dict | None = None,
    ) -> list[str]:
        """Convert feasibility results into hard constraint strings."""
        constraints: list[str] = []
        for fact in facts:
            if fact.layer1_result == "VIOLATED":
                negation = negate_constraint(
                    fact.variable,
                    fact.operator,
                    fact.value,
                )
                if negation:
                    constraints.append(negation)
            elif (
                fact.layer1_result == "CONSISTENT"
                and fact.operator == "=="
            ):
                constraints.append(f"{fact.variable} == {fact.value}")

        if tier2_results:
            for constraint in tier2_results.get("hard_constraints", []):
                if constraint and constraint not in constraints:
                    constraints.append(constraint)
        return constraints

    @staticmethod
    def layer1_rule_check(
        fact: AssumptionFact,
        global_constraints: str,
    ) -> str:
        """Run deterministic checks against known field initial values."""
        if not global_constraints:
            return "UNCERTAIN"

        field_values: dict[str, list[tuple[str, str]]] = {}
        for match in re.finditer(
            r"field\s+'(\w+(?:\.\w+)*)'\s+initial_value\s+'([^']+)'\s+"
            r"\(confidence:\s*(high|low|medium)\)",
            global_constraints,
        ):
            field_name = match.group(1)
            field_value = match.group(2)
            confidence = match.group(3).lower()
            field_values.setdefault(field_name, []).append(
                (field_value, confidence)
            )

        if fact.variable not in field_values:
            return "UNCERTAIN"
        entries = field_values[fact.variable]
        if fact.operator == "==":
            for value, confidence in entries:
                if confidence != "high":
                    continue
                return "CONSISTENT" if value == fact.value else "VIOLATED"
            return "UNCERTAIN"

        high_confidence_values = [
            value
            for value, confidence in entries
            if confidence == "high"
        ]
        if len(high_confidence_values) != 1:
            return "UNCERTAIN"
        try:
            known = int(high_confidence_values[0])
            assumed = int(fact.value)
        except (ValueError, TypeError):
            return "UNCERTAIN"

        operator = fact.operator
        contradicted = (
            (operator == "<=" and known > assumed)
            or (operator == "<" and known >= assumed)
            or (operator == ">" and known <= assumed)
            or (operator == ">=" and known < assumed)
            or (operator == "!=" and known == assumed)
        )
        return "VIOLATED" if contradicted else "UNCERTAIN"

    def layer2_llm_check(
        self,
        uncertain_facts: list[AssumptionFact],
        cumulative_state: str,
        global_constraints: str,
        segment,
        parsed,
    ) -> dict:
        """Ask the LLM to resolve assumptions the deterministic pass cannot."""
        safe_default = {
            "is_infeasible": False,
            "hard_constraints": [],
            "state_bindings": [],
        }
        if not uncertain_facts:
            return safe_default

        fact_lines = [
            (
                f"  - Event #{fact.event_number} L{fact.line_number}: "
                f"{fact.raw_description}\n"
                f"    -> {fact.variable} {fact.operator} {fact.value}\n"
                f"    (error_start={fact.is_error_start})"
            )
            for fact in uncertain_facts
        ]
        fact_text = "\n".join(fact_lines)
        source_context = getattr(segment, "code_from_entry", "") or ""
        function_name = getattr(segment, "function_name", "?")
        line_start = getattr(segment, "line_start", 0)
        line_end = getattr(segment, "line_end", 0)
        bug_metadata = ""
        if parsed is not None and hasattr(parsed, "metadata"):
            metadata = parsed.metadata
            bug_metadata = (
                f"- **Bug Type**: {getattr(metadata, 'bug_type', '?')}\n"
                f"- **Bug Location**: {getattr(metadata, 'bug_file', '?')}:"
                f"{getattr(metadata, 'bug_line', '?')}\n"
            )

        prompt = (
            f"## Source Context ({function_name} "
            f"L{line_start}-L{line_end})\n"
            f"```cpp\n{source_context[:8000]}\n```\n\n"
            "## Prior State from Preceding Segments\n"
            f"{cumulative_state}\n\n"
            "## Uncertain Assumptions to Evaluate\n"
            f"{fact_text}\n\n"
            "## External Constraints\n"
            f"{global_constraints or '(no project-wide constraints)'}\n\n"
            "## Bug Metadata\n"
            f"{bug_metadata}\n"
        )
        analyzer = self._analyzer
        try:
            if analyzer._provider is None:
                logger.debug(
                    "Layer2: no LLM provider - returning safe default "
                    "(not infeasible)."
                )
                return safe_default
            raw = analyzer._call_llm(self._system_prompt(), prompt)
            data = analyzer._parse_json_response(
                raw,
                "assumption_feasibility",
            )
            is_infeasible = data.get("overall_infeasible", False)
            state_bindings: list[dict] = []
            hard_constraints: list[str] = []
            for assumption in data.get("assumptions", []):
                if not assumption.get("is_feasible", True):
                    is_infeasible = True
                    for constraint in assumption.get(
                        "hard_constraints",
                        [],
                    ):
                        if constraint and constraint not in hard_constraints:
                            hard_constraints.append(constraint)
                state_bindings.extend(
                    assumption.get("state_bindings", [])
                )
            logger.info(
                "Layer2 LLM: %d assumption(s) -> %s "
                "(%d hard constraint(s), %d state binding(s))",
                len(uncertain_facts),
                "INFEASIBLE" if is_infeasible else "feasible",
                len(hard_constraints),
                len(state_bindings),
            )
            return {
                "is_infeasible": is_infeasible,
                "hard_constraints": hard_constraints,
                "state_bindings": state_bindings,
            }
        except (RuntimeError, json.JSONDecodeError) as exc:
            logger.warning(
                "Layer2 LLM call failed: %s - returning safe default.",
                exc,
            )
            return safe_default

    @staticmethod
    def _system_prompt() -> str:
        return (
            "You are a C++ static analysis expert. Evaluate whether "
            "the CSA (Clang Static Analyzer) assumptions listed below "
            "are feasible under real-world constraints.\n\n"
            "For each assumption, determine:\n"
            "- **FEASIBLE**: real-world inputs exist where this "
            "assumption holds.\n"
            "- **INFEASIBLE**: this assumption contradicts real-world "
            "constraints, type semantics, or the known behavior of the "
            "program.\n\n"
            "For INFEASIBLE assumptions, provide **hard_constraints**: "
            "what MUST be true instead (e.g. if CSA assumes "
            "'blockLength_ <= 0' is infeasible, the hard constraint is "
            "'blockLength_ > 0').\n\n"
            "Output JSON:\n"
            "{\"assumptions\": [{\"event\": N, \"is_feasible\": bool, "
            "\"reasoning\": \"...\", "
            "\"hard_constraints\": [\"constraint1\", ...], "
            "\"state_bindings\": [{\"var\": \"...\", \"value\": \"...\"}]}], "
            "\"overall_infeasible\": bool}"
        )
