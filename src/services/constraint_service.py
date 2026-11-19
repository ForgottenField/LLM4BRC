"""Global report-constraint analysis orchestration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from typing import Any

from constraints.report_bundle import (
    GlobalConstraintBundle,
    build_global_constraint_bundle,
    render_bundle,
    solve_immediate_conflicts,
    validate_solution,
)
from prompts.templates import (
    GLOBAL_CONSTRAINT_SOLVE_PROMPT,
    GLOBAL_CONSTRAINT_SOLVE_SYSTEM_PROMPT,
)


@dataclass
class ConstraintAnalysisResult:
    bundle: GlobalConstraintBundle
    solution: dict[str, Any]


class GlobalConstraintService:
    """Build the constraint bundle, run deterministic checks, then optional LLM."""

    def __init__(
        self,
        *,
        source_root: str = "",
        sdg_provider: Callable[[], object | None],
        compile_commands: str = "",
        llm_call: Callable[..., str] | None = None,
        json_parser: Callable[[str, str], dict] | None = None,
    ) -> None:
        self._source_root = source_root
        self._sdg_provider = sdg_provider
        self._compile_commands = compile_commands
        self._llm_call = llm_call
        self._json_parser = json_parser

    def analyze(self, parsed, semantic_context=None) -> ConstraintAnalysisResult:
        bundle = build_global_constraint_bundle(
            parsed,
            self._source_root,
            sdg=self._sdg_provider(),
            compile_commands=self._compile_commands or None,
            semantic_context=semantic_context,
        )
        deterministic = solve_immediate_conflicts(bundle)
        if deterministic["status"] == "unsat":
            return ConstraintAnalysisResult(bundle, deterministic)
        if not bundle.facts and not bundle.effects:
            return ConstraintAnalysisResult(bundle, deterministic)
        if self._llm_call is None or self._json_parser is None:
            return ConstraintAnalysisResult(bundle, {
                "status": "unknown",
                "contradictions": [],
                "derived_facts": [],
                "missing_information": [
                    "LLM constraint solver is unavailable"
                ],
                "reason": "",
            })

        prompt = GLOBAL_CONSTRAINT_SOLVE_PROMPT.format(
            bug_type=parsed.metadata.bug_type,
            bug_file=parsed.metadata.bug_file,
            bug_line=parsed.metadata.bug_line,
            bug_function=parsed.metadata.function_name,
            constraint_bundle=render_bundle(bundle),
        )
        try:
            raw = self._llm_call(
                GLOBAL_CONSTRAINT_SOLVE_SYSTEM_PROMPT,
                prompt,
                max_tokens=8192,
            )
            solution = validate_solution(
                self._json_parser(raw, "global_constraint_solve"),
                bundle,
            )
        except (RuntimeError, json.JSONDecodeError) as exc:
            solution = {
                "status": "unknown",
                "contradictions": [],
                "derived_facts": [],
                "missing_information": [str(exc)],
                "reason": "",
            }
        return ConstraintAnalysisResult(bundle, solution)
