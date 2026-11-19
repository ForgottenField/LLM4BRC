"""Constraint-completion workflow for one selected warning path."""

from __future__ import annotations

import json
import logging

from prompts.templates import (
    CONSTRAINT_COMPLETION_PROMPT,
    CONSTRAINT_COMPLETION_SYSTEM_PROMPT,
)
from report.models import AnalysisResult, CompletedPath

logger = logging.getLogger(__name__)


class ConstraintCompletionService:
    """Run LLM constraint completion using analyzer-provided context callbacks."""

    def __init__(self, analyzer) -> None:
        self._analyzer = analyzer

    def complete(
        self,
        analysis_result: AnalysisResult,
        previous_conflicts: list[str] | None = None,
        selected_branches: list[dict] | None = None,
    ) -> CompletedPath:
        analyzer = self._analyzer
        parsed = analysis_result.parsed_report
        source_context = analyzer._source_extractor.extract(parsed)
        source_context_text = source_context.format_for_llm(max_lines=80)
        source_file_index = analyzer._build_event_source_index(parsed)
        path_lines: list[str] = []
        for event in parsed.path_events:
            line_info = f" L{event['line_number']}" if event["line_number"] else ""
            prefix = "⚠ " if event.get("is_error_start") else "  "
            source_annotation = ""
            line = event.get("line_number", 0)
            if line and event.get("is_control_flow"):
                source_line = source_file_index.get(line)
                if source_line:
                    source_annotation = f"  // {source_line.strip()}"
            path_lines.append(
                f"{prefix}#{event['path_number']} [{event['event_kind']}]{line_info}: "
                f"{event['description']}{source_annotation}"
            )
        path_text = "\n".join(path_lines)
        error_start_info = analyzer._format_error_start_info(
            parsed.error_start_event,
            bug_type=parsed.metadata.bug_type,
        )
        error_start_legend = analyzer._get_error_start_legend(
            parsed.metadata.bug_type,
        )
        prompt = CONSTRAINT_COMPLETION_PROMPT.format(
            bug_type=parsed.metadata.bug_type,
            bug_location=parsed.metadata.bug_file,
            bug_line=parsed.metadata.bug_line,
            bug_function=parsed.metadata.function_name,
            bug_description=parsed.metadata.bug_description,
            source_context=source_context_text,
            path_events=path_text,
            error_start_legend=error_start_legend,
            num_events=len(parsed.path_events),
            error_start_info=error_start_info,
        )
        if previous_conflicts:
            prompt += (
                "\n\n## Previously Found Conflicts (to be resolved)\n"
                "The completion below was flagged with these conflicts. "
                "Please adjust the constraints to RESOLVE them:\n"
                + "\n".join(f"  - {conflict}" for conflict in previous_conflicts)
                + "\n\n**IMPORTANT**: The CSA path events are GROUND TRUTH. "
                "Do not override explicit path events. Check variable "
                "qualification carefully when a concretization conflicts with "
                "a branch on another object or accumulated message state.\n"
            )
        source_root = analyzer._source_root or analysis_result.source_root
        target_classes = analyzer._extract_class_names_from_path(parsed)
        global_constraints = analyzer._load_global_constraints(
            source_root,
            target_classes=target_classes,
        )
        if (
            global_constraints
            and global_constraints != "(no project-wide constraints)"
        ):
            prompt += (
                "\n\n## Project-Wide Real-World Constraints\n"
                "Use these as hard preconditions:\n"
                f"{global_constraints}\n"
            )
        render_entry = getattr(
            analyzer,
            "render_repository_entry_closure",
            None,
        )
        entry_text = render_entry() if callable(render_entry) else ""
        if entry_text:
            prompt += (
                "\n\n## Repository Entry Context\n"
                "The following call chain connects the real repository entry "
                "to the report entry. Concretize values so this chain is "
                "feasible; do not replace it with a direct call to an internal "
                "function.\n"
                f"{entry_text}\n"
            )
        if analyzer._lite_evidence:
            prompt += "\n\n" + analyzer._lite_evidence + "\n"
        if selected_branches:
            blueprint = analyzer._format_selected_branch_blueprint(
                selected_branches,
            )
            if blueprint:
                prompt += (
                    "\n\n## Selected Feasible Path — Concretize Along These Branches\n"
                    "Resolve every concretized value so it forces exactly these "
                    "decisions:\n"
                    f"{blueprint}\n"
                )
        try:
            raw = analyzer._call_llm(
                CONSTRAINT_COMPLETION_SYSTEM_PROMPT,
                prompt,
            )
            data = analyzer._parse_json_response_tolerant(
                raw,
                "constraint_completion",
            )
        except (RuntimeError, json.JSONDecodeError) as first_error:
            logger.warning(
                "Constraint completion failed (retrying max_tokens=%d): %s",
                analyzer._max_tokens * 2,
                first_error,
            )
            old_max_tokens = analyzer._max_tokens
            analyzer._max_tokens = old_max_tokens * 2
            try:
                raw = analyzer._call_llm(
                    CONSTRAINT_COMPLETION_SYSTEM_PROMPT,
                    prompt,
                )
                data = analyzer._parse_json_response_tolerant(
                    raw,
                    "constraint_completion",
                )
            except (RuntimeError, json.JSONDecodeError) as retry_error:
                raise RuntimeError(
                    "Constraint completion failed even with "
                    f"max_tokens={old_max_tokens * 2}: {retry_error}"
                ) from retry_error
            finally:
                analyzer._max_tokens = old_max_tokens
        return analyzer._parse_completed_constraints(data, analysis_result)
