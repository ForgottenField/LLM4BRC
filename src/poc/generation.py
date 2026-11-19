"""POC generation workflow built on analyzer-provided context callbacks."""

from __future__ import annotations

from prompts.templates import (
    OOM_RULES,
    OOM_TRIGGER_INSTRUCTION,
    POC_GENERATION_PROMPT,
    POC_GENERATION_SYSTEM_PROMPT,
)
from report.models import AnalysisResult, CompletedPath


class PocGenerationService:
    """Assemble the POC prompt and extract generated source."""

    def __init__(self, analyzer, project_hints: dict[str, dict[str, str]]) -> None:
        self._analyzer = analyzer
        self._project_hints = project_hints

    def generate(
        self,
        completed: CompletedPath,
        analysis: AnalysisResult,
        selected_branches: list[dict] | None = None,
    ) -> str:
        analyzer = self._analyzer
        source_context = analyzer._source_extractor.extract(
            analysis.parsed_report,
        )
        source_context_text = source_context.format_for_llm(max_lines=60)
        preconditions = (
            "\n".join(f"  - {item}" for item in completed.preconditions)
            if completed.preconditions
            else "  (none)"
        )
        concretized = (
            "\n".join(
                f"  - {key} = {value}"
                for key, value in completed.concretized_values.items()
            )
            if completed.concretized_values
            else "  (none)"
        )
        project_name = analyzer._project_name or "unknown"
        hints = self._project_hints.get(
            project_name,
            self._project_hints["default"],
        )
        system_prompt = POC_GENERATION_SYSTEM_PROMPT.format(
            project_name=project_name,
            oom_rules=OOM_RULES,
        )
        prompt = POC_GENERATION_PROMPT.format(
            bug_type=analysis.parsed_report.metadata.bug_type,
            bug_location=analysis.parsed_report.metadata.bug_file,
            bug_line=analysis.parsed_report.metadata.bug_line,
            bug_function=analysis.parsed_report.metadata.function_name,
            completed_path_summary=completed.final_path_summary,
            preconditions=preconditions,
            concretized_values=concretized,
            source_context=source_context_text,
            project_name=project_name,
            project_specific_context=hints["poc_context"],
            oom_trigger_instruction=OOM_TRIGGER_INSTRUCTION,
        )

        callee_sources = analyzer._extract_callee_sources_for_prompt(
            analysis.parsed_report,
        )
        if callee_sources:
            prompt += (
                "\n\n## Source of the Functions the Reported Path Calls Into\n"
                "These are the REAL bodies of the callees on the reported path "
                "(use them to decide whether the precondition can arise from a "
                "real caller, and to set up real inputs — not to invent an "
                "entry state the report's own path could never pass through). "
                "Line numbers in each body are relative to that body, not to "
                "the file:\n"
                f"{callee_sources}\n"
            )
        render_entry = getattr(
            analyzer,
            "render_repository_entry_closure",
            None,
        )
        entry_text = render_entry() if callable(render_entry) else ""
        if entry_text:
            prompt += (
                "\n\n## Repository Entry Chain\n"
                "If the status below is `reachable`, start the test execution "
                "through that entry, supply inputs that cause each listed call "
                "edge, and follow the reported CSA path. Do not skip a proven "
                "bridge by directly calling the reported internal function. A "
                "`candidate` or `unknown` status is advisory evidence only.\n"
                f"{entry_text}\n"
            )
        if analyzer._lite_evidence:
            prompt += (
                "\n\n## Lightweight AST / PDG-Lite Evidence\n"
                "The exact PDG remains authoritative. Use this syntax-derived "
                "evidence only as a cross-check; mark unresolved calls and "
                "macro/template-sensitive claims as uncertain.\n"
                f"{analyzer._lite_evidence}\n"
            )
        if selected_branches:
            blueprint = analyzer._format_selected_branch_blueprint(
                selected_branches,
            )
            if blueprint:
                prompt += (
                    "\n\n## Selected Feasible Path — Force These Branches\n"
                    "The path selector chose a SPECIFIC feasible path. Write "
                    "the test case so its inputs drive execution along EXACTLY "
                    "these branch decisions below (no other combination). If "
                    "forcing them is impossible, say so rather than silently "
                    "substituting a different path:\n"
                    f"{blueprint}\n"
                )
        return analyzer._extract_code(analyzer._call_llm(system_prompt, prompt))
