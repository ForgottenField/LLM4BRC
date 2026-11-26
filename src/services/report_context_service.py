"""Report-side context assembly used by the analyzer facade."""

from __future__ import annotations

import logging
from pathlib import Path
import re

from constraints.cache import ConstraintCache
from constraints.project_miner import mine_all_constraints, scan_parameter_constraints
from report.models import ParsedReport, code_model_of
from report.source_context import SourceContextExtractor

logger = logging.getLogger(__name__)


class ReportContextService:
    """Build class, source, callee, and project-constraint context."""

    def __init__(
        self,
        *,
        source_root: str,
        project_name: str,
        source_extractor: SourceContextExtractor | None,
    ) -> None:
        self._source_root = source_root
        self._project_name = project_name
        self._source_extractor = source_extractor

    @staticmethod
    def extract_class_names(parsed_report: ParsedReport) -> list[str]:
        """Extract likely class names from path events and report metadata."""

        class_names: set[str] = set()
        for event in parsed_report.path_events:
            description = event.get("description", "")
            for match in re.finditer(r"(\w+)::\w+", description):
                class_names.add(match.group(1))
        bug_stem = Path(parsed_report.metadata.bug_file).stem
        if bug_stem:
            class_names.add(bug_stem)
        function_name = parsed_report.metadata.function_name
        if "::" in function_name:
            for part in function_name.split("::"):
                if part and part[0].isupper():
                    class_names.add(part)
        return sorted(class_names)

    def load_global_constraints(
        self,
        source_root: str | None = None,
        target_classes: list[str] | None = None,
    ) -> str:
        """Load or mine project-wide constraints and format them for prompts."""

        try:
            project_root = self._source_root or source_root
            if not project_root:
                local = Path("project")
                if not local.exists():
                    return ""
                project_root = str(local.resolve())
            project_name = self._project_name or "unknown"
            cache = ConstraintCache()
            database = cache.get(project_name)
            if database is None:
                database = mine_all_constraints(project_root, project_name)
                cache.set(project_name, database)
            if not database.parameter_constraints and target_classes:
                database.parameter_constraints.extend(
                    scan_parameter_constraints(project_root, target_classes)
                )
            return database.format_relevant_constraints(target_classes)
        except Exception as exc:  # noqa: BLE001 - prompt context is best effort
            logger.debug("Could not load global constraints: %s", exc)
            return ""

    def extract_callee_sources(self, parsed: ParsedReport | None) -> str:
        """Return best-effort bodies of functions called on the reported path."""

        if self._source_extractor is None or parsed is None:
            return ""
        try:
            return self._source_extractor.extract_callee_sources(
                parsed,
                skip_functions=(
                    getattr(parsed.metadata, "function_name", "") or "",
                ),
            )
        except Exception as exc:  # noqa: BLE001 - advisory context only
            logger.warning("Callee source extraction failed: %s", exc)
            return ""

    def build_event_source_index(self, parsed: ParsedReport) -> dict[int, str]:
        """Map control-event line numbers to class-file source lines."""

        if not self._source_root:
            return {}
        src_dir = Path(self._source_root) / "src"
        if not src_dir.exists():
            return {}
        class_names: set[str] = set()
        for event in parsed.path_events:
            match = re.search(
                r"(?:Calling|← Calling)\s+'(\w+)::",
                event.get("description", ""),
            )
            if match:
                class_names.add(match.group(1))
        function_name = parsed.metadata.function_name
        if "::" in function_name:
            class_names.add(function_name.split("::")[0])
        if not class_names:
            return {}

        model = code_model_of(parsed, self._source_root)
        file_cache: dict[str, list[str]] = {}
        for class_name in class_names:
            for extension in (".cc", ".cpp"):
                candidate = src_dir / f"{class_name}{extension}"
                if not candidate.exists():
                    continue
                hit = (
                    model.resolve_strong(str(candidate))
                    if model is not None else None
                )
                lines = (
                    model.lines(hit)
                    if model is not None and hit is not None
                    else None
                )
                if lines is None:
                    try:
                        lines = candidate.read_text(
                            encoding="utf-8", errors="replace",
                        ).splitlines()
                    except OSError:
                        lines = None
                if lines is not None:
                    file_cache[class_name] = lines
                break
        if not file_cache:
            return {}

        result: dict[int, str] = {}
        current_class: str | None = None
        for event in parsed.path_events:
            description = event.get("description", "")
            line = event.get("line_number", 0)
            if not line:
                continue
            match = re.search(r"(?:Calling|← Calling)\s+'(\w+)::", description)
            if match:
                current_class = match.group(1)
            if (
                event.get("is_control_flow")
                and current_class
                and current_class in file_cache
            ):
                lines = file_cache[current_class]
                index = line - 1
                if 0 <= index < len(lines):
                    result[line] = lines[index]

        found = set(result)
        for event in parsed.path_events:
            line = event.get("line_number", 0)
            if not line or line in found or not event.get("is_control_flow"):
                continue
            for lines in file_cache.values():
                index = line - 1
                if 0 <= index < len(lines):
                    result[line] = lines[index]
                    found.add(line)
                    break
        return result
