#!/usr/bin/env python3
"""Audit report-to-source resolution without running the analysis pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from report_frontend import ReportFrontend  # noqa: E402
from report_frontend.code_model import SourceCodeModel  # noqa: E402
from tree_sitter_backend import TreeSitterBackend  # noqa: E402


@dataclass
class ReferenceAudit:
    reported: str
    line: int
    role: str
    strategy: str
    local: str | None
    strong: bool
    usable: bool
    ambiguous: bool
    inside_root: bool
    exists: bool
    line_in_range: bool
    candidates: list[str] = field(default_factory=list)


@dataclass
class ReportAudit:
    project: str
    report: str
    status: str = "ok"
    error: str = ""
    bug_file: str = ""
    bug_line: int = 0
    function: str = ""
    references: list[ReferenceAudit] = field(default_factory=list)
    drift: list[dict] = field(default_factory=list)
    function_status: str = "not_reported"
    function_start: int = 0
    function_end: int = 0
    function_file: str = ""
    resolved_function: str = ""
    findings: list[str] = field(default_factory=list)


def _inside(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def _audit_reference(
    model: SourceCodeModel,
    root: Path,
    reported: str,
    line: int,
    role: str,
) -> ReferenceAudit:
    resolved = model.resolve(reported)
    local = resolved.local
    exists = bool(local and local.is_file())
    inside = bool(local and _inside(local, root))
    line_in_range = False
    if local is not None and resolved.is_usable and inside:
        lines = model.lines(local)
        line_in_range = 1 <= line <= len(lines)
    return ReferenceAudit(
        reported=reported,
        line=line,
        role=role,
        strategy=resolved.strategy,
        local=str(local) if local is not None else None,
        strong=resolved.is_strong,
        usable=resolved.is_usable,
        ambiguous=resolved.is_ambiguous,
        inside_root=inside,
        exists=exists,
        line_in_range=line_in_range,
        candidates=[str(path) for path in resolved.candidates[:8]],
    )


def _function_location(
    root: Path,
    bug_file: Path | None,
    function: str,
    bug_line: int,
) -> tuple[str, int, int, str, str]:
    if bug_file is None or not function:
        return "not_checked", 0, 0, "", ""
    index = TreeSitterBackend().build_index([bug_file], root)
    resolved_file = str(bug_file.resolve())
    candidate = next(
        (
            info for info in index.functions.values()
            if info.file == resolved_file
            and info.start_line <= bug_line <= info.end_line
        ),
        None,
    )
    if candidate is None:
        return "definition_not_found", 0, 0, str(bug_file), ""

    reported_base = function.split("::")[-1].split("<", 1)[0].strip()
    resolved_base = candidate.qualified_name.split("::")[-1].split("<", 1)[0]
    status = (
        "contains_bug_line"
        if reported_base in {"", resolved_base}
        else "function_name_mismatch"
    )
    return (
        status,
        candidate.start_line,
        candidate.end_line,
        str(bug_file),
        candidate.qualified_name,
    )


def audit_report(project: str, report: Path, root: Path) -> ReportAudit:
    result = ReportAudit(project=project, report=str(report))
    try:
        loaded = ReportFrontend(source_root=root).load(report)
        finding = loaded.finding
        result.bug_file = finding.location.file
        result.bug_line = finding.location.line
        result.function = finding.function

        refs = loaded.code.references(finding)
        for ref in refs:
            result.references.append(_audit_reference(
                loaded.code,
                root,
                ref.reported,
                ref.line,
                ref.role,
            ))

        bug_ref = next(
            (item for item in result.references if item.role == "bug_file"),
            None,
        )
        bug_local = Path(bug_ref.local) if bug_ref and bug_ref.local else None
        (
            result.function_status,
            result.function_start,
            result.function_end,
            result.function_file,
            result.resolved_function,
        ) = _function_location(
            root, bug_local, finding.function, finding.location.line,
        )

        if result.bug_file and result.bug_line > 0:
            loaded.code.snippet(
                result.bug_file,
                result.bug_line,
                radius=3,
                embedded_first=True,
            )
            result.drift = loaded.code.drift

        if bug_ref is None:
            result.findings.append("bug_reference_missing")
        elif not bug_ref.usable:
            result.findings.append(f"bug_file_{bug_ref.strategy}")
        elif not bug_ref.inside_root:
            result.findings.append("bug_file_outside_root")
        elif not bug_ref.line_in_range:
            result.findings.append("bug_line_out_of_range")

        if result.function_status == "function_name_mismatch":
            result.findings.append("reported_function_mismatch")
        elif result.function_status == "definition_not_found":
            result.findings.append("function_definition_not_found")

        if result.drift:
            result.findings.append("local_source_differs_from_report")

        non_bug = [item for item in result.references if item.role != "bug_file"]
        if any(not item.usable for item in non_bug):
            result.findings.append("path_reference_unresolved")
        if any(item.local and not item.inside_root for item in result.references):
            result.findings.append("local_path_outside_root")
        if any(item.line and not item.line_in_range for item in non_bug if item.usable):
            result.findings.append("path_line_out_of_range")

        if not result.findings:
            result.findings.append("ok")
    except Exception as exc:  # noqa: BLE001 - audit must continue per report
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
        result.findings.append("parse_or_load_error")
    return result


def _discover(projects_root: Path, reports_root: Path) -> list[tuple[str, Path, list[Path]]]:
    projects: list[tuple[str, Path, list[Path]]] = []
    report_dirs = {
        path.name: path for path in reports_root.iterdir() if path.is_dir()
    }
    for project_dir in sorted(path for path in projects_root.iterdir() if path.is_dir()):
        reports_dir = report_dirs.get(project_dir.name)
        if reports_dir is None:
            continue
        reports = sorted(reports_dir.glob("report-*.html"))
        if reports:
            projects.append((project_dir.name, project_dir, reports))
    return projects


def _project_summary(results: list[ReportAudit]) -> dict:
    findings = Counter(
        finding for result in results for finding in result.findings
    )
    strategies = Counter(
        ref.strategy for result in results for ref in result.references
    )
    return {
        "reports": len(results),
        "errors": sum(result.status == "error" for result in results),
        "reports_with_findings": sum(
            result.findings != ["ok"] for result in results
        ),
        "findings": dict(sorted(findings.items())),
        "strategies": dict(sorted(strategies.items())),
        "drift_lines": sum(len(result.drift) for result in results),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--projects-root",
        type=Path,
        default=Path("/workspace/dataset/project"),
    )
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=Path("/workspace/dataset/csa_report/confirmed_reports"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/workspace/dataset/source_resolution_audit.json"),
    )
    args = parser.parse_args()

    projects = _discover(
        args.projects_root.resolve(),
        args.reports_root.resolve(),
    )
    all_results: list[ReportAudit] = []
    by_project: dict[str, dict] = {}
    for project, root, reports in projects:
        project_results = [
            audit_report(project, report, root) for report in reports
        ]
        all_results.extend(project_results)
        summary = _project_summary(project_results)
        by_project[project] = summary
        print(
            f"{project}: reports={summary['reports']} "
            f"errors={summary['errors']} "
            f"with_findings={summary['reports_with_findings']} "
            f"drift_lines={summary['drift_lines']}",
            flush=True,
        )

    payload = {
        "projects_root": str(args.projects_root.resolve()),
        "reports_root": str(args.reports_root.resolve()),
        "summary": {
            "projects": len(projects),
            "reports": len(all_results),
            "errors": sum(result.status == "error" for result in all_results),
            "reports_with_findings": sum(
                result.findings != ["ok"] for result in all_results
            ),
            "by_project": by_project,
        },
        "results": [asdict(result) for result in all_results],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"audit saved to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
