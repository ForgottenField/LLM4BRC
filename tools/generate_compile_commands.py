#!/usr/bin/env python3
"""Generate validated compile databases for the report-backed projects."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_client.config import provider_spec  # noqa: E402
from llm_client.credentials import load_provider_config  # noqa: E402
from pipeline.compile_commands import generate_compile_commands  # noqa: E402
from pipeline.io import write_json_atomic  # noqa: E402
from report_frontend import ReportRef  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct compile_commands.json from confirmed CSA reports. "
            "Existing databases are preserved unless --overwrite is supplied."
        ),
    )
    parser.add_argument(
        "--projects-root",
        default="/workspace/dataset/project",
        help="Directory containing project source roots.",
    )
    parser.add_argument(
        "--reports-root",
        default="/workspace/dataset/csa_report/confirmed_reports",
        help="Directory containing one confirmed-report directory per project.",
    )
    parser.add_argument(
        "--project",
        action="append",
        default=[],
        help="Project name to generate; repeat as needed (default: all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace an existing database after validation.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable the LLM fallback and use report commands only.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "For offline preparation, keep only entries that pass local "
            "preprocessing and record excluded files."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-file compiler preprocessing timeout (default: 30).",
    )
    parser.add_argument(
        "--summary",
        default="/workspace/dataset/compile_commands_generation.json",
        help="Machine-readable batch result path.",
    )
    return parser


def _report_projects(projects_root: Path, reports_root: Path) -> list[str]:
    return sorted(
        path.name
        for path in projects_root.iterdir()
        if path.is_dir() and (reports_root / path.name).is_dir()
    )


def main() -> int:
    args = _parser().parse_args()
    projects_root = Path(args.projects_root).resolve()
    reports_root = Path(args.reports_root).resolve()
    available = _report_projects(projects_root, reports_root)
    projects = sorted(set(args.project) or set(available))
    unknown = sorted(set(projects) - set(available))
    if unknown:
        print(
            "unknown project(s) without source/report directories: "
            + ", ".join(unknown),
            file=sys.stderr,
        )
        return 2

    llm_args = None
    if not args.no_llm:
        spec = provider_spec("deepseek")
        try:
            provider_config = load_provider_config(spec.name)
        except Exception as exc:  # noqa: BLE001 - report setup failure per batch
            print(f"LLM setup failed: {exc}", file=sys.stderr)
            return 2
        llm_args = SimpleNamespace(
            api_key=provider_config.api_key,
            provider=spec.name,
            model=provider_config.model or spec.default_model,
            base_url=provider_config.base_url,
            llm_timeout=120.0,
        )

    started = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    summary: dict = {
        "started_at_utc": started.isoformat(),
        "projects_root": str(projects_root),
        "reports_root": str(reports_root),
        "overwrite": args.overwrite,
        "llm_enabled": not args.no_llm,
        "allow_partial": args.allow_partial,
        "projects": [],
    }
    failures = 0
    for index, project in enumerate(projects, 1):
        source_root = projects_root / project
        reports = [
            ReportRef(path.resolve())
            for path in sorted(
                (reports_root / project).glob("report-*.html")
            )
        ]
        destination = source_root / "compile_commands.json"
        previous = destination.is_file()
        print(
            f"[{index}/{len(projects)}] {project}: {len(reports)} reports, "
            f"existing={previous}",
            flush=True,
        )
        started_project = time.monotonic()
        record = {
            "project": project,
            "source_root": str(source_root),
            "reports": len(reports),
            "existing_database": previous,
        }
        try:
            result = generate_compile_commands(
                source_root,
                reports,
                overwrite=args.overwrite,
                args=llm_args,
                allow_llm=not args.no_llm,
                allow_partial=args.allow_partial,
                timeout=args.timeout,
            )
            record.update({
                "status": "ok",
                **result.to_dict(),
                "elapsed_sec": round(time.monotonic() - started_project, 1),
            })
            print(
                f"  OK source={result.source} entries={result.entry_count} "
                f"warnings={len(result.warnings)}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - continue the batch
            failures += 1
            record.update({
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "database_preserved": destination.is_file(),
                "elapsed_sec": round(time.monotonic() - started_project, 1),
            })
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)
        summary["projects"].append(record)
        write_json_atomic(Path(args.summary), summary)

    summary.update({
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.monotonic() - started_monotonic, 1),
        "ok": len(projects) - failures,
        "failed": failures,
    })
    write_json_atomic(Path(args.summary), summary)
    print(f"Summary: {args.summary}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
