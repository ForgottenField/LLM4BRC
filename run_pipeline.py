#!/usr/bin/env python3
"""Integrated Stage 1-5 analysis pipeline — the CLI entry point.

The default execution path runs report parsing, project assembly, trace
anchoring, critical-branch extraction, constraint solving, semantic recovery,
critical-path coverage, unified constraint extraction, and final path
feasibility. Every report result
contains per-stage timing and LLM token accounting.

**This file is only the runner.**  The implementation lives in
``pipeline`` (see that package's ``__init__`` for the
layer map); this module parses the arguments, loads API credentials, configures
logging, resolves every work item up front so a misinvocation fails in seconds,
and hands the list to the batch driver.  The compatibility block below
re-exports the names the harness tools (``tools/``) and the CLI tests import
from here — those imports are unchanged by the move, on purpose.

Usage:
    python3 run_pipeline.py --report <path/to/report.html>
    python3 run_pipeline.py --source-root ~/csa_reports/project/faiss --report <path>
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

_HERE = Path(__file__).resolve().parent

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-5s %(name)s: %(message)s",
)
logger = logging.getLogger("path_selection")

HERE = _HERE

# ─── Compatibility re-exports ────────────────────────────────────────────────────
# The implementation lives in pipeline.*.  These names are
# re-bound here because the harness tools (tools/abc_compare.py,
# tools/replay_steps1to6.py, tools/probe_report_consistency.py) and the CLI tests
# (tests/test_report_frontend/test_cli_integration.py,
# tests/test_analysis/test_location_only_verdict.py) import them from this
# module.  Keeping the block means the move changed no import site.  A test
# asserts each alias is the *same object* as the pipeline module's attribute, so
# it cannot rot into a second, divergent definition.
#
# Note the three genuinely-owned imports just below (CFGCacheSet,
# _resolve_source_file_for_cfg, build_dense_path_annotations): the tools got
# those from this module's import block before the refactor, so they are kept
# pointing at their real home rather than re-exported through the pipeline.
from graph.cfg.cache import CFGCacheSet  # noqa: F401
from graph.cfg.feasibility import resolve_source_file_for_cfg  # noqa: F401
from path.seeds import build_dense_path_annotations  # noqa: F401
from llm_client.config import PROVIDER_SPECS, provider_spec
from llm_client.credentials import DEFAULT_API_KEY_FILE, load_provider_config
from report_frontend import ReportFrontend, ReportRef  # noqa: F401
from report_frontend.adapters.base import describe_adapters_table
from tree_sitter_backend import (
    clear_graph_cache,
    clear_preprocess_cache,
    configure_graph_cache,
    configure_preprocess_cache,
    get_graph_cache,
    get_preprocess_cache,
    graph_cache_stats,
    preprocess_cache_stats,
)

from pipeline import (  # noqa: F401
    code_model_report,
    report_fields,
    report_key,
    report_out_path,
)
from pipeline import (
    collect_reports,
    CompileCommandsError,
    ensure_compile_commands,
    is_report_file,
    run_batch,
)
from pipeline import DEFAULT_PROJECTS_DIR  # noqa: F401
from pipeline import (  # noqa: F401
    check_pdg_artifact_version,
    infer_source_root,
    resolve_paths,
    load_cfg_cache,
    load_sdg,
)
from pipeline import (  # noqa: F401
    infer_entry_function,
    build_slice_mask,
    parse_report,
    segment_path,
)
from pipeline.results import (
    capture_console,
    configure_results_args,
    create_results_layout,
    write_manifest,
)

# Legacy underscore-prefixed names remain available for evaluation scripts.
# They are aliases, not wrappers, so there is still one implementation.
_collect_reports = collect_reports
_is_report_file = is_report_file
_check_pdg_artifact_version = check_pdg_artifact_version
_infer_source_root = infer_source_root
_resolve_paths = resolve_paths
_resolve_source_file_for_cfg = resolve_source_file_for_cfg
_infer_entry_function = infer_entry_function


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Integrated Stage 1-5 analyzer (trace anchoring, constraints, "
            "semantic recovery, path coverage, and feasibility). Single --report, or "
            "batch-scan a project's reports dir with "
            "--project / --projects-dir, or an arbitrary directory with --scan-dir."
        ),
    )
    parser.add_argument("--report", default=None,
                        help="Path to a single CSA report HTML file")
    parser.add_argument("--scan-dir", default=None,
                        help="Batch mode: recursively process all report-*.html under this dir")
    parser.add_argument("--project", default=None,
                        help="Project name or source-root path. Without --report, scans "
                             "<projects-dir>/<project>/reports/ (TP, FP).")
    parser.add_argument("--projects-dir", default=str(DEFAULT_PROJECTS_DIR),
                        help=f"Base dir containing project source trees "
                             f"(default: {DEFAULT_PROJECTS_DIR})")
    parser.add_argument("--source-root", default=None,
                        help="Explicit source root (overrides --project inference)")
    parser.add_argument(
        "--pdg",
        default=None,
        help="Path to an exact PDG JSON file; supplying it selects the exact "
             "backend.",
    )
    parser.add_argument(
        "--callgraph",
        default=None,
        help="Path to a native callgraph JSON artifact. If omitted, the "
             "pipeline loads callgraph_<project>.json or derives a direct "
             "call graph from the SDG.",
    )
    parser.add_argument("--cfg-cache", default=None, help="Path to CFG cache JSON file")
    parser.add_argument("--output", default=None,
                        help="Results JSON path: the file itself for a single "
                             "--report run, or the DIRECTORY holding one "
                             "path_selection_<report>.json per report in batch "
                             "mode (default: output/path_selection_<report>.json)")
    parser.add_argument("--batch-summary", default=None,
                        help="Batch aggregate JSON path (default: "
                             "output/batch_summary.json).  Separate from --output "
                             "so the aggregate cannot overwrite a report's result.")
    parser.add_argument("--max-reports", type=int, default=None,
                        help="Batch mode: process at most this many reports (no cap by default)")
    parser.add_argument("--report-format", default=None,
                        help="Pin the report adapter (e.g. csa-html, sarif) instead "
                             "of detecting it from the file's content. Use when the "
                             "detector reports an ambiguous or unknown format. "
                             "See --list-formats.")
    parser.add_argument("--list-formats", action="store_true",
                        help="Print the registered report adapters and exit.")
    parser.add_argument("--list-findings", action="store_true",
                        help="Print every finding in --report (id, rule, location) "
                             "and exit — the selectors --report accepts as "
                             "'<path>::<finding id>'.")
    parser.add_argument("--provider", choices=sorted(PROVIDER_SPECS),
                        default="deepseek",
                        help="LLM provider (default: deepseek).")
    parser.add_argument("--model", default=None,
                        help="Provider model override; defaults are provider-specific.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Provider API base URL override; config/api_key.json is used otherwise.",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=None,
        help=(
            "Optional per-request LLM timeout in seconds. By default no "
            "client-side timeout is applied."
        ),
    )
    parser.add_argument(
        "--llm-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override provider thinking mode for every LLM call. "
            "Use --no-llm-thinking to disable reasoning when supported; "
            "the default leaves the provider setting unchanged."
        ),
    )
    parser.add_argument(
        "--llm-reasoning-effort",
        choices=("low", "medium", "high"),
        default="low",
        help=(
            "Override provider reasoning effort when supported. "
            "Defaults to low-thinking analysis for all LLM calls."
        ),
    )
    parser.add_argument("--results-root", default=None,
                        help="Root for timestamped run outputs (default: ./results).")
    parser.add_argument("--api-key-file", default=str(DEFAULT_API_KEY_FILE),
                        help="JSON credential file (default: config/api_key.json).")
    parser.add_argument("--no-lite-graph", action="store_true",
                        help="Disable the Tree-sitter fast path and require an "
                             "exact Clang/PDG artifact.")
    parser.add_argument("--lite-graph-timeout", type=float, default=30.0,
                        help="Timeout in seconds for one isolated Tree-sitter "
                             "graph build (default: 30).")
    parser.add_argument(
        "--project-syntax-index",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Build or load a project-wide syntax-only Tree-sitter index before "
            "on-demand call expansion (default: enabled)."
        ),
    )
    parser.add_argument(
        "--project-syntax-index-timeout",
        type=float,
        default=300.0,
        help=(
            "Timeout in seconds for each project syntax-index parser batch "
            "(default: 300)."
        ),
    )
    parser.add_argument(
        "--project-syntax-index-chunk-size",
        type=int,
        default=256,
        help=(
            "Maximum source files in each isolated project syntax-index "
            "batch (default: 256)."
        ),
    )
    parser.add_argument(
        "--project-syntax-index-parallelism",
        type=int,
        default=8,
        help=(
            "Maximum isolated project syntax-index batches parsed "
            "concurrently (default: 8)."
        ),
    )
    parser.add_argument("--max-call-depth", type=int, default=3,
                        help="Maximum on-demand callee expansion depth during "
                             "Stage 3 (default: 3).")
    parser.add_argument("--max-patterns", type=int, default=200_000,
                        help="Maximum Stage 3 path patterns to materialize.")
    parser.add_argument("--max-graph-states", type=int, default=200_000,
                        help="Maximum Stage 3 CFG branch-state states.")
    parser.add_argument(
        "--max-loop-iterations",
        type=int,
        default=2,
        help=(
            "Maximum sensitive-loop back-edge traversals per SCC during "
            "Stage 3 path-space construction (default: 2)."
        ),
    )
    parser.add_argument(
        "--max-loop-paths-per-scc",
        type=int,
        default=64,
        help=(
            "Maximum unique branch-mask states retained per sensitive SCC "
            "(default: 64)."
        ),
    )
    parser.add_argument(
        "--stage5-max-feasible-paths",
        dest="stage5_max_feasible_paths",
        type=int,
        default=128,
        help=(
            "Hard cap for exact feasible paths before per-path verification; "
            "exceeding it returns UNKNOWN (default: 128; 0 disables the cap)."
        ),
    )
    parser.add_argument(
        "--stage5-max-paths",
        dest="stage5_max_paths",
        type=int,
        default=0,
        help=(
            "Maximum exact paths selected by Stage 5; 0 explores the "
            "materialized feasible path space exhaustively."
        ),
    )
    parser.add_argument(
        "--stage5-source-lines",
        dest="stage5_source_lines", type=int, default=60,
                        help="Maximum source lines per function in a Stage 5 prompt.")
    parser.add_argument(
        "--stage5-semantic-limit",
        dest="stage5_semantic_limit", type=int, default=32,
                        help="Maximum semantic constraints included per Stage 5 path.")
    parser.add_argument(
        "--stage5-llm-parallelism",
        dest="stage5_llm_parallelism",
        type=int,
        default=2,
        help=(
            "Maximum independent Stage 5 paths analyzed concurrently "
            "(default: 2)."
        ),
    )
    parser.add_argument(
        "--stage5-scout-first",
        dest="stage5_scout_first",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Solve one representative path before parallel batches so its "
            "UNSAT core can prune later paths (default: enabled)."
        ),
    )
    parser.add_argument(
        "--stage5-scout-min-paths",
        dest="stage5_scout_min_paths",
        type=int,
        default=4,
        help=(
            "Minimum number of feasible paths before scout-first scheduling "
            "is enabled (default: 4)."
        ),
    )
    parser.add_argument(
        "--stage5-split-constraint-construction",
        dest="stage5_split_constraint_construction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Solve constraints for all paths in a batch before running "
            "construction validation for SAT paths (default: enabled)."
        ),
    )
    parser.add_argument(
        "--stage4-semantic-cases-per-batch",
        dest="stage4_semantic_cases_per_batch",
        type=int,
        default=6,
        help=(
            "Maximum semantic cases in one Stage 4 fact-extraction "
            "LLM request (default: 6)."
        ),
    )
    parser.add_argument(
        "--stage4-semantic-parallelism",
        dest="stage4_semantic_parallelism",
        type=int,
        default=3,
        help=(
            "Maximum Stage 4 semantic fact batches analyzed concurrently "
            "(default: 3)."
        ),
    )
    parser.add_argument(
        "--stage4-semantic-categories",
        dest="stage4_semantic_categories",
        default="call_memory",
        help=(
            "Comma-separated Stage 4 LLM categories; defaults to "
            "call_memory. Available categories: call_memory, state_value, "
            "lifecycle_temporal."
        ),
    )
    parser.add_argument(
        "--stage5-select-only",
        dest="stage5_select_only", action="store_true",
                        help="Build the final Stage 5 plan without LLM solving.")
    parser.add_argument(
        "--generate-poc",
        action="store_true",
        help=(
            "After a Stage 5 TP verdict, optionally generate and simulate a "
            "PoC as debugging evidence. Disabled by default; PoC results do "
            "not change the Stage 5 verdict."
        ),
    )
    parser.add_argument(
        "--poc-max-rounds",
        type=int,
        default=3,
        help="Maximum optional PoC simulation/refinement rounds (default: 3).",
    )
    parser.add_argument(
        "--cache-prewarm-only",
        action="store_true",
        help=(
            "Run only Stages 1-2 to build reusable graph and project syntax "
            "caches, then stop before Stage 3."
        ),
    )
    parser.add_argument(
        "--no-unsat-core-reuse",
        action="store_true",
        help="Disable reuse of previously proven deterministic unsat cores.",
    )
    parser.add_argument(
        "--semantic-llm-candidates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ask the configured LLM for candidate Stage 4 facts on unresolved "
             "calls, external APIs, and complex side effects.",
    )
    parser.add_argument(
        "--compile-commands",
        default=None,
        help="Explicit compilation database. Otherwise the project root and its "
             "subdirectories are scanned before automatic generation.",
    )
    parser.add_argument(
        "--no-auto-compile-commands",
        action="store_true",
        help="Require a manually supplied compile_commands.json instead of "
             "reconstructing one from report evidence.",
    )
    parser.add_argument(
        "--no-preprocess-cache",
        action="store_true",
        help="Disable the persistent compiler-preprocessing cache.",
    )
    parser.add_argument(
        "--preprocess-cache-dir",
        default=None,
        help="Cache root for compiler-preprocessed sources. Defaults to "
             "<repo>/cache/preprocess/v1.",
    )
    parser.add_argument(
        "--preprocess-cache-max-gb",
        type=float,
        default=20.0,
        help="Maximum preprocessing cache size in GB (default: 20).",
    )
    parser.add_argument(
        "--preprocess-cache-max-age-days",
        type=float,
        default=30.0,
        help="Maximum preprocessing cache age in days (default: 30).",
    )
    parser.add_argument(
        "--clear-preprocess-cache",
        action="store_true",
        help="Delete the preprocessing cache and exit.",
    )
    parser.add_argument(
        "--graph-cache-dir",
        default=None,
        help="Base cache directory for graph artifacts. Defaults to "
             "<repo>/cache/graph/v1.",
    )
    parser.add_argument(
        "--graph-cache-max-gb",
        type=float,
        default=20.0,
        help="Maximum graph cache size in GB (default: 20).",
    )
    parser.add_argument(
        "--graph-cache-max-age-days",
        type=float,
        default=30.0,
        help="Maximum graph cache age in days (default: 30).",
    )
    parser.add_argument(
        "--clear-graph-cache",
        action="store_true",
        help="Delete the graph cache and exit.",
    )
    parser.add_argument(
        "--list-graph-cache",
        action="store_true",
        help="Print cached graph entries and exit.",
    )
    parser.add_argument(
        "--graph-cache-project",
        default=None,
        help="Project source root used to filter --list-graph-cache.",
    )
    args = parser.parse_args()
    args.unsat_core_reuse = not args.no_unsat_core_reuse
    args.pipeline_version = "stage1-5"

    configure_preprocess_cache(
        enabled=not args.no_preprocess_cache,
        cache_dir=args.preprocess_cache_dir,
        max_gb=args.preprocess_cache_max_gb,
        max_age_days=args.preprocess_cache_max_age_days,
    )
    cache_settings = get_preprocess_cache().settings
    configure_graph_cache(
        enabled=True,
        cache_dir=args.graph_cache_dir,
        max_gb=args.graph_cache_max_gb,
        max_age_days=args.graph_cache_max_age_days,
    )
    graph_cache_settings = get_graph_cache().settings
    if args.clear_preprocess_cache:
        clear_preprocess_cache()
        print("Preprocessing cache cleared.")
        sys.exit(0)
    if args.clear_graph_cache:
        clear_graph_cache()
        print("Graph cache cleared.")
        sys.exit(0)
    if args.list_graph_cache:
        entries = get_graph_cache().list_entries(args.graph_cache_project)
        if not entries:
            print("Graph cache is empty.")
        for entry in entries:
            project = entry.get("project") or {}
            print(
                f"{project.get('name', '?')} "
                f"{project.get('root_fingerprint', '?')} "
                f"{entry.get('kind', '?')} "
                f"{entry.get('key', '?')} "
                f"{entry.get('payload_bytes', 0)} bytes"
            )
        sys.exit(0)

    if args.list_formats:
        print(describe_adapters_table())
        sys.exit(0)

    if args.list_findings:
        if not args.report:
            print("❌ --list-findings needs --report <path>", file=sys.stderr)
            sys.exit(1)
        ref = ReportRef.parse(args.report)
        frontend = ReportFrontend(report_format=args.report_format)
        document = frontend.load_document(ref)
        print(f"{document.path.name}: {len(document.findings)} finding(s) "
              f"[{document.format.value} / {document.analyzer.value}]")
        for finding_id, finding in frontend.iter_findings(ref):
            print(f"  {finding_id}")
            print(f"      {finding.rule_id or '(no rule)'} · {finding.severity.value}"
                  f" · {finding.location.describe()}")
            if finding.message:
                print(f"      {finding.message.splitlines()[0][:160]}")
        sys.exit(0)

    reports = collect_reports(args)
    if args.max_reports:
        reports = reports[: args.max_reports]
    if not reports:
        print("No reports found to process.", file=sys.stderr)
        sys.exit(1)

    project_hint = _project_hint(args, reports)
    layout = create_results_layout(args.results_root, project_hint)
    configure_results_args(args, layout)
    started_at = datetime.now(timezone.utc)
    manifest = {
        "run_id": layout.run_id,
        "started_at_utc": started_at.isoformat(),
        "status": "running",
        "project": project_hint,
        "provider": args.provider,
        "model": args.model or provider_spec(args.provider).default_model,
        "pipeline_version": args.pipeline_version,
        "optional_poc_generation": {
            "enabled": bool(args.generate_poc),
            "max_rounds": int(args.poc_max_rounds),
            "affects_verdict": False,
        },
        "report_count": len(reports),
        "preprocess_cache": {
            "enabled": not args.no_preprocess_cache,
            "directory": str(cache_settings.root),
            "max_gb": args.preprocess_cache_max_gb,
            "max_age_days": args.preprocess_cache_max_age_days,
        },
        "graph_cache": {
            "enabled": True,
            "directory": str(graph_cache_settings.root),
            "max_gb": args.graph_cache_max_gb,
            "max_age_days": args.graph_cache_max_age_days,
        },
        "reports": [ref.key for ref in reports],
        "results": {
            "project_dir": str(layout.project_dir),
            "reports_dir": str(layout.reports_dir),
            "pocs_dir": str(layout.pocs_dir),
            "batch_summary": str(args.batch_summary),
            "log": str(layout.log_path),
        },
    }
    write_manifest(layout, manifest)

    spec = provider_spec(args.provider)
    try:
        provider_config = load_provider_config(
            args.provider,
            args.api_key_file,
        )
    except Exception as exc:
        manifest.update({
            "status": "blocked",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
        })
        write_manifest(layout, manifest)
        print(
            f"❌ {exc}; "
            f"run metadata saved to {layout.manifest_path}",
            file=sys.stderr,
        )
        sys.exit(1)
    args.api_key = provider_config.api_key
    args.model = args.model or provider_config.model or spec.default_model
    args.base_url = args.base_url or provider_config.base_url
    manifest["model"] = args.model
    manifest["base_url_configured"] = bool(args.base_url)
    write_manifest(layout, manifest)
    logger.info(
        "Using LLM provider: %s model=%s base_url_configured=%s",
        spec.name,
        args.model,
        bool(args.base_url),
    )

    # Fail fast: resolve every report's source root / PDG *before* the first LLM
    # call.  Otherwise a misinvocation is either silently analysed against the
    # wrong project (the removed fallback) or reported as a per-report ERROR row
    # only after tens of minutes of unrelated work.
    source_roots: set[Path] = set()
    reports_by_root: dict[Path, list[ReportRef]] = {}
    for rp in reports:
        try:
            _, _, pdg_path, source_root = resolve_paths(
                args, rp, require_pdg=args.no_lite_graph,
            )
        except (ValueError, FileNotFoundError) as e:
            manifest.update({
                "status": "preflight_failed",
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "error": str(e),
            })
            write_manifest(layout, manifest)
            print(f"❌ {rp.key}: {e}", file=sys.stderr)
            sys.exit(2)
        source_roots.add(source_root)
        reports_by_root.setdefault(source_root, []).append(rp)
        logger.info(
            "Resolved %s → source_root=%s | exact_pdg=%s",
            rp.key, source_root, pdg_path.name if pdg_path else "not required",
        )

    compile_db_paths: set[Path] = set()
    compile_db_results: list[dict] = []
    compile_db_by_root: dict[Path, Path] = {}
    if not args.no_lite_graph and not args.pdg:
        if args.compile_commands and len(source_roots) > 1:
            message = (
                "--compile-commands names one file but this run resolves "
                f"{len(source_roots)} source roots. Run each project separately "
                "or omit it so each project can reuse or generate its own "
                "compile_commands.json."
            )
            manifest.update({
                "status": "preflight_failed",
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "error": message,
            })
            write_manifest(layout, manifest)
            print(f"❌ {message}", file=sys.stderr)
            sys.exit(2)
        for source_root in source_roots:
            try:
                result = ensure_compile_commands(
                    source_root,
                    reports_by_root[source_root],
                    explicit_path=args.compile_commands,
                    auto_generate=not args.no_auto_compile_commands,
                    report_format=args.report_format,
                    args=args,
                    allow_llm=not args.no_auto_compile_commands,
                    timeout=max(30.0, args.lite_graph_timeout),
                )
            except (CompileCommandsError, OSError) as exc:
                message = (
                    f"{source_root}: compile database preflight failed: {exc}"
                )
                manifest.update({
                    "status": "preflight_failed",
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "error": message,
                })
                write_manifest(layout, manifest)
                print(f"❌ {message}", file=sys.stderr)
                sys.exit(2)
            compile_db_paths.add(result.path)
            compile_db_by_root[source_root] = result.path
            compile_db_results.append(result.to_dict())
            logger.info(
                "Compile database for %s: %s (%s, %d entries)",
                source_root,
                result.path,
                result.source,
                result.entry_count,
            )
            for warning in result.warnings:
                logger.warning("compile database: %s", warning)

        args.compile_commands_by_root = compile_db_by_root

    actual_project = (
        next(iter(source_roots)).name if len(source_roots) == 1 else "mixed"
    )
    manifest.update({
        "project": actual_project,
        "source_roots": sorted(str(path) for path in source_roots),
        "exact_pdg": str(pdg_path) if pdg_path else None,
        "graph_strategy": "exact" if args.no_lite_graph else "tree-sitter-first",
        "compile_commands": sorted(str(path) for path in compile_db_paths),
        "compile_commands_resolution": compile_db_results,
    })
    write_manifest(layout, manifest)

    root_logger = logging.getLogger()
    file_handler = logging.FileHandler(layout.log_path, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(levelname)-5s %(name)s: %(message)s")
    )
    root_logger.addHandler(file_handler)
    try:
        with capture_console(layout.log_path):
            summary = run_batch(args, reports)
        manifest.update({
            "status": "completed",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(time.time() - started_at.timestamp(), 1),
            "summary": {
                key: summary[key]
                for key in ("total", "tp", "fp", "unknown", "error")
            },
            "llm": summary.get("llm", {}),
            "preprocess_cache_stats": preprocess_cache_stats(),
            "graph_cache_stats": graph_cache_stats(),
        })
    except BaseException as exc:
        manifest.update({
            "status": "failed",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(time.time() - started_at.timestamp(), 1),
            "error": str(exc),
        })
        raise
    finally:
        root_logger.removeHandler(file_handler)
        file_handler.close()
        write_manifest(layout, manifest)


def _project_hint(args, reports) -> str:
    for value in (getattr(args, "source_root", None), getattr(args, "project", None)):
        if value:
            return Path(str(value)).name
    if getattr(args, "scan_dir", None):
        return Path(args.scan_dir).name
    if reports:
        return reports[0].path.parent.name
    return "unknown"


if __name__ == "__main__":
    main()
