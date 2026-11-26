#!/usr/bin/env python3
"""Run deterministic stages 1-5 and report semantic-constraint recovery."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pipeline.execution_constraints import build_constraint_representation
from pipeline.io import write_json_atomic
from pipeline.lite_graph import build_lite_graph
from pipeline.runner import (
    _stage1_assemble,
    _stage1_parse,
    _stage1_resolve_entry,
    _stage2_trace,
    _stage3_slice,
)
from pipeline.semantic_constraints import recover_semantic_constraints
from pipeline.semantic_fact_llm import recover_llm_semantic_facts
from report.models import code_model_of
from report_frontend import ReportRef
from llm_client.base import LLMConfig
from llm_client.config import provider_spec
from llm_client.credentials import load_provider_config
from services.path_analyzer import FPAnalyzer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Recover Stage 5 semantic constraints without Stage 4 LLM solving "
            "or path-space exploration."
        ),
    )
    parser.add_argument(
        "--reports-root",
        type=Path,
        default=Path("/workspace/dataset/csa_report/confirmed_reports"),
    )
    parser.add_argument(
        "--projects-root",
        type=Path,
        default=Path("/workspace/dataset/project"),
    )
    parser.add_argument("--report-name", default="")
    parser.add_argument("--project", default="")
    parser.add_argument("--max-reports", type=int, default=1)
    parser.add_argument("--max-call-depth", type=int, default=3)
    parser.add_argument("--lite-graph-timeout", type=float, default=60.0)
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output" / "semantic_constraints_audit.json",
    )
    return parser


def _arguments(compile_commands: Path | None, timeout: float, depth: int):
    return SimpleNamespace(
        report_format=None,
        lite_graph_timeout=timeout,
        no_lite_graph=False,
        pdg=None,
        callgraph=None,
        max_call_depth=depth,
        compile_commands=(
            str(compile_commands) if compile_commands is not None else None
        ),
        compile_commands_by_root=(
            {str(compile_commands.parent): str(compile_commands)}
            if compile_commands is not None else {}
        ),
    )


def _reports(args) -> list[tuple[Path, str]]:
    selected: list[tuple[Path, str]] = []
    for report in sorted(args.reports_root.rglob("report-*.html")):
        project = report.parent.name
        if args.project and project != args.project:
            continue
        if args.report_name and args.report_name not in {
            report.name,
            report.stem,
        }:
            continue
        selected.append((report, project))
    return selected[:max(0, args.max_reports)]


def _analyze(report: Path, project: str, args) -> dict:
    source_root = (args.projects_root / project).resolve()
    default_database = source_root / "compile_commands.json"
    compile_commands = (
        default_database if default_database.is_file() else None
    )
    stage_args = _arguments(
        compile_commands,
        args.lite_graph_timeout,
        args.max_call_depth,
    )
    report_ref = ReportRef(report.resolve())
    stage1 = _stage1_parse(stage_args, report_ref, source_root)
    lite_graph = build_lite_graph(
        stage1.loaded,
        source_root,
        timeout=args.lite_graph_timeout,
        compile_commands=compile_commands,
    )
    if not lite_graph.available:
        raise RuntimeError(lite_graph.error or "Tree-sitter graph unavailable")
    assembled = _stage1_assemble(
        source_root,
        None,
        None,
        stage1.parsed_report,
        lite_graph=lite_graph,
        loaded=stage1.loaded,
        bug_path=stage1.bug_path,
    )
    _stage1_resolve_entry(
        stage1.entry_fn,
        assembled.sdg,
        stage1.parsed_report,
    )
    stage2 = _stage2_trace(
        stage1.parsed_report,
        stage1.bug_path,
        assembled.sdg,
        source_root,
        stage1.loaded,
        lite_graph,
        assembled.function_catalog,
    )
    stage3 = _stage3_slice(
        assembled.sdg,
        stage1.parsed_report,
        stage1.bug_path,
        source_root,
        0.0,
        trace_execution=stage2.trace,
        function_catalog=assembled.function_catalog,
        lite_graph=lite_graph,
        compile_commands=compile_commands,
        max_call_depth=args.max_call_depth,
    )
    representation = build_constraint_representation(
        stage2.trace,
        critical_analysis=stage3.critical_analysis,
        sdg=assembled.sdg,
        function_catalog=assembled.function_catalog,
    )
    recovery_started = time.perf_counter()
    recovery = recover_semantic_constraints(
        stage1.parsed_report,
        source_root,
        trace_execution=stage2.trace,
        critical_analysis=stage3.critical_analysis,
        constraint_representation=representation,
        function_catalog=assembled.function_catalog,
        sdg=assembled.sdg,
        code_model=code_model_of(stage1.parsed_report, str(source_root)),
    )
    recovery_sec = time.perf_counter() - recovery_started
    candidate_count = 0
    raw_candidate_count = 0
    llm_sec = 0.0
    if args.with_llm:
        spec = provider_spec(args.provider)
        provider_config = load_provider_config(
            spec.name,
            args.api_key_file,
        )
        model = (
            args.model
            or provider_config.model
            or spec.default_model
        )
        config = LLMConfig(
            provider_name=spec.name,
            api_key=provider_config.api_key,
            base_url=args.base_url or provider_config.base_url,
            default_model=model,
            default_timeout=120.0,
        )
        analyzer = FPAnalyzer(
            llm_config=config,
            model=model,
            source_root=str(source_root),
            sdg=assembled.sdg,
        )
        llm_started = time.perf_counter()
        candidates = recover_llm_semantic_facts(
            analyzer,
            stage1.parsed_report,
            recovery,
        )
        llm_sec = time.perf_counter() - llm_started
        raw_candidate_count = len(candidates)
        if candidates:
            recovery = recovery.with_additional_facts(
                candidates,
                sdg=assembled.sdg,
            )
            candidate_count = len(recovery.fact_set.candidate_facts())
    return {
        "report": report_ref.key,
        "project": project,
        "function": stage1.entry_fn,
        "trace_regions": len(stage2.trace.regions),
        "dependency_functions": len(
            getattr(stage3.critical_analysis, "dependency_functions", ())
        ),
        "semantic_constraints": recovery.to_dict(),
        "prompt_chars": len(recovery.prompt_text),
        "llm_candidate_count": candidate_count,
        "llm_raw_candidate_count": raw_candidate_count,
        "stage5_recovery_sec": round(recovery_sec, 4),
        "stage5_llm_sec": round(llm_sec, 4),
    }


def main() -> int:
    args = _parser().parse_args()
    results = []
    for report, project in _reports(args):
        print(f"[semantic] {project}/{report.name}")
        try:
            result = _analyze(report, project, args)
        except Exception as exc:  # noqa: BLE001 - audit records failures
            result = {
                "report": report.name,
                "project": project,
                "status": "error",
                "error": str(exc),
            }
        else:
            result["status"] = "ok"
        recovery = result.get("semantic_constraints", {})
        dependency_set = recovery.get("semantic_dependency_set", {})
        facts = recovery.get("semantic_facts", {})
        print(
            "  "
            f"variables={dependency_set.get('variable_count', 0)} "
            f"nodes={dependency_set.get('node_count', 0)} "
            f"edges={dependency_set.get('edge_count', 0)} "
            f"facts={facts.get('fact_count', 0)} "
            f"llm_candidates={result.get('llm_candidate_count', 0)} "
            f"raw_llm_candidates={result.get('llm_raw_candidate_count', 0)} "
            f"functions={recovery.get('summary_count', 0)} "
            f"constraints={recovery.get('constraint_count', 0)} "
            f"counts={recovery.get('constraint_counts', {})}"
            f" stage5={result.get('stage5_recovery_sec', 0.0):.4f}s"
            f" llm={result.get('stage5_llm_sec', 0.0):.4f}s"
        )
        results.append(result)
    write_json_atomic(args.output, {"reports": results})
    print(f"Wrote {args.output}")
    return 0 if all(item["status"] == "ok" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
