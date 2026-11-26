#!/usr/bin/env python3
"""Run Stages 1-6, with optional coverage-guided Stage 7 LLM solving."""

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
from pipeline.path_coverage import analyze_path_coverage
from pipeline.stage7_path_selection import (
    analyze_stage7,
    build_stage7_selection_plan,
)
from pipeline.runner import (
    _stage1_assemble,
    _stage1_parse,
    _stage1_resolve_entry,
    _stage2_trace,
    _stage3_slice,
)
from pipeline.semantic_constraints import recover_semantic_constraints
from pipeline.stages import stage_label
from report.models import code_model_of
from report_frontend import ReportRef
from llm_client.base import LLMConfig, LLMRequest
from llm_client.config import provider_spec
from llm_client.credentials import load_provider_config
from llm_client.factory import ProviderFactory


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Stage 6 critical T/F/N path patterns without LLM calls."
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
    parser.add_argument("--max-patterns", type=int, default=200_000)
    parser.add_argument("--max-graph-states", type=int, default=200_000)
    parser.add_argument(
        "--include-patterns",
        action="store_true",
        help="Include generated path patterns in the JSON output.",
    )
    parser.add_argument("--pattern-output-limit", type=int, default=5_000)
    parser.add_argument(
        "--run-stage7",
        action="store_true",
        help="Run path selection and LLM feasibility solving after Stage 6.",
    )
    parser.add_argument(
        "--stage7-max-paths",
        type=int,
        default=0,
        help=(
            "Maximum exact paths selected by Stage 7; 0 explores all "
            "materialized feasible paths."
        ),
    )
    parser.add_argument(
        "--stage7-votes",
        type=int,
        default=1,
        help="Deprecated compatibility option; one solver call is used.",
    )
    parser.add_argument(
        "--stage7-select-only",
        action="store_true",
        help="Build the Stage 7 selection plan without calling the LLM.",
    )
    parser.add_argument(
        "--no-unsat-core-reuse",
        action="store_true",
        help="Disable reuse of deterministic unsat cores across paths.",
    )
    parser.add_argument("--stage7-source-lines", type=int, default=60)
    parser.add_argument("--stage7-semantic-limit", type=int, default=32)
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-file", default="")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output" / "path_coverage_analysis.json",
    )
    return parser


def _reports(args) -> list[tuple[Path, str]]:
    selected = []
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
    root = (args.projects_root / project).resolve()
    compile_db = root / "compile_commands.json"
    compile_commands = compile_db if compile_db.is_file() else None
    stage_args = SimpleNamespace(
        report_format=None,
        lite_graph_timeout=args.lite_graph_timeout,
        no_lite_graph=False,
        pdg=None,
        callgraph=None,
        max_call_depth=args.max_call_depth,
        compile_commands=(
            str(compile_commands) if compile_commands is not None else None
        ),
        compile_commands_by_root=(
            {str(root): str(compile_commands)}
            if compile_commands is not None else {}
        ),
    )
    ref = ReportRef(report.resolve())
    stage1 = _stage1_parse(stage_args, ref, root)
    lite = build_lite_graph(
        stage1.loaded,
        root,
        timeout=args.lite_graph_timeout,
        compile_commands=compile_commands,
    )
    if not lite.available:
        raise RuntimeError(lite.error or "Tree-sitter graph unavailable")
    assembled = _stage1_assemble(
        root,
        None,
        None,
        stage1.parsed_report,
        lite_graph=lite,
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
        root,
        stage1.loaded,
        lite,
        assembled.function_catalog,
    )
    stage3 = _stage3_slice(
        assembled.sdg,
        stage1.parsed_report,
        stage1.bug_path,
        root,
        0.0,
        trace_execution=stage2.trace,
        function_catalog=assembled.function_catalog,
        lite_graph=lite,
        compile_commands=compile_commands,
        max_call_depth=args.max_call_depth,
    )
    representation = build_constraint_representation(
        stage2.trace,
        critical_analysis=stage3.critical_analysis,
        sdg=assembled.sdg,
        function_catalog=assembled.function_catalog,
    )
    recovery = recover_semantic_constraints(
        stage1.parsed_report,
        root,
        trace_execution=stage2.trace,
        critical_analysis=stage3.critical_analysis,
        constraint_representation=representation,
        function_catalog=assembled.function_catalog,
        sdg=assembled.sdg,
        code_model=code_model_of(stage1.parsed_report, str(root)),
    )
    coverage = analyze_path_coverage(
        stage1.parsed_report,
        stage2.trace,
        stage3.critical_analysis,
        recovery,
        assembled.sdg,
        assembled.function_catalog,
        max_patterns=args.max_patterns,
        max_graph_states=args.max_graph_states,
    )
    result = {
        "report": ref.key,
        "project": project,
        "function": stage1.entry_fn,
        "path_coverage": coverage.to_dict(
            include_patterns=args.include_patterns,
            pattern_limit=args.pattern_output_limit,
        ),
    }
    if getattr(args, "run_stage7", False):
        if args.stage7_select_only:
            result["stage7_selection_plan"] = (
                build_stage7_selection_plan(
                    coverage,
                    assembled.function_catalog,
                    recovery.constraint_index,
                    max_paths=args.stage7_max_paths,
                    max_source_lines_per_function=args.stage7_source_lines,
                    max_semantic_constraints=args.stage7_semantic_limit,
                    trace=stage2.trace,
                    report_function=str(
                        getattr(
                            stage1.parsed_report.metadata,
                            "function_name",
                            "",
                        ) or ""
                    ),
                    constraint_representation=representation,
                ).to_dict()
            )
        else:
            result["stage7"] = analyze_stage7(
                stage1.parsed_report,
                coverage,
                assembled.function_catalog,
                recovery.constraint_index,
                llm_call=_stage7_llm_call(args),
                max_paths=args.stage7_max_paths,
                vote_count=args.stage7_votes,
                max_source_lines_per_function=args.stage7_source_lines,
                max_semantic_constraints=args.stage7_semantic_limit,
                trace=stage2.trace,
                constraint_representation=representation,
                enable_unsat_core_reuse=not args.no_unsat_core_reuse,
            ).to_dict()
    return result


def _stage7_llm_call(args):
    spec = provider_spec(args.provider)
    provider_config = load_provider_config(
        spec.name,
        args.api_key_file or None,
    )
    api_key = args.api_key or provider_config.api_key
    if not api_key:
        print(
            "Stage 7: no API key found; path solving will return UNKNOWN.",
        )
        return None
    model = args.model or provider_config.model or spec.default_model
    base_url = args.base_url or provider_config.base_url
    provider = ProviderFactory.create(LLMConfig(
        provider_name=spec.name,
        api_key=api_key,
        base_url=base_url,
        default_model=model,
        default_timeout=120.0,
    ))
    call_index = 0

    def call(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal call_index
        response = provider.send(LLMRequest(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            model=model,
            temperature=0.1 if call_index % 3 else 0.0,
            max_tokens=max_tokens,
            timeout=120.0,
        ))
        call_index += 1
        return response.content

    return call


def main() -> int:
    args = _parser().parse_args()
    results = []
    for report, project in _reports(args):
        print(f"[path-coverage] {project}/{report.name}")
        started = time.time()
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
        coverage = result.get("path_coverage", {})
        metrics = coverage.get("report_path_metrics", {})
        print(
            f"{stage_label(6)}: "
            f"{coverage.get('coverage_obligation_count', 0)} coverage "
            f"obligation(s), "
            f"cover_rules={coverage.get('cover_rule_counts', {})}"
        )
        print(
            "  "
            f"critical={coverage.get('critical_branch_count', 0)} "
            f"obligations={coverage.get('coverage_obligation_count', 0)} "
            f"candidate_patterns={coverage.get('candidate_pattern_count', 0)} "
            f"materialized={coverage.get('materialized_pattern_count', 0)} "
            f"counts={coverage.get('counts', {})} "
            f"structural_fp={coverage.get('structural_fp', False)} "
            f"report_path_survives="
            f"{metrics.get('observed_pattern_survives')} "
            f"elapsed={time.time() - started:.2f}s"
        )
        stage7 = result.get("stage7")
        selection_plan = result.get("stage7_selection_plan")
        if selection_plan:
            print(
                f"{stage_label(7)} selection: "
                f"feasible_paths="
                f"{selection_plan['feasible_path_count']} "
                f"selected={selection_plan['selected_path_count']} "
                f"branch_outcomes="
                f"{selection_plan['selected_branch_outcomes']}/"
                f"{selection_plan['total_branch_outcomes']} "
                f"coverage="
                f"{selection_plan['branch_outcome_coverage']}"
            )
        if stage7:
            print(
                f"{stage_label(7)}: verdict={stage7['verdict']} "
                f"feasible_paths="
                f"{stage7['selection_plan']['feasible_path_count']} "
                f"selected={stage7['evaluated_path_count']} "
                f"tp_paths={stage7['conclusive_bug_path_count']} "
                f"fp_paths={stage7['conclusive_no_bug_path_count']} "
                f"unknown_paths={stage7['unknown_path_count']} "
                f"reason={stage7['reason']}"
            )
        results.append(result)
    write_json_atomic(args.output, {"reports": results})
    print(f"Wrote {args.output}")
    return 0 if all(item["status"] == "ok" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
