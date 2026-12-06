"""Unified final-stage feasibility services."""

from __future__ import annotations

from typing import Any

from pipeline.models import (
    ReportPathAnalysis,
    Stage4UnifiedConstraints,
)
from pipeline.report_path_solver import ReportPathConstraintSolver


def run_path_constraint_precheck(
    analyzer,
    parsed_report,
    source_root,
    unified: Stage4UnifiedConstraints,
    *,
    sdg=None,
    compile_commands=None,
    trace_execution=None,
    function_catalog=None,
    vote_count: int = 1,
) -> ReportPathAnalysis:
    """Run deterministic path checks; exact-path analysis owns LLM solving."""
    solver = ReportPathConstraintSolver(
        analyzer,
        parsed_report,
        source_root,
        sdg=sdg,
        compile_commands=compile_commands,
        trace_execution=trace_execution,
        function_catalog=function_catalog,
        vote_count=vote_count,
    )
    result = solver.solve(
        unified.path_constraint_ir,
        semantic_facts=unified.semantic_fact_ir.facts,
        project_constraints=unified.project_constraints,
        bundle=unified.global_bundle,
        run_special_checks=False,
    )
    analyzer._global_constraint_solution = result.to_dict()
    analyzer._global_constraint_bundle = unified.global_bundle
    hard_constraints = unified.path_constraint_ir.hard_constraints()
    cumulative_state = unified.path_constraint_ir.cumulative_state()
    return ReportPathAnalysis(
        hard_constraints=hard_constraints,
        cumulative_state=cumulative_state,
        elapsed_sec=0.0,
        num_hard_constraints=len(hard_constraints),
        num_state_bindings=len(cumulative_state),
        constraint_solution=result.to_dict(),
        path_constraint_ir=unified.path_constraint_ir,
        status=result.status,
        contradictions=list(result.contradictions),
        derived_facts=list(result.derived_facts),
        missing_information=list(result.missing_information),
        report_contradictions=[],
        entry_finding=None,
    )


def final_stage_bundle(
    *,
    path_constraint_precheck: ReportPathAnalysis,
    unified: Stage4UnifiedConstraints,
    coverage,
    path_selection,
    verdict: str,
    reason: str,
    diagnostics=(),
) -> dict[str, Any]:
    """Serialize the common Stage 5 result shape."""
    path_selection_summary = (
        path_selection.to_dict()
        if hasattr(path_selection, "to_dict") else path_selection
    )
    return {
        "verdict": verdict,
        "reason": reason,
        "path_constraint_precheck": path_constraint_precheck.to_dict()
        if hasattr(path_constraint_precheck, "to_dict")
        else path_constraint_precheck,
        "path_selection": (
            {
                key: value
                for key, value in path_selection_summary.items()
                if key != "path_results"
            }
            if isinstance(path_selection_summary, dict)
            else path_selection_summary
        ),
        # Keep the detailed evidence for every selected path. This is needed
        # to diagnose whether an UNKNOWN verdict came from constraint solving,
        # construction, or post-solve report relevance checks.
        "path_results": (
            path_selection_summary.get("path_results", [])
            if isinstance(path_selection_summary, dict) else []
        ),
        "coverage": coverage.to_dict(include_patterns=False)
        if hasattr(coverage, "to_dict") else coverage,
        "constraint_ir_counts": unified.constraint_ir.counts(),
        "diagnostics": list(diagnostics),
    }


__all__ = [
    "final_stage_bundle",
    "run_path_constraint_precheck",
]
