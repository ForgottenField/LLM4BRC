"""Stage 7 path selection, constraint bundling, and LLM feasibility solving."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from pipeline.execution_constraints import ConstraintRepresentation
from pipeline.boolean_formula import parse_condition_formula
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.llm_constraint_solver import (
    UnsatCoreRegistry,
    solve_stage7_path_constraints,
)
from pipeline.path_coverage import (
    CriticalBranchObligation,
    PathCoverageAnalysis,
    PathPattern,
    resolve_function_target,
)
from pipeline.semantic_constraint_index import SemanticConstraintIndex
from pipeline.trace_path import TraceExecution
from pipeline.trace_render import render_trace_execution

LLMCall = Callable[[str, str, int], str]


@dataclass(frozen=True)
class Stage7Path:
    """One materialized exact path selected for LLM feasibility analysis."""

    selection_id: str
    pattern_id: str
    score: float
    outcomes: dict[str, tuple[str, ...]]
    witness_outcomes: dict[str, str]
    witness_blocks_by_function: dict[str, tuple[int, ...]]
    source_lines_by_function: dict[str, tuple[int, ...]]
    new_coverage: tuple[str, ...]
    observed_matches: int
    loop_sensitive: bool
    source_context: str
    reported_constraint_context: str
    path_constraints: tuple[dict[str, Any], ...]
    reported_path_constraints: tuple[dict[str, Any], ...]
    reported_state_transitions: tuple[dict[str, Any], ...]
    semantic_constraints: tuple[dict[str, Any], ...]
    constraint_ids: tuple[str, ...]
    omitted_semantic_constraint_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "selection_id": self.selection_id,
            "pattern_id": self.pattern_id,
            "score": round(self.score, 3),
            "outcomes": {
                branch_id: list(values)
                for branch_id, values in self.outcomes.items()
            },
            "witness_outcomes": dict(self.witness_outcomes),
            "witness_blocks_by_function": {
                function: list(blocks)
                for function, blocks in self.witness_blocks_by_function.items()
            },
            "source_lines_by_function": {
                function: list(lines)
                for function, lines in self.source_lines_by_function.items()
            },
            "new_coverage": list(self.new_coverage),
            "observed_matches": self.observed_matches,
            "loop_sensitive": self.loop_sensitive,
            "source_context": self.source_context,
            "reported_constraint_context": self.reported_constraint_context,
            "path_constraints": [dict(item) for item in self.path_constraints],
            "reported_path_constraints": [
                dict(item) for item in self.reported_path_constraints
            ],
            "reported_state_transitions": [
                dict(item) for item in self.reported_state_transitions
            ],
            "semantic_constraints": [
                dict(item) for item in self.semantic_constraints
            ],
            "constraint_ids": list(self.constraint_ids),
            "omitted_semantic_constraint_count": (
                self.omitted_semantic_constraint_count
            ),
        }


@dataclass(frozen=True)
class Stage7SelectionPlan:
    """Coverage-guided subset of the exact feasible path space."""

    feasible_path_count: int
    selected_paths: tuple[Stage7Path, ...]
    selected_path_count: int
    unselected_path_count: int
    total_branch_outcomes: int
    selected_branch_outcomes: int
    strategy: str = "observed_first_coverage_greedy"
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible_path_count": self.feasible_path_count,
            "selected_path_count": self.selected_path_count,
            "unselected_path_count": self.unselected_path_count,
            "total_branch_outcomes": self.total_branch_outcomes,
            "selected_branch_outcomes": self.selected_branch_outcomes,
            "branch_outcome_coverage": (
                self.selected_branch_outcomes / self.total_branch_outcomes
                if self.total_branch_outcomes else None
            ),
            "strategy": self.strategy,
            "diagnostics": list(self.diagnostics),
            "selected_paths": [path.to_dict() for path in self.selected_paths],
        }


@dataclass(frozen=True)
class Stage7Vote:
    status: str
    bug_reachable: bool | None
    confidence: str
    reason: str
    constraint_ids: tuple[str, ...]
    missing_information: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "bug_reachable": self.bug_reachable,
            "confidence": self.confidence,
            "reason": self.reason,
            "constraint_ids": list(self.constraint_ids),
            "missing_information": list(self.missing_information),
        }


@dataclass(frozen=True)
class Stage7PathResult:
    path_id: str
    status: str
    bug_reachable: bool | None
    confidence: str
    reason: str
    constraint_ids: tuple[str, ...]
    votes: tuple[Stage7Vote, ...] = ()
    vote_counts: dict[str, int] = field(default_factory=dict)
    method: str = "llm"
    witness: dict[str, Any] = field(default_factory=dict)
    unsat_core: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "status": self.status,
            "bug_reachable": self.bug_reachable,
            "confidence": self.confidence,
            "reason": self.reason,
            "constraint_ids": list(self.constraint_ids),
            "votes": [vote.to_dict() for vote in self.votes],
            "vote_counts": dict(self.vote_counts),
            "method": self.method,
            "witness": dict(self.witness),
            "unsat_core": list(self.unsat_core),
            "missing_information": list(self.missing_information),
            "error": self.error or None,
        }


@dataclass(frozen=True)
class Stage7Analysis:
    """Stage 7 selection and feasibility result for one report."""

    verdict: str
    reason: str
    plan: Stage7SelectionPlan
    path_results: tuple[Stage7PathResult, ...]
    evaluated_path_count: int
    conclusive_bug_path_count: int
    conclusive_no_bug_path_count: int
    uncertified_bug_path_count: int
    unknown_path_count: int
    exhausted_path_space: bool
    coverage_truncated: bool
    common_unsat_core: tuple[str, ...] = ()
    unsat_core_counts: dict[str, int] = field(default_factory=dict)
    unsat_core_registry: dict[str, Any] = field(default_factory=dict)
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "reason": self.reason,
            "evaluated_path_count": self.evaluated_path_count,
            "conclusive_bug_path_count": self.conclusive_bug_path_count,
            "conclusive_no_bug_path_count": (
                self.conclusive_no_bug_path_count
            ),
            "uncertified_bug_path_count": self.uncertified_bug_path_count,
            "unknown_path_count": self.unknown_path_count,
            "exhausted_path_space": self.exhausted_path_space,
            "coverage_truncated": self.coverage_truncated,
            "common_unsat_core": list(self.common_unsat_core),
            "unsat_core_counts": dict(self.unsat_core_counts),
            "unsat_core_registry": dict(self.unsat_core_registry),
            "selection_plan": self.plan.to_dict(),
            "path_results": [result.to_dict() for result in self.path_results],
            "diagnostics": list(self.diagnostics),
        }


def build_stage7_selection_plan(
    coverage: PathCoverageAnalysis,
    function_catalog: FunctionCatalog | None,
    semantic_index: SemanticConstraintIndex | None,
    *,
    max_paths: int | None = None,
    max_source_lines_per_function: int = 60,
    max_semantic_constraints: int = 32,
    trace: TraceExecution | None = None,
    report_function: str = "",
    constraint_representation: ConstraintRepresentation | None = None,
) -> Stage7SelectionPlan:
    """Select diverse exact paths, prioritizing the reported branch profile."""
    all_exact = tuple(
        pattern for pattern in coverage.patterns
        if pattern.status == "feasible"
        and pattern.witness_outcomes
        and pattern.witness_blocks_by_function
    )
    exact = all_exact
    diagnostics: list[str] = []
    if len(all_exact) < coverage.feasible:
        diagnostics.append(
            f"{coverage.feasible - len(all_exact)} feasible pattern(s) lack a "
            "materialized code witness"
        )
    obligations = {
        branch.branch_id: branch
        for branch in coverage.critical_branches
    }
    observed = dict(
        (coverage.report_path_metrics or {}).get("observed_outcomes", {})
    )
    all_outcomes = {
        (branch_id, outcome)
        for pattern in exact
        for branch_id, outcome in pattern.witness_outcomes.items()
        if outcome in {"T", "F", "N"}
    }
    selected_patterns: list[
        tuple[PathPattern, float, tuple[str, ...], int]
    ] = []
    covered: set[tuple[str, str]] = set()
    for selected in _iter_ranked_patterns(exact, observed):
        if (
            max_paths is not None
            and max_paths > 0
            and len(selected_patterns) >= max_paths
        ):
            break
        selected_patterns.append(selected)
        pattern = selected[0]
        covered.update(
            (branch_id, outcome)
            for branch_id, outcome in pattern.witness_outcomes.items()
            if outcome in {"T", "F", "N"}
        )
    report_context = _render_report_context(trace, function_catalog)
    materialized = tuple(
        _materialize_path(
            index,
            pattern,
            score,
            new_coverage,
            observed_matches,
            obligations,
            function_catalog,
            semantic_index,
            max_source_lines_per_function=max_source_lines_per_function,
            max_semantic_constraints=max_semantic_constraints,
            trace=trace,
            report_function=report_function,
            constraint_representation=constraint_representation,
            report_context=report_context,
        )
        for index, (
            pattern,
            score,
            new_coverage,
            observed_matches,
        ) in enumerate(selected_patterns, 1)
    )
    if len(exact) > len(materialized):
        diagnostics.append(
            f"selection budget omitted {len(exact) - len(materialized)} "
            "exact feasible path(s)"
        )
    return Stage7SelectionPlan(
        feasible_path_count=len(exact),
        selected_paths=materialized,
        selected_path_count=len(materialized),
        unselected_path_count=max(0, len(exact) - len(materialized)),
        total_branch_outcomes=len(all_outcomes),
        selected_branch_outcomes=len(covered),
        diagnostics=tuple(diagnostics),
    )


def _iter_ranked_patterns(
    exact: tuple[PathPattern, ...],
    observed: dict[str, str],
):
    """Yield a greedy coverage-diverse path order without a fixed budget."""

    selected_ids: set[str] = set()
    covered: set[tuple[str, str]] = set()
    selected_profiles: list[dict[str, str]] = []
    while len(selected_ids) < len(exact):
        best: tuple[
            tuple[int, int, int, int, int, str],
            float,
            PathPattern,
            tuple[str, ...],
            int,
        ] | None = None
        for pattern in exact:
            if pattern.pattern_id in selected_ids:
                continue
            pairs = {
                (branch_id, outcome)
                for branch_id, outcome in pattern.witness_outcomes.items()
                if outcome in {"T", "F", "N"}
            }
            new_coverage = tuple(sorted(
                f"{branch_id}={outcome}"
                for branch_id, outcome in pairs - covered
            ))
            observed_matches = sum(
                pattern.witness_outcomes.get(branch_id) == outcome
                for branch_id, outcome in observed.items()
                if outcome in {"T", "F"}
            )
            diversity = min(
                (
                    sum(
                        previous.get(branch_id) != outcome
                        for branch_id, outcome
                        in pattern.witness_outcomes.items()
                    )
                    for previous in selected_profiles
                ),
                default=0,
            )
            score = (
                len(new_coverage) * 100.0
                + observed_matches * 30.0
                + diversity * 20.0
                - (10.0 if pattern.loop_sensitive else 0.0)
                - len(pattern.constraint_ids) * 0.05
            )
            rank = (
                len(new_coverage),
                observed_matches if not selected_profiles else diversity,
                diversity,
                observed_matches,
                -len(pattern.constraint_ids),
                pattern.pattern_id,
            )
            if best is None or rank > best[0]:
                best = (
                    rank,
                    score,
                    pattern,
                    new_coverage,
                    observed_matches,
                )
        if best is None:
            break
        _rank, score, pattern, new_coverage, observed_matches = best
        if selected_profiles and not new_coverage:
            break
        selected_ids.add(pattern.pattern_id)
        selected_profiles.append(dict(pattern.witness_outcomes))
        covered.update(
            (branch_id, outcome)
            for branch_id, outcome in pattern.witness_outcomes.items()
            if outcome in {"T", "F", "N"}
        )
        yield pattern, score, new_coverage, observed_matches

    remaining = [
        pattern for pattern in exact
        if pattern.pattern_id not in selected_ids
    ]

    def static_rank(pattern: PathPattern) -> tuple[float, str]:
        observed_matches = sum(
            pattern.witness_outcomes.get(branch_id) == outcome
            for branch_id, outcome in observed.items()
            if outcome in {"T", "F"}
        )
        score = (
            observed_matches * 30.0
            - (10.0 if pattern.loop_sensitive else 0.0)
            - len(pattern.constraint_ids) * 0.05
        )
        return -score, pattern.pattern_id

    for pattern in sorted(remaining, key=static_rank):
        observed_matches = sum(
            pattern.witness_outcomes.get(branch_id) == outcome
            for branch_id, outcome in observed.items()
            if outcome in {"T", "F"}
        )
        yield (
            pattern,
            (
                observed_matches * 30.0
                - (10.0 if pattern.loop_sensitive else 0.0)
                - len(pattern.constraint_ids) * 0.05
            ),
            (),
            observed_matches,
        )


def _observed_outcomes(
    coverage: PathCoverageAnalysis,
) -> dict[str, str]:
    return dict(
        (coverage.report_path_metrics or {}).get("observed_outcomes", {})
    )


def _report_anchor_consistent_patterns(
    patterns: tuple[PathPattern, ...],
    function_catalog: FunctionCatalog | None,
    trace: TraceExecution | None,
    *,
    enforce: bool,
) -> tuple[tuple[PathPattern, ...], int]:
    if not enforce or function_catalog is None or trace is None:
        return patterns, 0
    consistent = tuple(
        pattern for pattern in patterns
        if _pattern_executes_report_anchors(
            pattern,
            function_catalog,
            trace,
        )
    )
    return consistent, len(patterns) - len(consistent)


def _pattern_executes_report_anchors(
    pattern: PathPattern,
    function_catalog: FunctionCatalog,
    trace: TraceExecution,
) -> bool:
    selected = pattern.witness_blocks_by_function or {}
    for anchor in trace.anchors:
        if anchor.event_kind not in {"call", "report"}:
            continue
        function = anchor.function_name
        if function not in selected:
            continue
        line = anchor.matched_line or anchor.line
        if line <= 0:
            continue
        target = resolve_function_target(function, function_catalog)
        if target is None or target.graph is None:
            continue
        required = {
            block_id
            for binding in target.source_bindings(line)
            for block_id in binding.cfg_block_ids
        }
        required.update(
            node.block_id for node in target.graph.nodes
            if node.line <= line <= node.end_line
        )
        required.update(
            block.block_id for block in target.graph.basic_blocks
            if block.start_line <= line <= block.end_line
        )
        if required and not set(selected[function]) & required:
            return False
    return True


def _selection_plan_from_paths(
    exact: tuple[PathPattern, ...],
    selected_paths: tuple[Stage7Path, ...],
) -> Stage7SelectionPlan:
    all_outcomes = {
        (branch_id, outcome)
        for pattern in exact
        for branch_id, outcome in (pattern.witness_outcomes or {}).items()
        if outcome in {"T", "F", "N"}
    }
    selected_outcomes = {
        (branch_id, outcome)
        for path in selected_paths
        for branch_id, outcome in path.witness_outcomes.items()
        if outcome in {"T", "F", "N"}
    }
    omitted = max(0, len(exact) - len(selected_paths))
    diagnostics = (
        (
            f"selection budget omitted {omitted} exact feasible path(s)",
        )
        if omitted else ()
    )
    return Stage7SelectionPlan(
        feasible_path_count=len(exact),
        selected_paths=selected_paths,
        selected_path_count=len(selected_paths),
        unselected_path_count=omitted,
        total_branch_outcomes=len(all_outcomes),
        selected_branch_outcomes=len(selected_outcomes),
        diagnostics=diagnostics,
    )


def analyze_stage7(
    parsed_report,
    coverage: PathCoverageAnalysis,
    function_catalog: FunctionCatalog | None,
    semantic_index: SemanticConstraintIndex | None,
    *,
    llm_call: LLMCall | None,
    max_paths: int | None = None,
    vote_count: int = 1,
    max_source_lines_per_function: int = 60,
    max_semantic_constraints: int = 32,
    trace: TraceExecution | None = None,
    constraint_representation: ConstraintRepresentation | None = None,
    enable_unsat_core_reuse: bool = True,
) -> Stage7Analysis:
    """Select and solve paths lazily, then derive TP/FP/UNKNOWN.

    Paths are materialized one at a time so an unsat core learned from an
    earlier path can cheaply eliminate later selections. A non-positive
    ``max_paths`` means exhaustive exploration.
    """

    all_exact = tuple(
        pattern for pattern in coverage.patterns
        if pattern.status == "feasible"
        and pattern.witness_outcomes
        and pattern.witness_blocks_by_function
    )
    metadata = getattr(parsed_report, "metadata", None)
    bug_type = str(getattr(metadata, "bug_type", "") or "").lower()
    exact, anchor_rejected = _report_anchor_consistent_patterns(
        all_exact,
        function_catalog,
        trace,
        enforce=("leak" not in bug_type),
    )
    diagnostics = []
    if anchor_rejected:
        diagnostics.append(
            f"{anchor_rejected} exact path(s) omitted required report anchors "
            "and were excluded before solving"
        )
    if len(all_exact) < coverage.feasible:
        diagnostics.append(
            f"{coverage.feasible - len(all_exact)} feasible pattern(s) lack a "
            "materialized code witness"
        )
    empty_plan = _selection_plan_from_paths(
        exact,
        (),
    )
    unsat_registry = (
        UnsatCoreRegistry() if enable_unsat_core_reuse else None
    )
    if coverage.structural_fp:
        return _result(
            "FP",
            "all generated critical-path patterns are structurally infeasible",
            empty_plan,
            (),
            diagnostics,
        )
    if not coverage.critical_branches:
        diagnostics.append(
            "no critical branches were recovered; absence of branch "
            "evidence cannot establish a false positive"
        )
        return _result(
            "UNKNOWN",
            "critical-branch evidence is unavailable",
            empty_plan,
            (),
            diagnostics,
        )
    if coverage.truncated:
        diagnostics.append(
            "Stage 6 path materialization was truncated; FP is not permitted"
        )
    if coverage.feasible == 0 and not coverage.truncated:
        if coverage.unresolved:
            diagnostics.append(
                "no exact feasible path is available, but unresolved patterns "
                "remain"
            )
            return _result(
                "UNKNOWN",
                "structural path evidence is incomplete",
                empty_plan,
                (),
                diagnostics,
            )
        return _result(
            "FP",
            "no exact feasible critical-path pattern remains",
            empty_plan,
            (),
            diagnostics,
        )
    if not exact:
        if (
            all_exact
            and not coverage.truncated
            and coverage.unresolved == 0
            and anchor_rejected == 0
        ):
            diagnostics.append(
                "every structurally feasible exact path contradicts the "
                "directed report trace"
            )
            return _result(
                "FP",
                "no feasible exact path is consistent with the report trace",
                empty_plan,
                (),
                diagnostics,
            )
        diagnostics.append(
            (
                "exact feasible patterns exist but all are inconsistent "
                "with the report trace"
                if all_exact
                else "exact feasible patterns exist but no path could be "
                "materialized"
            )
        )
        return _result(
            "UNKNOWN",
            (
                "every materialized feasible path contradicts the directed "
                "report trace, but Stage 6 coverage is truncated"
                if all_exact and coverage.truncated
                else "no materialized exact path is available for solving"
            ),
            empty_plan,
            (),
            diagnostics,
        )

    observed = _observed_outcomes(coverage)
    report_function = str(
        getattr(
            getattr(parsed_report, "metadata", None),
            "function_name",
            "",
        ) or ""
    )
    report_context = _render_report_context(trace, function_catalog)
    selected_paths: list[Stage7Path] = []
    path_results: list[Stage7PathResult] = []
    path_evidence = str(
        getattr(
            getattr(parsed_report, "metadata", None),
            "path_evidence",
            "",
        ) or ""
    )
    uncertified_bug_paths = 0
    selection_limit = (
        max_paths
        if max_paths is not None and max_paths > 0
        else None
    )
    for selected in _iter_ranked_patterns(exact, observed):
        if (
            selection_limit is not None
            and len(selected_paths) >= selection_limit
        ):
            break
        pattern, score, new_coverage, observed_matches = selected
        path = _materialize_path(
            len(selected_paths) + 1,
            pattern,
            score,
            new_coverage,
            observed_matches,
            {
                branch.branch_id: branch
                for branch in coverage.critical_branches
            },
            function_catalog,
            semantic_index,
            max_source_lines_per_function=(
                max_source_lines_per_function
            ),
            max_semantic_constraints=max_semantic_constraints,
            trace=trace,
            report_function=report_function,
            constraint_representation=constraint_representation,
            report_context=report_context,
        )
        selected_paths.append(path)
        plan = _selection_plan_from_paths(
            exact,
            tuple(selected_paths),
        )
        if llm_call is None:
            path_results.append(_unavailable_path_result(path, "LLM unavailable"))
            break
        path_results.append(_solve_path_with_votes(
            parsed_report,
            path,
            semantic_index,
            llm_call,
            vote_count=max(1, vote_count),
            unsat_registry=unsat_registry,
        ))
        if (
            path_results[-1].status == "sat"
            and path_results[-1].bug_reachable
            and path_evidence == "trace"
        ):
            return Stage7Analysis(
                verdict="TP",
                reason=(
                    f"path {path.selection_id} is feasible under the collected "
                    f"constraints and can reach the reported bug: "
                    f"{path_results[-1].reason}"
                ),
                plan=plan,
                path_results=tuple(path_results),
                evaluated_path_count=len(path_results),
                conclusive_bug_path_count=1,
                conclusive_no_bug_path_count=sum(
                    result.status in {"unsat", "sat_no_bug"}
                    for result in path_results[:-1]
                ),
                uncertified_bug_path_count=0,
                unknown_path_count=sum(
                    result.status == "unknown"
                    for result in path_results[:-1]
                ),
                exhausted_path_space=False,
                coverage_truncated=coverage.truncated,
                common_unsat_core=_common_unsat_core(path_results),
                unsat_core_counts=_unsat_core_counts(path_results),
                unsat_core_registry=_registry_dict(unsat_registry),
                diagnostics=tuple(diagnostics),
            )
        if path_results[-1].status == "sat" and path_results[-1].bug_reachable:
            uncertified_bug_paths += 1

    plan = _selection_plan_from_paths(
        exact,
        tuple(selected_paths),
    )
    diagnostics.extend(plan.diagnostics)
    conclusive_no_bug = sum(
        result.status in {"unsat", "sat_no_bug"}
        for result in path_results
    )
    unknown = sum(result.status == "unknown" for result in path_results)
    exhausted = (
        not coverage.truncated
        and coverage.unresolved == 0
        and anchor_rejected == 0
        and plan.unselected_path_count == 0
        and len(path_results) == len(exact)
    )
    if (
        exhausted
        and uncertified_bug_paths == 0
        and sum(
            result.status == "sat" and result.bug_reachable is True
            for result in path_results
        ) == 0
    ):
        if unknown:
            diagnostics.append(
                f"{unknown} path(s) retained unresolved solver evidence and "
                "were ignored because the full path space contained no "
                "bug-capable feasible path"
            )
        return Stage7Analysis(
            verdict="FP",
            reason=(
                "all exact feasible critical-path patterns were solved as "
                "infeasible or unable to reach the reported bug"
            ),
            plan=plan,
            path_results=tuple(path_results),
            evaluated_path_count=len(path_results),
            conclusive_bug_path_count=0,
            conclusive_no_bug_path_count=conclusive_no_bug,
            uncertified_bug_path_count=uncertified_bug_paths,
            unknown_path_count=unknown,
            exhausted_path_space=True,
            coverage_truncated=False,
            common_unsat_core=_common_unsat_core(path_results),
            unsat_core_counts=_unsat_core_counts(path_results),
            unsat_core_registry=_registry_dict(unsat_registry),
            diagnostics=tuple(diagnostics),
        )
    if plan.unselected_path_count:
        reason = (
            f"{plan.unselected_path_count} exact feasible path(s) were not "
            "examined within the selection budget"
        )
    elif uncertified_bug_paths:
        reason = (
            "a path appears feasible and bug-reachable, but the report does "
            f"not provide a walkable path (path_evidence={path_evidence or 'unknown'})"
        )
    elif unknown:
        reason = f"{unknown} selected path(s) have unresolved solver evidence"
    else:
        reason = "path exploration did not produce a decisive report verdict"
    return Stage7Analysis(
        verdict="UNKNOWN",
        reason=reason,
        plan=plan,
        path_results=tuple(path_results),
        evaluated_path_count=len(path_results),
        conclusive_bug_path_count=0,
        conclusive_no_bug_path_count=conclusive_no_bug,
        uncertified_bug_path_count=uncertified_bug_paths,
        unknown_path_count=unknown,
        exhausted_path_space=exhausted,
        coverage_truncated=coverage.truncated,
        common_unsat_core=_common_unsat_core(path_results),
        unsat_core_counts=_unsat_core_counts(path_results),
        unsat_core_registry=_registry_dict(unsat_registry),
        diagnostics=tuple(diagnostics),
    )


def _materialize_path(
    index: int,
    pattern: PathPattern,
    score: float,
    new_coverage: tuple[str, ...],
    observed_matches: int,
    obligations: dict[str, CriticalBranchObligation],
    function_catalog: FunctionCatalog | None,
    semantic_index: SemanticConstraintIndex | None,
    *,
    max_source_lines_per_function: int,
    max_semantic_constraints: int,
    trace: TraceExecution | None,
    report_function: str,
    constraint_representation: ConstraintRepresentation | None,
    report_context: str | None = None,
) -> Stage7Path:
    selection_id = f"S7-P{index}"
    path_constraints = _path_constraint_rows(
        selection_id,
        pattern,
        obligations,
    )
    path_constraints = (
        *path_constraints,
        *_witness_branch_rows(
            selection_id,
            path_constraints,
            pattern,
            function_catalog,
        ),
    )
    if report_context is None:
        report_context = _render_report_context(trace, function_catalog)
    witness_source = _render_witness_source(
        pattern,
        obligations,
        function_catalog,
        max_source_lines_per_function=max_source_lines_per_function,
    )
    source_context = "\n\n".join(section for section in (
        (
            "// ===== REPORT EXECUTION CONTEXT =====\n"
            + report_context
        ) if report_context else "",
        (
            "// ===== SELECTED EXACT CFG PATH =====\n"
            + witness_source
        ) if witness_source else "",
    ) if section)
    reported_constraints = (
        constraint_representation.render(max_path=60, max_state=60)
        if constraint_representation is not None else ""
    )
    reported_path_constraints = tuple(
        item.to_dict()
        for item in (
            constraint_representation.path_constraints
            if constraint_representation is not None else ()
        )
    )
    reported_state_transitions = tuple(
        item.to_dict()
        for item in (
            constraint_representation.state_transitions
            if constraint_representation is not None else ()
        )
    )
    path_constraints = _attach_invocation_ids(
        path_constraints,
        reported_path_constraints,
    )
    semantic_rows, omitted = _semantic_constraint_rows(
        pattern,
        semantic_index,
        max_semantic_constraints,
        obligations=obligations,
        report_function=report_function,
        supporting_text="\n".join((
            source_context,
            reported_constraints,
        )),
    )
    return Stage7Path(
        selection_id=selection_id,
        pattern_id=pattern.pattern_id,
        score=score,
        outcomes=dict(pattern.outcomes),
        witness_outcomes=dict(pattern.witness_outcomes or {}),
        witness_blocks_by_function=dict(
            pattern.witness_blocks_by_function or {}
        ),
        source_lines_by_function=dict(pattern.source_lines_by_function),
        new_coverage=new_coverage,
        observed_matches=observed_matches,
        loop_sensitive=pattern.loop_sensitive,
        source_context=source_context,
        reported_constraint_context=reported_constraints,
        path_constraints=path_constraints,
        reported_path_constraints=reported_path_constraints,
        reported_state_transitions=reported_state_transitions,
        semantic_constraints=semantic_rows,
        constraint_ids=tuple(dict.fromkeys(
            [
                item["constraint_id"] for item in path_constraints
            ] + [
                item["constraint_id"] for item in semantic_rows
            ]
        )),
        omitted_semantic_constraint_count=omitted,
    )


def _render_report_context(
    trace: TraceExecution | None,
    function_catalog: FunctionCatalog | None,
) -> str:
    if trace is None or function_catalog is None:
        return ""
    return render_trace_execution(
        trace,
        function_catalog,
        include_cfg_fragments=True,
    )


def _path_constraint_rows(
    selection_id: str,
    pattern: PathPattern,
    obligations: dict[str, CriticalBranchObligation],
) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for index, (branch_id, outcome) in enumerate(
        sorted((pattern.witness_outcomes or {}).items()),
        1,
    ):
        branch = obligations.get(branch_id)
        if branch is None:
            continue
        if outcome == "T":
            assertion = branch.condition
        elif outcome == "F":
            assertion = f"!({branch.condition})"
        elif outcome == "N":
            assertion = "branch is not executed on this path"
        else:
            assertion = f"branch has unknown outcome {outcome}"
        rows.append({
            "constraint_id": f"{selection_id}:B{index:03d}",
            "branch_id": branch_id,
            "function_name": branch.function_name,
            "file": branch.file,
            "line": branch.line,
            "condition": branch.condition,
            "outcome": outcome,
            "assertion": assertion,
            "formula": parse_condition_formula(branch.condition),
        })
    return tuple(rows)


def _attach_invocation_ids(
    rows: tuple[dict[str, Any], ...],
    reported: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], ...]:
    by_location = {
        (
            str(item.get("function_name") or ""),
            int(item.get("line", 0) or 0),
        ): str(item.get("invocation_id") or "")
        for item in reported
        if item.get("invocation_id")
    }
    return tuple({
        **item,
        "invocation_id": (
            item.get("invocation_id")
            or by_location.get((
                str(item.get("function_name") or ""),
                int(item.get("line", 0) or 0),
            ), "")
        ),
    } for item in rows)


def _witness_branch_rows(
    selection_id: str,
    existing: tuple[dict[str, Any], ...],
    pattern: PathPattern,
    function_catalog: FunctionCatalog | None,
) -> tuple[dict[str, Any], ...]:
    seen = {
        (
            str(item.get("function_name") or ""),
            int(item.get("line", 0) or 0),
        )
        for item in existing
    }
    rows: list[dict[str, Any]] = []
    for function, blocks in pattern.witness_blocks_by_function.items():
        target = resolve_function_target(function, function_catalog)
        if target is None or target.graph is None:
            continue
        controls = {
            node.block_id: node
            for node in target.graph.nodes
            if node.kind in {"control", "case"}
        }
        edges = {
            (edge.source_block, edge.target_block): edge
            for edge in target.graph.cfg_edges
        }
        for source, target_block in zip(blocks, blocks[1:]):
            control = controls.get(source)
            edge = edges.get((source, target_block))
            if control is None or edge is None:
                continue
            if edge.kind not in {"true", "false"}:
                continue
            location = (function, control.line)
            if location in seen:
                continue
            seen.add(location)
            outcome = "T" if edge.kind == "true" else "F"
            rows.append({
                "constraint_id": (
                    f"{selection_id}:W{len(rows) + 1:03d}"
                ),
                "branch_id": "",
                "function_name": function,
                "file": target.local_file,
                "line": control.line,
                "condition": control.text,
                "outcome": outcome,
                "assertion": (
                    control.text if outcome == "T"
                    else f"!({control.text})"
                ),
                "formula": parse_condition_formula(control.text),
                "invocation_id": (
                    f"{function}@witness:{blocks[0]}:{blocks[-1]}"
                ),
                "source": "cfg_witness",
            })
    return tuple(rows)


def _semantic_constraint_rows(
    pattern: PathPattern,
    semantic_index: SemanticConstraintIndex | None,
    limit: int,
    *,
    obligations: dict[str, CriticalBranchObligation],
    report_function: str,
    supporting_text: str,
) -> tuple[tuple[dict[str, Any], ...], int]:
    if semantic_index is None:
        return (), 0
    wanted = tuple(dict.fromkeys(
        (*pattern.constraint_ids, *pattern.global_constraint_ids)
    ))
    constraints = semantic_index.constraints_by_ids(wanted)
    classifications = {
        item.constraint_id: item
        for item in semantic_index.classifications
    }
    selected_functions = {
        *pattern.witness_blocks_by_function.keys(),
        *pattern.source_lines_by_function.keys(),
    }
    if report_function:
        selected_functions.add(report_function)
    selected_variables: set[str] = set()
    for branch_id in pattern.witness_outcomes or {}:
        branch = obligations.get(branch_id)
        if branch is not None:
            selected_variables.update(_identifiers(branch.condition))
    constraints = tuple(
        item for item in constraints
        if _constraint_is_path_relevant(
            item,
            classifications.get(item.constraint_id),
            selected_functions,
            selected_variables,
            supporting_text,
        )
    )
    constraints = tuple(sorted(
        constraints,
        key=lambda item: (
            -(
                classifications[item.constraint_id].priority
                if item.constraint_id in classifications else 0
            ),
            item.constraint_id,
        ),
    ))
    selected = constraints[:max(0, limit)]
    rows = tuple(
        {
            "constraint_id": item.constraint_id,
            "kind": item.kind,
            "scope": (
                classifications[item.constraint_id].primary_scope
                if item.constraint_id in classifications else "unknown"
            ),
            "function_name": item.function_name,
            "file": item.file,
            "line": item.line,
            "expression": item.expression,
            "summary": dict(item.summary),
            "rendered": (
                item.expression
                if "?" in item.render() and item.expression
                else item.render()
            ),
            "confidence": item.confidence,
            "path_related": item.path_related,
        }
        for item in selected
    )
    return rows, max(0, len(constraints) - len(rows))


def _constraint_is_path_relevant(
    constraint,
    classification,
    selected_functions: set[str],
    selected_variables: set[str],
    supporting_text: str,
) -> bool:
    function = constraint.function_name
    if not function:
        return True
    if function in selected_functions:
        return True
    function_tail = function.replace("->", "::").rsplit("::", 1)[-1]
    if function_tail and re.search(
        rf"\b{re.escape(function_tail)}\s*\(",
        supporting_text,
    ):
        return True
    subject_tail = constraint.subject.replace("->", "::").rsplit("::", 1)[-1]
    if subject_tail and re.search(
        rf"\b{re.escape(subject_tail)}\s*\(",
        supporting_text,
    ):
        return True
    scope = (
        classification.primary_scope
        if classification is not None else ""
    )
    if (
        scope == "global"
        and constraint.kind in {
            "finite_domain",
            "numeric_bound",
            "nullability",
            "state_implication",
        }
        and _identifiers(constraint.subject) & selected_variables
    ):
        return True
    return False


def _identifiers(value: str) -> set[str]:
    return {
        token for token in re.findall(r"[A-Za-z_]\w*", value or "")
        if token not in {"if", "else", "true", "false", "nullptr", "null"}
    }


def _render_witness_source(
    pattern: PathPattern,
    obligations: dict[str, CriticalBranchObligation],
    function_catalog: FunctionCatalog | None,
    *,
    max_source_lines_per_function: int,
) -> str:
    outcomes = pattern.witness_outcomes or {}
    branch_lines: dict[tuple[str, int], list[str]] = {}
    for branch_id, outcome in outcomes.items():
        branch = obligations.get(branch_id)
        if branch is None:
            continue
        branch_lines.setdefault(
            (branch.function_name, branch.line),
            [],
        ).append(f"{branch_id}={outcome}: {branch.condition}")
    sections: list[str] = []
    for function, blocks in sorted(
        (pattern.witness_blocks_by_function or {}).items()
    ):
        target = resolve_function_target(function, function_catalog)
        if target is None:
            line_numbers = sorted(
                pattern.source_lines_by_function.get(function, ())
            )
            sections.append(
                f"// ===== {function}: no configured source target =====\n"
                + "\n".join(
                    f"// source line {line}"
                    for line in line_numbers
                    if line > 0
                )
            )
            continue
        sections.append(_render_target_blocks(
            target,
            blocks,
            branch_lines,
            max_lines=max_source_lines_per_function,
        ))
    return "\n\n".join(section for section in sections if section)


def _render_target_blocks(
    target: FunctionTarget,
    blocks: tuple[int, ...],
    branch_lines: dict[tuple[str, int], list[str]],
    *,
    max_lines: int,
) -> str:
    block_map = {
        block.block_id: block for block in (target.graph.basic_blocks
                                            if target.graph is not None else ())
    }
    selected_lines: list[int] = []
    for block_id in blocks:
        block = block_map.get(block_id)
        if block is None:
            continue
        if block.start_line <= 0:
            continue
        end = max(block.start_line, block.end_line)
        selected_lines.extend(range(block.start_line, end + 1))
    selected_lines.extend(
        line for function, line in branch_lines
        if function == target.qualified_name
        or function == target.pdg_function_name
        or function == target.raw_function_name
    )
    ordered = [
        line for line in dict.fromkeys(sorted(selected_lines))
        if target.start_line <= line <= target.end_line
    ]
    if len(ordered) > max_lines:
        branch_set = {
            line for function, line in branch_lines
            if function == target.qualified_name
            or function == target.pdg_function_name
            or function == target.raw_function_name
        }
        prioritized = [
            target.start_line,
            *sorted(branch_set),
            *ordered,
        ]
        ordered = list(dict.fromkeys(prioritized))[:max_lines]
        ordered.sort()
    rendered: list[str] = [
        f"// ===== {target.qualified_name} "
        f"[{target.local_file}:{target.start_line}-{target.end_line}] "
        f"CFG blocks={list(blocks)} =====",
    ]
    previous = None
    for line in ordered:
        if previous is not None and line > previous + 1:
            rendered.append("// ...")
        text = target.source_at(line)
        annotations = []
        for function, branch_line in branch_lines:
            if branch_line != line:
                continue
            annotations.extend(branch_lines[(function, branch_line)])
        suffix = (
            " // PATH: " + " | ".join(annotations)
            if annotations else ""
        )
        rendered.append(f"{line:6d} | {text}{suffix}")
        previous = line
    return "\n".join(rendered)


def _solve_path_with_votes(
    parsed_report,
    path: Stage7Path,
    semantic_index: SemanticConstraintIndex | None,
    llm_call: LLMCall,
    *,
    vote_count: int,
    unsat_registry: UnsatCoreRegistry | None = None,
) -> Stage7PathResult:
    del vote_count  # One dedicated solver call; voting is retired.
    solution = solve_stage7_path_constraints(
        path,
        semantic_index,
        parsed_report,
        llm_call,
        unsat_registry=unsat_registry,
    )
    vote = Stage7Vote(
        status=solution.status,
        bug_reachable=solution.bug_reachable,
        confidence=solution.confidence,
        reason=solution.reason,
        constraint_ids=solution.constraint_ids,
        missing_information=solution.missing_information,
    )
    return Stage7PathResult(
        path_id=path.selection_id,
        status=solution.status,
        bug_reachable=solution.bug_reachable,
        confidence=solution.confidence,
        reason=solution.reason,
        constraint_ids=solution.constraint_ids,
        votes=(vote,),
        vote_counts={solution.status: 1},
        method=solution.method,
        witness=solution.witness,
        unsat_core=(
            solution.constraint_ids
            if solution.status == "unsat" else ()
        ),
        missing_information=solution.missing_information,
        error=solution.error,
    )


def _unavailable_path_result(
    path: Stage7Path,
    reason: str,
) -> Stage7PathResult:
    return Stage7PathResult(
        path_id=path.selection_id,
        status="unknown",
        bug_reachable=None,
        confidence="low",
        reason=reason,
        constraint_ids=(),
        missing_information=(reason,),
    )


def _common_unsat_core(
    results: Iterable[Stage7PathResult],
) -> tuple[str, ...]:
    cores = [
        set(result.unsat_core)
        for result in results
        if result.status == "unsat" and result.unsat_core
    ]
    if not cores:
        return ()
    return tuple(sorted(set.intersection(*cores)))


def _unsat_core_counts(
    results: Iterable[Stage7PathResult],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        if result.status != "unsat":
            continue
        key = "|".join(result.unsat_core) or "<uncited>"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _registry_dict(
    registry: UnsatCoreRegistry | None,
) -> dict[str, Any]:
    return (
        registry.to_dict()
        if registry is not None
        else {"enabled": False, "core_count": 0, "reuse_count": 0}
    )


def _result(
    verdict: str,
    reason: str,
    plan: Stage7SelectionPlan,
    path_results: tuple[Stage7PathResult, ...],
    diagnostics: Iterable[str],
) -> Stage7Analysis:
    return Stage7Analysis(
        verdict=verdict,
        reason=reason,
        plan=plan,
        path_results=path_results,
        evaluated_path_count=len(path_results),
        conclusive_bug_path_count=sum(
            result.status == "sat" and result.bug_reachable is True
            for result in path_results
        ),
        conclusive_no_bug_path_count=sum(
            result.status in {"unsat", "sat_no_bug"}
            for result in path_results
        ),
        uncertified_bug_path_count=0,
        unknown_path_count=sum(
            result.status == "unknown" for result in path_results
        ),
        exhausted_path_space=False,
        coverage_truncated=False,
        common_unsat_core=_common_unsat_core(path_results),
        unsat_core_counts=_unsat_core_counts(path_results),
        unsat_core_registry=UnsatCoreRegistry().to_dict(),
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "LLMCall",
    "Stage7Analysis",
    "Stage7Path",
    "Stage7PathResult",
    "Stage7SelectionPlan",
    "Stage7Vote",
    "analyze_stage7",
    "build_stage7_selection_plan",
]
