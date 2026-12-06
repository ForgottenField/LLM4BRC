"""Stage 5 path selection, constraint bundling, and LLM feasibility solving."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from pipeline.path_constraint_ir import PathConstraintIRSet
from pipeline.boolean_formula import parse_condition_formula
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.llm_constraint_solver import (
    ConstraintSolution,
    LocalWitnessCache,
    UnsatCoreRegistry,
    match_stage5_path_unsat_core,
    solve_stage5_path_constraints,
    validate_stage5_path_construction,
)
from pipeline.path_coverage import (
    CriticalBranchObligation,
    PathCoverageAnalysis,
    PathPattern,
    resolve_function_target,
)
from pipeline.semantic_constraint_index import SemanticConstraintIndex
from pipeline.semantic_fact_ir import (
    SemanticFactIR,
    instantiate_semantic_facts_for_path,
)
from pipeline.trace_path import TraceExecution
from pipeline.trace_render import render_trace_execution

LLMCall = Callable[[str, str, int], str]
_RENDER_TARGET_CACHE: dict[tuple[Any, ...], str] = {}


@dataclass(frozen=True)
class Stage5Path:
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
    fault_variables: tuple[str, ...]
    source_context: str
    reported_constraint_context: str
    path_constraints: tuple[dict[str, Any], ...]
    reported_path_constraints: tuple[dict[str, Any], ...]
    semantic_constraints: tuple[dict[str, Any], ...]
    constraint_ids: tuple[str, ...]
    omitted_semantic_constraint_count: int = 0
    instantiated_semantic_facts: tuple[dict[str, Any], ...] = ()
    discarded_semantic_facts: tuple[dict[str, Any], ...] = ()
    callee_information: tuple[dict[str, Any], ...] = ()
    state_transitions: tuple[dict[str, Any], ...] = ()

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
            "fault_variables": list(self.fault_variables),
            "source_context": self.source_context,
            "reported_constraint_context": self.reported_constraint_context,
            "path_constraints": [dict(item) for item in self.path_constraints],
            "reported_path_constraints": [
                dict(item) for item in self.reported_path_constraints
            ],
            "semantic_constraints": [
                dict(item) for item in self.semantic_constraints
            ],
            "instantiated_semantic_facts": [
                dict(item) for item in self.instantiated_semantic_facts
            ],
            "discarded_semantic_facts": [
                dict(item) for item in self.discarded_semantic_facts
            ],
            "callee_information": [
                dict(item) for item in self.callee_information
            ],
            "state_transitions": [
                dict(item) for item in self.state_transitions
            ],
            "constraint_ids": list(self.constraint_ids),
            "omitted_semantic_constraint_count": (
                self.omitted_semantic_constraint_count
            ),
        }


@dataclass(frozen=True)
class Stage5SelectionPlan:
    """Coverage-guided subset of the exact feasible path space."""

    feasible_path_count: int
    selected_paths: tuple[Stage5Path, ...]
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
class Stage5Vote:
    status: str
    bug_reachable: bool | None
    confidence: str
    reason: str
    constraint_ids: tuple[str, ...]
    constructible: bool | None = None
    construction_evidence: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()
    constraint_solve: dict[str, Any] = field(default_factory=dict)
    construction_validation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "bug_reachable": self.bug_reachable,
            "confidence": self.confidence,
            "reason": self.reason,
            "constraint_ids": list(self.constraint_ids),
            "constructible": self.constructible,
            "construction_evidence": list(self.construction_evidence),
            "missing_information": list(self.missing_information),
            "constraint_solve": dict(self.constraint_solve),
            "construction_validation": dict(
                self.construction_validation
            ),
        }


@dataclass(frozen=True)
class Stage5PathResult:
    path_id: str
    status: str
    bug_reachable: bool | None
    confidence: str
    reason: str
    constraint_ids: tuple[str, ...]
    votes: tuple[Stage5Vote, ...] = ()
    vote_counts: dict[str, int] = field(default_factory=dict)
    method: str = "llm"
    witness: dict[str, Any] = field(default_factory=dict)
    constructible: bool | None = None
    construction_evidence: tuple[str, ...] = ()
    unsat_core: tuple[str, ...] = ()
    missing_information: tuple[str, ...] = ()
    error: str = ""
    constraint_solve: dict[str, Any] = field(default_factory=dict)
    construction_validation: dict[str, Any] = field(default_factory=dict)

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
            "constructible": self.constructible,
            "construction_evidence": list(self.construction_evidence),
            "unsat_core": list(self.unsat_core),
            "missing_information": list(self.missing_information),
            "error": self.error or None,
            "constraint_solve": dict(self.constraint_solve),
            "construction_validation": dict(
                self.construction_validation
            ),
        }


@dataclass(frozen=True)
class Stage5Analysis:
    """Stage 5 selection and feasibility result for one report."""

    verdict: str
    reason: str
    plan: Stage5SelectionPlan
    path_results: tuple[Stage5PathResult, ...]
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


def build_stage5_selection_plan(
    coverage: PathCoverageAnalysis,
    function_catalog: FunctionCatalog | None,
    semantic_index: SemanticConstraintIndex | None,
    *,
    max_paths: int | None = None,
    max_source_lines_per_function: int = 60,
    max_semantic_constraints: int = 32,
    trace: TraceExecution | None = None,
    report_function: str = "",
    path_constraint_ir: PathConstraintIRSet | None = None,
    semantic_facts: Iterable[SemanticFactIR] | None = None,
    fault_variables: Iterable[str] = (),
) -> Stage5SelectionPlan:
    """Select diverse exact paths, prioritizing the reported branch profile."""
    all_exact = tuple(
        pattern for pattern in coverage.patterns
        if pattern.status == "feasible"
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
    fact_ir_enabled = semantic_facts is not None
    semantic_facts = tuple(semantic_facts or ())
    fault_variables = tuple(dict.fromkeys(fault_variables))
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
            path_constraint_ir=path_constraint_ir,
            report_context=None,
            semantic_facts=semantic_facts,
            use_semantic_fact_ir=fact_ir_enabled,
            fault_variables=fault_variables,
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
    return Stage5SelectionPlan(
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
                (
                    observed_matches,
                    -int(pattern.loop_sensitive),
                    -len(pattern.witness_outcomes),
                    len(new_coverage),
                    -len(pattern.constraint_ids),
                    pattern.pattern_id,
                )
                if not selected_profiles else
                (
                    len(new_coverage),
                    diversity,
                    diversity,
                    observed_matches,
                    -len(pattern.constraint_ids),
                    pattern.pattern_id,
                )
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
    selected_paths: tuple[Stage5Path, ...],
) -> Stage5SelectionPlan:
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
    return Stage5SelectionPlan(
        feasible_path_count=len(exact),
        selected_paths=selected_paths,
        selected_path_count=len(selected_paths),
        unselected_path_count=omitted,
        total_branch_outcomes=len(all_outcomes),
        selected_branch_outcomes=len(selected_outcomes),
        diagnostics=diagnostics,
    )


def analyze_stage5(
    parsed_report,
    coverage: PathCoverageAnalysis,
    function_catalog: FunctionCatalog | None,
    semantic_index: SemanticConstraintIndex | None,
    *,
    llm_call: LLMCall | None,
    max_feasible_paths: int = 128,
    max_paths: int | None = None,
    vote_count: int = 1,
    max_source_lines_per_function: int = 60,
    max_semantic_constraints: int = 32,
    trace: TraceExecution | None = None,
    path_constraint_ir: PathConstraintIRSet | None = None,
    semantic_facts: Iterable[SemanticFactIR] | None = None,
    fault_variables: Iterable[str] = (),
    enable_unsat_core_reuse: bool = True,
    llm_parallelism: int = 2,
    scout_first: bool = True,
    scout_first_min_paths: int = 4,
    split_constraint_construction: bool = True,
) -> Stage5Analysis:
    """Select and solve paths lazily, then derive TP/FP/UNKNOWN.

    Paths are materialized in bounded batches. Paths in one batch use
    independent LLM analyses concurrently, while a later batch can reuse unsat
    cores learned by earlier batches. A non-positive ``max_paths`` means
    exhaustive exploration.
    """

    all_exact = tuple(
        pattern for pattern in coverage.patterns
        if pattern.status == "feasible"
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
    local_witness_cache = LocalWitnessCache()
    if coverage.structural_fp:
        return _result(
            "FP",
            "all generated critical-path patterns are structurally infeasible",
            empty_plan,
            (),
            diagnostics,
        )
    if not coverage.critical_branches and not exact:
        diagnostics.append(
            "no critical branches or observed-path witness were recovered; "
            "absence of path evidence cannot establish a false positive"
        )
        return _result(
            "UNKNOWN",
            "critical-branch and observed-path evidence are unavailable",
            empty_plan,
            (),
            diagnostics,
        )
    if coverage.truncated:
        diagnostics.append(
            "Stage 3 path materialization was truncated; unresolved patterns "
            "outside the materialized analysis domain are excluded"
        )
    if coverage.feasible == 0:
        if coverage.unresolved:
            diagnostics.append(
                f"{coverage.unresolved} unresolved pattern(s) are outside "
                "the tool's materialized analysis domain"
            )
        return _result(
            "FP",
            "no feasible critical-path pattern was materialized",
            empty_plan,
            (),
            diagnostics,
        )
    if not exact:
        if (
            all_exact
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
                else "feasible annotations exist but no exact path witness "
                "could be materialized"
            )
        )
        return _result(
            "UNKNOWN",
            (
                "every materialized feasible path contradicts the directed "
                "report trace"
                if all_exact and coverage.truncated
                else "no materialized exact path is available for solving"
            ),
            empty_plan,
            (),
            diagnostics,
        )

    if (
        max_feasible_paths > 0
        and len(exact) > max_feasible_paths
    ):
        diagnostics.append(
            f"{len(exact)} exact feasible path(s) exceed the verification "
            f"limit {max_feasible_paths}"
        )
        return _result(
            "UNKNOWN",
            (
                f"exact feasible path count {len(exact)} exceeds the "
                f"verification limit {max_feasible_paths}"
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
    fact_ir_enabled = semantic_facts is not None
    semantic_facts = tuple(semantic_facts or ())
    fault_variables = tuple(dict.fromkeys(fault_variables))
    selected_paths: list[Stage5Path] = []
    path_results: list[Stage5PathResult] = []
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
    batch_size = max(1, int(llm_parallelism))
    scout_pending = bool(
        scout_first and len(exact) >= max(1, scout_first_min_paths)
    )
    ranked_patterns = iter(_iter_ranked_patterns(exact, observed))
    while True:
        current_batch_size = 1 if scout_pending else batch_size
        selected_batch = []
        while len(selected_batch) < current_batch_size and (
            selection_limit is None
            or len(selected_paths) + len(selected_batch) < selection_limit
        ):
            try:
                selected_batch.append(next(ranked_patterns))
            except StopIteration:
                break
        if not selected_batch:
            break
        path_batch: list[Stage5Path] = []
        for selected in selected_batch:
            pattern, score, new_coverage, observed_matches = selected
            path = _materialize_path(
                len(selected_paths) + len(path_batch) + 1,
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
                path_constraint_ir=path_constraint_ir,
                report_context=None,
                semantic_facts=semantic_facts,
                use_semantic_fact_ir=fact_ir_enabled,
                fault_variables=fault_variables,
            )
            path_batch.append(path)
        selected_paths.extend(path_batch)
        if llm_call is None:
            path_results.append(
                _unavailable_path_result(
                    path_batch[0],
                    "LLM unavailable",
                )
            )
            break
        batch_results = _solve_path_batch(
            parsed_report,
            tuple(path_batch),
            semantic_index,
            llm_call,
            vote_count=max(1, vote_count),
            unsat_registry=unsat_registry,
            local_witness_cache=local_witness_cache,
            parallelism=batch_size,
            split_constraint_construction=split_constraint_construction,
        )
        scout_pending = False
        path_results.extend(batch_results)
        _reuse_new_unsat_cores_on_previous_paths(
            selected_paths,
            path_results,
            semantic_index,
            unsat_registry,
        )
        tp_results = [
            result
            for result in batch_results
            if result.status == "sat" and result.bug_reachable
        ]
        if tp_results and path_evidence == "trace":
            plan = _selection_plan_from_paths(
                exact,
                tuple(selected_paths),
            )
            return Stage5Analysis(
                verdict="TP",
                reason=(
                    f"path {tp_results[0].path_id} is feasible under the collected "
                    f"constraints and can reach the reported bug: "
                    f"{tp_results[0].reason}"
                ),
                plan=plan,
                path_results=tuple(path_results),
                evaluated_path_count=len(path_results),
                conclusive_bug_path_count=len(tp_results),
                conclusive_no_bug_path_count=sum(
                    result.status in {"unsat", "sat_no_bug"}
                    for result in path_results
                ),
                uncertified_bug_path_count=0,
                unknown_path_count=sum(
                    result.status == "unknown"
                    for result in path_results
                ),
                exhausted_path_space=False,
                coverage_truncated=coverage.truncated,
                common_unsat_core=_common_unsat_core(path_results),
                unsat_core_counts=_unsat_core_counts(path_results),
                unsat_core_registry=_registry_dict(unsat_registry),
                diagnostics=tuple(diagnostics),
            )
        uncertified_bug_paths += len(tp_results) if (
            path_evidence != "trace"
        ) else 0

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
        anchor_rejected == 0
        and plan.unselected_path_count == 0
        and len(path_results) == len(exact)
    )
    if (
        exhausted
        and unknown == 0
        and uncertified_bug_paths == 0
        and sum(
            result.status == "sat" and result.bug_reachable is True
            for result in path_results
        ) == 0
    ):
        return Stage5Analysis(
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
            coverage_truncated=coverage.truncated,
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
    return Stage5Analysis(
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


def _reuse_new_unsat_cores_on_previous_paths(
    selected_paths: list[Stage5Path],
    path_results: list[Stage5PathResult],
    semantic_index: SemanticConstraintIndex | None,
    unsat_registry: UnsatCoreRegistry | None,
) -> None:
    if unsat_registry is None:
        return
    by_path = {
        result.path_id: index
        for index, result in enumerate(path_results)
    }
    for path in selected_paths:
        index = by_path.get(path.selection_id)
        if index is None or path_results[index].status != "unknown":
            continue
        solution = match_stage5_path_unsat_core(
            path,
            semantic_index,
            unsat_registry,
        )
        if solution is not None:
            path_results[index] = _path_result_from_solution(path, solution)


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
    path_constraint_ir: PathConstraintIRSet | None,
    semantic_facts: tuple[SemanticFactIR, ...] = (),
    use_semantic_fact_ir: bool = False,
    fault_variables: Iterable[str] = (),
    report_context: str | None = None,
) -> Stage5Path:
    selection_id = f"S5-P{index}"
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
        report_context = _render_report_context(
            trace,
            function_catalog,
            pattern=pattern,
            obligations=obligations,
        )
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
        path_constraint_ir.render()
        if path_constraint_ir is not None else ""
    )
    reported_path_constraints = tuple(
        item.to_dict()
        for item in (
            path_constraint_ir.path_constraints
            if path_constraint_ir is not None else ()
        )
    ) + _trace_state_assumption_rows(trace)
    path_constraints = _attach_reported_constraint_metadata(
        path_constraints,
        reported_path_constraints,
    )
    path_constraints = _suppress_report_conflicting_witness_rows(
        path_constraints,
        reported_path_constraints,
    )
    if use_semantic_fact_ir:
        semantic_rows: tuple[dict[str, Any], ...] = ()
        omitted = 0
    else:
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
    report_guards = {
        item.constraint_id: (
            "T" if item.value == "true" else
            "F" if item.value == "false" else "X"
        )
        for item in (
            path_constraint_ir.path_constraints
            if path_constraint_ir is not None else ()
        )
        if item.enforceable
    }
    instantiated_facts, discarded_facts = (
        instantiate_semantic_facts_for_path(
            semantic_facts,
            selection_id=selection_id,
            witness_blocks_by_function=pattern.witness_blocks_by_function,
            witness_line_status_by_function=(
                _witness_line_status_by_function(
                    pattern,
                    function_catalog,
                    trace,
                )
            ),
            witness_outcomes=pattern.witness_outcomes or {},
            report_guards=report_guards,
            context_functions=(
                region.function_name
                for region in (trace.regions if trace is not None else ())
            ),
        )
    )
    callee_information = tuple(
        dict(item)
        for item in (
            ((trace.connectivity or {}).get(
                "callee_information", {}
            ).get("callees", ()))
            if trace is not None else ()
        )
        if isinstance(item, dict)
    )
    semantic_rows = (
        instantiated_facts
        if use_semantic_fact_ir
        else (*semantic_rows, *instantiated_facts)
    )
    return Stage5Path(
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
        fault_variables=tuple(dict.fromkeys(fault_variables)),
        source_context=source_context,
        reported_constraint_context=reported_constraints,
        path_constraints=path_constraints,
        reported_path_constraints=reported_path_constraints,
        semantic_constraints=semantic_rows,
        instantiated_semantic_facts=instantiated_facts,
        discarded_semantic_facts=discarded_facts,
        callee_information=callee_information,
        state_transitions=tuple(
            item.to_dict()
            for item in (
                path_constraint_ir.state_transitions
                if path_constraint_ir is not None else ()
            )
        ),
        constraint_ids=tuple(dict.fromkeys(
            [
                item["constraint_id"] for item in path_constraints
            ] + [
                item["constraint_id"] for item in semantic_rows
            ]
        )),
        omitted_semantic_constraint_count=omitted,
    )


def _witness_line_status_by_function(
    pattern: PathPattern,
    function_catalog: FunctionCatalog | None,
    trace: TraceExecution | None,
) -> dict[str, dict[int, bool]]:
    result: dict[str, dict[int, bool]] = {}
    trace_lines: dict[str, set[int]] = {}
    for region in trace.regions if trace is not None else ():
        function = region.function_name
        trace_lines.setdefault(function, set()).update(
            int(line)
            for line in region.reachable_lines
            if int(line) > 0
        )
    for function, block_ids in (
        pattern.witness_blocks_by_function or {}
    ).items():
        line_status: dict[int, bool] = {}
        target = resolve_function_target(function, function_catalog)
        if target is not None and target.graph is not None:
            blocks = {
                block.block_id: block
                for block in target.graph.basic_blocks
            }
            for block in blocks.values():
                if block.start_line <= 0:
                    continue
                for line in range(
                    block.start_line,
                    max(block.start_line, block.end_line) + 1,
                ):
                    line_status[line] = False
            for block_id in block_ids:
                block = blocks.get(block_id)
                if block is None or block.start_line <= 0:
                    continue
                for line in range(
                    block.start_line,
                    max(block.start_line, block.end_line) + 1,
                ):
                    line_status[line] = True
        allowed_trace_lines = trace_lines.get(function)
        if allowed_trace_lines:
            for line in tuple(line_status):
                if line not in allowed_trace_lines:
                    line_status[line] = False
        for line in pattern.source_lines_by_function.get(function, ()):
            if int(line) > 0:
                line_status[int(line)] = (
                    int(line) in allowed_trace_lines
                    if allowed_trace_lines else True
                )
        if line_status:
            result[function] = line_status
    return result


def _render_report_context(
    trace: TraceExecution | None,
    function_catalog: FunctionCatalog | None,
    *,
    pattern: PathPattern | None = None,
    obligations: dict[str, CriticalBranchObligation] | None = None,
) -> str:
    if trace is None or function_catalog is None:
        return ""
    return render_trace_execution(
        trace,
        function_catalog,
        include_cfg_fragments=True,
        selected_branch_outcomes=(
            _selected_branch_outcomes(pattern, obligations)
            if pattern is not None else None
        ),
    )


def _trace_state_assumption_rows(
    trace: TraceExecution | None,
) -> tuple[dict[str, Any], ...]:
    """Promote variable-free CSA state assumptions into hard path facts."""
    if trace is None:
        return ()
    rows: list[dict[str, Any]] = []
    for anchor in trace.anchors:
        description = anchor.description.lower()
        if (
            anchor.event_kind != "assume"
            or "pointer value is null" not in description
        ):
            continue
        dereferenced = re.findall(
            r"(?<![A-Za-z0-9_])([A-Za-z_]\w*)\s*->",
            anchor.code or "",
        )
        compared_null = re.findall(
            r"(?<![A-Za-z0-9_])([A-Za-z_]\w*)\s*!=\s*"
            r"(?:nullptr|__null|NULL)\b",
            anchor.code or "",
        )
        symbol = next(iter(dereferenced or compared_null), "")
        if not symbol:
            continue
        line = anchor.matched_line or anchor.line
        rows.append({
            "constraint_id": (
                f"RA{anchor.event_number}:{symbol}:null"
            ),
            "source": "report_assumption",
            "event_numbers": [anchor.event_number],
            "function_name": anchor.function_name,
            "function_id": anchor.function_id,
            "file": anchor.local_file or anchor.file,
            "line": line,
            "condition": f"{symbol} == __null",
            "operator": "==",
            "value": "true",
            "status": "resolved",
            "selected_blocks": [],
            "excluded_blocks": [],
            "enforceable": True,
            "formula": {
                "op": "eq",
                "args": [
                    {"op": "symbol", "name": symbol},
                    {"op": "symbol", "name": "__null"},
                ],
            },
            "symbol_versions": {},
            "versioned_condition": f"{symbol} == __null",
            "null_symbols": {symbol: True},
            "sequence_index": anchor.event_number,
        })
    return tuple(rows)


def _selected_branch_outcomes(
    pattern: PathPattern,
    obligations: dict[str, CriticalBranchObligation] | None,
) -> tuple[dict[str, object], ...]:
    if not obligations:
        return ()
    selected_functions = {
        function.rsplit("::", 1)[-1]
        for function in pattern.witness_blocks_by_function
    }
    rows: dict[
        tuple[str, int, str, str],
        dict[str, object],
    ] = {}
    for branch_id, branch in obligations.items():
        function = branch.function_name.rsplit("::", 1)[-1]
        if selected_functions and function not in selected_functions:
            continue
        outcome = (
            (pattern.witness_outcomes or {}).get(branch_id)
            or branch.fixed_outcome
        )
        if outcome not in {"T", "F", "N"}:
            continue
        key = (
            branch.function_name,
            branch.line,
            branch.condition,
            outcome,
        )
        rows[key] = {
            "branch_id": branch_id,
            "function_name": branch.function_name,
            "line": branch.line,
            "condition": branch.condition,
            "outcome": outcome,
        }
    return tuple(sorted(
        rows.values(),
        key=lambda item: (
            str(item["function_name"]),
            int(item["line"]),
            str(item["condition"]),
        ),
    ))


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


def _attach_reported_constraint_metadata(
    rows: tuple[dict[str, Any], ...],
    reported: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], ...]:
    by_location: dict[
        tuple[str, int],
        list[dict[str, Any]],
    ] = {}
    for item in reported:
        by_location.setdefault((
            str(item.get("function_name") or ""),
            int(item.get("line", 0) or 0),
        ), []).append(item)

    attached: list[dict[str, Any]] = []
    for row in rows:
        location = (
            str(row.get("function_name") or ""),
            int(row.get("line", 0) or 0),
        )
        candidates = by_location.get(location, [])
        invocation = str(row.get("invocation_id") or "")
        condition = " ".join(
            str(row.get("condition") or "").split()
        )
        match = next(
            (
                candidate for candidate in candidates
                if (
                    (not invocation or not candidate.get("invocation_id")
                     or str(candidate.get("invocation_id")) == invocation)
                    and " ".join(
                        str(candidate.get("condition") or "").split()
                    ) == condition
                )
            ),
            candidates[0] if len(candidates) == 1 else None,
        )
        merged = dict(row)
        if match is not None:
            for key in (
                "invocation_id",
                "symbol_versions",
                "versioned_condition",
                "null_symbols",
                "sequence_index",
            ):
                if merged.get(key) in (None, "", {}, ()):
                    merged[key] = match.get(key)
        attached.append(merged)
    return tuple(attached)


def _suppress_report_conflicting_witness_rows(
    rows: tuple[dict[str, Any], ...],
    reported: tuple[dict[str, Any], ...],
) -> tuple[dict[str, Any], ...]:
    """Prefer enforceable report directions over inferred aggregate-path edges.

    Fallback identity witnesses describe a region rather than one exact CFG
    walk, so they can contain both successors of a branch. A report-fixed
    direction at the same location must remain authoritative.
    """

    reported_locations = {
        (
            str(item.get("function_name") or ""),
            int(item.get("line", 0) or 0),
        )
        for item in reported
        if item.get("enforceable")
        and item.get("value") not in (None, "")
    }
    return tuple(
        row for row in rows
        if not (
            str(row.get("source") or "") == "cfg_witness"
            and (
                str(row.get("function_name") or ""),
                int(row.get("line", 0) or 0),
            ) in reported_locations
        )
    )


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
        annotation_key = tuple(sorted(
            (
                function,
                line,
                tuple(values),
            )
            for (function, line), values in branch_lines.items()
        ))
        cache_key = (
            target.local_file,
            target.start_line,
            target.end_line,
            tuple(blocks),
            annotation_key,
            max_source_lines_per_function,
        )
        rendered = _RENDER_TARGET_CACHE.get(cache_key)
        if rendered is None:
            rendered = _render_target_blocks(
            target,
            blocks,
            branch_lines,
            max_lines=max_source_lines_per_function,
            )
            if len(_RENDER_TARGET_CACHE) >= 4096:
                _RENDER_TARGET_CACHE.clear()
            _RENDER_TARGET_CACHE[cache_key] = rendered
        sections.append(rendered)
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
    path: Stage5Path,
    semantic_index: SemanticConstraintIndex | None,
    llm_call: LLMCall,
    *,
    vote_count: int,
    unsat_registry: UnsatCoreRegistry | None = None,
    local_witness_cache: LocalWitnessCache | None = None,
) -> Stage5PathResult:
    del vote_count  # One dedicated solver call; voting is retired.
    solution = solve_stage5_path_constraints(
        path,
        semantic_index,
        parsed_report,
        llm_call,
        unsat_registry=unsat_registry,
        local_witness_cache=local_witness_cache,
    )
    return _path_result_from_solution(path, solution)


def _path_result_from_solution(
    path: Stage5Path,
    solution: ConstraintSolution,
) -> Stage5PathResult:
    vote = Stage5Vote(
        status=solution.status,
        bug_reachable=solution.bug_reachable,
        confidence=solution.confidence,
        reason=solution.reason,
        constraint_ids=solution.constraint_ids,
        constructible=solution.constructible,
        construction_evidence=solution.construction_evidence,
        missing_information=solution.missing_information,
        constraint_solve=solution.constraint_solve,
        construction_validation=solution.construction_validation,
    )
    return Stage5PathResult(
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
        constructible=solution.constructible,
        construction_evidence=solution.construction_evidence,
        unsat_core=(
            solution.constraint_ids
            if solution.status == "unsat" else ()
        ),
        missing_information=solution.missing_information,
        error=solution.error,
        constraint_solve=solution.constraint_solve,
        construction_validation=solution.construction_validation,
    )


def _solve_path_batch(
    parsed_report,
    paths: tuple[Stage5Path, ...],
    semantic_index: SemanticConstraintIndex | None,
    llm_call: LLMCall,
    *,
    vote_count: int,
    unsat_registry: UnsatCoreRegistry | None,
    local_witness_cache: LocalWitnessCache | None,
    parallelism: int,
    split_constraint_construction: bool,
) -> tuple[Stage5PathResult, ...]:
    """Solve independent paths concurrently while preserving selection order."""
    if len(paths) <= 1 or parallelism <= 1:
        return tuple(
            _solve_path_with_votes(
                parsed_report,
                path,
                semantic_index,
                llm_call,
                vote_count=vote_count,
                unsat_registry=unsat_registry,
                local_witness_cache=local_witness_cache,
            )
            for path in paths
        )
    if split_constraint_construction:
        with ThreadPoolExecutor(
            max_workers=min(parallelism, len(paths)),
            thread_name_prefix="stage5-constraint",
        ) as executor:
            solutions = tuple(executor.map(
                lambda path: solve_stage5_path_constraints(
                    path,
                    semantic_index,
                    parsed_report,
                    llm_call,
                    unsat_registry=unsat_registry,
                    local_witness_cache=local_witness_cache,
                    defer_construction=True,
                ),
                paths,
            ))
        with ThreadPoolExecutor(
            max_workers=min(parallelism, len(paths)),
            thread_name_prefix="stage5-construction",
        ) as executor:
            completed = tuple(executor.map(
                lambda item: validate_stage5_path_construction(
                    parsed_report,
                    item[0],
                    item[1],
                    llm_call,
                ),
                zip(paths, solutions),
            ))
        return tuple(
            _path_result_from_solution(path, solution)
            for path, solution in zip(paths, completed)
        )
    with ThreadPoolExecutor(
        max_workers=min(parallelism, len(paths)),
        thread_name_prefix="stage5-path",
    ) as executor:
        return tuple(executor.map(
            lambda path: _solve_path_with_votes(
                parsed_report,
                path,
                semantic_index,
                llm_call,
                vote_count=vote_count,
                unsat_registry=unsat_registry,
                local_witness_cache=local_witness_cache,
            ),
            paths,
        ))


def _unavailable_path_result(
    path: Stage5Path,
    reason: str,
) -> Stage5PathResult:
    return Stage5PathResult(
        path_id=path.selection_id,
        status="unknown",
        bug_reachable=None,
        confidence="low",
        reason=reason,
        constraint_ids=(),
        missing_information=(reason,),
    )


def _common_unsat_core(
    results: Iterable[Stage5PathResult],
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
    results: Iterable[Stage5PathResult],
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
    plan: Stage5SelectionPlan,
    path_results: tuple[Stage5PathResult, ...],
    diagnostics: Iterable[str],
) -> Stage5Analysis:
    return Stage5Analysis(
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
    "Stage5Analysis",
    "Stage5Path",
    "Stage5PathResult",
    "Stage5SelectionPlan",
    "Stage5Vote",
    "analyze_stage5",
    "build_stage5_selection_plan",
]
