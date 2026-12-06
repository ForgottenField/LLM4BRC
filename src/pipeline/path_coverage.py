"""Critical-path coverage and path-space construction.

The implementation follows Rican's Critical Path Analysis and Loop Impact
Analysis. Stage 3 uses :func:`analyze_critical_path_space` with its dependency
closure as the source of bug-relevant definition blocks. Stage 5 applies
semantic constraints to those already materialized witnesses with
:func:`refine_materialized_path_space`; it does not repeat path combination.
"""

from __future__ import annotations

import itertools
import re
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from graph.pdg.models import SDG
from pipeline.critical_branches import BranchFact, CriticalBranchAnalysis
from pipeline.function_catalog import ControlSite, FunctionCatalog, FunctionTarget
from pipeline.semantic_constraint_index import SemanticConstraintIndex
from pipeline.semantic_constraints import SemanticConstraintRecovery
from pipeline.semantic_dependencies import BugRelevantSemanticDependencySet
from pipeline.trace_path import TraceExecution
from tree_sitter_backend.models import FunctionGraph

_N_DEFINITION_KINDS = frozenset({
    "definition",
    "lifecycle",
    "call",
    "alias",
})
_HARD_SEMANTIC_CONFIDENCES = frozenset({"definite", "verified"})

@dataclass(frozen=True)
class CriticalBranchObligation:
    """Coverage obligation for one Stage 3 critical branch."""

    branch_id: str
    function_name: str
    function_id: str
    file: str
    line: int
    condition: str
    control_block: int
    true_blocks: tuple[int, ...] = ()
    false_blocks: tuple[int, ...] = ()
    true_in_bdef: bool = False
    false_in_bdef: bool = False
    cover_groups: tuple[frozenset[str], ...] = ()
    observed_outcome: str = "X"
    fixed_outcome: str = ""
    switch_target: str = ""
    fixed_target_blocks: tuple[int, ...] = ()
    coverage_status: str = "unresolved"
    confidence: str = "high"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "function_name": self.function_name,
            "function_id": self.function_id or None,
            "file": self.file,
            "line": self.line,
            "condition": self.condition,
            "control_block": self.control_block,
            "true_blocks": list(self.true_blocks),
            "false_blocks": list(self.false_blocks),
            "true_in_bdef": self.true_in_bdef,
            "false_in_bdef": self.false_in_bdef,
            "cover_groups": [
                sorted(group) for group in self.cover_groups
            ],
            "observed_outcome": self.observed_outcome,
            "fixed_outcome": self.fixed_outcome or None,
            "switch_target": self.switch_target or None,
            "fixed_target_blocks": list(self.fixed_target_blocks),
            "coverage_status": self.coverage_status,
            "confidence": self.confidence,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PathPattern:
    """One combination of critical-branch coverage outcomes."""

    pattern_id: str
    outcomes: dict[str, tuple[str, ...]]
    source_lines_by_function: dict[str, tuple[int, ...]]
    status: str = "candidate"
    reason: str = ""
    constraint_ids: tuple[str, ...] = ()
    path_constraint_ids: tuple[str, ...] = ()
    global_constraint_ids: tuple[str, ...] = ()
    unresolved_constraint_ids: tuple[str, ...] = ()
    witness_outcomes: dict[str, str] | None = None
    witness_blocks_by_function: dict[str, tuple[int, ...]] | None = None
    loop_truncated: bool = False
    loop_sensitive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "outcomes": {
                branch_id: list(values)
                for branch_id, values in self.outcomes.items()
            },
            "source_lines_by_function": {
                function: list(lines)
                for function, lines in self.source_lines_by_function.items()
            },
            "status": self.status,
            "reason": self.reason,
            "constraint_ids": list(self.constraint_ids),
            "path_constraint_ids": list(self.path_constraint_ids),
            "global_constraint_ids": list(self.global_constraint_ids),
            "unresolved_constraint_ids": list(self.unresolved_constraint_ids),
            "witness_outcomes": (
                dict(self.witness_outcomes)
                if self.witness_outcomes is not None else None
            ),
            "witness_blocks_by_function": (
                {
                    function: list(blocks)
                    for function, blocks in self.witness_blocks_by_function.items()
                }
                if self.witness_blocks_by_function is not None else None
            ),
            "loop_truncated": self.loop_truncated,
            "loop_sensitive": self.loop_sensitive,
        }


@dataclass(frozen=True)
class PathCoverageAnalysis:
    """Path-space result for one input-agnostic alarm."""

    critical_branches: tuple[CriticalBranchObligation, ...]
    patterns: tuple[PathPattern, ...]
    diagnostics: tuple[str, ...] = ()
    candidate_pattern_count: int = 0
    materialized_pattern_count: int = 0
    structurally_feasible: int = 0
    structurally_infeasible: int = 0
    semantically_infeasible: int = 0
    loop_sensitive: int = 0
    unresolved: int = 0
    feasible: int = 0
    structural_fp: bool = False
    truncated: bool = False
    coverage_obligation_count: int = 0
    cover_rule_counts: dict[str, int] | None = None
    loop_impact_counts: dict[str, int] | None = None
    loop_summaries: tuple[dict[str, Any], ...] = ()
    loop_limits: dict[str, int] | None = None
    loop_limited: bool = False
    loop_limit_reason_counts: dict[str, int] | None = None
    unresolved_reason_counts: dict[str, int] | None = None
    loop_truncated_pattern_count: int = 0
    guard_pruned_pattern_count: int = 0
    report_path_metrics: dict[str, Any] | None = None
    pruning_details: tuple[dict[str, Any], ...] = ()

    def to_dict(
        self,
        *,
        include_patterns: bool = True,
        pattern_limit: int | None = None,
    ) -> dict[str, Any]:
        patterns = self.patterns
        omitted = 0
        if not include_patterns:
            patterns = ()
            omitted = len(self.patterns)
        elif pattern_limit is not None and len(patterns) > pattern_limit:
            omitted = len(patterns) - max(0, pattern_limit)
            patterns = patterns[:max(0, pattern_limit)]
        return {
            "critical_branch_count": len(self.critical_branches),
            "coverage_obligation_count": self.coverage_obligation_count,
            "critical_branches": [
                branch.to_dict() for branch in self.critical_branches
            ],
            "candidate_pattern_count": self.candidate_pattern_count,
            "materialized_pattern_count": self.materialized_pattern_count,
            "counts": {
                "structurally_feasible": self.structurally_feasible,
                "structurally_infeasible": self.structurally_infeasible,
                "semantically_infeasible": self.semantically_infeasible,
                "loop_sensitive": self.loop_sensitive,
                "unresolved": self.unresolved,
                "feasible": self.feasible,
            },
            "structural_fp": self.structural_fp,
            "truncated": self.truncated,
            "cover_rule_counts": dict(self.cover_rule_counts or {}),
            "loop_impact_counts": dict(self.loop_impact_counts or {}),
            "loop_summaries": [
                dict(summary) for summary in self.loop_summaries
            ],
            "loop_limits": dict(self.loop_limits or {}),
            "loop_limited": self.loop_limited,
            "loop_limit_reason_counts": dict(
                self.loop_limit_reason_counts or {}
            ),
            "unresolved_reason_counts": dict(
                self.unresolved_reason_counts or {}
            ),
            "loop_truncated_pattern_count": (
                self.loop_truncated_pattern_count
            ),
            "guard_pruned_pattern_count": (
                self.guard_pruned_pattern_count
            ),
            "report_path_metrics": dict(self.report_path_metrics or {}),
            "pruning_details": [
                dict(item) for item in self.pruning_details
            ],
            "patterns": [pattern.to_dict() for pattern in patterns],
            "omitted_pattern_count": omitted,
            "diagnostics": list(self.diagnostics),
        }


def refine_path_space_with_semantics(
    parsed_report,
    trace: TraceExecution | None,
    critical: CriticalBranchAnalysis | None,
    recovery: SemanticConstraintRecovery,
    *,
    sdg: SDG | None,
    function_catalog: FunctionCatalog | None,
    max_patterns: int = 200_000,
    max_graph_states: int = 200_000,
    max_loop_iterations: int = 2,
    max_loop_paths_per_scc: int = 128,
) -> PathCoverageAnalysis:
    """Refine the Stage 3 structural path space with Stage 5 constraints."""
    definition_blocks = {
        function: set(blocks)
        for function, blocks in (
            critical.definition_blocks or {}
        ).items()
    } if critical is not None else {}
    for function, blocks in _definition_blocks(
        recovery,
        function_catalog,
    ).items():
        definition_blocks.setdefault(function, set()).update(blocks)
    return analyze_critical_path_space(
        parsed_report,
        trace,
        critical,
        definition_blocks=definition_blocks,
        sdg=sdg,
        function_catalog=function_catalog,
        constraint_index=recovery.constraint_index,
        dependency_set=recovery.dependency_set,
        max_patterns=max_patterns,
        max_graph_states=max_graph_states,
        max_loop_iterations=max_loop_iterations,
        max_loop_paths_per_scc=max_loop_paths_per_scc,
        semantic_pruning=True,
    )


def refine_materialized_path_space(
    coverage: PathCoverageAnalysis,
    recovery: SemanticConstraintRecovery,
) -> PathCoverageAnalysis:
    """Apply semantic constraints to Stage 3 witnesses without recombining."""
    index = recovery.constraint_index
    if index is None or not coverage.patterns:
        return coverage
    obligations = {
        branch.branch_id: branch
        for branch in coverage.critical_branches
    }
    patterns: list[PathPattern] = []
    diagnostics = list(coverage.diagnostics)
    for pattern in coverage.patterns:
        if pattern.status == "structurally_infeasible":
            patterns.append(pattern)
            continue
        constraints = index.constraints_for_path(
            pattern.source_lines_by_function,
            include_path_dependencies=True,
            include_context=False,
            include_candidates=False,
        )
        conflicts: list[str] = []
        for branch_id, outcome in (
            pattern.witness_outcomes or {}
        ).items():
            branch = obligations.get(branch_id)
            if branch is None or outcome not in {"T", "F"}:
                continue
            reason = _outcome_semantic_conflict(
                branch,
                outcome,
                constraints,
            )
            if reason:
                conflicts.append(reason)
        unresolved_ids = tuple(
            constraint.constraint_id
            for constraint in constraints
            if constraint.confidence in {"unknown", "candidate"}
        )
        if conflicts:
            status = "semantically_infeasible"
            reason = " | ".join(dict.fromkeys(conflicts))
        elif pattern.status == "unresolved":
            status = "unresolved"
            reason = pattern.reason or "Stage 3 witness remains unresolved"
        elif (
            pattern.witness_outcomes
            and pattern.witness_blocks_by_function
        ):
            status = "feasible"
            reason = (
                "no hard semantic conflict; non-definite evidence is deferred"
                if unresolved_ids
                else "no deterministic semantic conflict"
            )
        else:
            status = pattern.status
            reason = pattern.reason
        patterns.append(replace(
            pattern,
            status=status,
            reason=reason,
            constraint_ids=tuple(
                constraint.constraint_id
                for constraint in constraints
            ),
            path_constraint_ids=tuple(
                constraint.constraint_id
                for constraint in constraints
                if constraint.path_related
            ),
            global_constraint_ids=tuple(
                constraint.constraint_id
                for constraint in index.global_constraints()
            ),
            unresolved_constraint_ids=unresolved_ids,
        ))
    observed = dict(
        (coverage.report_path_metrics or {}).get("observed_outcomes", {})
    )
    if not any(
        pattern.status == "feasible" and pattern.witness_blocks_by_function
        for pattern in patterns
    ):
        fallback = _semantic_pruning_fallback(patterns, observed)
        if fallback is not None:
            index_in_patterns = patterns.index(fallback)
            patterns[index_in_patterns] = replace(
                fallback,
                status="feasible",
                reason=(
                    "semantic pruning rejected every materialized witness; "
                    "retained the report-directed witness for Stage 5 "
                    "constraint validation"
                ),
            )
            diagnostics.append(
                "retained one report-directed witness after semantic pruning "
                "removed all Stage 3 candidates"
            )
    counts = {
        status: sum(pattern.status == status for pattern in patterns)
        for status in (
            "structurally_infeasible",
            "semantically_infeasible",
            "unresolved",
            "feasible",
        )
    }
    diagnostics.append(
        "semantic filtering consumed the existing Stage 3 path witnesses "
        "without recombining branch outcomes"
    )
    unresolved_reasons: dict[str, int] = {}
    for pattern in patterns:
        if pattern.status == "unresolved":
            unresolved_reasons[pattern.reason] = (
                unresolved_reasons.get(pattern.reason, 0) + 1
            )
    return replace(
        coverage,
        patterns=tuple(patterns),
        diagnostics=tuple(dict.fromkeys(diagnostics)),
        structurally_infeasible=counts["structurally_infeasible"],
        semantically_infeasible=counts["semantically_infeasible"],
        unresolved=counts["unresolved"],
        feasible=counts["feasible"],
        unresolved_reason_counts=unresolved_reasons,
        pruning_details=_pruning_details(patterns),
    )


def _semantic_pruning_fallback(
    patterns: Iterable[PathPattern],
    observed_outcomes: dict[str, str],
) -> PathPattern | None:
    """Choose one report-directed witness when semantic pruning removes all.

    Hard semantic conflicts are useful for filtering a large candidate space.
    They are not, by themselves, a proof that the observed report path is
    impossible. Preserve the strongest witness for the downstream solver,
    which can validate the complete conjunction.
    """

    def rank(pattern: PathPattern) -> tuple[int, int, int, str]:
        observed_matches = sum(
            pattern.witness_outcomes is not None
            and pattern.witness_outcomes.get(branch_id) == outcome
            for branch_id, outcome in observed_outcomes.items()
            if outcome in {"T", "F"}
        )
        return (
            observed_matches,
            len(pattern.source_lines_by_function),
            len(pattern.witness_blocks_by_function or {}),
            pattern.pattern_id,
        )

    candidates = [
        pattern for pattern in patterns
        if pattern.status == "semantically_infeasible"
        and pattern.witness_blocks_by_function
    ]
    return max(candidates, key=rank) if candidates else None


def analyze_critical_path_space(
    parsed_report,
    trace: TraceExecution | None,
    critical: CriticalBranchAnalysis | None,
    *,
    definition_blocks: dict[str, set[int]],
    sdg: SDG | None,
    function_catalog: FunctionCatalog | None,
    constraint_index: SemanticConstraintIndex | None = None,
    dependency_set: BugRelevantSemanticDependencySet | None = None,
    dependency_variables: dict[str, set[str]] | None = None,
    max_patterns: int = 200_000,
    max_graph_states: int = 200_000,
    max_loop_iterations: int = 2,
    max_loop_paths_per_scc: int = 128,
    semantic_pruning: bool = False,
) -> PathCoverageAnalysis:
    """Build the branch-outcome path space for the selected critical branches.

    ``definition_blocks`` is the Rican ``Bdef`` set. Stage 3 derives it from
    its dependency closure and the recovered semantic dependency set.
    Semantic pruning is optional because the initial Stage 3 pass runs before
    Stage 5.
    """
    diagnostics: list[str] = []
    metadata = getattr(parsed_report, "metadata", None)
    leak_mode = "leak" in str(
        getattr(metadata, "bug_type", "") or ""
    ).lower()
    if critical is None:
        return PathCoverageAnalysis(
            critical_branches=(),
            patterns=(),
            diagnostics=("no critical branches available",),
        )
    pruned_ids = {
        branch.branch_id for branch in critical.pruned_branches
    }
    report_branches = tuple(
        branch for branch in (
            critical.path_branches or critical.critical_branches
        )
        if (
            f"{branch.function_name}::{branch.node_id}" not in pruned_ids
            and not _is_synthetic_macro_branch(branch)
        )
    )
    all_obligations = tuple(
        _branch_obligation(branch, definition_blocks, function_catalog)
        for branch in report_branches
    )
    fixed_obligations = tuple(
        branch for branch in all_obligations
        if branch.coverage_status == "fixed"
    )
    anchored_fixed = tuple(
        branch for branch in fixed_obligations
        if _obligation_has_cfg_anchor(branch, function_catalog)
    )
    unanchored_fixed_count = (
        len(fixed_obligations) - len(anchored_fixed)
    )
    if unanchored_fixed_count:
        diagnostics.append(
            f"{unanchored_fixed_count} fixed report branch(es) have no "
            "resolvable CFG node and were retained as constraints without "
            "being used as structural path obligations"
        )
    obligations = tuple(
        branch for branch in all_obligations
        if branch.coverage_status == "resolved" and branch.cover_groups
    )
    structural_obligations = (*anchored_fixed, *obligations)
    cover_rule_counts: dict[str, int] = {}
    for branch in all_obligations:
        key = _cover_rule_name(branch)
        cover_rule_counts[key] = cover_rule_counts.get(key, 0) + 1
    candidate_count = 1
    for branch in obligations:
        candidate_count *= len(branch.cover_groups)
    if not structural_obligations:
        identity = _report_identity_pattern(trace)
        patterns = (identity,) if identity is not None else ()
        return PathCoverageAnalysis(
            critical_branches=all_obligations,
            patterns=patterns,
            diagnostics=(
                "critical branches exist but no branch changes a bug-relevant "
                "definition block; using the observed report path as the "
                "single coverage witness",
            ),
            candidate_pattern_count=1 if patterns else 0,
            materialized_pattern_count=len(patterns),
            structurally_feasible=len(patterns),
            feasible=len(patterns),
            coverage_obligation_count=0,
            cover_rule_counts=cover_rule_counts,
            loop_impact_counts={},
            unresolved_reason_counts={},
            report_path_metrics=_report_path_metrics(
                trace,
                all_obligations,
                obligations,
                None,
            ),
        )

    structural = _StructuralCFG(
        trace=trace,
        sdg=sdg,
        catalog=function_catalog,
        obligations=structural_obligations,
        max_graph_states=max_graph_states,
        max_loop_iterations=max_loop_iterations,
        max_loop_paths_per_scc=max_loop_paths_per_scc,
        definition_blocks=definition_blocks,
        dependency_set=dependency_set,
        dependency_variables=dependency_variables,
        leak_mode=leak_mode,
    )
    diagnostics.extend(structural.diagnostics)
    exhaustive_limit = max(0, max_patterns)
    if candidate_count <= exhaustive_limit:
        patterns, truncated, guard_pruned = _exhaustive_patterns(
            obligations,
            structural,
            constraint_index,
            max_patterns=exhaustive_limit,
            semantic_pruning=semantic_pruning,
        )
        if truncated:
            diagnostics.append(
                f"pattern materialization truncated at {exhaustive_limit}"
            )
    else:
        (
            patterns,
            guided_diagnostics,
            truncated,
            guard_pruned,
        ) = _guided_patterns(
            obligations,
            structural,
            constraint_index,
            max_patterns=exhaustive_limit,
            semantic_pruning=semantic_pruning,
        )
        diagnostics.extend(guided_diagnostics)
        diagnostics.append(
            "candidate space exceeds the exhaustive limit; generated "
            "patterns directly from realizable CFG path masks"
        )
    if guard_pruned:
        diagnostics.append(
            f"{guard_pruned} candidate pattern(s) were removed by guard "
            "dominance"
        )
    if patterns and not any(
        pattern.status in {"feasible", "loop_sensitive"}
        for pattern in patterns
    ):
        identity = _report_identity_pattern(trace)
        if identity is not None:
            patterns = (identity,)
            diagnostics.append(
                "structural branch obligations rejected the observed report "
                "path; preserved the report path as a candidate for Stage 5 "
                "constraint validation"
            )

    counts = {
        status: sum(pattern.status == status for pattern in patterns)
        for status in (
            "structurally_infeasible",
            "semantically_infeasible",
            "unresolved",
            "feasible",
        )
    }
    unresolved_reason_counts: dict[str, int] = {}
    for pattern in patterns:
        if pattern.status == "unresolved":
            unresolved_reason_counts[pattern.reason] = (
                unresolved_reason_counts.get(pattern.reason, 0) + 1
            )
    structurally_feasible = (
        counts["feasible"]
        + counts["semantically_infeasible"]
        + counts["unresolved"]
    )
    structural_fp = (
        not truncated
        and not structural.loop_limited
        and candidate_count > 0
        and structurally_feasible == 0
        and counts["structurally_infeasible"] == len(patterns)
        and structural.alarm_verified
        and not any(
            branch.coverage_status == "unresolved"
            for branch in all_obligations
        )
    )
    if counts["unresolved"]:
        diagnostics.append(
            f"{counts['unresolved']} pattern(s) could not be resolved "
            "structurally with the available CFG evidence"
        )
    if structural.loop_limited:
        diagnostics.extend(
            reason for reason in structural._loop_limit_reasons
            if reason not in diagnostics
        )
    pruning_details = _pruning_details(patterns)
    return PathCoverageAnalysis(
        critical_branches=all_obligations,
        patterns=tuple(patterns),
        diagnostics=tuple(diagnostics),
        candidate_pattern_count=max(0, candidate_count - guard_pruned),
        materialized_pattern_count=len(patterns),
        structurally_feasible=structurally_feasible,
        structurally_infeasible=counts["structurally_infeasible"],
        semantically_infeasible=counts["semantically_infeasible"],
        loop_sensitive=sum(
            pattern.loop_sensitive for pattern in patterns
        ),
        unresolved=counts["unresolved"],
        feasible=counts["feasible"],
        structural_fp=structural_fp,
        truncated=truncated or structural.loop_limited,
        coverage_obligation_count=len(obligations),
        cover_rule_counts=cover_rule_counts,
        loop_impact_counts=structural.loop_impact_counts,
        loop_summaries=structural.loop_summaries,
        loop_limits=structural.loop_limits,
        loop_limited=structural.loop_limited,
        loop_limit_reason_counts=structural.loop_limit_reason_counts,
        unresolved_reason_counts=unresolved_reason_counts,
        loop_truncated_pattern_count=sum(
            pattern.loop_truncated for pattern in patterns
        ),
        guard_pruned_pattern_count=guard_pruned,
        report_path_metrics=_report_path_metrics(
            trace,
            all_obligations,
            obligations,
            structural,
        ),
        pruning_details=pruning_details,
    )


def _pruning_details(
    patterns: Iterable[PathPattern],
    *,
    limit: int = 64,
) -> tuple[dict[str, Any], ...]:
    details = [
        {
            "pattern_id": pattern.pattern_id,
            "status": pattern.status,
            "reason": pattern.reason,
            "constraint_ids": list(pattern.constraint_ids[:12]),
            "path_constraint_ids": list(pattern.path_constraint_ids[:12]),
            "unresolved_constraint_ids": list(
                pattern.unresolved_constraint_ids[:12]
            ),
            "loop_sensitive": pattern.loop_sensitive,
            "loop_truncated": pattern.loop_truncated,
        }
        for pattern in patterns
        if pattern.status in {
            "structurally_infeasible",
            "semantically_infeasible",
            "unresolved",
        }
    ]
    return tuple(details[:max(0, limit)])


def _obligation_has_cfg_anchor(
    branch: CriticalBranchObligation,
    function_catalog: FunctionCatalog | None,
) -> bool:
    """Return whether a fixed report direction names a resolvable CFG node."""
    target = resolve_function_target(branch.function_name, function_catalog)
    if target is None:
        return False
    node_id = branch.branch_id.rsplit("::", 1)[-1]
    graph = target.graph
    if graph is not None:
        node_ids = {node.node_id for node in graph.nodes}
        block_ids = {block.block_id for block in graph.basic_blocks}
        if node_id in node_ids:
            return True
        if branch.fixed_target_blocks and any(
            block in block_ids for block in branch.fixed_target_blocks
        ):
            return True
    for site in target.control_sites_by_line.get(branch.line, ()):
        if (
            site.node_id == node_id
            or int(site.block_id or 0) == int(branch.control_block or 0)
        ):
            return True
    return False


def _report_identity_pattern(
    trace: TraceExecution | None,
) -> PathPattern | None:
    """Represent the observed report path when it has no branch obligations."""
    if trace is None or not trace.has_path or not trace.regions:
        return None
    blocks: dict[str, set[int]] = {}
    lines: dict[str, set[int]] = {}
    for region in trace.regions:
        if not region.reachable_blocks:
            continue
        blocks.setdefault(region.function_name, set()).update(
            int(block) for block in region.reachable_blocks
        )
        lines.setdefault(region.function_name, set()).update(
            int(line)
            for line in region.reachable_lines
            if int(line) > 0
        )
    if not blocks:
        return None
    return PathPattern(
        pattern_id="P1",
        outcomes={},
        source_lines_by_function={
            function: tuple(sorted(values))
            for function, values in lines.items()
        },
        status="feasible",
        reason=(
            "no critical branch changes a bug-relevant definition; "
            "the observed report path is the coverage witness"
        ),
        witness_outcomes={},
        witness_blocks_by_function={
            function: tuple(sorted(values))
            for function, values in blocks.items()
        },
    )


def _definition_blocks(
    recovery: SemanticConstraintRecovery,
    catalog: FunctionCatalog | None,
) -> dict[str, set[int]]:
    blocks: dict[str, set[int]] = {}
    for node in recovery.dependency_set.nodes:
        if node.kind not in _N_DEFINITION_KINDS:
            continue
        target = _target_for(node.function_name, catalog)
        if target is None or node.line <= 0:
            continue
        blocks.setdefault(node.function_name, set()).update(
            _blocks_for_line(target, node.line)
        )
    return blocks


def build_branch_obligations(
    branches: Iterable[BranchFact],
    definition_blocks: dict[str, set[int]],
    catalog: FunctionCatalog | None,
) -> tuple[CriticalBranchObligation, ...]:
    """Expose the Rican cover-group rules to Stage 3."""
    return tuple(
        _branch_obligation(branch, definition_blocks, catalog)
        for branch in branches
    )


def _branch_obligation(
    branch: BranchFact,
    bdef_blocks: dict[str, set[int]],
    catalog: FunctionCatalog | None,
) -> CriticalBranchObligation:
    target = _target_for(branch.function_name, catalog)
    site = _control_site(target, branch)
    true_blocks = site.true_blocks if site is not None else ()
    false_blocks = site.false_blocks if site is not None else ()
    if branch.switch_target:
        target_blocks = _switch_target_blocks(
            target,
            branch,
            site.block_id if site is not None else branch.block_id,
        )
        return CriticalBranchObligation(
            branch_id=f"{branch.function_name}::{branch.node_id}",
            function_name=branch.function_name,
            function_id=branch.function_id,
            file=branch.file,
            line=branch.line,
            condition=branch.condition,
            control_block=branch.block_id,
            true_blocks=tuple(true_blocks),
            false_blocks=tuple(false_blocks),
            observed_outcome="X",
            switch_target=branch.switch_target,
            fixed_target_blocks=tuple(target_blocks),
            coverage_status=(
                "fixed" if target_blocks else "unresolved"
            ),
            confidence="high" if target_blocks else "low",
            reason=(
                f"report fixes switch successor {branch.switch_target}"
                if target_blocks else
                f"report switch successor {branch.switch_target} "
                "could not be mapped to a CFG block"
            ),
        )
    blocks = bdef_blocks.get(branch.function_name, set())
    true_in = bool(set(true_blocks) & blocks)
    false_in = bool(set(false_blocks) & blocks)
    observed_outcome = (
        "T" if branch.direction is True
        else "F" if branch.direction is False
        else "X"
    )
    if observed_outcome in {"T", "F"}:
        return CriticalBranchObligation(
            branch_id=f"{branch.function_name}::{branch.node_id}",
            function_name=branch.function_name,
            function_id=branch.function_id,
            file=branch.file,
            line=branch.line,
            condition=branch.condition,
            control_block=branch.block_id,
            true_blocks=tuple(true_blocks),
            false_blocks=tuple(false_blocks),
            true_in_bdef=true_in,
            false_in_bdef=false_in,
            cover_groups=(),
            observed_outcome=observed_outcome,
            fixed_outcome=observed_outcome,
            coverage_status="fixed",
            confidence="high",
            reason="report fixes this branch outcome",
        )
    coverage_status = "resolved"
    confidence = "high"
    reason = ""
    if site is None or (not true_blocks and not false_blocks):
        groups = ()
        coverage_status = "unresolved"
        confidence = "low"
        reason = "CFG successors unavailable"
    elif true_in and false_in:
        groups = (frozenset({"T"}), frozenset({"F"}), frozenset({"N"}))
        reason = "both successors are definition blocks"
    elif true_in:
        groups = (frozenset({"T"}), frozenset({"F", "N"}))
        reason = "only the true successor is a definition block"
    elif false_in:
        groups = (frozenset({"F"}), frozenset({"T", "N"}))
        reason = "only the false successor is a definition block"
    else:
        groups = ()
        coverage_status = "not_applicable"
        confidence = "high"
        reason = (
            "neither successor is a bug-relevant definition block; "
            "branch contributes no coverage obligation"
        )
    return CriticalBranchObligation(
        branch_id=f"{branch.function_name}::{branch.node_id}",
        function_name=branch.function_name,
        function_id=branch.function_id,
        file=branch.file,
        line=branch.line,
        condition=branch.condition,
        control_block=branch.block_id,
        true_blocks=tuple(true_blocks),
        false_blocks=tuple(false_blocks),
        true_in_bdef=true_in,
        false_in_bdef=false_in,
        cover_groups=groups,
        observed_outcome=observed_outcome,
        coverage_status=coverage_status,
        confidence=confidence,
        reason=reason,
    )


def _switch_target_blocks(
    target: FunctionTarget | None,
    branch: BranchFact,
    dispatch_block: int,
) -> set[int]:
    """Map a report-selected switch successor to concrete CFG blocks."""
    if target is None or target.graph is None:
        return set()
    graph = target.graph
    edges = [
        edge for edge in graph.cfg_edges
        if (
            edge.source_block == dispatch_block
            and edge.kind in {"switch_case", "switch_default"}
        )
    ]
    if not edges:
        return set()
    if branch.switch_is_default:
        defaults = [
            edge.target_block for edge in edges
            if edge.kind == "switch_default" or edge.label == "default"
        ]
        if defaults:
            return set(defaults)
    target_line = branch.switch_target_line
    if target_line > 0:
        blocks = {
            block.block_id: block for block in graph.basic_blocks
        }
        matching = {
            edge.target_block for edge in edges
            if (
                edge.target_block in blocks
                and blocks[edge.target_block].start_line
                <= target_line
                <= blocks[edge.target_block].end_line
            )
        }
        if matching:
            return matching
    return set()


def _cover_rule_name(branch: CriticalBranchObligation) -> str:
    if branch.coverage_status == "fixed":
        return "fixed_by_report"
    if branch.coverage_status == "unresolved":
        return "unresolved"
    if branch.coverage_status == "not_applicable":
        return "no_definition_successor"
    if branch.true_in_bdef and branch.false_in_bdef:
        return "double"
    if branch.true_in_bdef:
        return "single_true"
    if branch.false_in_bdef:
        return "single_false"
    return "no_definition_successor"


def _is_synthetic_macro_branch(branch: BranchFact) -> bool:
    """Exclude assertion/helper-macro expansion branches from coverage.

    Their control-flow is an implementation detail of the macro, not an
    independent program decision. Fatal guards are modeled separately by the
    witness admissibility layer.
    """
    macros = {
        str(name).upper()
        for name in (branch.macro_names or ())
        if str(name).strip()
    }
    if macros & {
        "GPR_ASSERT",
        "ASSERT_HOST",
        "ASSERT_DEATH",
        "ABSL_CHECK",
        "CHECK",
        "GOOGLE_CHECK",
        "FAISS_THROW_IF_NOT",
    }:
        return True
    condition = re.sub(r"\s+", "", branch.condition or "")
    if condition in {"0", "1"} and bool(macros):
        return True
    if condition.startswith("__builtin_expect") and bool(macros):
        return True
    if macros & {"GPR_MIN", "GPR_MAX", "GPR_CLAMP"}:
        return True
    return False


def _ordered_outcomes(values: Iterable[str]) -> list[str]:
    order = {"T": 0, "F": 1, "N": 2}
    return sorted(set(values), key=lambda value: order.get(value, 99))


def _target_for(
    function_name: str,
    catalog: FunctionCatalog | None,
) -> FunctionTarget | None:
    if catalog is None:
        return None
    if function_name in catalog.targets:
        return catalog.targets[function_name]
    exact = [
        target for target in catalog.targets.values()
        if function_name in {
            target.qualified_name,
            target.pdg_function_name,
            target.raw_function_name,
        }
    ]
    if len(exact) == 1:
        return exact[0]
    wanted = function_name.rsplit("::", 1)[-1]
    matches = [
        target for target in catalog.targets.values()
        if (
            target.qualified_name.rsplit("::", 1)[-1] == wanted
            or target.raw_function_name.rsplit("::", 1)[-1] == wanted
            or target.pdg_function_name.rsplit("::", 1)[-1] == wanted
        )
    ]
    return matches[0] if len(matches) == 1 else None


def resolve_function_target(
    function_name: str,
    catalog: FunctionCatalog | None,
) -> FunctionTarget | None:
    """Resolve a report/PDG function name to one configured catalog target."""
    return _target_for(function_name, catalog)


def _control_site(
    target: FunctionTarget | None,
    branch: BranchFact,
) -> ControlSite | None:
    if target is None:
        return None
    sites = list(target.control_sites(branch.line))
    for site in sites:
        if site.node_id == branch.node_id or site.block_id == branch.block_id:
            return site
    if len(sites) == 1:
        return sites[0]
    return None


def _blocks_for_line(target: FunctionTarget, line: int) -> set[int]:
    blocks = {
        block_id
        for binding in target.source_bindings(line)
        for block_id in binding.cfg_block_ids
    }
    graph = target.graph
    if graph is not None:
        blocks.update(
            node.block_id for node in graph.nodes
            if node.line <= line <= node.end_line
        )
        blocks.update(
            block.block_id for block in graph.basic_blocks
            if block.start_line <= line <= block.end_line
        )
    return blocks


def _pattern_lines(
    obligations: tuple[CriticalBranchObligation, ...],
    outcomes: dict[str, tuple[str, ...]],
) -> dict[str, tuple[int, ...]]:
    lines: dict[str, set[int]] = {}
    for branch in obligations:
        values = outcomes.get(branch.branch_id, ())
        if not set(values) & {"T", "F"}:
            continue
        lines.setdefault(branch.function_name, set()).add(branch.line)
    return {
        function: tuple(sorted(values))
        for function, values in lines.items()
    }


def _exhaustive_patterns(
    obligations: tuple[CriticalBranchObligation, ...],
    structural: "_StructuralCFG",
    index: SemanticConstraintIndex | None,
    *,
    max_patterns: int,
    semantic_pruning: bool,
) -> tuple[list[PathPattern], bool, int]:
    """Run the bounded exhaustive path-space enumeration."""

    pattern_inputs = list(itertools.islice(
        itertools.product(*(branch.cover_groups for branch in obligations)),
        max(0, max_patterns) + 1,
    ))
    truncated = len(pattern_inputs) > max_patterns
    if truncated:
        pattern_inputs = pattern_inputs[:max_patterns]
    patterns: list[PathPattern] = []
    seen: set[tuple[tuple[str, tuple[str, ...]], ...]] = set()
    guard_pruned = 0
    for selected_groups in pattern_inputs:
        outcomes = {
            branch.branch_id: tuple(_ordered_outcomes(group))
            for branch, group in zip(obligations, selected_groups)
        }
        narrowed = structural.narrow_guard_outcomes(outcomes)
        if narrowed is None:
            guard_pruned += 1
            continue
        outcomes = narrowed
        key = tuple(
            (branch.branch_id, outcomes[branch.branch_id])
            for branch in obligations
        )
        if key in seen:
            guard_pruned += 1
            continue
        seen.add(key)
        lines = _pattern_lines(obligations, outcomes)
        structural_check = structural.check(outcomes)
        if structural_check.status == "infeasible":
            patterns.append(PathPattern(
                pattern_id=f"P{len(patterns) + 1}",
                outcomes=outcomes,
                source_lines_by_function=lines,
                status="structurally_infeasible",
                reason=structural_check.reason,
            ))
            continue
        if structural_check.status == "unresolved":
            patterns.append(PathPattern(
                pattern_id=f"P{len(patterns) + 1}",
                outcomes=outcomes,
                source_lines_by_function=lines,
                status="unresolved",
                reason=structural_check.reason,
                witness_outcomes=structural_check.witness,
                witness_blocks_by_function=structural_check.witness_blocks,
                loop_truncated=structural_check.loop_truncated,
                loop_sensitive=structural_check.loop_sensitive,
            ))
            continue
        semantic = (
            _semantic_pattern(
                outcomes,
                lines,
                index,
                structural,
            )
            if semantic_pruning
            else _structural_pattern(
                structural_check,
            )
        )
        patterns.append(PathPattern(
            pattern_id=f"P{len(patterns) + 1}",
            outcomes=outcomes,
            source_lines_by_function=lines,
            status=semantic["status"],
            reason=semantic["reason"],
            constraint_ids=tuple(semantic["constraint_ids"]),
            path_constraint_ids=tuple(semantic["path_constraint_ids"]),
            global_constraint_ids=tuple(semantic["global_constraint_ids"]),
            unresolved_constraint_ids=tuple(
                semantic["unresolved_constraint_ids"]
            ),
            witness_outcomes=(
                semantic.get("witness_outcomes")
                or structural_check.witness
            ),
            witness_blocks_by_function=(
                semantic.get("witness_blocks_by_function")
                or structural_check.witness_blocks
            ),
            loop_truncated=bool(
                semantic.get("loop_truncated")
                or structural_check.loop_truncated
            ),
            loop_sensitive=bool(
                semantic.get("loop_sensitive")
                or structural_check.loop_sensitive
            ),
        ))
    return patterns, truncated, guard_pruned


def _guided_patterns(
    obligations: tuple[CriticalBranchObligation, ...],
    structural: "_StructuralCFG",
    index: SemanticConstraintIndex | None,
    *,
    max_patterns: int,
    semantic_pruning: bool,
) -> tuple[list[PathPattern], tuple[str, ...], bool, int]:
    """Generate patterns from realizable CFG path masks.

    This is the scalable path for large critical-branch sets. Each witness is
    already structurally executable, so the analysis only has to project its
    observed T/F/X mask onto compatible cover groups. The function never
    enumerates the combinatorial cover-group product before finding a CFG
    witness.
    """

    enumerations, diagnostics = structural.enumerate_witness_masks(
        max_masks_per_function=max_patterns,
    )
    functions = tuple(dict.fromkeys(
        branch.function_name for branch in obligations
    ))
    unavailable = [
        function for function in functions
        if not enumerations.get(
            function,
            _MaskEnumeration(masks=()),
        ).masks
    ]
    if unavailable:
        reason = "; ".join(
            enumerations.get(function, _MaskEnumeration(masks=())).reason
            or f"no realizable CFG path mask for {function}"
            for function in unavailable
        )
        return (
            [PathPattern(
                pattern_id="P1",
                outcomes={},
                source_lines_by_function={},
                status="unresolved",
                reason=reason,
            )],
            tuple(dict.fromkeys((*diagnostics, reason))),
            True,
            0,
        )

    observed = {
        branch.branch_id: branch.observed_outcome
        for branch in obligations
    }
    mask_products = itertools.product(*(
        enumerations[function].masks for function in functions
    ))
    patterns: list[PathPattern] = []
    seen: set[tuple[tuple[str, tuple[str, ...]], ...]] = set()
    guard_pruned = 0
    truncated = any(
        enumerations[function].truncated for function in functions
    )
    for mask_product in mask_products:
        raw_by_branch: dict[str, str] = {}
        blocks: dict[str, tuple[int, ...]] = {}
        for function, (mask, path) in zip(functions, mask_product):
            function_cfg = structural._functions[function]
            blocks[function] = path
            for branch_index, branch in enumerate(function_cfg.branches):
                raw_by_branch[branch.branch_id] = _mask_outcome(
                    mask,
                    branch_index,
                )
        compatible: list[tuple[CriticalBranchObligation, list]] = []
        for branch in obligations:
            raw = raw_by_branch.get(branch.branch_id, "N")
            groups = [
                group for group in branch.cover_groups
                if _mask_matches_group(raw, group)
            ]
            if not groups:
                break
            groups.sort(key=lambda group: _cover_group_priority(
                group,
                observed.get(branch.branch_id),
            ))
            compatible.append((branch, groups))
        else:
            for selected_groups in itertools.product(
                *(groups for _, groups in compatible)
            ):
                outcomes = {
                    branch.branch_id: tuple(_ordered_outcomes(group))
                    for branch, group in zip(obligations, selected_groups)
                }
                narrowed = structural.narrow_guard_outcomes(outcomes)
                if narrowed is None:
                    guard_pruned += 1
                    continue
                outcomes = narrowed
                key = tuple(
                    (branch.branch_id, outcomes[branch.branch_id])
                    for branch in obligations
                )
                if key in seen:
                    guard_pruned += 1
                    continue
                seen.add(key)
                lines = _pattern_lines(obligations, outcomes)
                witness = {
                    branch.branch_id: _witness_outcome(
                        raw_by_branch.get(branch.branch_id, "N"),
                        outcomes[branch.branch_id],
                    )
                    for branch in obligations
                }
                patterns.append(_pattern_from_witness(
                    pattern_index=len(patterns) + 1,
                    outcomes=outcomes,
                    lines=lines,
                    witness=witness,
                    witness_blocks=blocks,
                    raw_by_branch=raw_by_branch,
                    index=index,
                    structural=structural,
                    semantic_pruning=semantic_pruning,
                ))
                if len(patterns) >= max_patterns:
                    return patterns, diagnostics, True, guard_pruned
    return patterns, diagnostics, truncated, guard_pruned


def _cover_group_priority(
    group: frozenset[str],
    observed: str,
) -> tuple[int, tuple[int, ...]]:
    outcome_order = ("T", "F", "N")
    return (
        0 if observed in group else 1,
        tuple(
            outcome_order.index(value)
            for value in _ordered_outcomes(group)
        ),
    )


def _mask_matches_group(raw: str, group: frozenset[str]) -> bool:
    if raw == "X":
        return bool(group & {"T", "F"})
    return raw in group


def _pattern_from_witness(
    *,
    pattern_index: int,
    outcomes: dict[str, tuple[str, ...]],
    lines: dict[str, tuple[int, ...]],
    witness: dict[str, str],
    witness_blocks: dict[str, tuple[int, ...]],
    raw_by_branch: dict[str, str],
    index: SemanticConstraintIndex | None,
    structural: "_StructuralCFG",
    semantic_pruning: bool,
) -> PathPattern:
    if not semantic_pruning:
        loop_flags = [
            _mask_loop_flags(function_cfg, raw_by_branch)
            for function_cfg in structural._functions.values()
        ]
        loop_sensitive = any(
            sensitive for sensitive, _truncated in loop_flags
        )
        loop_truncated = any(
            truncated for _sensitive, truncated in loop_flags
        )
        return PathPattern(
            pattern_id=f"P{pattern_index}",
            outcomes=outcomes,
            source_lines_by_function=lines,
            status="loop_sensitive" if loop_sensitive else "feasible",
            reason=(
                "loop iterations can change bug-relevant state"
                if loop_sensitive
                else "realizable in the Stage 3 CFG path space"
            ),
            witness_outcomes=witness,
            witness_blocks_by_function=witness_blocks,
            loop_truncated=loop_truncated,
            loop_sensitive=loop_sensitive,
        )
    if index is None:
        return PathPattern(
            pattern_id=f"P{pattern_index}",
            outcomes=outcomes,
            source_lines_by_function=lines,
            status="unresolved",
            reason="Stage 5 constraint index unavailable",
            witness_outcomes=witness,
            witness_blocks_by_function=witness_blocks,
        )
    constraints = index.constraints_for_path(
        lines,
        include_path_dependencies=True,
        include_context=False,
        include_candidates=False,
    )
    conflict_reasons: list[str] = []
    for function_cfg in structural._functions.values():
        for branch in function_cfg.branches:
            if branch.branch_id not in outcomes:
                continue
            candidate = witness.get(branch.branch_id, "N")
            if candidate not in {"T", "F"}:
                continue
            reason = _outcome_semantic_conflict(
                branch,
                candidate,
                constraints,
            )
            if reason:
                conflict_reasons.append(reason)
    unresolved_ids = tuple(
        constraint.constraint_id
        for constraint in constraints
        if constraint.confidence in {"unknown", "candidate"}
    )
    loop_flags = [
        _mask_loop_flags(function_cfg, raw_by_branch)
        for function_cfg in structural._functions.values()
    ]
    loop_sensitive = any(
        sensitive for sensitive, _truncated in loop_flags
    )
    loop_truncated = any(
        truncated for _sensitive, truncated in loop_flags
    )
    if conflict_reasons:
        status = "semantically_infeasible"
        reason = " | ".join(dict.fromkeys(conflict_reasons))
    else:
        status = "loop_sensitive" if loop_sensitive else "feasible"
        reason = (
            "loop-sensitive path requires dynamic iteration validation"
            if loop_sensitive else
            "no hard semantic conflict; non-definite evidence is deferred"
            if unresolved_ids else
            "no deterministic semantic conflict"
        )
    return PathPattern(
        pattern_id=f"P{pattern_index}",
        outcomes=outcomes,
        source_lines_by_function=lines,
        status=status,
        reason=reason,
        constraint_ids=tuple(
            constraint.constraint_id for constraint in constraints
        ),
        path_constraint_ids=tuple(
            constraint.constraint_id
            for constraint in constraints
            if constraint.path_related
        ),
        global_constraint_ids=tuple(
            constraint.constraint_id
            for constraint in index.global_constraints()
        ),
        unresolved_constraint_ids=unresolved_ids,
        witness_outcomes=witness,
        witness_blocks_by_function=witness_blocks,
        loop_truncated=loop_truncated,
        loop_sensitive=loop_sensitive,
    )


def _structural_pattern(
    structural_check,
) -> dict[str, Any]:
    """Represent a Stage 3 structural witness before Stage 5 constraints."""
    return {
        "status": (
            "loop_sensitive"
            if structural_check.loop_sensitive
            else "feasible"
        ),
        "reason": (
            "loop iterations can change bug-relevant state"
            if structural_check.loop_sensitive
            else "realizable in the Stage 3 CFG path space; "
            "semantic constraints are evaluated downstream"
        ),
        "constraint_ids": [],
        "path_constraint_ids": [],
        "global_constraint_ids": [],
        "unresolved_constraint_ids": [],
        "witness_outcomes": structural_check.witness,
        "witness_blocks_by_function": structural_check.witness_blocks,
        "loop_truncated": structural_check.loop_truncated,
        "loop_sensitive": structural_check.loop_sensitive,
    }


def _semantic_pattern(
    outcomes: dict[str, tuple[str, ...]],
    lines: dict[str, tuple[int, ...]],
    index: SemanticConstraintIndex | None,
    structural: "_StructuralCFG",
) -> dict[str, Any]:
    if index is None:
        return {
            "status": "unresolved",
            "reason": "Stage 5 constraint index unavailable",
            "constraint_ids": [],
            "path_constraint_ids": [],
            "global_constraint_ids": [],
            "unresolved_constraint_ids": [],
        }
    constraints = index.constraints_for_path(
        lines,
        include_path_dependencies=True,
        include_context=False,
        include_candidates=False,
    )
    path_ids = tuple(
        constraint.constraint_id
        for constraint in constraints
        if constraint.path_related
    )
    global_ids = tuple(
        constraint.constraint_id
        for constraint in index.global_constraints()
    )
    unresolved_ids = tuple(
        constraint.constraint_id
        for constraint in constraints
        if constraint.confidence in {"unknown", "candidate"}
    )
    semantic_check = structural.semantic_check(outcomes, constraints)
    if semantic_check.status == "infeasible":
        return {
            "status": "semantically_infeasible",
            "reason": semantic_check.reason,
            "constraint_ids": [c.constraint_id for c in constraints],
            "path_constraint_ids": path_ids,
            "global_constraint_ids": global_ids,
            "unresolved_constraint_ids": unresolved_ids,
            "witness_outcomes": semantic_check.witness,
            "witness_blocks_by_function": semantic_check.witness_blocks,
            "loop_truncated": semantic_check.loop_truncated,
            "loop_sensitive": semantic_check.loop_sensitive,
        }
    return {
        "status": (
            "loop_sensitive"
            if semantic_check.status == "loop_sensitive"
            else "feasible"
        ),
        "reason": (
            "loop-sensitive path requires dynamic iteration validation"
            if semantic_check.status == "loop_sensitive"
            else "no hard semantic conflict; non-definite evidence is deferred"
            if unresolved_ids
            else "no deterministic semantic conflict"
        ),
        "constraint_ids": [c.constraint_id for c in constraints],
        "path_constraint_ids": path_ids,
        "global_constraint_ids": global_ids,
        "unresolved_constraint_ids": unresolved_ids,
        "witness_outcomes": semantic_check.witness,
        "witness_blocks_by_function": semantic_check.witness_blocks,
        "loop_truncated": semantic_check.loop_truncated,
        "loop_sensitive": semantic_check.loop_sensitive,
    }


def _outcome_semantic_conflict(
    branch: CriticalBranchObligation,
    outcome: str,
    constraints: Iterable,
) -> str:
    if outcome == "N":
        return ""
    comparison = _simple_comparison(branch.condition)
    if comparison is None:
        return ""
    subject, operator, literal = comparison
    for constraint in constraints:
        if not _constraint_supports_hard_pruning(constraint):
            continue
        if constraint.function_name != branch.function_name:
            continue
        if constraint.line and constraint.line > branch.line:
            continue
        if not _subjects_match(subject, constraint.subject):
            continue
        if constraint.kind == "finite_domain":
            conflict = _finite_domain_outcome_conflict(
                branch,
                outcome,
                operator,
                literal,
                constraint,
            )
        elif constraint.kind == "numeric_bound":
            conflict = _numeric_outcome_conflict(
                branch,
                outcome,
                operator,
                literal,
                constraint,
            )
        else:
            continue
        if conflict:
            return conflict
    return ""


def _constraint_supports_hard_pruning(constraint) -> bool:
    """Only definite, source-grounded constraints may remove a path."""
    if str(getattr(constraint, "provenance", "")) == "llm_candidate":
        return False
    confidence = str(getattr(constraint, "confidence", "") or "").lower()
    if confidence in _HARD_SEMANTIC_CONFIDENCES:
        return True
    summary = getattr(constraint, "summary", {}) or {}
    certainty = str(summary.get("certainty") or "").lower()
    return certainty in _HARD_SEMANTIC_CONFIDENCES


def _simple_comparison(
    condition: str,
) -> tuple[str, str, str] | None:
    match = re.fullmatch(
        r"\s*(?P<subject>[A-Za-z_]\w*"
        r"(?:(?:->|\.)[A-Za-z_]\w*)*)\s*"
        r"(?P<operator>==|!=|<=|>=|<|>)\s*"
        r"(?P<literal>[^&|]+?)\s*",
        condition or "",
    )
    if match is None:
        return None
    return (
        match.group("subject").replace(" ", ""),
        match.group("operator"),
        match.group("literal").strip("() "),
    )


def _subjects_match(left: str, right: str) -> bool:
    left = left.replace(" ", "")
    right = right.replace(" ", "")
    return (
        left == right
        or left.endswith("." + right)
        or left.endswith("->" + right)
        or right.endswith("." + left)
        or right.endswith("->" + left)
    )


def _finite_domain_outcome_conflict(
    branch: CriticalBranchObligation,
    outcome: str,
    operator: str,
    literal: str,
    constraint,
) -> str:
    domain = {
        str(value).strip().strip("'\"")
        for value in constraint.summary.get("domain", ())
        if str(value).strip()
    }
    if not domain:
        return ""
    target = literal.strip().strip("'\"")
    if operator == "==":
        possible = target in domain if outcome == "T" else bool(
            domain - {target}
        )
    elif operator == "!=":
        possible = bool(domain - {target}) if outcome == "T" else (
            target in domain
        )
    else:
        return ""
    if possible:
        return ""
    return (
        f"branch {branch.branch_id} outcome {outcome} for "
        f"'{branch.condition}' conflicts with finite domain "
        f"{sorted(domain)}"
    )


def _numeric_outcome_conflict(
    branch: CriticalBranchObligation,
    outcome: str,
    operator: str,
    literal: str,
    constraint,
) -> str:
    condition_value = _number(literal)
    bound = _number(str(constraint.summary.get("bound", "")))
    source_operator = str(constraint.summary.get("operator", ""))
    if (
        condition_value is None
        or bound is None
        or source_operator not in {"<", "<=", ">", ">=", "==", "!="}
    ):
        return ""
    allowed = _comparison_set(source_operator, bound)
    branch_set = _comparison_set(operator, condition_value)
    if outcome == "F":
        branch_set = _complement_set(branch_set)
    if _sets_intersect(allowed, branch_set):
        return ""
    return (
        f"branch {branch.branch_id} outcome {outcome} for "
        f"'{branch.condition}' conflicts with recovered bound "
        f"{branch.function_name}:{constraint.line} "
        f"{constraint.subject} {source_operator} {bound}"
    )


@dataclass(frozen=True)
class _StructuralCheck:
    status: str
    reason: str = ""
    witness: dict[str, str] | None = None
    witness_blocks: dict[str, tuple[int, ...]] | None = None
    loop_truncated: bool = False
    loop_sensitive: bool = False
    loop_limited: bool = False


@dataclass
class _FunctionCFG:
    graph: FunctionGraph
    branches: tuple[CriticalBranchObligation, ...]
    target_blocks: frozenset[int]
    branch_by_block: dict[int, tuple[int, ...]]
    adjacency: dict[int, tuple[tuple[int, str], ...]]
    unresolved_reason: str = ""
    loop_status: str = "not_applicable"
    loop_reason: str = ""
    loop_summaries: tuple["_LoopSCCSummary", ...] = ()
    cyclic_branch_ids: frozenset[str] = frozenset()
    loop_edge_ids: dict[tuple[int, int], int] | None = None
    loop_by_block: dict[int, tuple[int, ...]] = field(
        default_factory=dict
    )
    branch_loop_ids: dict[str, frozenset[int]] = field(
        default_factory=dict
    )
    max_graph_states: int = 200_000
    max_loop_iterations: int = 2
    max_loop_paths_per_scc: int = 128
    query_cache: dict[Any, "_FunctionQueryResult"] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class _LoopSCCSummary:
    """Static summary of one cyclic strongly connected CFG component."""

    index: int
    blocks: frozenset[int]
    internal_edges: tuple[tuple[int, int, str], ...]
    entry_blocks: frozenset[int]
    exit_edges: tuple[tuple[int, int, str], ...]
    branch_indices: tuple[int, ...]
    back_edges: tuple[tuple[int, int], ...]
    status: str = "loop_insensitive"
    reason: str = ""
    relevant_variables: tuple[str, ...] = ()
    syntactically_updated_variables: tuple[str, ...] = ()
    varying_variables: tuple[str, ...] = ()
    invariant_variables: tuple[str, ...] = ()
    stable_definition_blocks: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "blocks": sorted(self.blocks),
            "entry_blocks": sorted(self.entry_blocks),
            "exit_edges": [
                [source, target, kind]
                for source, target, kind in self.exit_edges
            ],
            "back_edges": [
                [source, target]
                for source, target in self.back_edges
            ],
            "branch_indices": list(self.branch_indices),
            "status": self.status,
            "reason": self.reason,
            "relevant_variables": list(self.relevant_variables),
            "syntactically_updated_variables": list(
                self.syntactically_updated_variables
            ),
            "varying_variables": list(self.varying_variables),
            "invariant_variables": list(self.invariant_variables),
            "stable_definition_blocks": list(
                self.stable_definition_blocks
            ),
        }


@dataclass(frozen=True)
class _FunctionQueryResult:
    status: str
    reason: str = ""
    mask: int | None = None
    path: tuple[int, ...] | None = None
    loop_truncated: bool = False
    loop_limited: bool = False


@dataclass(frozen=True)
class _MaskEnumeration:
    masks: tuple[tuple[int, tuple[int, ...]], ...]
    truncated: bool = False
    loop_limited: bool = False
    reason: str = ""


class _StructuralCFG:
    """Branch-sensitive path oracle over the Stage 1 CFG cache.

    A cover group is an existential set. For example, ``{F, N}`` means that
    either the false successor or no execution of the branch satisfies the
    obligation. The checker therefore searches for at least one concrete CFG
    path whose observed T/F/N outcomes fit all selected groups.
    """

    def __init__(
        self,
        *,
        trace: TraceExecution | None,
        sdg: SDG | None,
        catalog: FunctionCatalog | None,
        obligations: tuple[CriticalBranchObligation, ...],
        max_graph_states: int = 200_000,
        max_loop_iterations: int = 2,
        max_loop_paths_per_scc: int = 128,
        definition_blocks: dict[str, set[int]] | None = None,
        dependency_set: BugRelevantSemanticDependencySet | None = None,
        dependency_variables: dict[str, set[str]] | None = None,
        leak_mode: bool = False,
    ) -> None:
        del sdg
        self._catalog = catalog
        self._leak_mode = leak_mode
        self._diagnostics: list[str] = []
        self._loop_limit_reasons: set[str] = set()
        self._targets = _alarm_blocks(trace, catalog)
        self.alarm_verified = (
            bool(self._targets)
            and trace is not None
            and trace.unknown_branches == 0
        )
        self._functions: dict[str, _FunctionCFG] = {}
        definition_blocks = definition_blocks or {}
        grouped: dict[str, list[CriticalBranchObligation]] = {}
        for branch in obligations:
            grouped.setdefault(branch.function_name, []).append(branch)
        for function, branches in grouped.items():
            target = _target_for(function, catalog)
            graph = target.graph if target is not None else None
            if graph is None:
                self._functions[function] = _FunctionCFG(
                    graph=FunctionGraph(function, "", 0, 0),
                    branches=tuple(branches),
                    target_blocks=frozenset(),
                    branch_by_block={},
                    adjacency={},
                    unresolved_reason=(
                        f"no configured CFG is available for {function}"
                    ),
                )
                continue
            target_blocks = self._targets.get(function)
            if self._leak_mode:
                target_blocks = _leak_target_blocks(graph)
            if target_blocks is None:
                target_blocks = {graph.exit_block}
            branch_by_block: dict[int, list[int]] = {}
            for index, branch in enumerate(branches):
                branch_by_block.setdefault(branch.control_block, []).append(
                    index
                )
            adjacency: dict[int, list[tuple[int, str]]] = {}
            sources: set[int] = set()
            for edge in graph.cfg_edges:
                adjacency.setdefault(edge.source_block, []).append(
                    (edge.target_block, edge.kind)
                )
                sources.add(edge.source_block)
            missing_control = any(
                block not in sources for block in branch_by_block
            )
            function_cfg = _FunctionCFG(
                graph=graph,
                branches=tuple(branches),
                target_blocks=frozenset(target_blocks),
                branch_by_block={
                    block: tuple(indices)
                    for block, indices in branch_by_block.items()
                },
                adjacency={
                    block: tuple(edges)
                    for block, edges in adjacency.items()
                },
                max_graph_states=max_graph_states,
                max_loop_iterations=max(0, min(
                    int(max_loop_iterations), 63,
                )),
                max_loop_paths_per_scc=max(
                    1,
                    int(max_loop_paths_per_scc),
                ),
            )
            loop_summaries = _loop_scc_summaries(
                graph,
                function_cfg.branches,
                function_cfg.branch_by_block,
            )
            loop_summaries = _classify_loop_summaries(
                function_cfg,
                loop_summaries,
                definition_blocks.get(function, set()),
                dependency_set,
                dependency_variables.get(function, set())
                if dependency_variables is not None else None,
            )
            function_cfg.loop_summaries = loop_summaries
            function_cfg.loop_edge_ids = {
                (source, target): summary.index
                for summary in loop_summaries
                for source, target in summary.back_edges
            }
            function_cfg.loop_by_block = {
                block: tuple(
                    summary.index
                    for summary in loop_summaries
                    if block in summary.blocks
                )
                for block in {
                    member
                    for summary in loop_summaries
                    for member in summary.blocks
                }
            }
            function_cfg.branch_loop_ids = {
                branch.branch_id: frozenset(
                    summary.index
                    for summary in loop_summaries
                    if branch.control_block in summary.blocks
                )
                for branch in function_cfg.branches
            }
            function_cfg.cyclic_branch_ids = frozenset(
                branch.branch_id
                for summary in loop_summaries
                for index in summary.branch_indices
                if 0 <= index < len(function_cfg.branches)
                for branch in (function_cfg.branches[index],)
            )
            if missing_control:
                function_cfg.unresolved_reason = (
                    f"one or more branch control blocks are absent from "
                    f"the {function} CFG"
                )
            function_cfg.loop_status, function_cfg.loop_reason = (
                _aggregate_loop_status(function_cfg, loop_summaries)
            )
            self._functions[function] = function_cfg
        self._guard_requirements = {
            function: self._guard_requirements_for(function_cfg)
            for function, function_cfg in self._functions.items()
        }

    @property
    def diagnostics(self) -> tuple[str, ...]:
        return tuple(self._diagnostics)

    @property
    def loop_limited(self) -> bool:
        return bool(self._loop_limit_reasons)

    @property
    def loop_limit_reason_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for reason in self._loop_limit_reasons:
            counts[reason] = counts.get(reason, 0) + 1
        return counts

    @property
    def loop_limits(self) -> dict[str, int]:
        values: dict[str, int] = {}
        for function_cfg in self._functions.values():
            values["max_loop_iterations"] = max(
                values.get("max_loop_iterations", 0),
                function_cfg.max_loop_iterations,
            )
            values["max_loop_paths_per_scc"] = max(
                values.get("max_loop_paths_per_scc", 0),
                function_cfg.max_loop_paths_per_scc,
            )
        return values

    def narrow_guard_outcomes(
        self,
        outcomes: dict[str, tuple[str, ...]],
    ) -> dict[str, tuple[str, ...]] | None:
        """Narrow impossible descendant outcomes using dominating guards."""
        narrowed = {
            branch_id: set(values)
            for branch_id, values in outcomes.items()
        }
        changed = True
        while changed:
            changed = False
            for function, requirements in self._guard_requirements.items():
                function_cfg = self._functions[function]
                for guarded, guards in requirements.items():
                    if guarded not in narrowed:
                        continue
                    for guard, required in guards:
                        guard_values = narrowed.get(guard)
                        if guard_values is None:
                            guard_branch = next(
                                (
                                    branch
                                    for branch in function_cfg.branches
                                    if branch.branch_id == guard
                                ),
                                None,
                            )
                            guard_values = (
                                {guard_branch.fixed_outcome}
                                if guard_branch is not None
                                and guard_branch.fixed_outcome in {"T", "F"}
                                else set()
                            )
                        if required in guard_values:
                            continue
                        allowed = narrowed[guarded] & {"N"}
                        if not allowed:
                            return None
                        if allowed != narrowed[guarded]:
                            narrowed[guarded] = allowed
                            changed = True
        return {
            branch_id: tuple(_ordered_outcomes(values))
            for branch_id, values in narrowed.items()
        }

    @staticmethod
    def _guard_requirements_for(
        function_cfg: "_FunctionCFG",
    ) -> dict[str, tuple[tuple[str, str], ...]]:
        graph = function_cfg.graph
        adjacency = function_cfg.adjacency
        entry = graph.entry_block
        requirements: dict[str, list[tuple[str, str]]] = {}
        reachable_cache: dict[tuple[int, int | None], set[int]] = {}

        def reachable(
            start: int,
            excluded: int | None = None,
        ) -> set[int]:
            cache_key = (start, excluded)
            cached = reachable_cache.get(cache_key)
            if cached is not None:
                return cached
            seen: set[int] = set()
            queue = deque([start])
            while queue:
                block = queue.popleft()
                if block in seen or block == excluded:
                    continue
                seen.add(block)
                queue.extend(
                    target
                    for target, _kind in adjacency.get(block, ())
                    if target not in seen
                )
            reachable_cache[cache_key] = seen
            return seen

        def dominates(guard_block: int, target_block: int) -> bool:
            if guard_block == target_block:
                return False
            seen: set[int] = set()
            queue = deque([entry])
            while queue:
                block = queue.popleft()
                if block == guard_block or block in seen:
                    continue
                if block == target_block:
                    return False
                seen.add(block)
                queue.extend(
                    target
                    for target, _kind in adjacency.get(block, ())
                    if target not in seen
                )
            return True

        for guard in function_cfg.branches:
            if guard.coverage_status not in {"fixed", "resolved"}:
                continue
            entry_reach = reachable(entry)
            guard_excluded = guard.control_block
            true_reach = (
                set().union(*(
                    reachable(block, guard_excluded)
                    for block in guard.true_blocks
                ))
                if guard.true_blocks else set()
            )
            false_reach = (
                set().union(*(
                    reachable(block, guard_excluded)
                    for block in guard.false_blocks
                ))
                if guard.false_blocks else set()
            )
            for target in function_cfg.branches:
                if target.branch_id == guard.branch_id:
                    continue
                if target.control_block not in entry_reach:
                    continue
                if not dominates(guard.control_block, target.control_block):
                    continue
                target_block = target.control_block
                true_hit = target_block in true_reach
                false_hit = target_block in false_reach
                if true_hit == false_hit:
                    continue
                requirements.setdefault(target.branch_id, []).append((
                    guard.branch_id,
                    "T" if true_hit else "F",
                ))
        return {
            branch_id: tuple(dict.fromkeys(values))
            for branch_id, values in requirements.items()
        }

    @property
    def loop_impact_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for function_cfg in self._functions.values():
            for summary in function_cfg.loop_summaries:
                counts[summary.status] = counts.get(summary.status, 0) + 1
        return counts

    @property
    def loop_summaries(self) -> tuple[dict[str, Any], ...]:
        result: list[dict[str, Any]] = []
        for function_cfg in self._functions.values():
            for summary in function_cfg.loop_summaries:
                result.append({
                    "function_name": function_cfg.graph.function,
                    **summary.to_dict(),
                })
        return tuple(result)

    def enumerate_witness_masks(
        self,
        *,
        max_masks_per_function: int = 200_000,
    ) -> tuple[dict[str, _MaskEnumeration], tuple[str, ...]]:
        """Enumerate concrete CFG path signatures without global branching.

        Pattern-directed analysis does not need the Cartesian product of all
        cover groups. It first walks each CFG and records masks that are
        actually realizable at the alarm, then projects those masks onto
        compatible cover groups. This keeps irrelevant branch combinations out
        of the query state space.
        """

        results: dict[str, _MaskEnumeration] = {}
        diagnostics: list[str] = []
        for function, function_cfg in self._functions.items():
            if function_cfg.unresolved_reason:
                results[function] = _MaskEnumeration(
                    masks=(),
                    reason=function_cfg.unresolved_reason,
                )
                diagnostics.append(function_cfg.unresolved_reason)
                continue
            enumerated = _enumerate_function_masks(
                function_cfg,
                max_masks=max_masks_per_function,
            )
            results[function] = enumerated
            if enumerated.reason:
                diagnostics.append(enumerated.reason)
            if enumerated.loop_limited:
                self._loop_limit_reasons.add(enumerated.reason)
        return results, tuple(dict.fromkeys(diagnostics))

    def check(
        self,
        outcomes: dict[str, tuple[str, ...]],
        *,
        wildcard_branch_ids: frozenset[str] = frozenset(),
    ) -> _StructuralCheck:
        witness: dict[str, str] = {}
        witness_blocks: dict[str, tuple[int, ...]] = {}
        unresolved: list[str] = []
        loop_truncated = False
        loop_sensitive = False
        for function, function_cfg in self._functions.items():
            if function_cfg.unresolved_reason:
                unresolved.append(function_cfg.unresolved_reason)
                continue
            result = _search_function_query(
                function_cfg,
                outcomes,
                wildcard_branch_ids,
                constraints=None,
            )
            if result.loop_limited and result.reason:
                self._loop_limit_reasons.add(result.reason)
            if result.status == "unresolved":
                unresolved.append(result.reason)
                continue
            if result.status == "infeasible":
                return _StructuralCheck(
                    status="infeasible",
                    reason=result.reason,
                )
            if result.path:
                witness_blocks[function] = result.path
            loop_truncated |= result.loop_truncated
            matching = result.mask or 0
            for index, branch in enumerate(function_cfg.branches):
                raw_outcome = _mask_outcome(matching, index)
                if raw_outcome == "X":
                    loop_ids = function_cfg.branch_loop_ids.get(
                        branch.branch_id,
                        frozenset(),
                    )
                    if any(
                        function_cfg.loop_summaries[loop_id].status
                        == "loop_sensitive"
                        for loop_id in loop_ids
                        if 0 <= loop_id < len(function_cfg.loop_summaries)
                    ):
                        loop_sensitive = True
                    elif loop_ids:
                        loop_truncated = True
                witness[branch.branch_id] = _witness_outcome(
                    raw_outcome,
                    outcomes.get(branch.branch_id, ()),
                )
        if unresolved:
            self._diagnostics.extend(
                reason for reason in unresolved
                if reason not in self._diagnostics
            )
            return _StructuralCheck(
                status="unresolved",
                reason="; ".join(dict.fromkeys(unresolved)),
                witness=witness or None,
                witness_blocks=witness_blocks or None,
                loop_limited=bool(self._loop_limit_reasons),
            )
        return _StructuralCheck(
            status="feasible",
            witness=witness,
            witness_blocks=witness_blocks or None,
            loop_truncated=loop_truncated,
            loop_sensitive=loop_sensitive,
            loop_limited=bool(self._loop_limit_reasons),
        )

    def semantic_check(
        self,
        outcomes: dict[str, tuple[str, ...]],
        constraints: Iterable,
    ) -> _StructuralCheck:
        witness: dict[str, str] = {}
        witness_blocks: dict[str, tuple[int, ...]] = {}
        conflict_reasons: list[str] = []
        loop_truncated = False
        loop_sensitive = False
        for function_cfg in self._functions.values():
            if function_cfg.unresolved_reason:
                return _StructuralCheck(
                    status="unresolved",
                    reason=function_cfg.unresolved_reason,
                )
            result = _search_function_query(
                function_cfg,
                outcomes,
                frozenset(),
                constraints=tuple(constraints),
                semantic=True,
            )
            if result.loop_limited and result.reason:
                self._loop_limit_reasons.add(result.reason)
            if result.status == "unresolved":
                return _StructuralCheck(
                    status="unresolved",
                    reason=result.reason,
                    loop_limited=True,
                )
            if result.status == "infeasible":
                conflict_reasons.append(result.reason)
                continue
            valid_mask = result.mask
            if result.path:
                witness_blocks[function_cfg.graph.function] = result.path
            loop_truncated |= result.loop_truncated
            if any(
                _mask_outcome(valid_mask or 0, index) == "X"
                for index in range(len(function_cfg.branches))
            ):
                for index, branch in enumerate(function_cfg.branches):
                    if _mask_outcome(valid_mask or 0, index) != "X":
                        continue
                    loop_ids = function_cfg.branch_loop_ids.get(
                        branch.branch_id,
                        frozenset(),
                    )
                    if any(
                        function_cfg.loop_summaries[loop_id].status
                        == "loop_sensitive"
                        for loop_id in loop_ids
                        if 0 <= loop_id < len(function_cfg.loop_summaries)
                    ):
                        loop_sensitive = True
                    elif loop_ids:
                        loop_truncated = True
            for index, branch in enumerate(function_cfg.branches):
                witness[branch.branch_id] = _witness_outcome(
                    _mask_outcome(valid_mask or 0, index),
                    outcomes.get(branch.branch_id, ()),
                )
        if conflict_reasons:
            return _StructuralCheck(
                status="infeasible",
                reason=" | ".join(dict.fromkeys(conflict_reasons)),
            )
        return _StructuralCheck(
            status="feasible",
            witness=witness,
            witness_blocks=witness_blocks or None,
            loop_truncated=loop_truncated,
            loop_sensitive=loop_sensitive,
            loop_limited=bool(self._loop_limit_reasons),
        )

def _witness_candidates(
    outcome: str,
    allowed: tuple[str, ...],
) -> tuple[str, ...]:
    if outcome != "X":
        return (outcome,)
    return tuple(value for value in ("T", "F") if value in allowed)


def _witness_outcome(
    outcome: str,
    allowed: tuple[str, ...],
) -> str:
    if outcome != "X":
        return outcome
    candidates = _witness_candidates(outcome, allowed)
    return candidates[0] if candidates else "X"


def _candidate_semantic_conflict(
    branch: CriticalBranchObligation,
    candidates: tuple[str, ...],
    constraints: Iterable,
) -> str:
    reasons = [
        _outcome_semantic_conflict(branch, candidate, constraints)
        for candidate in candidates
    ]
    if any(not reason for reason in reasons):
        return ""
    return " | ".join(reason for reason in reasons if reason)


def _search_function_query(
    function_cfg: _FunctionCFG,
    outcomes: dict[str, tuple[str, ...]],
    wildcard_branch_ids: frozenset[str],
    *,
    constraints: tuple | None,
    semantic: bool = False,
) -> _FunctionQueryResult:
    cache_key = (
        tuple(
            (
                branch.branch_id,
                outcomes.get(branch.branch_id, ()),
                branch.branch_id in wildcard_branch_ids,
            )
            for branch in function_cfg.branches
        ),
        tuple(
            item.constraint_id for item in (constraints or ())
        ),
    )
    if not semantic:
        cached = function_cfg.query_cache.get(cache_key)
        if cached is not None:
            return cached
    start_state = (
        function_cfg.graph.entry_block,
        0,
        _initial_loop_context(
            function_cfg,
            function_cfg.graph.entry_block,
        ),
    )
    queue: deque[tuple[int, int, int]] = deque([start_state])
    parents: dict[
        tuple[int, int, int],
        tuple[int, int, int] | None,
    ] = {start_state: None}
    semantic_reasons: list[str] = []
    loop_truncated = False
    unknown_loop_reason = ""
    loop_limit_reason = ""
    loop_state_keys: dict[int, set[tuple[int, int]]] = {}
    while queue:
        block, mask, loop_usage = queue.popleft()
        state_limit_reason = ""
        for loop_id in function_cfg.loop_by_block.get(block, ()):
            summary = function_cfg.loop_summaries[loop_id]
            if summary.status != "loop_sensitive":
                continue
            state_key = (
                mask,
                _sensitive_loop_count(loop_usage, loop_id),
            )
            seen = loop_state_keys.setdefault(loop_id, set())
            if state_key not in seen:
                seen.add(state_key)
                if len(seen) > function_cfg.max_loop_paths_per_scc:
                    state_limit_reason = (
                        f"{function_cfg.graph.function} loop {loop_id} "
                        "exceeded the per-SCC path-mask limit "
                        f"{function_cfg.max_loop_paths_per_scc}"
                    )
                    loop_limit_reason = state_limit_reason
                    break
        if state_limit_reason:
            continue
        if block in function_cfg.target_blocks:
            unknown_ids = _unknown_loop_ids(function_cfg, loop_usage)
            if unknown_ids:
                unknown_loop_reason = (
                    f"{function_cfg.graph.function} reaches the alarm through "
                    "loops whose impact is unknown: "
                    + ", ".join(str(index) for index in unknown_ids)
                )
                continue
            accepted, reasons = _query_accepts(
                function_cfg,
                mask,
                outcomes,
                wildcard_branch_ids,
                constraints,
            )
            if accepted:
                result = _FunctionQueryResult(
                    status="feasible",
                    reason=loop_limit_reason,
                    mask=mask,
                    path=_reconstruct_query_path(
                        (block, mask, loop_usage),
                        parents,
                    ),
                    loop_truncated=loop_truncated,
                    loop_limited=bool(loop_limit_reason),
                )
                function_cfg.query_cache[cache_key] = result
                return result
            semantic_reasons.extend(reasons)
            continue
        for target_block, edge_kind in function_cfg.adjacency.get(block, ()):
            if not _edge_permits_fixed_targets(
                function_cfg,
                block,
                target_block,
            ):
                continue
            next_mask = mask
            branch_indices = function_cfg.branch_by_block.get(block, ())
            blocked = False
            for index in branch_indices:
                branch = function_cfg.branches[index]
                if branch.branch_id in wildcard_branch_ids:
                    continue
                if not _edge_permits_pattern(
                    function_cfg,
                    branch,
                    index,
                    edge_kind,
                    target_block,
                    outcomes,
                ):
                    blocked = True
                    break
                next_mask |= _edge_outcome_bit(index, edge_kind)
            if blocked:
                continue
            next_loop_usage = loop_usage
            loop_id = (function_cfg.loop_edge_ids or {}).get(
                (block, target_block)
            )
            if loop_id is not None:
                summary = function_cfg.loop_summaries[loop_id]
                if summary.status == "loop_insensitive":
                    bit = _insensitive_loop_bit(loop_id)
                    if loop_usage & bit:
                        loop_truncated = True
                        continue
                    next_loop_usage |= bit
                elif summary.status == "loop_sensitive":
                    count = _sensitive_loop_count(loop_usage, loop_id)
                    if count >= function_cfg.max_loop_iterations:
                        loop_limit_reason = (
                            f"{function_cfg.graph.function} loop {loop_id} "
                            "exceeded the sensitive-loop back-edge limit "
                            f"{function_cfg.max_loop_iterations}"
                        )
                        continue
                    next_loop_usage = _increment_sensitive_loop(
                        next_loop_usage,
                        loop_id,
                    )
                elif summary.status == "loop_unknown":
                    next_loop_usage |= _unknown_loop_bit(loop_id)
            next_loop_usage = _apply_block_loop_context(
                function_cfg,
                target_block,
                next_loop_usage,
            )
            state = (target_block, next_mask, next_loop_usage)
            if state in parents:
                continue
            if len(parents) >= function_cfg.max_graph_states:
                result = _FunctionQueryResult(
                    status="unresolved",
                    reason=(
                        "CFG state exploration exceeded "
                        f"{function_cfg.max_graph_states} states for "
                        f"{function_cfg.graph.function}"
                    ),
                )
                function_cfg.query_cache[cache_key] = result
                return result
            parents[state] = (block, mask, loop_usage)
            queue.append(state)
    result = _FunctionQueryResult(
        status=(
            "unresolved"
            if unknown_loop_reason or loop_limit_reason
            else "infeasible"
        ),
        reason=(
            unknown_loop_reason
            if unknown_loop_reason else
            loop_limit_reason
            if loop_limit_reason else
            "semantic constraints reject every structurally matching path: "
            + " | ".join(dict.fromkeys(semantic_reasons))
            if semantic and semantic_reasons
            else (
                f"no CFG path in {function_cfg.graph.function} realizes "
                "the selected critical-branch outcomes"
            )
        ),
        loop_limited=bool(loop_limit_reason),
    )
    if not semantic:
        function_cfg.query_cache[cache_key] = result
    return result


def _edge_permits_pattern(
    function_cfg: _FunctionCFG,
    branch: CriticalBranchObligation,
    index: int,
    edge_kind: str,
    target_block: int,
    outcomes: dict[str, tuple[str, ...]],
) -> bool:
    """Return whether an edge can still contribute to the current pattern.

    A branch in a cyclic SCC may be observed with different outcomes on
    separate iterations. For example, a loop-header branch can be true on the
    body iteration and false on the exit iteration; the resulting observation
    is the mixed value ``X``. Treating the second edge as immediately invalid
    loses that witness, so cyclic branches are pruned only when the pattern
    permits no concrete T/F observation at all.
    """

    if branch.fixed_target_blocks:
        return target_block in branch.fixed_target_blocks
    if branch.fixed_outcome in {"T", "F"}:
        if edge_kind == "true":
            return branch.fixed_outcome == "T"
        if edge_kind == "false":
            return branch.fixed_outcome == "F"
        return True
    allowed = set(outcomes.get(branch.branch_id, ()))
    if branch.branch_id in function_cfg.cyclic_branch_ids:
        return bool(allowed & {"T", "F"})
    if edge_kind == "true":
        return "T" in allowed
    if edge_kind == "false":
        return "F" in allowed
    return True


def _edge_permits_fixed_targets(
    function_cfg: _FunctionCFG,
    source_block: int,
    target_block: int,
) -> bool:
    """Reject edges that contradict a report-fixed switch successor."""
    return all(
        (
            not branch.fixed_target_blocks
            or target_block in branch.fixed_target_blocks
        )
        for index in function_cfg.branch_by_block.get(source_block, ())
        for branch in (function_cfg.branches[index],)
    )


def _edge_outcome_bit(index: int, edge_kind: str) -> int:
    if edge_kind == "true":
        return 1 << (index * 2)
    if edge_kind == "false":
        return 2 << (index * 2)
    return 0


def _query_accepts(
    function_cfg: _FunctionCFG,
    mask: int,
    outcomes: dict[str, tuple[str, ...]],
    wildcard_branch_ids: frozenset[str],
    constraints: tuple | None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for index, branch in enumerate(function_cfg.branches):
        if branch.branch_id in wildcard_branch_ids:
            continue
        if branch.fixed_target_blocks:
            continue
        raw = _mask_outcome(mask, index)
        if branch.fixed_outcome in {"T", "F"}:
            if raw != branch.fixed_outcome:
                return False, reasons
            continue
        allowed = tuple(outcomes.get(branch.branch_id, ()))
        if raw == "X":
            accepted = bool(set(allowed) & {"T", "F"})
        else:
            accepted = raw in allowed
        if not accepted:
            return False, reasons
        if constraints:
            candidates = _witness_candidates(raw, allowed)
            reason = _candidate_semantic_conflict(
                branch,
                candidates,
                constraints,
            )
            if reason:
                reasons.append(reason)
    return not reasons, reasons


def _reconstruct_query_path(
    target,
    parents,
) -> tuple[int, ...]:
    path: list[int] = []
    current = target
    while current is not None:
        path.append(current[0])
        current = parents.get(current)
    path.reverse()
    return tuple(path)


def _loop_scc_summaries(
    graph: FunctionGraph,
    branches: tuple[CriticalBranchObligation, ...],
    branch_by_block: dict[int, tuple[int, ...]],
) -> tuple[_LoopSCCSummary, ...]:
    """Build compact entry, exit, branch, and back-edge information per SCC."""

    summaries: list[_LoopSCCSummary] = []
    for component in _strongly_connected_components(graph):
        internal_edges = tuple(
            (edge.source_block, edge.target_block, edge.kind)
            for edge in graph.cfg_edges
            if (
                edge.source_block in component
                and edge.target_block in component
            )
        )
        if len(component) == 1 and not internal_edges:
            continue
        entry_blocks = {
            edge.target_block
            for edge in graph.cfg_edges
            if (
                edge.source_block not in component
                and edge.target_block in component
            )
        }
        if graph.entry_block in component:
            entry_blocks.add(graph.entry_block)
        exit_edges = tuple(
            (edge.source_block, edge.target_block, edge.kind)
            for edge in graph.cfg_edges
            if (
                edge.source_block in component
                and edge.target_block not in component
            )
        )
        back_edges = tuple(
            (source, target)
            for source, target, _ in internal_edges
            if target in entry_blocks or source == target
        )
        branch_indices = tuple(
            index
            for block in sorted(component)
            for index in branch_by_block.get(block, ())
            if 0 <= index < len(branches)
        )
        summaries.append(_LoopSCCSummary(
            index=len(summaries),
            blocks=frozenset(component),
            internal_edges=internal_edges,
            entry_blocks=frozenset(entry_blocks),
            exit_edges=exit_edges,
            branch_indices=branch_indices,
            back_edges=back_edges,
        ))
    return tuple(summaries)


def _enumerate_function_masks(
    function_cfg: _FunctionCFG,
    *,
    max_masks: int,
) -> _MaskEnumeration:
    """Collect target-reachable branch masks with bounded CFG exploration."""

    start_state = (
        function_cfg.graph.entry_block,
        0,
        _initial_loop_context(
            function_cfg,
            function_cfg.graph.entry_block,
        ),
    )
    queue: deque[tuple[int, int, int]] = deque([start_state])
    parents: dict[
        tuple[int, int, int],
        tuple[int, int, int] | None,
    ] = {start_state: None}
    found: list[tuple[int, tuple[int, ...]]] = []
    seen_masks: set[int] = set()
    unknown_loop_seen = False
    loop_limit_reason = ""
    loop_state_keys: dict[int, set[tuple[int, int]]] = {}
    state_limit = min(
        function_cfg.max_graph_states,
        max(4_096, max_masks * 16),
    )
    while queue:
        block, mask, loop_usage = queue.popleft()
        for loop_id in function_cfg.loop_by_block.get(block, ()):
            summary = function_cfg.loop_summaries[loop_id]
            if summary.status != "loop_sensitive":
                continue
            state_key = (
                mask,
                _sensitive_loop_count(loop_usage, loop_id),
            )
            seen = loop_state_keys.setdefault(loop_id, set())
            if state_key not in seen:
                seen.add(state_key)
                if len(seen) > function_cfg.max_loop_paths_per_scc:
                    loop_limit_reason = (
                        f"{function_cfg.graph.function} loop {loop_id} "
                        "exceeded the per-SCC path-mask limit "
                        f"{function_cfg.max_loop_paths_per_scc}"
                    )
                    break
        if loop_limit_reason:
            break
        if block in function_cfg.target_blocks:
            if not _mask_satisfies_fixed(function_cfg, mask):
                continue
            if _unknown_loop_ids(function_cfg, loop_usage):
                unknown_loop_seen = True
                continue
            if mask not in seen_masks:
                seen_masks.add(mask)
                found.append((
                    mask,
                    _reconstruct_query_path(
                        (block, mask, loop_usage),
                        parents,
                    ),
                ))
                if len(found) >= max_masks:
                    return _MaskEnumeration(
                        masks=tuple(found),
                        truncated=True,
                        reason=(
                            f"guided mask enumeration reached {max_masks} "
                            f"masks for {function_cfg.graph.function}"
                        ),
                    )
            continue
        for target_block, edge_kind in function_cfg.adjacency.get(block, ()):
            if not _edge_permits_fixed_targets(
                function_cfg,
                block,
                target_block,
            ):
                continue
            next_mask = mask
            for index in function_cfg.branch_by_block.get(block, ()):
                next_mask |= _edge_outcome_bit(index, edge_kind)
            next_loop_usage = loop_usage
            loop_id = (function_cfg.loop_edge_ids or {}).get(
                (block, target_block)
            )
            if loop_id is not None:
                summary = function_cfg.loop_summaries[loop_id]
                if summary.status == "loop_insensitive":
                    bit = _insensitive_loop_bit(loop_id)
                    if loop_usage & bit:
                        continue
                    next_loop_usage |= bit
                elif summary.status == "loop_sensitive":
                    count = _sensitive_loop_count(loop_usage, loop_id)
                    if count >= function_cfg.max_loop_iterations:
                        loop_limit_reason = (
                            f"{function_cfg.graph.function} loop {loop_id} "
                            "exceeded the sensitive-loop back-edge limit "
                            f"{function_cfg.max_loop_iterations}"
                        )
                        break
                    next_loop_usage = _increment_sensitive_loop(
                        next_loop_usage,
                        loop_id,
                    )
                elif summary.status == "loop_unknown":
                    next_loop_usage |= _unknown_loop_bit(loop_id)
            next_loop_usage = _apply_block_loop_context(
                function_cfg,
                target_block,
                next_loop_usage,
            )
            state = (target_block, next_mask, next_loop_usage)
            if state in parents:
                continue
            if len(parents) >= state_limit:
                return _MaskEnumeration(
                    masks=tuple(found),
                    truncated=True,
                    reason=(
                        "guided CFG state exploration exceeded "
                        f"{state_limit} states for "
                        f"{function_cfg.graph.function}"
                    ),
                )
            parents[state] = (block, mask, loop_usage)
            queue.append(state)
        if loop_limit_reason:
            break
    if loop_limit_reason:
        return _MaskEnumeration(
            masks=tuple(found),
            truncated=True,
            loop_limited=True,
            reason=loop_limit_reason,
        )
    return _MaskEnumeration(
        masks=tuple(found),
        loop_limited=False,
        reason=(
            f"only paths through unknown-impact loops reach the alarm in "
            f"{function_cfg.graph.function}"
            if unknown_loop_seen and not found else ""
        ),
    )


def _alarm_blocks(
    trace: TraceExecution | None,
    catalog: FunctionCatalog | None,
) -> dict[str, set[int]]:
    result: dict[str, set[int]] = {}
    if trace is None:
        return result
    for anchor in trace.anchors:
        if anchor.event_kind != "report":
            continue
        target = _target_for(anchor.function_name, catalog)
        if target is None:
            continue
        result.setdefault(anchor.function_name, set()).update(
            _blocks_for_line(target, anchor.matched_line or anchor.line)
        )
    return result


def _leak_target_blocks(graph: FunctionGraph) -> set[int]:
    """Return all terminal blocks that can report an end-of-function leak."""

    terminals = {
        node.block_id
        for node in graph.nodes
        if re.match(r"\s*(?:return|throw)\b", node.text or "")
    }
    terminals.add(graph.exit_block)
    return terminals


def _mask_outcome(mask: int, index: int) -> str:
    value = (mask >> (index * 2)) & 0b11
    if value == 0:
        return "N"
    if value == 1:
        return "T"
    if value == 2:
        return "F"
    return "X"


def _mask_satisfies_fixed(
    function_cfg: _FunctionCFG,
    mask: int,
) -> bool:
    return all(
        branch.fixed_target_blocks
        or branch.fixed_outcome not in {"T", "F"}
        or _mask_outcome(mask, index) == branch.fixed_outcome
        for index, branch in enumerate(function_cfg.branches)
    )


def _mask_loop_flags(
    function_cfg: _FunctionCFG,
    raw_by_branch: dict[str, str],
) -> tuple[bool, bool]:
    loop_sensitive = False
    loop_truncated = False
    for branch in function_cfg.branches:
        if raw_by_branch.get(branch.branch_id) != "X":
            continue
        loop_ids = function_cfg.branch_loop_ids.get(
            branch.branch_id,
            frozenset(),
        )
        statuses = {
            function_cfg.loop_summaries[loop_id].status
            for loop_id in loop_ids
            if 0 <= loop_id < len(function_cfg.loop_summaries)
        }
        if "loop_sensitive" in statuses:
            loop_sensitive = True
        elif "loop_insensitive" in statuses:
            loop_truncated = True
    return loop_sensitive, loop_truncated


def _insensitive_loop_bit(index: int) -> int:
    return 1 << (index * 8)


def _unknown_loop_bit(index: int) -> int:
    return 1 << (index * 8 + 1)


def _sensitive_loop_count_shift(index: int) -> int:
    return index * 8 + 2


def _sensitive_loop_count(loop_usage: int, index: int) -> int:
    shift = _sensitive_loop_count_shift(index)
    return (loop_usage >> shift) & 0x3F


def _increment_sensitive_loop(
    loop_usage: int,
    index: int,
) -> int:
    return loop_usage + (1 << _sensitive_loop_count_shift(index))


def _initial_loop_context(
    function_cfg: _FunctionCFG,
    block: int,
) -> int:
    return _apply_block_loop_context(function_cfg, block, 0)


def _apply_block_loop_context(
    function_cfg: _FunctionCFG,
    block: int,
    loop_usage: int,
) -> int:
    for loop_id in function_cfg.loop_by_block.get(block, ()):
        if (
            0 <= loop_id < len(function_cfg.loop_summaries)
            and function_cfg.loop_summaries[loop_id].status
            == "loop_unknown"
        ):
            loop_usage |= _unknown_loop_bit(loop_id)
    return loop_usage


def _unknown_loop_ids(
    function_cfg: _FunctionCFG,
    loop_usage: int,
) -> tuple[int, ...]:
    return tuple(
        summary.index
        for summary in function_cfg.loop_summaries
        if loop_usage & _unknown_loop_bit(summary.index)
    )


def _classify_loop_summaries(
    function_cfg: _FunctionCFG,
    summaries: tuple[_LoopSCCSummary, ...],
    definition_blocks: set[int],
    dependency_set: BugRelevantSemanticDependencySet | None,
    dependency_variables: set[str] | None = None,
) -> tuple[_LoopSCCSummary, ...]:
    """Classify each loop with a reaching-definition LICM approximation."""
    if not summaries:
        return ()
    if dependency_set is None and dependency_variables is None:
        return tuple(
            replace(
                summary,
                status=(
                    "loop_insensitive"
                    if not summary.blocks & definition_blocks
                    else "loop_unknown"
                ),
                reason=(
                    "no bug-relevant definition block belongs to this loop"
                    if not summary.blocks & definition_blocks
                    else "bug-relevant dependency variables are unavailable"
                ),
            )
            for summary in summaries
        )
    relevant = {
        _normalise_variable(variable)
        for variable in (dependency_variables or ())
    }
    if dependency_set is not None:
        relevant.update(
            _normalise_variable(variable.variable)
            for variable in dependency_set.variables
            if (
                not variable.functions
                or function_cfg.graph.function in variable.functions
            )
        )
    relevant.discard("")
    if not relevant:
        if dependency_set is not None:
            relevant.update(
                _normalise_variable(variable)
                for node in dependency_set.nodes
                if (
                    not node.function_name
                    or node.function_name == function_cfg.graph.function
                )
                for variable in node.variables
            )
        relevant.update(
            _normalise_variable(name)
            for node in function_cfg.graph.nodes
            if node.block_id in definition_blocks
            for name in node.defines
        )
        relevant.discard("")
    if not relevant:
        return tuple(
            replace(
                summary,
                status=(
                    "loop_insensitive"
                    if not summary.blocks & definition_blocks
                    else "loop_unknown"
                ),
                reason=(
                    "no bug-relevant definition block belongs to this loop"
                    if not summary.blocks & definition_blocks
                    else "no bug-relevant dependency variable was recovered"
                ),
            )
            for summary in summaries
        )

    reaching_in = _reaching_definitions(function_cfg.graph)
    nodes_by_block: dict[int, list] = {}
    for node in function_cfg.graph.nodes:
        nodes_by_block.setdefault(node.block_id, []).append(node)

    result: list[_LoopSCCSummary] = []
    for summary in summaries:
        if not summary.blocks & definition_blocks:
            result.append(replace(
                summary,
                status="loop_insensitive",
                reason=(
                    "no bug-relevant definition block belongs to this loop"
                ),
            ))
            continue
        local_updated = {
            _normalise_variable(name)
            for block in summary.blocks
            for node in nodes_by_block.get(block, ())
            for name in node.defines
        }
        local_updated.discard("")
        varying: set[str] = set()
        invariant: set[str] = set()
        stable_blocks: set[int] = set()
        for variable in relevant:
            local_defs = {
                node.block_id
                for block in summary.blocks
                for node in nodes_by_block.get(block, ())
                if _variable_sets_match(variable, node.defines)
            }
            if not local_defs:
                invariant.add(variable)
                continue
            carried_defs = {
                definition
                for entry in summary.entry_blocks
                for definition in reaching_in.get(entry, {}).get(
                    variable,
                    frozenset(),
                )
                if definition in summary.blocks
            }
            if not carried_defs:
                invariant.add(variable)
                stable_blocks.update(local_defs)
                continue
            stable = True
            expressions: set[str] = set()
            for block in carried_defs:
                for node in nodes_by_block.get(block, ()):
                    if not _variable_sets_match(variable, node.defines):
                        continue
                    node_stable, expression = _stable_loop_definition(
                        node,
                        local_updated,
                    )
                    if not node_stable:
                        stable = False
                    if expression:
                        expressions.add(expression)
            if stable and len(expressions) <= 1:
                invariant.add(variable)
                stable_blocks.update(carried_defs)
            else:
                varying.add(variable)

        if varying:
            details = ", ".join(sorted(varying))
            result.append(replace(
                summary,
                status="loop_sensitive",
                reason=(
                    "LICM/reaching definitions found loop-carried varying "
                    f"bug-relevant variables: {details}"
                ),
                relevant_variables=tuple(sorted(relevant)),
                syntactically_updated_variables=tuple(sorted(
                    local_updated
                )),
                varying_variables=tuple(sorted(varying)),
                invariant_variables=tuple(sorted(invariant)),
                stable_definition_blocks=tuple(sorted(stable_blocks)),
            ))
            continue
        result.append(replace(
            summary,
            status="loop_insensitive",
            reason=(
                "relevant variables are loop-invariant by reaching "
                "definitions or stable loop definitions"
            ),
            relevant_variables=tuple(sorted(relevant)),
            syntactically_updated_variables=tuple(sorted(local_updated)),
            varying_variables=(),
            invariant_variables=tuple(sorted(invariant)),
            stable_definition_blocks=tuple(sorted(stable_blocks)),
        ))
    return tuple(result)


def _aggregate_loop_status(
    function_cfg: _FunctionCFG,
    summaries: tuple[_LoopSCCSummary, ...],
) -> tuple[str, str]:
    del function_cfg
    if not summaries:
        return "loop_insensitive", "no cyclic CFG region"
    if any(summary.status == "loop_unknown" for summary in summaries):
        return (
            "loop_unknown",
            "; ".join(
                summary.reason for summary in summaries
                if summary.status == "loop_unknown"
            ),
        )
    if any(summary.status == "loop_sensitive" for summary in summaries):
        return (
            "loop_sensitive",
            "; ".join(
                summary.reason for summary in summaries
                if summary.status == "loop_sensitive"
            ),
        )
    return (
        "loop_insensitive",
        "all critical loops are loop-invariant",
    )


def _reaching_definitions(
    graph: FunctionGraph,
) -> dict[int, dict[str, frozenset[int]]]:
    """Compute block-level reaching-definition origins for loop LICM."""
    blocks = {
        block.block_id for block in graph.basic_blocks
    }
    blocks.update((graph.entry_block, graph.exit_block))
    predecessors: dict[int, set[int]] = {
        block: set() for block in blocks
    }
    for edge in graph.cfg_edges:
        blocks.update((edge.source_block, edge.target_block))
        predecessors.setdefault(edge.source_block, set())
        predecessors.setdefault(edge.target_block, set()).add(
            edge.source_block
        )
    generated: dict[int, dict[str, frozenset[int]]] = {}
    killed: dict[int, frozenset[str]] = {}
    for node in graph.nodes:
        variables = {
            _normalise_variable(name)
            for name in node.defines
            if _normalise_variable(name)
        }
        if not variables:
            continue
        bucket = generated.setdefault(node.block_id, {})
        for variable in variables:
            bucket[variable] = frozenset({node.block_id})
        killed[node.block_id] = frozenset({
            *killed.get(node.block_id, frozenset()),
            *variables,
        })

    in_sets: dict[int, dict[str, frozenset[int]]] = {
        block: {} for block in blocks
    }
    out_sets: dict[int, dict[str, frozenset[int]]] = {
        block: dict(generated.get(block, {})) for block in blocks
    }
    changed = True
    iterations = 0
    limit = max(8, len(blocks) * 4)
    while changed and iterations < limit:
        changed = False
        iterations += 1
        for block in sorted(blocks):
            incoming: dict[str, set[int]] = {}
            for predecessor in predecessors.get(block, ()):
                for variable, definitions in out_sets.get(
                    predecessor,
                    {},
                ).items():
                    incoming.setdefault(variable, set()).update(definitions)
            new_in = {
                variable: frozenset(definitions)
                for variable, definitions in incoming.items()
            }
            if new_in != in_sets[block]:
                in_sets[block] = new_in
                changed = True
            new_out = {
                variable: set(definitions)
                for variable, definitions in new_in.items()
                if variable not in killed.get(block, frozenset())
            }
            for variable, definitions in generated.get(block, {}).items():
                new_out.setdefault(variable, set()).update(definitions)
            frozen_out = {
                variable: frozenset(definitions)
                for variable, definitions in new_out.items()
            }
            if frozen_out != out_sets[block]:
                out_sets[block] = frozen_out
                changed = True
    return in_sets


def _stable_loop_definition(
    node,
    local_updated: set[str],
) -> tuple[bool, str]:
    """Approximate LICM stability for one in-loop definition."""
    text = (node.text or "").strip()
    assignment = re.search(r"(?<![=!<>])=(?!=)", text)
    if assignment is None and node.defines:
        return False, text
    expression = (
        text[assignment.end():].strip().rstrip(";")
        if assignment is not None else text
    )
    normalized = re.sub(r"\s+", "", expression)
    uses = {
        _normalise_variable(name)
        for name in node.uses
        if _normalise_variable(name)
    }
    if any(variable in local_updated for variable in uses):
        return False, expression
    if re.search(
        r"(?<![A-Za-z0-9_])[A-Za-z_]\w*"
        r"(?:(?:::|->|\.)[A-Za-z_]\w*)*\s*\(",
        expression,
    ):
        return False, expression
    return True, normalized


def _strongly_connected_components(
    graph: FunctionGraph,
) -> list[set[int]]:
    adjacency: dict[int, set[int]] = {}
    blocks = {graph.entry_block, graph.exit_block}
    for edge in graph.cfg_edges:
        adjacency.setdefault(edge.source_block, set()).add(edge.target_block)
        adjacency.setdefault(edge.target_block, set())
        blocks.update((edge.source_block, edge.target_block))
    index = 0
    indexes: dict[int, int] = {}
    lowlinks: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    components: list[set[int]] = []

    def visit(block: int) -> None:
        nonlocal index
        indexes[block] = index
        lowlinks[block] = index
        index += 1
        stack.append(block)
        on_stack.add(block)
        for successor in adjacency.get(block, ()):
            if successor not in indexes:
                visit(successor)
                lowlinks[block] = min(
                    lowlinks[block],
                    lowlinks[successor],
                )
            elif successor in on_stack:
                lowlinks[block] = min(
                    lowlinks[block],
                    indexes[successor],
                )
        if lowlinks[block] != indexes[block]:
            return
        component: set[int] = set()
        while stack:
            member = stack.pop()
            on_stack.remove(member)
            component.add(member)
            if member == block:
                break
        components.append(component)

    for block in sorted(blocks):
        if block not in indexes:
            visit(block)
    return components


def _normalise_variable(value: str) -> str:
    return re.sub(r"\s+", "", value or "").strip(";,(){}[]")


def _variable_sets_match(variable: str, candidates: Iterable[str]) -> bool:
    tail = variable.rsplit("->", 1)[-1].rsplit(".", 1)[-1]
    return any(
        variable == candidate
        or tail == candidate.rsplit("->", 1)[-1].rsplit(".", 1)[-1]
        for candidate in candidates
    )


def _report_path_metrics(
    trace: TraceExecution | None,
    all_obligations: tuple[CriticalBranchObligation, ...],
    obligations: tuple[CriticalBranchObligation, ...],
    structural: _StructuralCFG | None,
) -> dict[str, Any]:
    observed_all = {
        branch.branch_id: branch.observed_outcome
        for branch in all_obligations
    }
    observed_unknown = {
        branch.branch_id: branch.observed_outcome
        for branch in obligations
    }
    directed = {
        branch_id: outcome
        for branch_id, outcome in observed_all.items()
        if outcome in {"T", "F"}
    }
    covered = sum(
        outcome in {
            value
            for group in branch.cover_groups
            for value in group
        }
        for branch in obligations
        for outcome in (
            branch.observed_outcome,
        )
        if outcome in {"T", "F"}
    )
    path_available = len(directed) == len(all_obligations)
    path_covered = path_available and covered == len(obligations)
    directed_covered = all(
        outcome in {
            value
            for group in branch.cover_groups
            for value in group
        }
        for branch in obligations
        if (outcome := branch.observed_outcome) in {"T", "F"}
    )
    structural_status = "unavailable"
    structural_reason = ""
    if structural is not None and directed:
        unknown_directed = {
            branch_id: (outcome,)
            for branch_id, outcome in directed.items()
            if branch_id in observed_unknown
        }
        check = structural.check(
            unknown_directed,
            wildcard_branch_ids=frozenset(
                branch.branch_id
                for branch in obligations
                if branch.branch_id not in unknown_directed
            ),
        )
        structural_status = check.status
        structural_reason = check.reason
    branch_total = len(obligations)
    return {
        "basis": (
            "Fixed report branch directions are enforced as CFG constraints; "
            "unresolved branches are checked against coverage groups."
        ),
        "coverage_obligation_count": branch_total,
        "report_critical_branch_count": len(all_obligations),
        "fixed_branch_count": sum(
            branch.fixed_outcome in {"T", "F"}
            for branch in all_obligations
        ),
        "observed_direction_count": len(directed),
        "observed_cover_group_count": covered,
        "observed_cover_group_rate": (
            covered / branch_total if branch_total else None
        ),
        "observed_pattern_available": path_available,
        "observed_pattern_covered": path_covered,
        "observed_directed_pattern_covered": directed_covered,
        "observed_pattern_structural_status": structural_status,
        "observed_pattern_structurally_feasible": (
            structural_status == "feasible"
            if path_available else None
        ),
        "observed_pattern_survives": (
            path_covered and structural_status == "feasible"
        ),
        "observed_directed_pattern_survives": (
            directed_covered and structural_status == "feasible"
        ),
        "observed_pattern_reason": structural_reason,
        "observed_outcomes": observed_all,
        "report_anchor_count": (
            sum(anchor.event_kind == "report" for anchor in trace.anchors)
            if trace is not None else 0
        ),
    }


@dataclass(frozen=True)
class _Interval:
    low: float
    high: float
    low_inclusive: bool = True
    high_inclusive: bool = True

    @property
    def empty(self) -> bool:
        return self.low > self.high or (
            self.low == self.high
            and not (self.low_inclusive and self.high_inclusive)
        )


def _number(value: str) -> float | None:
    try:
        return float(value.strip().rstrip("uUlLfF"))
    except ValueError:
        return None


def _comparison_set(operator: str, value: float) -> tuple[_Interval, ...]:
    negative = float("-inf")
    positive = float("inf")
    if operator == "<":
        return (_Interval(negative, value, high_inclusive=False),)
    if operator == "<=":
        return (_Interval(negative, value),)
    if operator == ">":
        return (_Interval(value, positive, low_inclusive=False),)
    if operator == ">=":
        return (_Interval(value, positive),)
    if operator == "==":
        return (_Interval(value, value),)
    if operator == "!=":
        return (
            _Interval(negative, value, high_inclusive=False),
            _Interval(value, positive, low_inclusive=False),
        )
    return ()


def _complement_set(
    intervals: tuple[_Interval, ...],
) -> tuple[_Interval, ...]:
    if not intervals:
        return ()
    interval = intervals[0]
    negative = float("-inf")
    positive = float("inf")
    if interval.low == interval.high:
        return (
            _Interval(negative, interval.low, high_inclusive=False),
            _Interval(interval.high, positive, low_inclusive=False),
        )
    if interval.low == negative:
        return (
            _Interval(
                interval.high,
                positive,
                low_inclusive=not interval.high_inclusive,
            ),
        )
    if interval.high == positive:
        return (
            _Interval(
                negative,
                interval.low,
                high_inclusive=not interval.low_inclusive,
            ),
        )
    return (
        _Interval(negative, interval.low, high_inclusive=not interval.low_inclusive),
        _Interval(interval.high, positive, low_inclusive=not interval.high_inclusive),
    )


def _sets_intersect(
    left: tuple[_Interval, ...],
    right: tuple[_Interval, ...],
) -> bool:
    for first in left:
        for second in right:
            low = max(first.low, second.low)
            high = min(first.high, second.high)
            low_inclusive = (
                first.low_inclusive
                if first.low > second.low
                else second.low_inclusive
                if second.low > first.low
                else first.low_inclusive and second.low_inclusive
            )
            high_inclusive = (
                first.high_inclusive
                if first.high < second.high
                else second.high_inclusive
                if second.high < first.high
                else first.high_inclusive and second.high_inclusive
            )
            if not _Interval(
                low,
                high,
                low_inclusive,
                high_inclusive,
            ).empty:
                return True
    return False


__all__ = [
    "CriticalBranchObligation",
    "PathCoverageAnalysis",
    "PathPattern",
    "analyze_critical_path_space",
    "build_branch_obligations",
    "refine_materialized_path_space",
    "refine_path_space_with_semantics",
    "resolve_function_target",
]
