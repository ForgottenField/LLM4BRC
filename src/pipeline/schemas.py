"""Typed result-document contract shared by pipeline exit paths."""

from __future__ import annotations

from typing import Any, TypedDict


class ReportIdentity(TypedDict):
    report: str
    report_file: str
    finding: str


class ConstraintAnalysis(TypedDict):
    status: str
    contradictions: list[dict[str, Any]]
    derived_facts: list[dict[str, Any]]
    missing_information: list[str]
    llm_vote_counts: dict[str, int]
    llm_vote_consensus: str
    llm_vote_reason: str
    num_hard_constraints: int
    hard_constraints: list[str]
    num_state_bindings: int
    state_bindings: dict[str, str]
    global_constraint_solve: dict[str, Any] | None
    report_path_contradictions: list[dict[str, Any]]
    entry_state_finding: dict[str, Any] | None
    path_constraint_count: int
    enforceable_path_constraint_count: int
    branch_induced_state_count: int
    constraint_conflict_count: int
    constraint_sequence_length: int
    constraint_sequence_complete: bool
    constraint_representation: dict[str, Any] | None
    elapsed_sec: float


class PathSelection(TypedDict):
    verdict: str | None
    elapsed_sec: float
    num_selections: int
    selections: list[dict[str, Any]] | None
    blocked_paths: list[str]
    max_path_attempts: int
    configured_max_path_attempts: int
    full_space_explore: bool
    generalized_fp: bool
    structural_generalized_fp: bool
    leak_consensus_fp: bool
    leak_layer: dict[str, Any]
    fp_exploration: dict[str, Any]


class ResultDocument(TypedDict, total=False):
    """One report result.

    Early exits intentionally carry a smaller field set.  Keeping that fact in
    one typed schema makes the variants explicit without forcing all stages to
    construct the same superset today.
    """

    report: str
    report_file: str
    finding: str
    algorithm: str
    entry_function: str
    bug_type: str
    verdict: str
    verdict_step: str | None
    verdict_reason: str | None
    verdict_steps: list[str]
    total_elapsed_sec: float
    project: str
    constraint_analysis: ConstraintAnalysis
    path_selection: PathSelection
    path_space: dict[str, Any]
    slice_relevance: dict[str, Any]
    context_insensitive: dict[str, Any]
    verification_status: str
    verification_flipped_to_fp: bool
    poc_verification: dict[str, Any]
    code_model: dict[str, Any]
    report_self_contradiction: dict[str, Any]
    entry_state_fabrication: dict[str, Any]
    global_constraint_solve: dict[str, Any]
    semantic_constraints: dict[str, Any] | None
    lite_graph: dict[str, Any] | None
    trace_execution: dict[str, Any] | None
    critical_branches: dict[str, Any] | None
