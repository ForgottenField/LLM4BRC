"""Tests for Stage 7 path selection and LLM feasibility aggregation."""

from __future__ import annotations

import json

from pipeline.llm_constraint_solver import ConstraintSolution
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.path_coverage import (
    CriticalBranchObligation,
    PathCoverageAnalysis,
    PathPattern,
)
from pipeline.stage7_path_selection import (
    _report_anchor_consistent_patterns,
    analyze_stage7,
    build_stage7_selection_plan,
)
from pipeline.semantic_constraint_index import SemanticConstraintIndex
from pipeline.semantic_facts import SemanticConstraint
from pipeline.trace_path import (
    ExecutedCodeRegion,
    TraceAnchor,
    TraceExecution,
)
from tree_sitter_backend.models import (
    BasicBlock,
    CFGEdge,
    FunctionGraph,
    GraphNode,
)


def _catalog() -> FunctionCatalog:
    source_lines = tuple(
        f"line {line}" for line in range(1, 21)
    )
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[
            GraphNode(
                "control",
                "f",
                "control",
                "src/f.cc",
                10,
                10,
                "x > 0",
                block_id=1,
            ),
            GraphNode(
                "nested",
                "f",
                "control",
                "src/f.cc",
                11,
                11,
                "y > 0",
                block_id=2,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "branch", 10, 10),
            BasicBlock(2, "then", 11, 12),
            BasicBlock(3, "else", 13, 14),
            BasicBlock(4, "alarm", 18, 18),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
            CFGEdge(2, 4, "true"),
            CFGEdge(3, 4, "normal"),
        ],
        entry_block=0,
        exit_block=4,
    )
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=20,
        view="configured",
        graph=graph,
        source_lines=source_lines,
    )
    return FunctionCatalog(targets={"fn": target})


def _coverage(
    *,
    structural_fp: bool = False,
    report_observed: bool = True,
) -> PathCoverageAnalysis:
    obligation = CriticalBranchObligation(
        branch_id="f::branch",
        function_name="f",
        function_id="fn",
        file="src/f.cc",
        line=10,
        condition="x > 0",
        control_block=1,
        true_blocks=(2,),
        false_blocks=(3,),
        true_in_bdef=True,
        false_in_bdef=False,
        cover_groups=(frozenset({"T"}), frozenset({"F", "N"})),
        observed_outcome="T",
        coverage_status="resolved",
    )
    patterns = tuple(
        PathPattern(
            pattern_id=f"P{index}",
            outcomes={"f::branch": (outcome,)},
            source_lines_by_function={"f": (10,)},
            status="feasible",
            witness_outcomes={"f::branch": outcome},
            witness_blocks_by_function={
                "f": (0, 1, 2, 4) if outcome == "T" else (0, 1, 3, 4),
            },
        )
        for index, outcome in enumerate(("T", "F"), 1)
    )
    return PathCoverageAnalysis(
        critical_branches=(obligation,),
        patterns=patterns,
        candidate_pattern_count=2,
        materialized_pattern_count=2,
        structurally_feasible=2,
        feasible=2,
        structural_fp=structural_fp,
        coverage_obligation_count=1,
        report_path_metrics={
            "observed_outcomes": (
                {"f::branch": "T"} if report_observed else {}
            ),
        },
    )


def _llm_response(
    status: str,
    *,
    bug_reachable: bool | None = True,
    constraint_id: str = "S7-P1:B001",
    witness: dict | None = None,
) -> str:
    payload = {
        "status": status,
        "bug_reachable": bug_reachable,
        "confidence": "high",
        "constraint_ids": [constraint_id],
        "reason": f"test-{status}",
        "missing_information": [],
    }
    if witness is not None:
        payload["witness"] = witness
    return json.dumps(payload)


def test_selection_prioritizes_observed_path_and_coverage() -> None:
    plan = build_stage7_selection_plan(
        _coverage(),
        _catalog(),
        None,
        max_paths=2,
    )

    assert plan.feasible_path_count == 2
    assert [
        path.witness_outcomes["f::branch"] for path in plan.selected_paths
    ] == ["T", "F"]
    assert plan.selected_paths[0].observed_matches == 1
    assert "PATH: f::branch=T: x > 0" in (
        plan.selected_paths[0].source_context
    )
    assert plan.selected_paths[0].path_constraints[0]["assertion"] == "x > 0"
    assert any(
        item.get("source") == "cfg_witness"
        and item["line"] == 11
        for item in plan.selected_paths[0].path_constraints
    )
    assert plan.selected_branch_outcomes == 2


def test_selected_prompt_context_contains_report_and_exact_path() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(
            TraceAnchor(
                event_number=1,
                event_kind="report",
                file="src/f.cc",
                local_file="src/f.cc",
                line=18,
                matched_line=18,
                description="reported null dereference",
                function_name="f",
                function_id="fn",
            ),
        ),
        branch_anchors=(),
        regions=(
            ExecutedCodeRegion(
                file="src/f.cc",
                function_name="f",
                function_id="fn",
                start_line=1,
                end_line=20,
                reachable_lines=(10, 11, 18),
                pruned_lines=(13, 14),
                code={10: "if (x > 0)", 11: "use(x);", 18: "*p;"},
                reachable_blocks=(0, 1, 2, 4),
                block_order=(0, 1, 2, 4),
            ),
        ),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    plan = build_stage7_selection_plan(
        _coverage(report_observed=False),
        _catalog(),
        None,
        max_paths=1,
        trace=trace,
    )

    source = plan.selected_paths[0].source_context
    assert "REPORT EXECUTION CONTEXT" in source
    assert "reported null dereference" in source
    assert "SELECTED EXACT CFG PATH" in source


def test_report_anchor_filter_requires_event_execution() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(
            TraceAnchor(
                event_number=1,
                event_kind="call",
                file="src/f.cc",
                local_file="src/f.cc",
                line=11,
                matched_line=11,
                description="writes value",
                function_name="f",
                function_id="fn",
            ),
        ),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    patterns, rejected = _report_anchor_consistent_patterns(
        _coverage().patterns,
        _catalog(),
        trace,
        enforce=True,
    )

    assert rejected == 1
    assert [pattern.pattern_id for pattern in patterns] == ["P1"]


def test_sat_bug_path_returns_tp() -> None:
    calls: list[str] = []

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, prompt, max_tokens
        calls.append("sat")
        return _llm_response(
            "sat",
            bug_reachable=True,
            witness={"p": "null"},
        )

    result = analyze_stage7(
        _report(),
        _coverage(report_observed=False),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=1,
        vote_count=3,
    )

    assert result.verdict == "TP"
    assert result.evaluated_path_count == 1
    assert len(calls) == 1


def test_all_selected_paths_unsat_and_exhausted_returns_fp() -> None:
    calls = 0

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal calls
        del system, prompt, max_tokens
        calls += 1
        path_number = calls
        return _llm_response(
            "unsat",
            bug_reachable=False,
            constraint_id=f"S7-P{path_number}:B001",
        )

    result = analyze_stage7(
        _report(),
        _coverage(report_observed=False),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=2,
        vote_count=3,
    )

    assert result.verdict == "FP"
    assert result.exhausted_path_space is True
    assert result.conclusive_no_bug_path_count == 2


def test_unexamined_feasible_paths_stay_unknown() -> None:
    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, prompt, max_tokens
        return _llm_response(
            "unsat",
            bug_reachable=False,
            constraint_id="S7-P1:B001",
        )

    result = analyze_stage7(
        _report(),
        _coverage(report_observed=False),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=1,
        vote_count=3,
    )

    assert result.verdict == "UNKNOWN"
    assert result.plan.unselected_path_count == 1


def test_zero_path_budget_explores_all_feasible_paths() -> None:
    calls = 0

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal calls
        del system, prompt, max_tokens
        calls += 1
        return _llm_response(
            "unsat",
            bug_reachable=False,
            constraint_id=f"S7-P{calls}:B001",
        )

    result = analyze_stage7(
        _report(),
        _coverage(report_observed=False),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=0,
    )

    assert result.verdict == "FP"
    assert result.evaluated_path_count == 2
    assert result.exhausted_path_space is True
    assert result.plan.unselected_path_count == 0
    assert calls == 2


def test_iterative_selection_reuses_cores_across_unbounded_space(
    monkeypatch,
) -> None:
    base = _coverage()
    patterns = tuple(
        PathPattern(
            pattern_id=f"P{index}",
            outcomes={"f::branch": ("T",)},
            source_lines_by_function={"f": (10,)},
            status="feasible",
            witness_outcomes={"f::branch": "T"},
            witness_blocks_by_function={"f": (0, 1, 2, 4)},
        )
        for index in range(1, 5)
    )
    coverage = PathCoverageAnalysis(
        critical_branches=base.critical_branches,
        patterns=patterns,
        candidate_pattern_count=4,
        materialized_pattern_count=4,
        structurally_feasible=4,
        feasible=4,
        coverage_obligation_count=1,
        report_path_metrics=base.report_path_metrics,
    )
    semantic = SemanticConstraint(
        constraint_id="SC1",
        kind="numeric_bound",
        subject="x",
        expression="x < 0",
        summary={"operator": "<", "bound": "0"},
        function_name="f",
        file="src/f.cc",
        line=5,
        function_role="dependency",
        path_related=True,
    )
    semantic_index = SemanticConstraintIndex(
        constraints=(semantic,),
        classifications=(),
        by_scope={"dependency": ("SC1",)},
        by_function={"f": ("SC1",)},
        by_variable={"x": ("SC1",)},
        by_kind={"numeric_bound": ("SC1",)},
        path_lines_by_function={"f": (10,)},
    )

    def fake_deterministic(path, facts, index):
        del path, index
        ids = tuple(fact.constraint_id for fact in facts[:2])
        return ConstraintSolution(
            status="unsat",
            bug_reachable=False,
            confidence="high",
            reason="shared contradictory facts",
            constraint_ids=ids,
        )

    monkeypatch.setattr(
        "pipeline.llm_constraint_solver._deterministic_solve",
        fake_deterministic,
    )

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, prompt, max_tokens
        raise AssertionError("LLM should not run for reused cores")

    result = analyze_stage7(
        _report(),
        coverage,
        _catalog(),
        semantic_index,
        llm_call=call_llm,
        max_paths=0,
    )

    assert result.verdict == "FP"
    assert result.evaluated_path_count == 4
    assert result.path_results[0].method == "deterministic"
    assert all(
        item.method == "unsat_core_reuse"
        for item in result.path_results[1:]
    )
    assert result.unsat_core_registry["reuse_count"] == 3


def test_unknown_solver_result_returns_unknown() -> None:
    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, prompt, max_tokens
        return _llm_response("unknown", bug_reachable=None)

    result = analyze_stage7(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=1,
        vote_count=3,
    )

    assert result.verdict == "UNKNOWN"
    assert result.path_results[0].status == "unknown"


def test_exhausted_space_with_unknown_paths_returns_fp() -> None:
    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, prompt, max_tokens
        return _llm_response("unknown", bug_reachable=None)

    result = analyze_stage7(
        _report(),
        _coverage(report_observed=False),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=0,
    )

    assert result.verdict == "FP"
    assert result.exhausted_path_space is True
    assert result.evaluated_path_count == 2
    assert result.unknown_path_count == 2


def test_location_only_report_cannot_certify_tp() -> None:
    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, prompt, max_tokens
        return _llm_response(
            "sat",
            bug_reachable=True,
            witness={"p": "null"},
        )

    result = analyze_stage7(
        _report(path_evidence="location"),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=1,
        vote_count=3,
    )

    assert result.verdict == "UNKNOWN"
    assert result.uncertified_bug_path_count == 1


def test_structural_fp_returns_without_llm() -> None:
    result = analyze_stage7(
        _report(),
        _coverage(structural_fp=True),
        _catalog(),
        None,
        llm_call=None,
        max_paths=1,
    )

    assert result.verdict == "FP"
    assert "structurally infeasible" in result.reason


def _report(path_evidence: str = "trace"):
    from types import SimpleNamespace

    return SimpleNamespace(
        metadata=SimpleNamespace(
            bug_type="Dereference of null pointer",
            bug_file="src/f.cc",
            bug_line=18,
            function_name="f",
            bug_description="pointer is null",
            path_evidence=path_evidence,
        ),
    )
