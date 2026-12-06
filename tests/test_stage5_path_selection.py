"""Tests for Stage 5 path selection and LLM feasibility aggregation."""

from __future__ import annotations

import json
import threading
import time

from pipeline.llm_constraint_solver import ConstraintSolution
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.path_coverage import (
    CriticalBranchObligation,
    PathCoverageAnalysis,
    PathPattern,
)
from pipeline.stage5_path_selection import (
    _report_anchor_consistent_patterns,
    _suppress_report_conflicting_witness_rows,
    _trace_state_assumption_rows,
    _witness_line_status_by_function,
    analyze_stage5,
    build_stage5_selection_plan,
)
from pipeline.semantic_constraint_index import SemanticConstraintIndex
from pipeline.semantic_fact_ir import SemanticFactIR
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


def _constraint_response(
    status: str,
    *,
    constraint_ids: list[str],
    conflicts: list[dict] | None = None,
    witness: dict | None = None,
) -> str:
    payload = {
        "status": status,
        "confidence": "high",
        "constraint_ids": constraint_ids,
        "conflicts": conflicts or [],
        "reason": f"test-{status}",
    }
    if witness is not None:
        payload["witness"] = witness
    return json.dumps(payload)


def _construction_response(
    verdict: str,
    *,
    constructible: bool | None,
    bug_reachable: bool | None,
) -> str:
    return json.dumps({
        "verdict": verdict,
        "constructible": constructible,
        "bug_reachable": bug_reachable,
        "confidence": "high",
        "construction_evidence": (
            ["test witness is representable and caller-constructible"]
            if constructible is True else []
        ),
        "missing_information": (
            ["no source proof for constructibility"]
            if constructible is None else []
        ),
        "reason": f"test-{verdict}",
    })


def _prompt_constraint_ids(prompt: str) -> list[str]:
    payload = json.loads(prompt.split("\n\n", 1)[1])
    ids = [
        constraint_id
        for branch in payload["branches"]
        for constraint_id in branch["ids"]
    ]
    ids.extend(fact["id"] for fact in payload["facts"])
    return ids


def _prompt_semantic_fact() -> SemanticFactIR:
    return SemanticFactIR(
        id="SF_TEST",
        effect_type="value_constraint",
        target="x",
        expression="x == 1",
        pre_state=None,
        post_state=None,
        guard="path",
        scope="local",
        source_location="src/f.cc:9",
        evidence_type="test",
        certainty="definite",
        validation_status="verified",
        function_name="f",
        line=9,
    )


def test_selection_prioritizes_observed_path_and_coverage() -> None:
    plan = build_stage5_selection_plan(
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


def test_enforceable_report_direction_suppresses_opposite_cfg_witness_row() -> None:
    rows = (
        {
            "constraint_id": "S5-P1:W001",
            "function_name": "f",
            "line": 10,
            "condition": "mode != current",
            "outcome": "T",
            "source": "cfg_witness",
        },
        {
            "constraint_id": "S5-P1:W002",
            "function_name": "f",
            "line": 11,
            "condition": "enabled",
            "outcome": "T",
            "source": "cfg_witness",
        },
    )
    reported = (
        {
            "constraint_id": "P5",
            "function_name": "f",
            "line": 10,
            "condition": "mode != current",
            "value": "false",
            "enforceable": True,
        },
    )

    filtered = _suppress_report_conflicting_witness_rows(rows, reported)

    assert [row["constraint_id"] for row in filtered] == ["S5-P1:W002"]


def test_pointer_null_report_assumption_becomes_hard_fact() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(
            TraceAnchor(
                event_number=2,
                event_kind="assume",
                file="src/tls.cc",
                local_file="/repo/src/tls.cc",
                line=190,
                matched_line=190,
                description="Assuming pointer value is null",
                function_name="TlsArg::TlsArg",
                code=(
                    "if (c_arg_ != nullptr && "
                    "c_arg_->context != nullptr) {"
                ),
            ),
        ),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    rows = _trace_state_assumption_rows(trace)

    assert len(rows) == 1
    assert rows[0]["condition"] == "c_arg_ == __null"
    assert rows[0]["value"] == "true"
    assert rows[0]["enforceable"] is True
    assert rows[0]["source"] == "report_assumption"


def test_witness_line_status_respects_report_region_cutoff() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(),
        regions=(
            ExecutedCodeRegion(
                file="src/f.cc",
                function_name="f",
                function_id="fn",
                start_line=1,
                end_line=20,
                reachable_lines=(1, 10, 11, 12),
                pruned_lines=(18,),
                code={},
            ),
        ),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    status = _witness_line_status_by_function(
        _coverage().patterns[0],
        _catalog(),
        trace,
    )

    assert status["f"][11] is True
    assert status["f"][18] is False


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

    plan = build_stage5_selection_plan(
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


def test_fact_ir_mode_does_not_materialize_legacy_semantic_rows() -> None:
    stale = SemanticConstraint(
        constraint_id="SC-STALE",
        kind="temporal_order",
        subject="x",
        expression="x before x",
        summary={},
        function_name="f",
        file="src/f.cc",
        line=10,
        function_role="dependency",
        path_related=True,
    )
    index = SemanticConstraintIndex(
        constraints=(stale,),
        classifications=(),
        by_scope={"path": ("SC-STALE",)},
        by_function={"f": ("SC-STALE",)},
        by_variable={"x": ("SC-STALE",)},
        by_kind={"temporal_order": ("SC-STALE",)},
        path_lines_by_function={"f": (10,)},
    )

    plan = build_stage5_selection_plan(
        _coverage(),
        _catalog(),
        index,
        max_paths=1,
        semantic_facts=(),
    )

    assert plan.selected_paths[0].semantic_constraints == ()
    assert plan.selected_paths[0].instantiated_semantic_facts == ()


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
    budgets: list[int] = []

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        budgets.append(max_tokens)
        if "already known to be satisfiable" in system:
            calls.append("construction")
            return _construction_response(
                "tp",
                constructible=True,
                bug_reachable=True,
            )
        calls.append("constraint")
        return _constraint_response(
            "sat",
            constraint_ids=_prompt_constraint_ids(prompt)[:1],
            witness={"p": "null"},
        )

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=1,
        vote_count=3,
    )

    assert result.verdict == "TP"
    assert result.evaluated_path_count == 1
    assert calls == ["constraint", "construction"]
    assert budgets == [16384, 16384]
    assert result.path_results[0].constraint_solve["status"] == "sat"
    assert (
        result.path_results[0].construction_validation["status"]
        == "completed"
    )


def test_sat_without_constructibility_is_not_reported_as_tp() -> None:
    prompts: list[str] = []

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del max_tokens
        prompts.append(prompt)
        if "already known to be satisfiable" in system:
            return _construction_response(
                "unknown",
                constructible=None,
                bug_reachable=None,
            )
        return _constraint_response(
            "sat",
            constraint_ids=_prompt_constraint_ids(prompt)[:1],
            witness={"x": "1"},
        )

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=1,
    )

    assert result.verdict == "UNKNOWN"
    assert len(prompts) == 2
    assert '"facts"' in prompts[0]
    assert '"source"' not in prompts[0]
    assert '"constraint_solve"' in prompts[1]
    assert '"source"' in prompts[1]
    assert '"facts"' not in prompts[1]
    solution = result.path_results[0]
    assert solution.constructible is None
    assert "no source proof" in " ".join(solution.missing_information)


def test_exhausted_unknown_paths_do_not_become_fp() -> None:
    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, prompt, max_tokens
        raise RuntimeError("truncated response")

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=2,
    )

    assert result.verdict == "UNKNOWN"
    assert result.unknown_path_count == 2
    assert result.exhausted_path_space is True


def test_all_selected_paths_unsat_and_exhausted_returns_fp() -> None:
    calls = 0

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal calls
        del system, max_tokens
        calls += 1
        ids = _prompt_constraint_ids(prompt)
        conflict_ids = ids[:2]
        return _constraint_response(
            "unsat",
            constraint_ids=conflict_ids,
            conflicts=[{
                "constraint_ids": conflict_ids,
                "reason": "test conflict",
            }],
        )

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=2,
        vote_count=3,
        semantic_facts=(_prompt_semantic_fact(),),
    )

    assert result.verdict == "FP"
    assert result.exhausted_path_space is True
    assert result.conclusive_no_bug_path_count == 2
    assert calls == 2
    assert all(
        result.path_results[index].constraint_solve["status"] == "unsat"
        for index in range(2)
    )
    assert all(
        result.path_results[index].construction_validation["status"]
        == "skipped"
        for index in range(2)
    )


def test_unexamined_feasible_paths_stay_unknown() -> None:
    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, max_tokens
        ids = _prompt_constraint_ids(prompt)
        return _constraint_response(
            "unsat",
            constraint_ids=ids[:2],
            conflicts=[{
                "constraint_ids": ids[:2],
                "reason": "test conflict",
            }],
        )

    result = analyze_stage5(
        _report(),
        _coverage(),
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
        del system, max_tokens
        calls += 1
        ids = _prompt_constraint_ids(prompt)
        return _constraint_response(
            "unsat",
            constraint_ids=ids[:2],
            conflicts=[{
                "constraint_ids": ids[:2],
                "reason": "test conflict",
            }],
        )

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=0,
        semantic_facts=(_prompt_semantic_fact(),),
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

    result = analyze_stage5(
        _report(),
        coverage,
        _catalog(),
        semantic_index,
        llm_call=call_llm,
        max_paths=0,
        llm_parallelism=2,
        scout_first=True,
    )

    assert result.verdict == "FP"
    assert result.evaluated_path_count == 4
    assert result.path_results[0].method == "deterministic"
    assert all(
        item.method == "unsat_core_reuse"
        for item in result.path_results[1:]
    )
    assert result.unsat_core_registry["reuse_count"] == 3


def test_independent_paths_run_llm_analysis_concurrently() -> None:
    constraint_calls = 0
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=3)

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal constraint_calls
        del system, max_tokens
        ids = _prompt_constraint_ids(prompt)
        with lock:
            constraint_calls += 1
        barrier.wait()
        return _constraint_response(
            "unsat",
            constraint_ids=ids[:2],
            conflicts=[{
                "constraint_ids": ids[:2],
                "reason": "test conflict",
            }],
        )

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=2,
        semantic_facts=(_prompt_semantic_fact(),),
        llm_parallelism=2,
        scout_first=False,
    )

    assert constraint_calls == 2
    assert [item.path_id for item in result.path_results] == [
        "S5-P1",
        "S5-P2",
    ]
    assert result.verdict == "FP"


def test_scout_path_completes_before_parallel_followup_paths() -> None:
    events: list[str] = []

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del max_tokens
        payload = json.loads(prompt.split("\n\n", 1)[1])
        path_id = str(payload.get("path_id") or "")
        if "already known to be satisfiable" in system:
            events.append(f"{path_id}:construction")
            return _construction_response(
                "not_tp",
                constructible=True,
                bug_reachable=False,
            )
        events.append(f"{path_id}:constraint")
        return _constraint_response(
            "sat",
            constraint_ids=_prompt_constraint_ids(prompt)[:1],
            witness={"x": "1" if path_id == "S5-P1" else "0"},
        )

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=2,
        llm_parallelism=2,
        scout_first=True,
        scout_first_min_paths=2,
    )

    assert result.evaluated_path_count == 2
    assert events == [
        "S5-P1:constraint",
        "S5-P1:construction",
        "S5-P2:constraint",
        "S5-P2:construction",
    ]


def test_batch_runs_all_constraint_solves_before_construction() -> None:
    events: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=3)

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del max_tokens
        payload = json.loads(prompt.split("\n\n", 1)[1])
        path_id = str(payload.get("path_id") or "")
        if "already known to be satisfiable" in system:
            with lock:
                events.append(f"{path_id}:construction")
            return _construction_response(
                "not_tp",
                constructible=True,
                bug_reachable=False,
            )
        barrier.wait()
        if path_id == "S5-P2":
            time.sleep(0.1)
        with lock:
            events.append(f"{path_id}:constraint_done")
        return _constraint_response(
            "sat",
            constraint_ids=_prompt_constraint_ids(prompt)[:1],
            witness={"x": "1"},
        )

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=2,
        llm_parallelism=2,
        scout_first=False,
        split_constraint_construction=True,
    )

    assert result.evaluated_path_count == 2
    assert events.index("S5-P2:constraint_done") < events.index(
        "S5-P1:construction"
    )


def test_unknown_solver_result_returns_unknown() -> None:
    calls = 0

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal calls
        del system, max_tokens
        calls += 1
        return _constraint_response(
            "unknown",
            constraint_ids=_prompt_constraint_ids(prompt)[:1],
        )

    result = analyze_stage5(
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
    assert calls == 1


def test_exhausted_space_with_unknown_paths_returns_unknown() -> None:
    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, max_tokens
        ids = _prompt_constraint_ids(prompt)
        return _constraint_response("unknown", constraint_ids=ids[:1])

    result = analyze_stage5(
        _report(),
        _coverage(report_observed=False),
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=0,
    )

    assert result.verdict == "UNKNOWN"
    assert result.exhausted_path_space is True
    assert result.evaluated_path_count == 2
    assert result.unknown_path_count == 2


def test_location_only_report_cannot_certify_tp() -> None:
    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del max_tokens
        if "already known to be satisfiable" in system:
            return _construction_response(
                "tp",
                constructible=True,
                bug_reachable=True,
            )
        return _constraint_response(
            "sat",
            constraint_ids=_prompt_constraint_ids(prompt)[:1],
            witness={"p": "null"},
        )

    result = analyze_stage5(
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
    result = analyze_stage5(
        _report(),
        _coverage(structural_fp=True),
        _catalog(),
        None,
        llm_call=None,
        max_paths=1,
    )

    assert result.verdict == "FP"
    assert "structurally infeasible" in result.reason


def test_unresolved_patterns_outside_witness_domain_do_not_block_fp() -> None:
    base = _coverage()
    coverage = PathCoverageAnalysis(
        critical_branches=base.critical_branches,
        patterns=base.patterns,
        candidate_pattern_count=1_000,
        materialized_pattern_count=2,
        structurally_feasible=2,
        feasible=2,
        unresolved=900,
        truncated=True,
        coverage_obligation_count=1,
        report_path_metrics=base.report_path_metrics,
    )

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del max_tokens
        payload = json.loads(prompt.split("\n\n", 1)[1])
        path_id = str(payload.get("path_id") or "")
        if "already known to be satisfiable" in system:
            return _construction_response(
                "not_tp",
                constructible=True,
                bug_reachable=False,
            )
        return _constraint_response(
            "sat",
            constraint_ids=_prompt_constraint_ids(prompt)[:1],
            witness={"x": "1" if path_id == "S5-P1" else "0"},
        )

    result = analyze_stage5(
        _report(),
        coverage,
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=0,
    )

    assert result.verdict == "FP"
    assert result.coverage_truncated is True


def test_observed_path_without_critical_branches_is_solved() -> None:
    pattern = PathPattern(
        pattern_id="P1",
        outcomes={},
        source_lines_by_function={"f": (10, 18)},
        status="feasible",
        reason="observed report path",
        witness_outcomes={},
        witness_blocks_by_function={"f": (0, 1, 2, 4)},
    )
    coverage = PathCoverageAnalysis(
        critical_branches=(),
        patterns=(pattern,),
        candidate_pattern_count=1,
        materialized_pattern_count=1,
        structurally_feasible=1,
        feasible=1,
        coverage_obligation_count=0,
        report_path_metrics={"observed_outcomes": {}},
    )

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del prompt, max_tokens
        if "already known to be satisfiable" in system:
            return json.dumps({
                "verdict": "tp",
                "constructible": True,
                "bug_reachable": True,
                "confidence": "high",
                "construction_evidence": [
                    "The null pointer reaches the reported operation.",
                ],
                "missing_information": [],
                "reason": "The selected report path reaches a null pointer.",
            })
        return json.dumps({
            "status": "sat",
            "confidence": "high",
            "constraint_ids": [],
            "witness": {"pointer": "null"},
            "conflicts": [],
            "reason": "The observed path is satisfiable.",
        })

    result = analyze_stage5(
        _report(),
        coverage,
        _catalog(),
        None,
        llm_call=call_llm,
        max_paths=0,
    )

    assert result.verdict == "TP"
    assert result.evaluated_path_count == 1
    assert result.path_results[0].path_id == "S5-P1"


def test_no_materialized_feasible_path_still_returns_fp() -> None:
    base = _coverage()
    coverage = PathCoverageAnalysis(
        critical_branches=base.critical_branches,
        patterns=(),
        candidate_pattern_count=1_000,
        materialized_pattern_count=0,
        feasible=0,
        unresolved=1_000,
        truncated=True,
        coverage_obligation_count=1,
        report_path_metrics=base.report_path_metrics,
    )

    result = analyze_stage5(
        _report(),
        coverage,
        _catalog(),
        None,
        llm_call=None,
        max_paths=0,
    )

    assert result.verdict == "FP"
    assert "no feasible critical-path pattern" in result.reason


def test_feasible_path_cap_returns_unknown_before_llm_verification() -> None:
    calls = 0

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal calls
        del system, prompt, max_tokens
        calls += 1
        raise AssertionError("LLM must not run above the feasible-path cap")

    result = analyze_stage5(
        _report(),
        _coverage(),
        _catalog(),
        None,
        llm_call=call_llm,
        max_feasible_paths=1,
        max_paths=0,
    )

    assert calls == 0
    assert result.verdict == "UNKNOWN"
    assert result.evaluated_path_count == 0
    assert result.plan.selected_path_count == 0
    assert "exceeds the verification limit 1" in result.reason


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
