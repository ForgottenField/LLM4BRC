"""Tests for condition-embedded call handling in Stage 2 connectivity."""

from __future__ import annotations

from pipeline.function_catalog import FunctionTarget
from pipeline.graph_expansion import _is_simple_condition_callee
from pipeline.trace_connectivity import (
    CandidateCallSite,
    TraceCandidateAnalysis,
    _blocks_reaching,
    _call_in_condition,
    _condition_call_certainty,
    _dominators,
)
from pipeline.trace_path import SwitchTarget, TraceAnchor
from tree_sitter_backend.models import (
    BasicBlock,
    CFGEdge,
    FunctionGraph,
    GraphNode,
)


def test_qualified_call_in_report_condition_is_recognized() -> None:
    assert _call_in_condition(
        "net::getIPv4AddrConfigured",
        "!net::getIPv4AddrConfigured() && "
        "!net::getIPv6AddrConfigured()",
    )
    assert not _call_in_condition(
        "net::getIPv4AddrConfigured",
        "!net::getIPv6AddrConfigured()",
    )


def test_true_and_condition_makes_embedded_calls_must_execute() -> None:
    anchors = (
        TraceAnchor(
            event_number=3,
            event_kind="control",
            file="f.cc",
            line=10,
            description="Taking true branch",
            function_name="f",
            condition="!a() && !b()",
            direction=True,
        ),
    )

    assert _condition_call_certainty(
        "!a() && !b()",
        anchors,
    ) == "must"


def test_switch_condition_call_is_must_execute() -> None:
    anchors = (
        TraceAnchor(
            event_number=4,
            event_kind="control",
            file="f.cc",
            line=10,
            description="Control jumps to case 2",
            function_name="f",
            condition="kind()",
            switch_target=SwitchTarget(
                label="case 2",
                expression="2",
                target_line=11,
            ),
        ),
    )

    assert _condition_call_certainty("kind()", anchors) == "must"


def test_condition_candidate_is_expandable_even_when_certainty_is_may() -> None:
    analysis = TraceCandidateAnalysis(call_candidates=(
        CandidateCallSite(
            candidate_id="C1",
            caller="f",
            callee="query",
            file="f.cc",
            line=10,
            actual_params=(),
            status="accepted",
            execution_certainty="may",
            condition_embedded=True,
            condition="query() || other()",
        ),
    ))

    assert analysis.executable_calls == ()
    assert analysis.expandable_calls == analysis.call_candidates


def test_simple_getter_folds_but_branching_callee_does_not() -> None:
    simple_graph = FunctionGraph(
        function="get_value",
        file="f.cc",
        start_line=1,
        end_line=3,
        nodes=[
            GraphNode(
                "return",
                "get_value",
                "return",
                "f.cc",
                2,
                2,
                "return value;",
                block_id=1,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "return", 2, 2),
        ],
        cfg_edges=[CFGEdge(0, 1, "normal")],
        entry_block=0,
        exit_block=1,
    )
    branching_graph = FunctionGraph(
        function="get_value",
        file="f.cc",
        start_line=1,
        end_line=6,
        nodes=[
            GraphNode(
                "control",
                "get_value",
                "control",
                "f.cc",
                2,
                2,
                "flag",
                block_id=1,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "branch", 2, 2),
            BasicBlock(2, "then", 3, 3),
            BasicBlock(3, "else", 5, 5),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
        ],
        entry_block=0,
        exit_block=3,
    )

    assert _is_simple_condition_callee(
        _target(simple_graph)
    )
    assert not _is_simple_condition_callee(
        _target(branching_graph)
    )


def test_dominators_join_across_branch_paths() -> None:
    graph = FunctionGraph(
        function="f",
        file="f.cc",
        start_line=1,
        end_line=4,
        cfg_edges=[
            CFGEdge(0, 1, "true"),
            CFGEdge(0, 2, "false"),
            CFGEdge(1, 3, "normal"),
            CFGEdge(2, 3, "normal"),
        ],
        entry_block=0,
        exit_block=3,
    )

    assert _dominators(graph, {0, 1, 2, 3}, {3}) == {0, 3}


def test_dominators_handle_loops_and_unreachable_targets() -> None:
    graph = FunctionGraph(
        function="f",
        file="f.cc",
        start_line=1,
        end_line=4,
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(2, 1, "back"),
            CFGEdge(1, 3, "false"),
        ],
        entry_block=0,
        exit_block=3,
    )

    assert _dominators(graph, {0, 1, 2, 3}, {2}) == {0, 1, 2}
    assert _dominators(graph, {0, 1, 2, 3}, {99}) == set()


def test_reverse_reachability_returns_only_paths_to_call_block() -> None:
    graph = FunctionGraph(
        function="f",
        file="f.cc",
        start_line=1,
        end_line=5,
        cfg_edges=[
            CFGEdge(0, 1, "true"),
            CFGEdge(0, 2, "false"),
            CFGEdge(1, 3, "normal"),
            CFGEdge(4, 3, "normal"),
        ],
        entry_block=0,
        exit_block=3,
    )

    assert _blocks_reaching(graph, 3) == {0, 1, 3, 4}


def _target(graph: FunctionGraph) -> FunctionTarget:
    return FunctionTarget(
        function_id="fn",
        qualified_name="get_value",
        local_file="f.cc",
        start_line=1,
        end_line=graph.end_line,
        view="raw",
        graph=graph,
    )
