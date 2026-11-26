"""Tests for the fine-grained bug-relevant semantic dependency set."""

from __future__ import annotations

from types import SimpleNamespace

from graph.pdg.models import (
    DefUseEdge,
    FunctionPDG,
    FunctionSummary,
    PDGNode,
    SDG,
)
from pipeline.semantic_dependencies import (
    build_bug_relevant_semantic_dependency_set,
)
from pipeline.trace_path import TraceAnchor, TraceExecution


def _trace() -> TraceExecution:
    return TraceExecution(
        has_path=True,
        anchors=(
            TraceAnchor(
                event_number=9,
                event_kind="report",
                file="src/main.cc",
                local_file="src/main.cc",
                line=40,
                matched_line=40,
                description=(
                    "Dereference of null pointer "
                    "(loaded from variable 'x')"
                ),
                function_name="main_fn",
                condition="x != nullptr && p != nullptr",
                pdg_node_ids=("S_40_1",),
            ),
        ),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )


def _sdg() -> SDG:
    main_nodes = {
        "S_10_1": PDGNode(
            id="S_10_1",
            kind="call_expr",
            variable="x",
            expression="x = helper(y)",
            source_line=10,
            is_call=True,
            callee="helper",
            callees=["helper"],
            actual_params=["y"],
            call_actual_params=[["y"]],
            uses=["y"],
        ),
        "S_20_1": PDGNode(
            id="S_20_1",
            kind="assign",
            variable="p",
            expression="p = new Obj()",
            source_line=20,
        ),
        "S_30_1": PDGNode(
            id="S_30_1",
            kind="call_expr",
            expression="free(p)",
            source_line=30,
            is_call=True,
            callee="free",
            callees=["free"],
            actual_params=["p"],
            call_actual_params=[["p"]],
            uses=["p"],
        ),
        "S_40_1": PDGNode(
            id="S_40_1",
            kind="event",
            expression="*x",
            source_line=40,
            uses=["x"],
        ),
    }
    helper_nodes = {
        "H_5_1": PDGNode(
            id="H_5_1",
            kind="assign",
            variable="z",
            expression="z = y",
            source_line=5,
            uses=["y"],
        ),
        "H_6_1": PDGNode(
            id="H_6_1",
            kind="return",
            expression="return z",
            source_line=6,
            uses=["z"],
        ),
    }
    return SDG(pdgs={
        "main_fn": FunctionPDG(
            function_name="main_fn",
            source_file="src/main.cc",
            nodes=main_nodes,
            def_use_edges=[
                DefUseEdge("S_10_1", "S_40_1", "x"),
            ],
        ),
        "helper": FunctionPDG(
            function_name="helper",
            source_file="src/helper.cc",
            nodes=helper_nodes,
            summary=FunctionSummary(
                input_variables=["y"],
                output_variables=["z"],
            ),
        ),
    })


def test_dependency_set_walks_definitions_calls_and_lifecycle() -> None:
    parsed = SimpleNamespace(
        metadata=SimpleNamespace(function_name="main_fn"),
    )

    dependency_set = build_bug_relevant_semantic_dependency_set(
        parsed,
        _trace(),
        None,
        None,
        None,
        _sdg(),
    )

    assert {item.variable for item in dependency_set.variables} >= {
        "x",
        "p",
        "y",
        "z",
    }
    assert {
        node.kind for node in dependency_set.nodes
    } >= {"anchor", "definition", "lifecycle", "call"}
    assert any(
        node.lifecycle_action == "new"
        for node in dependency_set.nodes
    )
    assert any(
        edge.kind == "data_dep"
        for edge in dependency_set.edges
    )
    assert any(
        edge.kind == "call_parameter"
        for edge in dependency_set.edges
    )
    assert any(
        edge.kind == "temporal_order"
        for edge in dependency_set.edges
    )
    assert "main_fn" in dependency_set.functions
    assert "helper" in dependency_set.functions


def test_missing_sdg_falls_back_to_function_scope() -> None:
    parsed = SimpleNamespace(
        metadata=SimpleNamespace(function_name="main_fn"),
    )

    dependency_set = build_bug_relevant_semantic_dependency_set(
        parsed,
        _trace(),
        None,
        None,
        None,
        None,
    )

    assert dependency_set.functions == ("main_fn",)
    assert "x" in {item.variable for item in dependency_set.variables}
    assert dependency_set.diagnostics
