"""Repository entry discovery and entry-bridge context tests."""

from __future__ import annotations

from types import SimpleNamespace

from csa_analysis.callgraph_models import CallGraph
from graph.callgraph.builder import build_callgraph_from_sdg, ensure_callgraph
from graph.callgraph.entrypoints import EntryPolicy
from graph.pdg.models import (
    ControlDepEdge,
    FunctionPDG,
    FunctionSummary,
    PDGNode,
    SDG,
)
from report.models import ParsedReport, ReportMetadata
from semantic.closure import build_semantic_context
from semantic.entry_closure import (
    build_entry_closure,
    render_entry_closure,
)


def _parsed(function: str = "inner") -> ParsedReport:
    return ParsedReport(
        metadata=ReportMetadata(
            bug_type="Null dereference",
            bug_file="/tmp/project/src/inner.cpp",
            bug_line=30,
            function_name=function,
            path_evidence="trace",
        ),
        source_snippets={},
        raw_html_path="/tmp/report.html",
        path_events=[],
    )


def _entry_sdg() -> SDG:
    main = FunctionPDG(
        function_name="main",
        source_file="/tmp/project/src/main.cpp",
        summary=FunctionSummary(input_variables=["argc", "argv"]),
        nodes={
            "main_call": PDGNode(
                id="main_call",
                kind="call_expr",
                expression="public_api(config)",
                source_line=8,
                is_call=True,
                callee="public_api",
                actual_params=["config"],
            ),
        },
    )
    public_api = FunctionPDG(
        function_name="public_api",
        source_file="/tmp/project/src/api.cpp",
        summary=FunctionSummary(input_variables=["config"]),
        nodes={
            "guard": PDGNode(
                id="guard",
                kind="if_cond",
                expression="config.enabled",
                source_line=18,
            ),
            "api_call": PDGNode(
                id="api_call",
                kind="call_expr",
                expression="inner(config.buffer)",
                source_line=19,
                is_call=True,
                callee="inner",
                actual_params=["config.buffer"],
            ),
        },
        control_dep_edges=[
            ControlDepEdge("guard", "api_call"),
        ],
    )
    inner = FunctionPDG(
        function_name="inner",
        source_file="/tmp/project/src/inner.cpp",
        summary=FunctionSummary(input_variables=["buffer"]),
        nodes={
            "deref": PDGNode(
                id="deref",
                kind="member_expr",
                expression="buffer->field",
                source_line=30,
            ),
        },
    )
    return SDG(pdgs={
        "main": main,
        "public_api": public_api,
        "inner": inner,
    })


def test_sdg_builder_constructs_direct_repository_call_graph():
    sdg = _entry_sdg()
    graph = build_callgraph_from_sdg(sdg)
    call_node = sdg.pdgs["main"].nodes["main_call"]
    call_site = graph.calls_by_caller["main"][0]

    assert graph.metadata["source"] == "sdg-derived"
    assert graph.metadata["complete"] is False
    assert graph.get_callees("main") == ["public_api"]
    assert graph.get_callees("public_api") == ["inner"]
    assert graph.functions["main"].is_main is True
    assert call_node.call_site is call_site
    assert call_node.call_site_id == call_site.call_site_id
    assert graph.call_sites[call_site.call_site_id] is call_site


def test_artifact_call_site_is_attached_to_pdg_node_by_identity():
    sdg = _entry_sdg()
    graph = CallGraph.from_dict({
        "functions": {
            "main": {
                "file": "/tmp/project/src/main.cpp",
                "line": 1,
                "is_main": True,
            },
        },
        "calls": [{
            "caller": "main",
            "callee": "public_api",
            "file": "/tmp/project/src/main.cpp",
            "line": 8,
        }],
    })
    sdg.callgraph = graph

    attached = ensure_callgraph(sdg)
    call_node = sdg.pdgs["main"].nodes["main_call"]
    call_site = attached.calls_by_caller["main"][0]

    assert call_node.call_site is call_site
    assert call_node.call_site_id == call_site.call_site_id


def test_entry_closure_finds_main_to_report_function_chain():
    sdg = _entry_sdg()

    closure = build_entry_closure(_parsed(), sdg)

    assert closure.status == "reachable"
    assert closure.selected is not None
    assert closure.selected.entry_function == "main"
    assert closure.selected.entry_kind == "executable"
    assert closure.selected.functions == ("main", "public_api", "inner")
    assert closure.context_functions == ("main", "public_api", "inner")
    first_edge, second_edge = closure.selected.edges
    assert first_edge.parameter_bindings[0] == {
        "formal": "config",
        "actual": "config",
    }
    assert second_edge.guards == ("config.enabled",)
    assert second_edge.parameter_bindings[0] == {
        "formal": "buffer",
        "actual": "config.buffer",
    }


def test_entry_chain_is_not_truncated_at_three_callers():
    names = ["main", "f1", "f2", "f3", "f4", "inner"]
    pdgs = {}
    for index, name in enumerate(names):
        nodes = {}
        if index + 1 < len(names):
            callee = names[index + 1]
            nodes["call"] = PDGNode(
                id="call",
                kind="call_expr",
                expression=f"{callee}(value)",
                source_line=index + 1,
                is_call=True,
                callee=callee,
                actual_params=["value"],
            )
        pdgs[name] = FunctionPDG(
            function_name=name,
            source_file=f"/tmp/project/src/{name}.cpp",
            nodes=nodes,
            summary=FunctionSummary(input_variables=["value"]),
        )

    sdg = SDG(pdgs=pdgs)
    closure = build_entry_closure(_parsed(), sdg)

    assert closure.status == "reachable"
    assert closure.selected is not None
    assert closure.selected.functions == tuple(names)
    assert len(closure.selected.functions) == 6
    semantic = build_semantic_context(_parsed(), sdg=sdg)
    assert semantic.entry_closure is not None
    assert semantic.context_functions[0] == "main"


def test_entry_closure_reports_partial_graph_instead_of_inferring_fp():
    sdg = _entry_sdg()
    sdg.pdgs["public_api"].nodes["unresolved"] = PDGNode(
        id="unresolved",
        kind="call_expr",
        expression="callback()",
        source_line=20,
        is_call=True,
    )

    closure = build_entry_closure(_parsed(), sdg)

    assert closure.status == "reachable"
    assert closure.unresolved_calls == 1
    assert any(
        "caller coverage is partial" in item
        for item in closure.missing_information
    )


def test_closed_world_without_enabled_entry_root_is_unreachable():
    sdg = _entry_sdg()
    graph = CallGraph.from_dict({
        "functions": {
            "inner": {
                "file": "/tmp/project/src/inner.cpp",
                "line": 20,
                "linkage": "external",
            },
        },
        "calls": [],
        "metadata": {
            "source": "artifact",
            "closed_world": True,
            "complete": True,
        },
    })
    sdg.callgraph = graph

    closure = build_entry_closure(
        _parsed(),
        sdg,
        policy=EntryPolicy(
            include_main=True,
            include_public_api=False,
            include_callbacks=False,
        ),
    )

    assert closure.status == "unreachable"
    assert closure.closed_world is True


def test_partial_graph_external_root_is_only_a_candidate():
    sdg = _entry_sdg()
    sdg.callgraph = CallGraph.from_dict({
        "functions": {
            "inner": {
                "file": "/tmp/project/src/inner.cpp",
                "line": 20,
                "linkage": "external",
            },
        },
        "calls": [],
        "metadata": {
            "source": "artifact",
            "closed_world": False,
            "complete": False,
        },
    })

    closure = build_entry_closure(_parsed(), sdg)

    assert closure.status == "candidate"
    assert closure.selected is not None
    assert closure.selected.entry_kind == "public_api"
    assert any(
        "candidate, not a proven entry" in item
        for item in closure.missing_information
    )


def test_unresolved_native_call_shape_is_preserved():
    graph = CallGraph.from_dict({
        "functions": {
            "caller": {
                "file": "/tmp/project/src/caller.cpp",
                "line": 10,
            },
        },
        "calls": [{
            "caller": "caller",
            "callee": "",
            "file": "/tmp/project/src/caller.cpp",
            "line": 12,
            "is_indirect": True,
            "unresolved_reason": "function pointer",
        }],
    })

    assert graph.calls_by_caller["caller"] == []
    assert len(graph.unresolved_calls) == 1
    assert graph.unresolved_calls[0].reason == "function pointer"


def test_render_includes_entry_chain_and_parameter_flow():
    closure = build_entry_closure(_parsed(), _entry_sdg())

    rendered = render_entry_closure(closure)

    assert "Selected entry: main (executable" in rendered
    assert "main -> public_api -> inner" in rendered
    assert "config.buffer" in rendered
    assert "config.enabled" in rendered


def test_analyzer_renders_entry_closure_from_semantic_bundle():
    from services.path_analyzer import FPAnalyzer

    closure = build_entry_closure(_parsed(), _entry_sdg())
    analyzer = FPAnalyzer.__new__(FPAnalyzer)
    analyzer._global_constraint_bundle = SimpleNamespace(
        semantic_context=SimpleNamespace(entry_closure=closure),
    )

    rendered = analyzer.render_repository_entry_closure()

    assert "main -> public_api -> inner" in rendered
