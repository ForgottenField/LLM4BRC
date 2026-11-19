"""Tests for the semantic-closure implementation."""

from __future__ import annotations

from csa_analysis.callgraph_models import CallGraph
from constraints.report_bundle import (
    build_global_constraint_bundle,
    render_bundle,
)
from semantic.function_contracts import extract_function_contract
from semantic.global_invariants import mine_constant_argument_invariants
from report.models import ParsedReport, ReportMetadata
from semantic.ownership_analysis import (
    OwnershipApiModel,
    apply_ownership_effect,
    extract_ownership_effects,
)
from graph.pdg.models import (
    ControlDepEdge,
    FunctionPDG,
    FunctionSummary,
    PDGNode,
    SDG,
)
from semantic.closure import (
    build_semantic_context,
    render_semantic_context,
)
from semantic.ir import (
    Expr,
    ProofObligation,
    SemanticEffect,
)
from semantic.solver import verify_obligation


def _contract_pdg() -> FunctionPDG:
    nodes = {
        "guard": PDGNode(
            id="guard",
            kind="if_cond",
            expression="ok",
            source_line=4,
        ),
        "write_ok": PDGNode(
            id="write_ok",
            kind="assign",
            variable="out",
            expression="*out = value",
            source_line=5,
        ),
        "success": PDGNode(
            id="success",
            kind="return",
            expression="return true",
            source_line=7,
        ),
        "failure": PDGNode(
            id="failure",
            kind="return",
            expression="return false",
            source_line=8,
        ),
    }
    return FunctionPDG(
        function_name="parse",
        source_file="/tmp/parse.cpp",
        nodes=nodes,
        control_dep_edges=[
            ControlDepEdge(source_id="guard", target_id="write_ok"),
        ],
        summary=FunctionSummary(
            input_variables=["ok"],
            output_variables=["out"],
        ),
    )


def test_function_contract_is_conditional_and_path_sensitive():
    contract = extract_function_contract(_contract_pdg())

    assert contract.function == "parse"
    assert contract.outputs == ("out",)
    assert contract.must_write == ()
    assert contract.may_write == ("out",)
    success = next(item for item in contract.exits if "true" in item.return_expr)
    failure = next(item for item in contract.exits if "false" in item.return_expr)
    assert success.effects[0].condition is not None
    assert success.effects[0].condition.render() == "ok"
    assert success.effects[0].modality == "may"
    assert all(effect.modality == "may" for effect in failure.effects)


def _call_sdg() -> SDG:
    first = FunctionPDG(
        function_name="caller_a",
        source_file="/tmp/caller_a.cpp",
        nodes={
            "a": PDGNode(
                id="a",
                kind="call_expr",
                expression="queue_push(q, 7)",
                source_line=3,
                is_call=True,
                callee="queue_push",
                actual_params=["q", "7"],
            ),
            "a_free": PDGNode(
                id="a_free",
                kind="call_expr",
                expression="free(p)",
                source_line=4,
                is_call=True,
                callee="free",
                actual_params=["p"],
            ),
        },
    )
    second = FunctionPDG(
        function_name="caller_b",
        source_file="/tmp/caller_b.cpp",
        nodes={
            "b": PDGNode(
                id="b",
                kind="call_expr",
                expression="queue_push(q2, 7)",
                source_line=3,
                is_call=True,
                callee="queue_push",
                actual_params=["q2", "7"],
            ),
        },
    )
    return SDG(pdgs={first.function_name: first, second.function_name: second})


def test_constant_argument_invariant_is_explicitly_observed():
    invariants = mine_constant_argument_invariants(
        _call_sdg(),
        min_calls=2,
        target_callees={"queue_push"},
    )

    invariant = next(
        item for item in invariants
        if item.invariant_id == "INV:arg:queue_push:1"
    )
    assert invariant.predicate.render() == 'arg(queue_push, 1) == "7"'
    assert invariant.coverage.analyzed_sites == 2
    assert invariant.coverage.status == "observed"
    assert invariant.confidence == "observed"


def test_nonliteral_call_argument_prevents_constant_invariant():
    sdg = _call_sdg()
    pdg = sdg.pdgs["caller_b"]
    pdg.nodes["b"].actual_params = ["q2", "dynamic_value"]

    invariants = mine_constant_argument_invariants(
        sdg,
        min_calls=2,
        target_callees={"queue_push"},
    )

    assert not any(
        item.invariant_id == "INV:arg:queue_push:1"
        for item in invariants
    )


def test_ownership_effect_has_distinct_success_and_failure_states():
    model = OwnershipApiModel(
        callee="queue_push",
        argument_effects={1: ("owned_by_queue", "owned_by_caller")},
    )
    effects = extract_ownership_effects(
        _call_sdg(),
        models=[model],
    )

    queue_effect = next(item for item in effects if item.callee == "queue_push")
    assert apply_ownership_effect(queue_effect, success=True) == "owned_by_queue"
    assert apply_ownership_effect(queue_effect, success=False) == "owned_by_caller"
    free_effect = next(item for item in effects if item.callee == "free")
    assert free_effect.after_success == "freed"


def test_semantic_context_serializes_contracts_and_invariants():
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Uninitialized value",
            bug_file="/tmp/parse.cpp",
            bug_line=7,
            function_name="parse",
            qualifier={"CSA": "The value of 'out' is garbage"},
            path_evidence="trace",
        ),
        source_snippets={},
        raw_html_path="/tmp/report.html",
        path_events=[{
            "path_number": 1,
            "event_kind": "event",
            "line_number": 7,
            "file_path": "/tmp/parse.cpp",
            "description": "The value of 'out' is garbage",
        }],
    )
    sdg = SDG(pdgs={"parse": _contract_pdg(), **_call_sdg().pdgs})
    sdg.callgraph = CallGraph.from_dict({
        "functions": {
            "parse": {"file": "/tmp/parse.cpp", "line": 1},
            "caller_a": {"file": "/tmp/caller_a.cpp", "line": 1},
            "caller_b": {"file": "/tmp/caller_b.cpp", "line": 1},
        },
        "calls": [
            {"caller": "caller_a", "callee": "parse"},
            {"caller": "caller_b", "callee": "parse"},
        ],
    })

    context = build_semantic_context(parsed, sdg=sdg)
    rendered = render_semantic_context(context)
    payload = context.to_dict()

    assert payload["contracts"]
    assert payload["invariants"]
    assert payload["obligations"][0]["subject"] == "out"
    assert "## Semantic Closure" in rendered
    assert "Repository Invariants" in rendered


def test_obligation_accepts_unconditional_initialization():
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Uninitialized value",
            bug_file="/tmp/parse.cpp",
            bug_line=7,
            function_name="parse",
            qualifier={"CSA": "value 'out' is garbage"},
            path_evidence="trace",
        ),
        source_snippets={},
        raw_html_path="/tmp/report.html",
        path_events=[],
    )
    context = build_semantic_context(parsed, sdg=None)
    context.effects = [SemanticEffect(
        effect_id="E:init:out",
        kind="initialize",
        target="out",
        modality="must",
    )]
    obligation = ProofObligation(
        obligation_id="O:out",
        kind="use_initialized",
        subject="out",
        required=Expr.unary("initialized", Expr.symbol("out")),
    )
    result = verify_obligation(context, obligation)
    assert result.status == "holds"


def test_global_constraint_bundle_carries_semantic_context(tmp_path):
    source = tmp_path / "sample.c"
    source.write_text(
        "void f(void) {\n"
        "  int value;\n"
        "  use(value);\n"
        "}\n",
        encoding="utf-8",
    )
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Uninitialized value",
            bug_file=str(source),
            bug_line=3,
            function_name="f",
            qualifier={"CSA": "value 'value' is uninitialized"},
            path_evidence="trace",
        ),
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
        path_events=[],
    )
    bundle = build_global_constraint_bundle(parsed, tmp_path)
    rendered = render_bundle(bundle)

    assert bundle.semantic_context is not None
    assert "## Semantic Closure" in rendered
