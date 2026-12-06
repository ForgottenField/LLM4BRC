"""Advanced tests for alias, ownership, invariants, and LLM adjudication."""

from __future__ import annotations

from semantic.alias_points_to import extract_function_aliases
from semantic.api_contract_registry import (
    ApiContract,
    default_registry,
)
from semantic.field_invariant_prover import prove_field_implication
from semantic.format_domain import (
    SQLITE_PUBLIC_FORMAT,
    check_format_domain,
)
from semantic.memory_state import extract_function_memory_states
from graph.pdg.models import FunctionPDG, PDGNode, SDG
from semantic.llm_solver import SemanticLLMSolver
from semantic.ir import (
    Expr,
    GlobalInvariant,
    InvariantCoverage,
    InvariantScope,
    ProofObligation,
    SemanticContext,
)
from llm_client.base import LLMResponse


def _sdg_with_nodes(nodes: dict[str, PDGNode]) -> SDG:
    return SDG(pdgs={
        "probe": FunctionPDG(
            function_name="probe",
            source_file="/tmp/probe.cpp",
            nodes=nodes,
        ),
    })


def test_alias_and_points_to_extraction():
    pdg = FunctionPDG(
        function_name="probe",
        source_file="/tmp/probe.cpp",
        nodes={
            "alias": PDGNode(
                id="alias",
                kind="assign",
                expression="p = q",
                source_line=3,
            ),
            "address": PDGNode(
                id="address",
                kind="assign",
                expression="r = &object",
                source_line=4,
            ),
            "heap": PDGNode(
                id="heap",
                kind="assign",
                expression="buf = new char[8]",
                source_line=5,
            ),
        },
    )

    summary = extract_function_aliases(pdg)

    assert ("p", "q") in summary.alias_sets
    assert any(
        item.pointer == "r" and item.target == "object"
        for item in summary.points_to
    )
    assert any(item.target_kind == "heap_allocation" for item in summary.points_to)


def test_field_sensitive_memory_state_is_conditional():
    pdg = FunctionPDG(
        function_name="parse",
        source_file="/tmp/parse.cpp",
        nodes={
            "guard": PDGNode(
                id="guard",
                kind="if_cond",
                expression="ok",
                source_line=2,
            ),
            "write": PDGNode(
                id="write",
                kind="assign",
                expression="out->value = 1",
                source_line=3,
            ),
        },
        control_dep_edges=[],
    )
    from graph.pdg.models import ControlDepEdge
    pdg.control_dep_edges = [
        ControlDepEdge(source_id="guard", target_id="write"),
    ]
    pdg.__post_init__()

    facts, effects = extract_function_memory_states(pdg)

    assert facts[0].subject == "out.value"
    assert facts[0].modality == "may"
    assert facts[0].condition.render() == "ok"
    assert effects[0].kind == "initialize"


def test_format_domain_distinguishes_public_and_internal_sqlite_formats():
    assert check_format_domain('"value=%d"', SQLITE_PUBLIC_FORMAT).status == "holds"
    result = check_format_domain('"%S"', SQLITE_PUBLIC_FORMAT)
    assert result.status == "violated"
    assert result.directives[0].conversion == "S"


def test_api_contract_requires_literal_format_argument():
    contract = ApiContract(
        callee="mprintf",
        format_argument=0,
        format_policy=SQLITE_PUBLIC_FORMAT,
    )
    result = contract.check_format(["format_variable"])
    assert result is not None
    assert result.status == "unknown"
    assert default_registry().get("mprintf") is not None


def test_field_invariant_prover_detects_guarded_null_state():
    sdg = _sdg_with_nodes({
        "target": PDGNode(
            id="target",
            kind="assign",
            expression="s.buf = nullptr",
            source_line=2,
        ),
        "guard": PDGNode(
            id="guard",
            kind="assign",
            expression="s.ready = true",
            source_line=3,
        ),
    })
    proof = prove_field_implication(
        sdg,
        "s.ready",
        "s.buf",
        closed_world=True,
    )
    assert proof.status == "refuted"


class _FakeProvider:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.requests = []

    def send(self, request):
        self.requests.append(request)
        return LLMResponse(
            content=self.payload,
            model="fake",
            provider="fake",
            finish_reason="stop",
        )


def _semantic_context() -> SemanticContext:
    obligation = ProofObligation(
        obligation_id="O:1",
        kind="dereference_nonnull",
        subject="p",
        required=Expr.unary("nonnull", Expr.symbol("p")),
    )
    invariant = GlobalInvariant(
        invariant_id="I:1",
        kind="field_implication",
        scope=InvariantScope(kind="object_state", name="p"),
        predicate=Expr.unary("nonnull", Expr.symbol("p")),
        coverage=InvariantCoverage(status="proven"),
        confidence="proven",
    )
    return SemanticContext(
        report_id="report",
        scope=InvariantScope(kind="report_scope", name="sample"),
        invariants=[invariant],
        obligations=[obligation],
    )


def test_llm_semantic_solver_accepts_only_known_evidence():
    context = _semantic_context()
    provider = _FakeProvider(
        '{"obligations":[{"obligation_id":"O:1","status":"holds",'
        '"reason":"invariant","basis_ids":["I:1"],'
        '"missing_information":[]}],"missing_information":[]}'
    )
    solver = SemanticLLMSolver(provider)

    verdict = solver.solve(context)

    assert verdict.overall == "safe"
    assert verdict.obligations[0].status == "holds"
    assert verdict.obligations[0].basis_ids == ("I:1",)


def test_llm_semantic_solver_rejects_invented_basis_ids():
    context = _semantic_context()
    provider = _FakeProvider(
        '{"obligations":[{"obligation_id":"O:1","status":"violated",'
        '"reason":"invented","basis_ids":["DOES_NOT_EXIST"],'
        '"missing_information":[]}],"missing_information":[]}'
    )
    verdict = SemanticLLMSolver(provider).solve(context)

    assert verdict.overall == "unknown"
    assert verdict.obligations[0].status == "unknown"
