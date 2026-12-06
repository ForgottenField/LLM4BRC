"""Tests for Stage 4 inferred external callee contracts."""

from __future__ import annotations

import json
from types import SimpleNamespace

from pipeline.callee_information import (
    CalleeInformation,
    CalleeInformationAudit,
)
from pipeline.execution_constraints import ConstraintRepresentation
from pipeline.semantic_constraints import SemanticConstraintRecovery
from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
)
from pipeline.semantic_facts import SemanticFact, SemanticFactSet
from pipeline.semantic_fact_ir import build_semantic_fact_ir
from pipeline.unknown_callee_contracts import (
    recover_unknown_callee_contracts,
)


class _Analyzer:
    _provider = object()

    def __init__(self, contracts):
        self.contracts = contracts

    def _call_llm(self, system_prompt, prompt, max_tokens=None):
        del system_prompt, prompt, max_tokens
        self._last_llm_response_metadata = {
            "finish_reason": "stop",
        }
        return json.dumps({"contracts": self.contracts})

    @staticmethod
    def _parse_json_response(raw, context):
        del context
        return json.loads(raw)


def _audit() -> CalleeInformationAudit:
    return CalleeInformationAudit(
        callees=(
            CalleeInformation(
                callee_id="CI8",
                caller="aria2::net::checkAddrconfig",
                callee="htonl",
                resolved_callee="",
                file="/tmp/SocketCore.cc",
                line=1684,
                mode="unknown_boundary",
                required_for_path=True,
                body_available=False,
                contract_available=False,
                explored=False,
                execution_certainty="must",
                actual_params=("INADDR_LOOPBACK",),
                condition_embedded=True,
                condition=(
                    "ad.in.sin_addr.s_addr != "
                    "htonl(INADDR_LOOPBACK)"
                ),
                reason="callee body and contract are both unavailable",
            ),
        ),
        coverage={
            "required_callee_count": 1,
            "explored_callee_count": 0,
            "all_required_explored": False,
        },
    )


def _trace() -> SimpleNamespace:
    return SimpleNamespace(
        graph_expansion={
            "call_sites": [{
                "caller": "aria2::net::checkAddrconfig",
                "callee": "htonl",
                "file": "/tmp/SocketCore.cc",
                "line": 1684,
                "actual_params": ["INADDR_LOOPBACK"],
                "status": "unresolved",
            }],
        },
    )


def _contract() -> dict:
    return {
        "case_id": "UC1",
        "callee": "htonl",
        "contract_kind": "pure_function",
        "return_expression": (
            "network_byte_order(INADDR_LOOPBACK)"
        ),
        "return_domain": "network-byte-order uint32",
        "preconditions": [],
        "memory_reads": ["INADDR_LOOPBACK"],
        "memory_writes": [],
        "side_effects": [],
        "purity": "pure",
        "platform_assumptions": [
            "platform byte order is supplied in the case",
        ],
        "certainty": "possible",
        "evidence_refs": ["UC1"],
        "reason": "The system byte-order conversion is side-effect free.",
    }


def test_unknown_condition_callee_contract_becomes_path_fact() -> None:
    facts = recover_unknown_callee_contracts(
        _Analyzer([_contract()]),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
    )

    assert len(facts) == 1
    fact = facts[0]
    assert fact.kind == "call_contract"
    assert fact.subject == "htonl"
    assert fact.payload["external_contract"] is True
    assert fact.payload["return_expression"] == (
        "network_byte_order(INADDR_LOOPBACK)"
    )
    assert fact.payload["path_guard_contract"] is True
    assert fact.payload["certainty"] == "possible"
    assert fact.provenance == "llm_candidate"


def test_pure_contract_with_side_effect_is_rejected() -> None:
    contract = _contract()
    contract["memory_writes"] = ["*destination"]

    facts = recover_unknown_callee_contracts(
        _Analyzer([contract]),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
    )

    assert facts == ()


def test_external_contract_fields_survive_contract_merge() -> None:
    inferred = recover_unknown_callee_contracts(
        _Analyzer([_contract()]),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
    )
    existing = SemanticFact(
        fact_id="LF1",
        kind="call_contract",
        subject="htonl",
        predicate="inputs=[];outputs=[]",
        expression="htonl(INADDR_LOOPBACK)",
        condition="",
        payload={
            "callee": "htonl",
            "inputs": [],
            "outputs": [],
            "candidate": True,
            "evidence_refs": ["OLD"],
        },
        function_name="aria2::net::checkAddrconfig",
        file="/tmp/SocketCore.cc",
        line=1684,
        provenance="llm_candidate",
        confidence="candidate",
    )
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(facts=(existing,)),
        constraints=(),
        prompt_text="",
        dependency_set=BugRelevantSemanticDependencySet(),
    )

    merged = recovery.with_additional_facts(inferred)
    contract = next(
        fact for fact in merged.fact_set.facts
        if fact.kind == "call_contract"
        and fact.subject == "htonl"
    )

    assert contract.payload["external_contract"] is True
    assert contract.payload["contract_kind"] == "pure_function"
    assert contract.payload["return_expression"] == (
        "network_byte_order(INADDR_LOOPBACK)"
    )
    assert contract.payload["path_guard_contract"] is True
    assert contract.payload["purity"] == "pure"
    fact_ir = build_semantic_fact_ir(
        ConstraintRepresentation(),
        merged,
    )
    inferred_ir = next(
        fact for fact in fact_ir.facts
        if fact.target == "htonl"
    )
    assert inferred_ir.certainty == "possible"
    assert inferred_ir.validation_status == "partially_verified"
