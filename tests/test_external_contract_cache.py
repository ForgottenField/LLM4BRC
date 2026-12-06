"""Tests for persistent Stage 4 external-callee contract caching."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from pipeline.callee_information import (
    CalleeInformation,
    CalleeInformationAudit,
)
from pipeline.external_contract_cache import ExternalCalleeContractCache
from pipeline.unknown_callee_contracts import (
    recover_unknown_callee_contracts,
)


class _Analyzer:
    _provider = object()

    def __init__(self, contracts):
        self.contracts = contracts
        self.calls = 0

    def _call_llm(self, system_prompt, prompt, max_tokens=None):
        del system_prompt, prompt, max_tokens
        self.calls += 1
        self._last_llm_response_metadata = {"finish_reason": "stop"}
        return json.dumps({"contracts": self.contracts})

    @staticmethod
    def _parse_json_response(raw, context):
        del context
        return json.loads(raw)


class _FailingAnalyzer:
    _provider = object()

    def _call_llm(self, system_prompt, prompt, max_tokens=None):
        del system_prompt, prompt, max_tokens
        raise AssertionError("cache hit must not call the LLM")


def _audit(
    *,
    caller: str = "aria2::net::checkAddrconfig",
    condition: str = "addr != htonl(INADDR_LOOPBACK)",
    actual_params: tuple[str, ...] = ("INADDR_LOOPBACK",),
    source_file: str = "",
    line: int = 1684,
) -> CalleeInformationAudit:
    return CalleeInformationAudit(
        callees=(
            CalleeInformation(
                callee_id="CI8",
                caller=caller,
                callee="htonl",
                resolved_callee="",
                file=source_file,
                line=line,
                mode="unknown_boundary",
                required_for_path=True,
                body_available=False,
                contract_available=False,
                explored=False,
                execution_certainty="must",
                actual_params=actual_params,
                condition_embedded=True,
                condition=condition,
                reason="callee body and contract are both unavailable",
            ),
        ),
        coverage={
            "required_callee_count": 1,
            "explored_callee_count": 0,
            "all_required_explored": False,
        },
    )


def _trace(
    *,
    caller: str = "aria2::net::checkAddrconfig",
    source_file: str = "",
    line: int = 1684,
    actual_params: tuple[str, ...] = ("INADDR_LOOPBACK",),
) -> SimpleNamespace:
    return SimpleNamespace(
        graph_expansion={
            "call_sites": [{
                "caller": caller,
                "callee": "htonl",
                "file": source_file,
                "line": line,
                "actual_params": list(actual_params),
                "status": "unresolved",
            }],
        },
    )


def _contract(
    *,
    return_expression: str = "network_byte_order(INADDR_LOOPBACK)",
) -> dict:
    return {
        "case_id": "UC1",
        "callee": "htonl",
        "contract_kind": "pure_function",
        "return_expression": return_expression,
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
        "reason": "The conversion is side-effect free.",
    }


def test_contract_is_written_then_reused_without_llm(tmp_path: Path) -> None:
    project = tmp_path / "aria2"
    project.mkdir()
    cache = ExternalCalleeContractCache(
        project,
        cache_dir=tmp_path / "cache",
        model="test-model",
    )
    analyzer = _Analyzer([_contract()])

    first = recover_unknown_callee_contracts(
        analyzer,
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
        contract_cache=cache,
    )

    assert analyzer.calls == 1
    assert len(first) == 1
    assert cache.stats.cache_hits == 0
    assert cache.stats.cache_misses == 1
    assert cache.stats.cache_writes == 1
    assert cache.stats.llm_calls == 1
    assert len(list(cache.cache_dir.glob("*.json"))) == 1

    replay_cache = ExternalCalleeContractCache(
        project,
        cache_dir=tmp_path / "cache",
        model="test-model",
    )
    second = recover_unknown_callee_contracts(
        _FailingAnalyzer(),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
        contract_cache=replay_cache,
    )

    assert len(second) == 1
    assert second[0].payload["return_expression"] == (
        "network_byte_order(INADDR_LOOPBACK)"
    )
    assert replay_cache.stats.cache_hits == 1
    assert replay_cache.stats.cache_misses == 0
    assert replay_cache.stats.cache_writes == 0
    assert replay_cache.stats.llm_calls == 0


def test_cache_hit_rebinds_contract_to_current_report_context(
    tmp_path: Path,
) -> None:
    project = tmp_path / "aria2"
    project.mkdir()
    cache_dir = tmp_path / "cache"
    first_cache = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="test-model",
    )
    recover_unknown_callee_contracts(
        _Analyzer([_contract()]),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
        contract_cache=first_cache,
    )

    second_caller = "aria2::net::configureAddress"
    replay_cache = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="test-model",
    )
    facts = recover_unknown_callee_contracts(
        _FailingAnalyzer(),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(
            caller=second_caller,
            condition="configured != htonl(INADDR_LOOPBACK)",
            line=1900,
        ),
        trace=_trace(caller=second_caller, line=1900),
        contract_cache=replay_cache,
    )

    assert len(facts) == 1
    assert facts[0].function_name == second_caller
    assert facts[0].line == 1900
    assert facts[0].condition == (
        "configured != htonl(INADDR_LOOPBACK)"
    )


def test_parameter_or_model_change_invalidates_cache(tmp_path: Path) -> None:
    project = tmp_path / "aria2"
    project.mkdir()
    cache_dir = tmp_path / "cache"
    cache = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="model-a",
    )
    recover_unknown_callee_contracts(
        _Analyzer([_contract()]),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
        contract_cache=cache,
    )

    changed_model = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="model-b",
    )
    model_analyzer = _Analyzer([
        _contract(return_expression="network_byte_order(value)"),
    ])
    recover_unknown_callee_contracts(
        model_analyzer,
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
        contract_cache=changed_model,
    )
    assert model_analyzer.calls == 1
    assert changed_model.stats.cache_misses == 1

    changed_args = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="model-a",
    )
    args_analyzer = _Analyzer([
        _contract(return_expression="network_byte_order(value)"),
    ])
    recover_unknown_callee_contracts(
        args_analyzer,
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(actual_params=("value",)),
        trace=_trace(actual_params=("value",)),
        contract_cache=changed_args,
    )
    assert args_analyzer.calls == 1
    assert changed_args.stats.cache_misses == 1


def test_compile_context_change_invalidates_cache(tmp_path: Path) -> None:
    project = tmp_path / "aria2"
    project.mkdir()
    source = project / "SocketCore.cc"
    source.write_text("int value = htonl(INADDR_LOOPBACK);\n")
    compile_db = tmp_path / "compile_commands.json"
    compile_db.write_text(json.dumps([{
        "directory": str(project),
        "file": str(source),
        "command": "c++ -DFEATURE_A -c SocketCore.cc -o build/a.o",
    }]))
    cache_dir = tmp_path / "cache"
    first_cache = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="test-model",
    )
    recover_unknown_callee_contracts(
        _Analyzer([_contract()]),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(source_file=str(source)),
        trace=_trace(source_file=str(source)),
        compile_commands=compile_db,
        contract_cache=first_cache,
    )

    compile_db.write_text(json.dumps([{
        "directory": str(project),
        "file": str(source),
        "command": "c++ -DFEATURE_B -c SocketCore.cc -o build/a.o",
    }]))
    second_cache = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="test-model",
    )
    analyzer = _Analyzer([_contract()])
    recover_unknown_callee_contracts(
        analyzer,
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(source_file=str(source)),
        trace=_trace(source_file=str(source)),
        compile_commands=compile_db,
        contract_cache=second_cache,
    )

    assert analyzer.calls == 1
    assert second_cache.stats.cache_misses == 1


def test_corrupt_and_invalid_contracts_are_not_reused(
    tmp_path: Path,
) -> None:
    project = tmp_path / "aria2"
    project.mkdir()
    cache_dir = tmp_path / "cache"
    cache = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="test-model",
    )
    recover_unknown_callee_contracts(
        _Analyzer([_contract()]),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
        contract_cache=cache,
    )
    entry = next(cache.cache_dir.glob("*.json"))
    entry.write_text("{not-json", encoding="utf-8")

    replay = ExternalCalleeContractCache(
        project,
        cache_dir=cache_dir,
        model="test-model",
    )
    analyzer = _Analyzer([_contract()])
    facts = recover_unknown_callee_contracts(
        analyzer,
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
        contract_cache=replay,
    )

    assert len(facts) == 1
    assert analyzer.calls == 1
    assert replay.stats.invalidations == 1
    assert replay.stats.cache_writes == 1

    invalid = _contract()
    invalid["side_effects"] = ["*destination = value"]
    invalid_cache = ExternalCalleeContractCache(
        project,
        cache_dir=tmp_path / "other-cache",
        model="test-model",
    )
    assert recover_unknown_callee_contracts(
        _Analyzer([invalid]),
        SimpleNamespace(metadata=SimpleNamespace()),
        _audit(),
        trace=_trace(),
        contract_cache=invalid_cache,
    ) == ()
    assert invalid_cache.stats.cache_writes == 0


def test_project_roots_have_isolated_cache_directories(tmp_path: Path) -> None:
    first = ExternalCalleeContractCache(
        tmp_path / "project-a",
        cache_dir=tmp_path / "cache",
    )
    second = ExternalCalleeContractCache(
        tmp_path / "project-b",
        cache_dir=tmp_path / "cache",
    )

    assert first.cache_dir != second.cache_dir
    assert first.cache_dir.parent.parent == second.cache_dir.parent.parent


def test_duplicate_call_sites_share_one_llm_case_and_are_all_instantiated(
    tmp_path: Path,
) -> None:
    project = tmp_path / "aria2"
    project.mkdir()
    first = CalleeInformation(
        callee_id="CI1",
        caller="aria2::net::first",
        callee="htonl",
        resolved_callee="",
        file="",
        line=10,
        mode="unknown_boundary",
        required_for_path=True,
        body_available=False,
        contract_available=False,
        explored=False,
        actual_params=("INADDR_LOOPBACK",),
        condition_embedded=True,
        condition="first != htonl(INADDR_LOOPBACK)",
    )
    second = CalleeInformation(
        callee_id="CI2",
        caller="aria2::net::second",
        callee="htonl",
        resolved_callee="",
        file="",
        line=20,
        mode="unknown_boundary",
        required_for_path=True,
        body_available=False,
        contract_available=False,
        explored=False,
        actual_params=("INADDR_LOOPBACK",),
        condition_embedded=True,
        condition="second != htonl(INADDR_LOOPBACK)",
    )
    audit = CalleeInformationAudit(
        callees=(first, second),
        coverage={
            "required_callee_count": 2,
            "explored_callee_count": 0,
            "all_required_explored": False,
        },
    )
    trace = SimpleNamespace(
        graph_expansion={
            "call_sites": [
                {
                    "caller": first.caller,
                    "callee": "htonl",
                    "line": 10,
                    "actual_params": ["INADDR_LOOPBACK"],
                },
                {
                    "caller": second.caller,
                    "callee": "htonl",
                    "line": 20,
                    "actual_params": ["INADDR_LOOPBACK"],
                },
            ],
        },
    )
    cache = ExternalCalleeContractCache(
        project,
        cache_dir=tmp_path / "cache",
        model="test-model",
    )
    analyzer = _Analyzer([_contract()])

    facts = recover_unknown_callee_contracts(
        analyzer,
        SimpleNamespace(metadata=SimpleNamespace()),
        audit,
        trace=trace,
        contract_cache=cache,
    )

    assert analyzer.calls == 1
    assert {fact.function_name for fact in facts} == {
        first.caller,
        second.caller,
    }
    assert cache.stats.cache_misses == 2
    assert cache.stats.llm_cases == 1
    assert cache.stats.cache_writes == 1
