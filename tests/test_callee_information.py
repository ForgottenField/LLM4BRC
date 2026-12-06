"""Tests for unified callee-information mode auditing."""

from __future__ import annotations

from types import SimpleNamespace

from pipeline.callee_information import (
    CALLEE_INFORMATION_MODES,
    build_callee_information_audit,
)


def test_callee_information_covers_all_modes_and_reports_gaps() -> None:
    trace = SimpleNamespace(
        regions=(
            SimpleNamespace(function_name="root"),
            SimpleNamespace(function_name="aria2::expanded"),
        ),
        graph_expansion={
            "call_sites": [
                {
                    "caller": "root",
                    "callee": "expanded",
                    "resolved_function": "aria2::expanded",
                    "file": "root.cc",
                    "line": 10,
                    "status": "expanded",
                },
                {
                    "caller": "root",
                    "callee": "getter",
                    "resolved_function": "aria2::getter",
                    "file": "root.cc",
                    "line": 11,
                    "status": "folded_contract",
                },
                {
                    "caller": "root",
                    "callee": "malloc",
                    "resolved_function": "",
                    "file": "root.cc",
                    "line": 12,
                    "status": "external_skipped",
                },
                {
                    "caller": "root",
                    "callee": "unknown_external",
                    "resolved_function": "",
                    "file": "root.cc",
                    "line": 13,
                    "status": "external_skipped",
                },
                {
                    "caller": "root",
                    "callee": "missing_internal",
                    "resolved_function": "aria2::missing_internal",
                    "file": "root.cc",
                    "line": 14,
                    "status": "graph_unavailable",
                },
            ],
        },
    )
    semantic_context = SimpleNamespace(contracts=(
        SimpleNamespace(
            contract_id="C:getter",
            function="aria2::getter",
        ),
    ))
    candidates = (
        {
            "caller": "root",
            "line": 11,
            "callee": "getter",
            "execution_certainty": "must",
            "report_events": [3],
        },
    )

    audit = build_callee_information_audit(
        trace,
        semantic_context,
        call_candidates=candidates,
    )

    assert {
        item.mode for item in audit.callees
    } == set(CALLEE_INFORMATION_MODES)
    assert audit.coverage["required_callee_count"] == 5
    assert audit.coverage["explored_callee_count"] == 3
    assert audit.coverage["unexplored_callee_count"] == 2
    assert not audit.coverage["all_required_explored"]
    assert audit.coverage["unexplored_by_mode"] == {
        "unknown_boundary": 1,
        "missing_body": 1,
    }
    getter = next(
        item for item in audit.callees
        if item.callee == "getter"
    )
    assert getter.mode == "folded_contract"
    assert getter.contract_available
    assert getter.explored
    assert getter.execution_certainty == "must"
    assert getter.evidence == ("3",)
    malloc = next(
        item for item in audit.callees
        if item.callee == "malloc"
    )
    assert malloc.mode == "external_contract"
    assert malloc.explored


def test_extracted_semantic_fact_counts_as_external_contract() -> None:
    trace = SimpleNamespace(
        regions=(SimpleNamespace(function_name="root"),),
        graph_expansion={
            "call_sites": [{
                "caller": "root",
                "callee": "copy_bytes",
                "resolved_function": "",
                "file": "root.cc",
                "line": 12,
                "status": "external_skipped",
            }],
        },
    )
    semantic_fact = SimpleNamespace(
        id="SF_012",
        function_name="root",
        line=12,
        effect_type="memory_effect",
        target="destination",
        expression="copy_bytes(destination, source, count)",
        source_fact_ids=("T12",),
        metadata={"callee": "copy_bytes"},
    )

    audit = build_callee_information_audit(
        trace,
        semantic_facts=(semantic_fact,),
    )

    record = audit.callees[0]
    assert record.mode == "external_contract"
    assert record.contract_available
    assert record.explored
    assert record.contract_id == "SF_012"
    assert record.evidence == ("T12",)
    assert audit.coverage["all_required_explored"]
