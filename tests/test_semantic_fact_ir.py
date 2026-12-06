"""Tests for the SSA-oriented semantic fact IR."""

from __future__ import annotations

import json
from types import SimpleNamespace

from pipeline.execution_constraints import (
    ConstraintRepresentation,
    PathConstraint,
    StateTransition,
)
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.path_constraint_ir import PathConstraintIRSet
from pipeline.semantic_constraints import SemanticConstraintRecovery
from pipeline.semantic_dependencies import BugRelevantSemanticDependencySet
from pipeline.semantic_fact_ir import (
    _facts_from_configured_callees,
    _facts_from_reported_output_returns,
    build_semantic_fact_ir,
    instantiate_semantic_facts_for_path,
)
from pipeline.semantic_facts import SemanticFact, SemanticFactSet
from pipeline.trace_path import ExecutedCodeRegion, TraceAnchor, TraceExecution


def _recovery(*facts: SemanticFact) -> SemanticConstraintRecovery:
    return SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(facts=facts),
        constraints=(),
        prompt_text="",
        dependency_set=BugRelevantSemanticDependencySet(),
    )


def test_reported_return_without_write_becomes_output_contract() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(
            TraceAnchor(
                event_number=59,
                event_kind="call",
                file="src/filter.cpp",
                local_file="/repo/src/filter.cpp",
                line=492,
                description="Calling 'GetRange'",
                callee="CGUIDialogMediaFilter::GetRange",
                function_name="InitializeSettings",
                code="GetRange(filter, min, interval, max);",
            ),
            TraceAnchor(
                event_number=61,
                event_kind="return",
                file="src/filter.cpp",
                local_file="/repo/src/filter.cpp",
                line=852,
                description="Returning without writing to 'min'",
                function_name="CGUIDialogMediaFilter::GetRange",
            ),
        ),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    facts = _facts_from_reported_output_returns(trace)

    assert len(facts) == 1
    assert facts[0].effect_type == "function_call_contract"
    assert facts[0].function_name == "CGUIDialogMediaFilter::GetRange"
    assert facts[0].target == "min"
    assert facts[0].metadata["outputs_not_written"] == ["min"]
    assert facts[0].metadata["call_line"] == 492


def test_configured_callee_contract_honors_ndebug(tmp_path) -> None:
    source = tmp_path / "jemalloc_preamble.h"
    source.write_text(
        "static void jemalloc_abort() {\n"
        "#ifdef DEBUG\n"
        "  abort();\n"
        "#endif\n"
        "}\n",
        encoding="utf-8",
    )
    caller = tmp_path / "tsd.cpp"
    caller.write_text("void caller() { jemalloc_abort(); }\n", encoding="utf-8")
    compile_commands = tmp_path / "compile_commands.json"
    compile_commands.write_text(
        json.dumps([{
            "file": str(caller),
            "arguments": ["clang++", "-D", "NDEBUG", str(caller)],
        }]),
        encoding="utf-8",
    )
    target = FunctionTarget(
        function_id="abort",
        qualified_name="duckdb_jemalloc::jemalloc_abort",
        local_file=str(source),
        start_line=1,
        end_line=5,
        view="configured",
        source_lines=tuple(source.read_text().splitlines()),
    )
    catalog = FunctionCatalog(targets={"abort": target})
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(),
        regions=(
            ExecutedCodeRegion(
                file=str(caller),
                function_name="duckdb_jemalloc::tsd_boot1",
                function_id="caller",
                start_line=125,
                end_line=133,
                reachable_lines=(129,),
                pruned_lines=(),
                code={129: "jemalloc_abort();"},
            ),
        ),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    facts = _facts_from_configured_callees(
        trace,
        catalog,
        str(compile_commands),
    )

    assert len(facts) == 1
    assert facts[0].effect_type == "function_call_contract"
    assert facts[0].metadata["noreturn"] is False
    assert "NDEBUG" in facts[0].metadata["active_defines"]


def test_constructor_initializer_becomes_definite_state_assignment() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="S1",
                function_name="TextFormat::Parser::Parser",
                file="text_format.cc",
                line=1600,
                node_id="initializer",
                block_id=0,
                kind="call",
                subject="recursion_limit_",
                value="recursion_limit_(std::numeric_limits<int>::max())",
                expression="recursion_limit_(std::numeric_limits<int>::max())",
            ),
        ],
    )

    memory_effect = SemanticFact(
        fact_id="NF9",
        kind="memory_effect",
        subject="recursion_limit_",
        predicate="may_write(recursion_limit_)",
        expression="recursion_limit_(std::numeric_limits<int>::max())",
        payload={"effect": "may_write_through_call"},
        function_name="TextFormat::Parser::Parser",
        file="text_format.cc",
        line=1600,
        dependency_node_ids=("initializer",),
        provenance="dependency",
        confidence="syntactic",
    )

    result = build_semantic_fact_ir(
        representation,
        _recovery(memory_effect),
    )

    assert len(result.facts) == 1
    fact = result.facts[0]
    assert fact.effect_type == "value_assignment"
    assert fact.target == "this.recursion_limit_"
    assert fact.expression == "std::numeric_limits<int>::max()"
    assert fact.evidence_type == "ast_constructor_initializer"
    assert fact.certainty == "definite"
    assert fact.post_state == "this.recursion_limit_1"
    assert any(
        item["reason"] == "superseded by definite assignment"
        for item in result.rejected
    )


def test_trivial_temporal_fact_is_rejected() -> None:
    temporal = SemanticFact(
        fact_id="NF1",
        kind="temporal",
        subject="input",
        predicate="precedes(branch,branch)",
        expression="input.size() > 0 before input.size() > 0",
        payload={"before": "branch", "after": "branch"},
        function_name="f",
        file="f.cc",
        line=10,
        dependency_node_ids=("branch",),
    )

    result = build_semantic_fact_ir(
        ConstraintRepresentation(),
        _recovery(temporal),
    )

    assert result.facts == ()
    assert result.rejected[0]["reason"] == "trivial temporal self ordering"


def test_path_instantiation_rejects_inactive_function() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="S1",
                function_name="caller",
                file="f.cc",
                line=10,
                node_id="write",
                block_id=0,
                kind="write",
                subject="x",
                value="1",
                expression="x = 1",
            ),
        ],
    )
    facts = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts

    active, rejected = instantiate_semantic_facts_for_path(
        facts,
        selection_id="S5-P1",
        witness_blocks_by_function={"callee": (0, 1)},
        witness_outcomes={},
    )

    assert active == ()
    assert rejected[0]["reason"] == "fact function is absent from selected path"


def test_path_instantiation_accepts_function_from_report_trace_context() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="S1",
                function_name="caller",
                file="f.cc",
                line=10,
                node_id="write",
                block_id=0,
                kind="write",
                subject="x",
                value="1",
                expression="x = 1",
            ),
        ],
    )
    facts = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts

    active, rejected = instantiate_semantic_facts_for_path(
        facts,
        selection_id="S5-P1",
        witness_blocks_by_function={"callee": (0, 1)},
        witness_outcomes={},
        context_functions=("caller",),
    )

    assert rejected == ()
    assert active[0]["function_name"] == "caller"


def test_path_instantiation_rejects_inactive_cfg_block() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="S1",
                function_name="caller",
                file="f.cc",
                line=12,
                node_id="write",
                block_id=2,
                kind="write",
                subject="x",
                value="1",
                expression="x = 1",
            ),
        ],
    )
    facts = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts

    active, rejected = instantiate_semantic_facts_for_path(
        facts,
        selection_id="S5-P1",
        witness_blocks_by_function={"caller": (0, 1)},
        witness_line_status_by_function={
            "caller": {
                11: True,
                12: False,
            },
        },
        witness_outcomes={},
    )

    assert active == ()
    assert rejected[0]["reason"] == "fact block is absent from selected path"


def test_facts_after_trace_cutoff_and_unreturned_call_are_rejected() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="before",
                function_name="caller",
                file="f.cc",
                line=9,
                node_id="before",
                block_id=0,
                kind="write",
                subject="x",
                value="1",
                expression="x = 1",
                region_index=0,
            ),
            StateTransition(
                transition_id="after-call",
                function_name="caller",
                file="f.cc",
                line=10,
                node_id="return",
                block_id=1,
                kind="return",
                subject="return",
                value="false",
                expression="return false;",
                region_index=0,
            ),
            StateTransition(
                transition_id="after-cutoff",
                function_name="caller",
                file="f.cc",
                line=11,
                node_id="call",
                block_id=2,
                kind="call",
                subject="call:after",
                value="after()",
                expression="after()",
                region_index=0,
            ),
            StateTransition(
                transition_id="same-tail-call",
                function_name="Inner::caller",
                file="f.cc",
                line=20,
                node_id="call",
                block_id=0,
                kind="call",
                subject="call:next",
                value=";",
                expression=";",
                region_index=1,
            ),
        ],
    )
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(),
        regions=(
            ExecutedCodeRegion(
                file="f.cc",
                function_name="caller",
                function_id="caller-id",
                start_line=1,
                end_line=20,
                reachable_lines=(9, 10, 11),
                pruned_lines=(),
                code={9: "x = 1;", 10: "DO(checked());", 11: "after();"},
                reachable_blocks=(0, 1, 2),
                block_order=(0, 1, 2),
                trace_end_line=10,
            ),
            ExecutedCodeRegion(
                file="f.cc",
                function_name="Inner::caller",
                function_id="inner-caller-id",
                start_line=20,
                end_line=20,
                reachable_lines=(20,),
                pruned_lines=(),
                code={20: "next();"},
                reachable_blocks=(0,),
                block_order=(0,),
                trace_end_line=20,
            ),
        ),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
        connectivity={
            "anchor_links": [
                {
                    "kind": "call_transition",
                    "source_function": "caller",
                    "target_function": "checked",
                    "source_event": 1,
                    "target_event": 2,
                    "source_line": 10,
                },
                {
                    "kind": "call_transition",
                    "source_function": "Inner::caller",
                    "target_function": "next",
                    "source_event": 3,
                    "target_event": 4,
                    "source_line": 20,
                },
            ],
            "call_candidates": [
                {
                    "candidate_id": "C-NEXT",
                    "caller": "Inner::caller",
                    "callee": "next",
                    "line": 20,
                    "pdg_node_id": "call",
                    "actual_params": ["arg"],
                    "status": "accepted",
                    "execution_certainty": "reported",
                },
            ],
        },
    )

    result = build_semantic_fact_ir(
        representation,
        _recovery(),
        trace=trace,
    )

    assert {
        (fact.target, fact.expression) for fact in result.facts
    } == {
        ("x", "1"),
        ("next", "next(arg)"),
    }
    reasons = {item["fact_id"]: item["reason"] for item in result.rejected}
    assert reasons["after-call"] == "state transition follows a call that did not return"
    assert reasons["after-cutoff"] == "state transition is after the report trace cutoff"


def test_branch_predicate_and_member_call_have_semantic_shapes() -> None:
    representation = ConstraintRepresentation(
        path_constraints=[
            PathConstraint(
                constraint_id="P1",
                source="report_anchor",
                event_numbers=(1,),
                function_name="f",
                function_id="fn",
                file="f.cc",
                line=10,
                node_id="branch",
                control_block=0,
                condition="input.size() > 1",
                operator="==",
                value="true",
                status="resolved",
                enforceable=True,
            ),
        ],
        state_transitions=[
            StateTransition(
                transition_id="predicate",
                function_name="f",
                file="f.cc",
                line=10,
                node_id="branch",
                block_id=0,
                kind="call",
                subject="input",
                value="input.size() > 1",
                expression="input.size() > 1",
                region_index=0,
            ),
            StateTransition(
                transition_id="member-call",
                function_name="f",
                file="f.cc",
                line=12,
                node_id="call",
                block_id=1,
                kind="call",
                subject="error_collector",
                value='error_collector->AddError(-1, 0, StrCat("x"));',
                expression='error_collector->AddError(-1, 0, StrCat("x"));',
                region_index=0,
            ),
        ],
    )

    result = build_semantic_fact_ir(representation, _recovery())
    by_source = {fact.source_fact_ids[0]: fact for fact in result.facts}

    predicate = by_source["predicate"]
    assert predicate.effect_type == "value_constraint"
    assert predicate.target == "input.size()"
    assert predicate.guard == "P1"

    call = by_source["member-call"]
    assert call.effect_type == "function_call"
    assert call.target == "error_collector->AddError"
    assert call.metadata["actual_params"] == [
        "-1",
        "0",
        'StrCat("x")',
    ]


def test_ssa_versions_do_not_pollute_temporal_facts() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="S1",
                function_name="f",
                file="f.cc",
                line=1,
                node_id="w1",
                block_id=0,
                kind="write",
                subject="x",
                value="1",
                expression="x = 1",
            ),
            StateTransition(
                transition_id="S2",
                function_name="f",
                file="f.cc",
                line=2,
                node_id="w2",
                block_id=0,
                kind="write",
                subject="x",
                value="2",
                expression="x = 2",
            ),
        ],
    )
    temporal = SemanticFact(
        fact_id="T1",
        kind="temporal",
        subject="x",
        predicate="precedes(w1,w2)",
        expression="x = 1 before x = 2",
        payload={},
        function_name="f",
        file="f.cc",
        line=2,
        dependency_node_ids=("w1", "w2"),
    )

    result = build_semantic_fact_ir(
        representation,
        _recovery(temporal),
    )

    assignments = [
        fact for fact in result.facts
        if fact.effect_type == "value_assignment"
    ]
    assert [fact.post_state for fact in assignments] == ["x_1", "x_2"]
    assert assignments[0].pre_state is None
    assert assignments[1].pre_state == "x_1"
    temporal_fact = next(
        fact for fact in result.facts
        if fact.effect_type == "temporal_order"
    )
    assert temporal_fact.pre_state is None
    assert temporal_fact.post_state is None


def test_ssa_order_follows_execution_not_function_name() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="S1",
                function_name="caller",
                file="f.cc",
                line=20,
                node_id="decl",
                block_id=0,
                kind="write",
                subject="filter_type",
                value="BlockFilterType filter_type",
                expression="BlockFilterType filter_type;",
                sequence_index=2,
            ),
            StateTransition(
                transition_id="S2",
                function_name="callee",
                file="f.cc",
                line=10,
                node_id="write",
                block_id=0,
                kind="write",
                subject="filter_type",
                value="VALUE",
                expression="filter_type = VALUE;",
                sequence_index=3,
            ),
        ],
    )

    result = build_semantic_fact_ir(representation, None)
    assignments = [
        fact for fact in result.facts
        if fact.effect_type == "value_assignment"
        and fact.target == "filter_type"
    ]

    assert [fact.expression for fact in assignments] == [
        "BlockFilterType filter_type",
        "VALUE",
    ]


def test_unproven_may_write_becomes_call_and_member_contract_is_qualified() -> None:
    may_write = SemanticFact(
        fact_id="NF-WRITE",
        kind="memory_effect",
        subject="input",
        predicate="may_write(input)",
        expression=(
            "io::ArrayInputStream input_stream("
            "input.data(), input.size());"
        ),
        payload={"effect": "may_write_through_call"},
        function_name="Parser::ParseFromString",
        file="f.cc",
        line=20,
        dependency_node_ids=("call",),
        provenance="dependency",
        confidence="syntactic",
    )
    contract = SemanticFact(
        fact_id="NF-CONTRACT",
        kind="call_contract",
        subject="TextFormat::Parse",
        predicate="calls(TextFormat::Parse)",
        expression="return Parse(&input_stream, output);",
        payload={"callee": "TextFormat::Parse", "inputs": ["input", "output"]},
        function_name="TextFormat::Parser::ParseFromString",
        file="f.cc",
        line=21,
        dependency_node_ids=("call",),
        provenance="dependency",
        confidence="summary",
    )

    result = build_semantic_fact_ir(
        ConstraintRepresentation(),
        _recovery(may_write, contract),
    )
    by_id = {fact.source_fact_ids[0]: fact for fact in result.facts}

    converted = by_id["NF-WRITE"]
    assert converted.effect_type == "function_call"
    assert converted.target == "io::ArrayInputStream"
    assert converted.metadata["original_effect_type"] == "memory_effect"
    assert by_id["NF-CONTRACT"].target == "TextFormat::Parser::Parse"


def test_memcpy_records_explicit_memory_reads_and_write() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="copy",
                function_name="copy_address",
                file="address.cc",
                line=12,
                node_id="memcpy",
                block_id=0,
                kind="call",
                subject="memcpy",
                value="memcpy(&ad.storage, ifa->ifa_addr, addrlen)",
                expression="memcpy(&ad.storage, ifa->ifa_addr, addrlen)",
            ),
        ],
    )

    fact = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts[0]

    assert fact.effect_type == "memory_effect"
    assert fact.target == "ad.storage"
    assert fact.memory_access == "read_write"
    assert fact.memory_reads == ("ifa->ifa_addr", "addrlen")
    assert fact.memory_writes == ("ad.storage",)
    assert fact.memory_state == "partially_defined"
    assert {
        (
            access.operation,
            access.target,
            access.length,
        )
        for access in fact.memory_accesses
    } == {
        ("write", "ad.storage", "addrlen"),
        ("read", "ifa->ifa_addr", "addrlen"),
        ("read", "addrlen", ""),
    }
    assert fact.to_dict()["memory_writes"] == ["ad.storage"]


def test_uninitialized_declaration_records_memory_state() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="decl",
                function_name="check",
                file="check.cc",
                line=5,
                node_id="decl",
                block_id=0,
                kind="write",
                subject="ad",
                value="sockaddr_union ad",
                expression="sockaddr_union ad;",
            ),
        ],
    )

    fact = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts[0]

    assert fact.effect_type == "value_assignment"
    assert fact.memory_access == "none"
    assert fact.memory_state == "uninitialized"
    assert fact.memory_reads == ()
    assert fact.memory_writes == ()


def test_branch_predicate_records_memory_reads() -> None:
    representation = ConstraintRepresentation(
        path_constraints=[
            PathConstraint(
                constraint_id="P1",
                source="report_anchor",
                event_numbers=(1,),
                function_name="check",
                function_id="fn",
                file="check.cc",
                line=8,
                node_id="branch",
                control_block=0,
                condition=(
                    "ad.in.sin_addr.s_addr != htonl(INADDR_LOOPBACK)"
                ),
                operator="==",
                value="true",
                status="resolved",
                enforceable=True,
            ),
        ],
        state_transitions=[
            StateTransition(
                transition_id="predicate",
                function_name="check",
                file="check.cc",
                line=8,
                node_id="branch",
                block_id=0,
                kind="call",
                subject="ad",
                value="ad.in.sin_addr.s_addr != htonl(INADDR_LOOPBACK)",
                expression=(
                    "ad.in.sin_addr.s_addr != htonl(INADDR_LOOPBACK)"
                ),
                region_index=0,
            ),
        ],
    )

    fact = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts[0]

    assert fact.effect_type == "value_constraint"
    assert fact.memory_access == "read"
    assert fact.memory_reads == ("ad.in.sin_addr.s_addr",)
    assert fact.memory_writes == ()


def test_member_call_records_receiver_as_memory_read() -> None:
    representation = ConstraintRepresentation(
        path_constraints=[
            PathConstraint(
                constraint_id="P1",
                source="report_anchor",
                event_numbers=(1,),
                function_name="check",
                function_id="fn",
                file="check.cc",
                line=4,
                node_id="branch",
                control_block=0,
                condition="logger->levelEnabled(Logger::A2_INFO)",
                operator="==",
                value="false",
                status="resolved",
                enforceable=True,
            ),
        ],
        state_transitions=[
            StateTransition(
                transition_id="predicate",
                function_name="check",
                file="check.cc",
                line=4,
                node_id="branch",
                block_id=0,
                kind="call",
                subject="logger",
                value="logger->levelEnabled(Logger::A2_INFO)",
                expression="logger->levelEnabled(Logger::A2_INFO)",
                region_index=0,
            ),
        ],
    )

    fact = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts[0]

    assert fact.effect_type == "value_constraint"
    assert fact.target == "logger->levelEnabled(Logger::A2_INFO)"
    assert fact.memory_reads == ("logger",)


def test_output_parameter_call_records_both_written_locations() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="getifaddrs",
                function_name="check",
                file="check.cc",
                line=4,
                node_id="call",
                block_id=0,
                kind="call",
                subject="getifaddrs",
                value="rv = getifaddrs(&ifaddr)",
                expression="rv = getifaddrs(&ifaddr)",
            ),
        ],
    )

    fact = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts[0]

    assert fact.effect_type == "memory_effect"
    assert fact.memory_writes == ("ifaddr", "rv")
    assert fact.memory_state == "partially_defined"


def test_assignment_uses_full_source_expression_for_memory_reads() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="ifa",
                function_name="check",
                file="check.cc",
                line=4,
                node_id="assign",
                block_id=0,
                kind="write",
                subject="ifa",
                value="ifaddr",
                expression="ifaddrs* ifa = ifaddr;",
            ),
        ],
    )

    fact = build_semantic_fact_ir(
        representation,
        _recovery(),
    ).facts[0]

    assert fact.memory_access == "read_write"
    assert fact.memory_reads == ("ifaddr",)
    assert fact.memory_writes == ("ifa",)
    assert fact.memory_accesses[1].expression == "ifaddrs* ifa = ifaddr;"


def test_non_lvalue_case_block_assignment_is_rejected() -> None:
    representation = ConstraintRepresentation(
        state_transitions=[
            StateTransition(
                transition_id="case",
                function_name="check",
                file="check.cc",
                line=10,
                node_id="case",
                block_id=0,
                kind="write",
                subject=(
                    "case AF_INET: { addrlen = sizeof(sockaddr_in); "
                    "memcpy(&ad.storage, ifa->ifa_addr, addrlen); }"
                ),
                value=(
                    "sizeof(sockaddr_in); memcpy("
                    "&ad.storage, ifa->ifa_addr, addrlen);"
                ),
                expression=(
                    "case AF_INET: { addrlen = sizeof(sockaddr_in); "
                    "memcpy(&ad.storage, ifa->ifa_addr, addrlen); }"
                ),
            ),
        ],
    )

    result = build_semantic_fact_ir(
        representation,
        _recovery(),
    )

    assert result.facts == ()
    assert result.rejected[0]["reason"] == "non-lvalue state target"


def test_descriptive_memory_state_is_canonicalized() -> None:
    memory_effect = SemanticFact(
        fact_id="LLM-MEMORY",
        kind="memory_effect",
        subject="destination",
        predicate="copy writes destination",
        expression="copy_bytes(destination, source, count)",
        payload={
            "callee": "copy_bytes",
            "memory_access": "read_write",
            "memory_reads": ["source", "count"],
            "memory_writes": ["destination"],
            "memory_state": (
                "destination receives only count bytes from source; "
                "the remainder may remain unchanged"
            ),
        },
        function_name="copy",
        file="copy.cc",
        line=8,
        dependency_node_ids=("copy",),
        provenance="llm_candidate",
        confidence="candidate",
    )

    fact = build_semantic_fact_ir(
        ConstraintRepresentation(),
        _recovery(memory_effect),
    ).facts[0]

    assert fact.memory_state == "partially_defined"
    assert fact.memory_access == "read_write"


def test_candidate_memory_effect_uses_state_target_not_expression() -> None:
    memory_effect = SemanticFact(
        fact_id="LLM-MEMORY-TARGET",
        kind="memory_effect",
        subject="copy_bytes(destination, source, count)",
        predicate="copy writes destination",
        expression="copy_bytes(destination, source, count)",
        payload={
            "callee": "copy_bytes",
            "memory_access": "read_write",
            "memory_reads": ["source", "count"],
            "memory_writes": ["destination"],
            "memory_accesses": [
                {
                    "operation": "write",
                    "target": "destination",
                    "source": "source",
                    "length": "count",
                    "certainty": "certain",
                },
                {
                    "operation": "read",
                    "target": "source",
                    "source": "",
                    "length": "count",
                    "certainty": "certain",
                },
            ],
        },
        function_name="copy",
        file="copy.cc",
        line=8,
        dependency_node_ids=("copy",),
        provenance="llm_candidate",
        confidence="candidate",
    )

    fact = build_semantic_fact_ir(
        ConstraintRepresentation(),
        _recovery(memory_effect),
    ).facts[0]

    assert fact.target == "destination"
    assert fact.memory_access in {"write", "read_write"}


def test_folded_condition_call_contract_becomes_path_fact() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
        graph_expansion={
            "call_sites": [{
                "caller": "configure",
                "callee": "net::getIPv4AddrConfigured",
                "resolved_function": (
                    "aria2::net::getIPv4AddrConfigured"
                ),
                "file": "AsyncNameResolverMan.cc",
                "line": 216,
                "status": "folded_contract",
                "depth": 0,
            }],
        },
    )
    path_constraints = PathConstraintIRSet(path_constraints=(
        PathConstraint(
            constraint_id="P1",
            source="report_anchor",
            event_numbers=(3,),
            function_name="configure",
            function_id="fn",
            file="AsyncNameResolverMan.cc",
            line=216,
            node_id="condition",
            control_block=0,
            condition="!net::getIPv4AddrConfigured()",
            operator="==",
            value="true",
            status="resolved",
            enforceable=True,
        ),
    ))
    contract = SimpleNamespace(
        contract_id="C:getIPv4AddrConfigured",
        function="aria2::net::getIPv4AddrConfigured",
        exits=(SimpleNamespace(
            exit_kind="return",
            guard=None,
            effects=(),
            return_expr="return ipv4AddrConfigured;",
        ),),
        evidence=(SimpleNamespace(source={
            "file": "SocketCore.cc",
            "line": 1722,
        }),),
        evidence_ids=("EV:return:ipv4",),
    )
    context = SimpleNamespace(contracts=(contract,))

    result = build_semantic_fact_ir(
        ConstraintRepresentation(),
        _recovery(),
        trace=trace,
        path_constraint_ir=path_constraints,
        semantic_context=context,
    )

    fact = next(
        item for item in result.facts
        if item.evidence_type == "folded_condition_call_contract"
    )
    assert fact.effect_type == "function_return"
    assert fact.target == "aria2::net::getIPv4AddrConfigured"
    assert fact.expression == "ipv4AddrConfigured"
    assert fact.guard == "P1"
    assert fact.function_name == "configure"
    assert fact.line == 216
    assert fact.metadata["path_guard_contract"] is True
    assert fact.source_location == "SocketCore.cc:1722"
