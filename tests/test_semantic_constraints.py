"""Tests for Stage 5 semantic-constraint recovery."""

from __future__ import annotations

from types import SimpleNamespace

from pipeline.path_constraint_ir import PathConstraintIRSet
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.semantic_constraints import (
    _container_state_effects,
    _constant_return_contracts,
    _early_exit_guards,
    _numeric_bounds,
    _object_invariant_facts,
    _pointer_variables,
    _simple_call_effects,
    _switch_domains,
    recover_semantic_constraints,
)
from pipeline.trace_path import ExecutedCodeRegion, TraceExecution
from tree_sitter_backend.models import (
    BasicBlock,
    CFGEdge,
    FunctionGraph,
    GraphNode,
)


def _target(
    function_id: str,
    name: str,
    source: str,
) -> FunctionTarget:
    lines = source.splitlines()
    return FunctionTarget(
        function_id=function_id,
        qualified_name=name,
        local_file="src/target.cpp",
        start_line=1,
        end_line=len(lines),
        view="configured",
        source_lines=tuple(lines),
    )


def test_recovery_builds_typed_summaries_from_trace_scope() -> None:
    path_source = "\n".join([
        "void entry(int mode, int n, Obj* out, bool enabled) {",
        '  if (mode == fourcc("AAAA") || mode == fourcc("BBBB")) {',
        "    if (n <= 4) {",
        "      if (out == nullptr) { return; }",
        "      switch (mode) { case 1: break; case 2: break; }",
        "      if (enabled) { obj_ = new Obj(); } "
        "else { obj_ = nullptr; }",
        "    }",
        "  }",
        "}",
    ])
    dependency_source = "\n".join([
        "void helper(int* ptr) {",
        "  if (ptr != nullptr) { *ptr = 1; }",
        "}",
    ])
    unrelated_source = "void unrelated(int value) { if (value > 10) {} }"
    catalog = FunctionCatalog(targets={
        "fn-entry": _target("fn-entry", "entry", path_source),
        "fn-helper": _target("fn-helper", "helper", dependency_source),
        "fn-other": _target("fn-other", "unrelated", unrelated_source),
    })
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(),
        regions=(
            ExecutedCodeRegion(
                file="src/target.cpp",
                function_name="entry",
                function_id="fn-entry",
                start_line=1,
                end_line=9,
                reachable_lines=(1, 2, 3, 4, 5, 6, 7, 8, 9),
                pruned_lines=(),
                code={},
            ),
        ),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )
    critical = SimpleNamespace(
        dependency_functions=("helper",),
        execution_regions=(),
        graph_expansion=None,
    )
    parsed = SimpleNamespace(
        metadata=SimpleNamespace(function_name="entry"),
    )

    recovery = recover_semantic_constraints(
        parsed,
        ".",
        trace_execution=trace,
        critical_analysis=critical,
            path_constraint_ir=PathConstraintIRSet(),
        function_catalog=catalog,
        sdg=None,
    )

    assert {item.function_name for item in recovery.scope} == {
        "entry",
        "helper",
    }
    assert {item.kind for item in recovery.constraints} >= {
        "finite_domain",
        "numeric_bound",
        "nullability",
        "state_implication",
    }
    assert {fact.kind for fact in recovery.fact_set.facts} >= {
        "value_domain",
        "numeric_relation",
        "nullability",
        "implication",
    }
    assert all(
        constraint.fact_ids for constraint in recovery.constraints
    )
    finite = [
        item for item in recovery.constraints
        if item.kind == "finite_domain"
    ]
    assert any(
        'fourcc("AAAA")' in " ".join(item.summary["domain"])
        for item in finite
    )
    assert any(
        item.kind == "finite_domain"
        and item.summary["source"] == "switch"
        for item in finite
    )
    implication = next(
        item for item in recovery.constraints
        if item.kind == "state_implication"
    )
    assert implication.subject == "obj_"
    assert implication.summary["state"] == "non_null"
    assert implication.path_related is True
    assert "Recovered Semantic Constraints" in recovery.prompt_text
    assert "finite_domain(mode)" in recovery.prompt_text


def test_recovery_reports_counts_without_function_caps() -> None:
    source = "\n".join([
        "void f(int value) {",
        "  if (value < 1) {}",
        "  if (value < 2) {}",
        "  if (value < 3) {}",
        "}",
    ])
    catalog = FunctionCatalog(targets={
        "fn": _target("fn", "f", source),
    })
    parsed = SimpleNamespace(
        metadata=SimpleNamespace(function_name="f"),
    )

    recovery = recover_semantic_constraints(
        parsed,
        ".",
        trace_execution=None,
        critical_analysis=None,
            path_constraint_ir=PathConstraintIRSet(),
        function_catalog=catalog,
        sdg=None,
    )

    assert len(recovery.summaries) == 1
    assert recovery.constraint_counts() == {"numeric_bound": 3}
    assert recovery.to_dict()["constraint_count"] == 3
    assert recovery.to_dict()["summaries"][0]["constraint_counts"] == {
        "numeric_bound": 3,
    }


def test_zero_comparison_is_not_treated_as_boundary_nullability() -> None:
    source = "\n".join([
        "void f(int d_out) {",
        "  if (d_out == 0) { return; }",
        "}",
    ])
    catalog = FunctionCatalog(targets={
        "fn": _target("fn", "f", source),
    })
    parsed = SimpleNamespace(
        metadata=SimpleNamespace(function_name="f"),
    )

    recovery = recover_semantic_constraints(
        parsed,
        ".",
        trace_execution=None,
        critical_analysis=None,
            path_constraint_ir=PathConstraintIRSet(),
        function_catalog=catalog,
        sdg=None,
    )

    assert not any(
        item.kind == "nullability" for item in recovery.constraints
    )


def test_early_exit_guard_recovers_continuation_direction() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=8,
        nodes=[
            GraphNode(
                "guard",
                "f",
                "control",
                "src/f.cc",
                3,
                3,
                "length && !ptr",
                block_id=1,
            ),
            GraphNode(
                "return",
                "f",
                "statement",
                "src/f.cc",
                4,
                4,
                "return -1;",
                block_id=2,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "branch_true", 3, 3),
            BasicBlock(2, "branch_true", 4, 4),
            BasicBlock(3, "branch_false", 6, 6),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
        ],
        entry_block=0,
        exit_block=3,
    )
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=8,
        view="configured",
        graph=graph,
    )

    guards = _early_exit_guards(target, {})

    assert guards == [(
        "length,ptr",
        "length && !ptr",
        False,
        1,
        3,
    )]


def test_simple_call_effect_tracks_pointer_field_assignment() -> None:
    catalog = FunctionCatalog(targets={
        "set": _target(
            "set",
            "set_message",
            "\n".join([
                "static void set_message(struct Message *m,",
                "                         uint8_t opcode) {",
                "  m->opcode = opcode;",
                "  m->msg_length = 0;",
                "  m->rsv = 0xffu;",
                "}",
            ]),
        ),
    })

    effects = _simple_call_effects(
        {
            1: "void caller(void) {",
            2: "  set_message(ctx->imsg, iocb.opcode);",
            3: "}",
        },
        catalog,
    )

    assert (
        "ctx->imsg->opcode",
        "ctx->imsg->opcode = iocb.opcode",
        "set_message(ctx->imsg, iocb.opcode);",
    ) == effects[0][:3]
    assert effects[0][3]["callee"] == "set_message"
    assert effects[0][4] == 2
    assert any(
        effect[0] == "ctx->imsg->rsv"
        and effect[1] == "ctx->imsg->rsv = 0xffu"
        for effect in effects
    )


def test_pointer_variables_are_excluded_from_numeric_bounds() -> None:
    source = {
        1: "void f(size_t len) {",
        2: "  const unsigned char *s1, *s2, *end;",
        3: "  if (s1 < 16) return;",
        4: "  if (len >= 2) return;",
        5: "}",
    }

    pointers = _pointer_variables(source)
    bounds = _numeric_bounds(source, 1, excluded_variables=pointers)

    assert pointers == {"s1", "s2", "end"}
    assert all(item[0] != "s1" for item in bounds)
    assert any(item[:3] == ("len", ">=", "2") for item in bounds)


def test_container_set_and_clear_effects_are_recovered() -> None:
    effects = _container_state_effects(
        {
            1: "void f() {",
            2: "  splits.Set(255);",
            3: "  splits.Clear();",
            4: "}",
        },
        None,
    )

    assert effects[0][0] == "splits"
    assert effects[0][2]["operation"] == "set"
    assert effects[0][2]["key"] == "255"
    assert effects[1][2]["operation"] == "clear"
    assert effects[1][2]["key"] == ""


def test_constant_return_contract_is_recovered() -> None:
    catalog = FunctionCatalog(targets={
        "push": _target(
            "push",
            "push",
            "\n".join([
                "bool push(int value) {",
                "  if (value < 0) return false;",
                "  return true;",
                "}",
            ]),
        ),
    })
    contracts = _constant_return_contracts(
        {1: "void f() {", 2: "  if (!push(1)) return;", 3: "}"},
        None,
        catalog,
        sdg=None,
        source_root=".",
        code_model=None,
    )
    assert contracts == []

    catalog = FunctionCatalog(targets={
        "push": _target(
            "push",
            "push",
            "\n".join([
                "bool push(int value) {",
                "  return true;",
                "}",
            ]),
        ),
    })
    contracts = _constant_return_contracts(
        {1: "void f() {", 2: "  if (!push(1)) return;", 3: "}"},
        None,
        catalog,
        sdg=None,
        source_root=".",
        code_model=None,
    )

    assert contracts[0][2]["returns"] == "true"


def test_mbedtls_mpi_object_invariant_is_recovered() -> None:
    target = _target(
        "mpi",
        "mbedtls_mpi_resize_clear",
        "\n".join([
            "int mbedtls_mpi_resize_clear(mbedtls_mpi *X, size_t limbs) {",
            "  if (limbs == 0) return 0;",
            "  if (X->n == limbs) {",
            "    memset(X->p, 0, limbs);",
            "  }",
            "}",
        ]),
    )

    invariants = _object_invariant_facts(
        target,
        {
            1: target.source_at(1),
            2: target.source_at(2),
            3: target.source_at(3),
            4: target.source_at(4),
            5: target.source_at(5),
        },
    )

    assert invariants[0][2]["object"] == "X"
    assert invariants[0][2]["size_field"] == "n"
    assert invariants[0][2]["pointer_field"] == "p"


def test_bitfield_filter_invariant_is_recovered_for_member_function() -> None:
    target = _target(
        "bitfield",
        "aria2::BitfieldMan::getCompletedLength",
        "\n".join([
            "int BitfieldMan::getCompletedLength(bool useFilter) {",
            "  if (useFilter && filterEnabled_) {",
            "    return filterBitfield_ != nullptr;",
            "  }",
            "  return 0;",
            "}",
        ]),
    )

    invariants = _object_invariant_facts(
        target,
        {
            line: target.source_at(line)
            for line in range(1, 6)
        },
    )

    invariant = next(
        item for item in invariants
        if item[2].get("type_name") == "BitfieldMan"
    )
    assert invariant[2]["antecedent_field"] == "filterEnabled_"
    assert invariant[2]["consequent_field"] == "filterBitfield_"


def test_single_case_type_switch_is_treated_as_closed_enum_domain() -> None:
    domains = _switch_domains(
        {
            1: "void init(grpc_byte_buffer_reader* reader) {",
            2: "  switch (reader->buffer_in->type) {",
            3: "    case GRPC_BB_RAW:",
            4: "      reader->buffer_out = reader->buffer_in;",
            5: "      break;",
            6: "  }",
            7: "}",
        },
        1,
    )

    assert domains == [(
        "reader->buffer_in->type",
        ["GRPC_BB_RAW"],
        2,
        "switch (reader->buffer_in->type)",
        True,
    )]
