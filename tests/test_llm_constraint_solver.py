"""Deterministic checks for the one-shot path constraint solver."""

from __future__ import annotations

from types import SimpleNamespace

from pipeline.llm_constraint_solver import (
    SolverFact,
    UnsatCoreRegistry,
    _build_facts,
    _witness_assignment_conflict,
    _witness_formula_conflict,
    _witness_object_invariant_conflict,
    _witness_state_conflict,
    _witness_supports_reported_bug,
    _stable_predicate_conflicts,
    solve_stage7_path_constraints,
)
from pipeline.semantic_constraint_index import SemanticConstraintIndex
from pipeline.semantic_facts import SemanticConstraint


def _path(**overrides):
    values = {
        "selection_id": "S7-P1",
        "path_constraints": (),
        "reported_path_constraints": (),
        "reported_state_transitions": (),
        "semantic_constraints": (),
        "witness_blocks_by_function": {},
        "source_lines_by_function": {},
        "source_context": "",
        "reported_constraint_context": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _index(constraints=()) -> SemanticConstraintIndex:
    constraints = tuple(constraints)
    by_function: dict[str, tuple[str, ...]] = {}
    for constraint in constraints:
        if constraint.function_name:
            by_function[constraint.function_name] = (
                *by_function.get(constraint.function_name, ()),
                constraint.constraint_id,
            )
    return SemanticConstraintIndex(
        constraints=constraints,
        classifications=(),
        by_scope={},
        by_function=by_function,
        by_variable={},
        by_kind={},
        path_lines_by_function={},
    )


def test_faiss_style_disjunction_equals_excluded_value_set() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S7-P1:B001",
                "function_name": "read_VectorTransform",
                "line": 85,
                "condition": 'h == fourcc("rrot")',
                "outcome": "F",
            },
        ),
        reported_path_constraints=(
            {
                "constraint_id": "P2",
                "function_name": "read_VectorTransform",
                "line": 82,
                "condition": (
                    'h == fourcc("rrot") || h == fourcc("PCAm") || '
                    'h == fourcc("LTra") || h == fourcc("PcAm") || '
                    'h == fourcc("Viqm") || h == fourcc("Pcam")'
                ),
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
            {
                "constraint_id": "P6",
                "function_name": "read_VectorTransform",
                "line": 87,
                "condition": (
                    'h == fourcc("PCAm") || h == fourcc("PcAm") || '
                    'h == fourcc("Pcam")'
                ),
                "value": "false",
                "enforceable": True,
                "status": "resolved",
            },
            {
                "constraint_id": "P7",
                "function_name": "read_VectorTransform",
                "line": 103,
                "condition": 'h == fourcc("Viqm")',
                "value": "false",
                "enforceable": True,
                "status": "resolved",
            },
            {
                "constraint_id": "P8",
                "function_name": "read_VectorTransform",
                "line": 108,
                "condition": 'h == fourcc("LTra")',
                "value": "false",
                "enforceable": True,
                "status": "resolved",
            },
        ),
    )

    result = solve_stage7_path_constraints(path, None, _report(), None)

    assert result.status == "unsat"
    assert result.method == "deterministic"
    assert "every candidate is excluded" in result.reason


def test_grpc_style_return_contract_contradicts_zero_levels() -> None:
    contract = SemanticConstraint(
        constraint_id="SC91",
        kind="numeric_bound",
        subject="level",
        expression="level >= 1",
        summary={"operator": ">=", "bound": "1"},
        function_name="LLA_SkiplistLevels",
        file="low_level_alloc.cc",
        line=148,
        function_role="dependency",
    )
    insert_contract = SemanticConstraint(
        constraint_id="SC70",
        kind="call_contract",
        subject="LLA_SkiplistInsert",
        expression="LLA_SkiplistInsert(&arena->freelist, f, prev);",
        summary={
            "callee": "LLA_SkiplistInsert",
            "inputs": ["head", "e", "prev"],
        },
        function_name="AddToFreelist",
        file="low_level_alloc.cc",
        line=501,
        function_role="dependency",
    )
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S7-P1:B001",
                "function_name": "LLA_SkiplistInsert",
                "line": 176,
                "condition": "i != e->levels",
                "outcome": "F",
            },
        ),
        reported_state_transitions=(
            {
                "kind": "write",
                "subject": "i",
                "value": "0",
            },
        ),
        witness_blocks_by_function={"LLA_SkiplistInsert": ()},
        source_context=(
            "f->levels = LLA_SkiplistLevels(size, base, random);\n"
            "LLA_SkiplistInsert(&arena->freelist, f, prev);"
        ),
    )

    result = solve_stage7_path_constraints(
        path,
        _index((insert_contract, contract)),
        _report(),
        None,
    )

    assert result.status == "unsat"
    assert "contradicting" in result.reason


def test_unsat_core_is_reused_only_when_core_facts_remain() -> None:
    first = _path(
        selection_id="S7-P1",
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 1,
                "condition": 'h == "a" || h == "b"',
                "value": "true",
                "formula": {
                    "op": "or",
                    "args": [
                        {
                            "op": "eq",
                            "args": [
                                {"op": "symbol", "name": "h"},
                                {"op": "const", "value": "a"},
                            ],
                        },
                        {
                            "op": "eq",
                            "args": [
                                {"op": "symbol", "name": "h"},
                                {"op": "const", "value": "b"},
                            ],
                        },
                    ],
                },
            },
            {
                "constraint_id": "P2",
                "function_name": "f",
                "line": 2,
                "condition": 'h != "a" && h != "b"',
                "value": "true",
                "formula": {
                    "op": "and",
                    "args": [
                        {
                            "op": "ne",
                            "args": [
                                {"op": "symbol", "name": "h"},
                                {"op": "const", "value": "a"},
                            ],
                        },
                        {
                            "op": "ne",
                            "args": [
                                {"op": "symbol", "name": "h"},
                                {"op": "const", "value": "b"},
                            ],
                        },
                    ],
                },
            },
        ),
    )
    registry = UnsatCoreRegistry()

    first_result = solve_stage7_path_constraints(
        first,
        None,
        _report(),
        None,
        unsat_registry=registry,
    )
    second_result = solve_stage7_path_constraints(
        _path(
            selection_id="S7-P2",
            reported_path_constraints=first.reported_path_constraints,
        ),
        None,
        _report(),
        None,
        unsat_registry=registry,
    )

    assert first_result.status == "unsat"
    assert second_result.method == "unsat_core_reuse"
    assert registry.to_dict()["reuse_count"] == 1

    changed = _path(
        selection_id="S7-P3",
        reported_path_constraints=(
            {
                **first.reported_path_constraints[0],
                "constraint_id": "P1b",
                "condition": 'h == "a" || h == "b" || h == "c"',
                "formula": {
                    "op": "or",
                    "args": [
                        *first.reported_path_constraints[0]["formula"]["args"],
                        {
                            "op": "eq",
                            "args": [
                                {"op": "symbol", "name": "h"},
                                {"op": "const", "value": "c"},
                            ],
                        },
                    ],
                },
            },
            {
                **first.reported_path_constraints[1],
                "constraint_id": "P2b",
            },
        ),
    )
    changed_result = solve_stage7_path_constraints(
        changed,
        None,
        _report(),
        None,
        unsat_registry=registry,
    )

    assert changed_result.method != "unsat_core_reuse"
    assert changed_result.status == "unknown"


def test_field_implication_rejects_enabled_with_null_pointer() -> None:
    invariant = SemanticConstraint(
        constraint_id="SCFIELD",
        kind="state_implication",
        subject="filterBitfield_",
        expression="filterEnabled_ == true",
        summary={
            "guard": "filterEnabled_",
            "target": "filterBitfield_",
            "state": "non_null",
        },
        function_name="",
        file="bitfield.cc",
        line=1,
        function_role="global",
        confidence="observed",
    )
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S7-P1:B001",
                "function_name": "getCompletedLength",
                "line": 825,
                "condition": "filterEnabled_",
                "outcome": "T",
                "formula": {
                    "op": "symbol",
                    "name": "filterEnabled_",
                },
            },
            {
                "constraint_id": "S7-P1:B002",
                "function_name": "getCompletedLength",
                "line": 826,
                "condition": "!filterBitfield_",
                "outcome": "T",
                "formula": {
                    "op": "not",
                    "args": [
                        {"op": "symbol", "name": "filterBitfield_"},
                    ],
                },
            },
        ),
    )

    result = solve_stage7_path_constraints(
        path,
        _index((invariant,)),
        _report(),
        None,
    )

    assert result.status == "unsat"
    assert "field invariant" in result.reason


def test_constant_return_contract_rejects_impossible_failure_branch() -> None:
    contract = SemanticConstraint(
        constraint_id="SC-RET",
        kind="return_contract",
        subject="ParseState::PushRegexp",
        expression="ParseState::PushRegexp always returns true",
        summary={
            "callee": "ParseState::PushRegexp",
            "returns": "true",
            "activation_block": 5,
        },
        function_name="f",
        file="parse.cc",
        line=10,
        function_role="dependency",
    )
    path = _path(
        witness_blocks_by_function={"f": (5,)},
        path_constraints=(
            {
                "constraint_id": "S7-P1:B1",
                "function_name": "f",
                "line": 10,
                "condition": "!ps.PushRegexp(re)",
                "outcome": "T",
            },
        ),
    )

    result = solve_stage7_path_constraints(
        path,
        _index((contract,)),
        _report(),
        None,
    )

    assert result.status == "unsat"
    assert result.method == "deterministic"
    assert "constant return contract" in result.reason


def test_guard_effect_is_active_only_on_its_cfg_path() -> None:
    guard = SemanticConstraint(
        constraint_id="SC-GUARD",
        kind="guard_effect",
        subject="ctx->imsg->msg_length,msg",
        expression="ctx->imsg->msg_length && !msg",
        summary={
            "condition": "ctx->imsg->msg_length && !msg",
            "continuation_truth": False,
            "activation_block": 90,
            "continuation": "after_guard",
        },
        function_name="wslay_event_recv",
        file="wslay_event.c",
        line=698,
        function_role="dependency",
        path_related=True,
    )
    index = _index((guard,))
    active = _path(
        witness_blocks_by_function={"wslay_event_recv": (87, 90, 94)},
    )
    inactive = _path(
        witness_blocks_by_function={"wslay_event_recv": (87, 91, 92)},
    )

    active_facts = _build_facts(active, index)
    inactive_facts = _build_facts(inactive, index)

    assert any(fact.constraint_id == "SC-GUARD" for fact in active_facts)
    assert not any(
        fact.constraint_id == "SC-GUARD" for fact in inactive_facts
    )


def test_report_trace_overrides_conflicting_candidate_branch() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S7-P1:B001",
                "function_name": "f",
                "line": 10,
                "condition": "x > 0",
                "outcome": "F",
                "invocation_id": "inv-1",
            },
        ),
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 10,
                "condition": "x > 0",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
                "invocation_id": "inv-1",
            },
        ),
    )

    facts = _build_facts(path, None)

    assert [fact.constraint_id for fact in facts] == ["P1"]
    assert facts[0].metadata["truth"] is True


def test_cfg_witness_uses_location_binding_for_report_override() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S7-P1:W004",
                "function_name": "f",
                "line": 10,
                "condition": "*s1 == ' '",
                "outcome": "T",
                "source": "cfg_witness",
                "invocation_id": "f@witness:0:4",
            },
        ),
        reported_path_constraints=(
            {
                "constraint_id": "P8",
                "function_name": "f",
                "line": 10,
                "condition": "*s1 == ' '",
                "value": "false",
                "enforceable": True,
                "status": "resolved",
                "invocation_id": "ts_call@region0:<root>@0",
            },
        ),
    )

    facts = _build_facts(path, None)

    assert [fact.constraint_id for fact in facts] == ["P8"]


def test_report_trace_restores_branch_hidden_by_non_executed_candidate() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S7-P1:B011",
                "function_name": "f",
                "line": 10,
                "condition": "x > 0",
                "outcome": "N",
                "invocation_id": "inv-1",
            },
        ),
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 10,
                "condition": "x > 0",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
                "invocation_id": "inv-1",
            },
        ),
    )

    facts = _build_facts(path, None)

    assert [fact.constraint_id for fact in facts] == ["P1"]


def test_llm_witness_conflicts_with_container_state_effect() -> None:
    path = _path(
        semantic_constraints=(
            {
                "constraint_id": "SC-SET",
                "kind": "state_effect",
                "line": 853,
                "summary": {
                    "container": "splits",
                    "operation": "set",
                    "key": "255",
                    "activation_block": 3,
                },
            },
        ),
        reported_path_constraints=(
            {
                "constraint_id": "P10",
                "function_name": "f",
                "line": 874,
                "condition": "!splits.Test(hi)",
                "value": "true",
                "status": "resolved",
            },
        ),
    )

    reason, constraint_ids = _witness_state_conflict(
        path,
        {
            "hi": 255,
        },
    )

    assert "evaluate to false" in reason
    assert constraint_ids == ("SC-SET",)


def test_memory_leak_sat_witness_must_show_an_allocation() -> None:
    report = SimpleNamespace(
        metadata=SimpleNamespace(bug_type="Memory leak"),
    )
    path = _path()

    assert not _witness_supports_reported_bug(
        report,
        {"t": "'\\\\'"},
        "The reported leak is not actually triggered by this witness.",
        path,
    )
    assert _witness_supports_reported_bug(
        report,
        {"pem.buf": "non-null allocated buffer from calloc"},
        "The buffer is leaking on the early return.",
        path,
    )


def test_undefined_bug_requires_undefined_or_uninitialized_evidence() -> None:
    report = SimpleNamespace(
        metadata=SimpleNamespace(
            bug_type="Assigned value is garbage or undefined",
        ),
    )
    path = _path(source_context="257 | uint8_t c = cstr[i];")

    assert not _witness_supports_reported_bug(
        report,
        {"i": "0", "c": "65"},
        "A concrete defined value is reachable.",
        path,
    )
    assert _witness_supports_reported_bug(
        report,
        {"other[j]": "uninitialized"},
        "other[j] is read before initialization.",
        _path(source_context="1847 | b = other[j++];"),
    )
    assert not _witness_supports_reported_bug(
        report,
        {"v": "uninitialized"},
        "The caller passes v to the helper.",
        _path(source_context=(
            "// ===== REPORT EXECUTION CONTEXT =====\n"
            "205 | uint32_t v;\n"
            "// ===== SELECTED EXACT CFG PATH =====\n"
            "1545 | if (lhs == rhs) {"
        )),
    )


def test_fatal_mysql_allocator_cannot_return_null() -> None:
    report = SimpleNamespace(
        metadata=SimpleNamespace(
            bug_type="Argument with 'nonnull' attribute passed null",
        ),
    )
    path = _path(
        source_context=(
            "737 | node = ut_malloc_nokey(SIZEOF_NODE(tree));\n"
            "739 | memcpy(node->value, value, tree->sizeof_value);"
        ),
    )

    assert not _witness_supports_reported_bug(
        report,
        {"node": "nullptr (allocation failure)"},
        "Allocation can fail and return null.",
        path,
    )


def test_failed_require_cannot_continue_into_leak_path() -> None:
    report = SimpleNamespace(
        metadata=SimpleNamespace(bug_type="Memory leak"),
    )
    path = _path(
        source_context=(
            "// ===== SELECTED EXACT CFG PATH =====\n"
            "108 | REQUIRE(sqlite3_bind_text(stmt, 4, buffer, -1, &free) == SQLITE_OK);\n"
            "114 | buffer = malloc(6);\n"
            "251 | }"
        ),
        path_constraints=(
            {
                "constraint_id": "S7-P1:B001",
                "line": 108,
                "outcome": "F",
            },
        ),
    )

    assert not _witness_supports_reported_bug(
        report,
        {"buffer": "allocated and leaked"},
        "The buffer is allocated and not freed.",
        path,
    )


def test_sat_witness_must_satisfy_selected_branch_formula() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S7-P4:B002",
                "function_name": "mbedtls_mpi_resize_clear",
                "line": 189,
                "condition": "limbs == 0",
                "outcome": "F",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "limbs"},
                        {"op": "const", "value": "0"},
                    ],
                },
            },
        ),
    )

    reason, constraint_ids = _witness_formula_conflict(
        path,
        {
            "size": "0",
            "limbs": "0",
            "X->n": "0",
        },
    )

    assert "evaluate to true" in reason
    assert constraint_ids == ("S7-P4:B002",)


def test_sat_witness_must_satisfy_macro_assignment_expression() -> None:
    path = _path(
        reported_state_transitions=(
            {
                "transition_id": "S72403bc15bc1",
                "kind": "write",
                "subject": "limbs",
                "expression": (
                    "size_t const limbs = ( (size) / "
                    "(sizeof(mbedtls_mpi_uint)) + "
                    "( (size) % (sizeof(mbedtls_mpi_uint)) != 0 ) );"
                ),
            },
        ),
    )

    reason, constraint_ids = _witness_assignment_conflict(
        path,
        {
            "size": "0",
            "limbs": "1",
        },
    )

    assert "evaluates to 0.0" in reason
    assert constraint_ids == ("S72403bc15bc1",)


def test_mpi_size_positive_requires_non_null_pointer() -> None:
    fact = SolverFact(
        constraint_id="SC-INV",
        kind="object_invariant",
        text="X->n > 0 -> X->p != NULL",
        metadata={
            "summary": {
                "object": "X",
                "type_name": "mbedtls_mpi",
                "size_field": "n",
                "pointer_field": "p",
            },
        },
    )

    reason, constraint_ids = _witness_object_invariant_conflict(
        (fact,),
        {
            "X->n": "1",
            "X->p": "NULL",
        },
    )

    assert "violates mbedtls_mpi invariant" in reason
    assert constraint_ids == ("SC-INV",)


def test_same_stable_predicate_cannot_have_opposite_truth() -> None:
    path = _path()
    facts = (
        SolverFact(
            constraint_id="B1",
            kind="path",
            text="condition is true",
            function_name="f",
            line=10,
            metadata={
                "condition": "!no_buffering || is_ctrl(opcode)",
                "truth": True,
            },
        ),
        SolverFact(
            constraint_id="B2",
            kind="path",
            text="condition is false",
            function_name="f",
            line=20,
            metadata={
                "condition": "!no_buffering || is_ctrl(opcode)",
                "truth": False,
            },
        ),
    )

    reason, constraint_ids = _stable_predicate_conflicts(path, facts)

    assert "same predicate" in reason
    assert constraint_ids == ("B1", "B2")


def _report():
    return SimpleNamespace(
        metadata=SimpleNamespace(
            bug_type="test",
            bug_file="target.cc",
            bug_line=1,
            function_name="target",
            bug_description="test bug",
        ),
    )
