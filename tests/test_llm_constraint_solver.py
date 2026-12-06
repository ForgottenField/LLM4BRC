"""Deterministic checks for the one-shot path constraint solver."""

from __future__ import annotations

import json
from types import SimpleNamespace

from pipeline.llm_constraint_solver import (
    ConstraintSolution,
    LocalWitnessCache,
    SolverFact,
    UnsatCoreRegistry,
    _build_facts,
    _constant_assignments,
    _evaluate_formula,
    _finite_domain_conflicts,
    _filter_reported_contract_violations,
    _is_report_fixed_constraint,
    _literal_branch_conflict,
    _member_invariant_path_conflict,
    _normalize_witness,
    _parse_named_constants,
    _scope_condition_for_function,
    _source_call_return_bindings,
    _return_contract_conflicts,
    _seed_simple_condition,
    _witness_assignment_conflict,
    _witness_closed_domain_conflict,
    _witness_formula_conflict,
    _repair_simple_formula_witness,
    _witness_object_invariant_conflict,
    _witness_source_literal_conflict,
    _witness_state_conflict,
    _witness_supports_reported_bug,
    _stable_predicate_conflicts,
    _select_llm_prompt_facts,
    _compact_source_for_prompt,
    build_stage5_construction_payload,
    build_stage5_solver_payload,
    choose_solver_strategy,
    partition_constraint_components,
    match_stage5_path_unsat_core,
    solve_stage5_path_constraints,
    validate_stage5_path_construction,
)
from pipeline.semantic_constraint_index import SemanticConstraintIndex
from pipeline.semantic_facts import SemanticConstraint
from pipeline.witness_provenance import StateOrigin, WitnessStateModel


def _path(**overrides):
    values = {
        "selection_id": "S5-P1",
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
                "constraint_id": "S5-P1:B001",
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

    result = solve_stage5_path_constraints(path, None, _report(), None)

    assert result.status == "unsat"
    assert result.method == "deterministic"
    assert "every candidate is excluded" in result.reason


def test_formula_evaluation_accepts_numeric_witness_scalars() -> None:
    formula = {
        "op": "and",
        "args": [
            {
                "op": "eq",
                "args": [
                    {"op": "symbol", "name": "x"},
                    {"op": "const", "value": "0"},
                ],
            },
            {
                "op": "eq",
                "args": [
                    {"op": "symbol", "name": "y"},
                    {"op": "const", "value": "0"},
                ],
            },
        ],
    }

    assert _evaluate_formula(formula, {"x": 0, "y": 0}) is True


def test_formula_evaluation_uses_assigned_call_target() -> None:
    formula = {
        "op": "ne",
        "args": [
            {
                "op": "opaque",
                "text": "r = wslay_queue_push(queue, value)",
            },
            {"op": "const", "value": "0"},
        ],
    }

    assert _evaluate_formula(formula, {"r": 1}) is True
    assert _evaluate_formula(formula, {"r": 0}) is False

    scoped_formula = {
        "op": "ne",
        "args": [
            {
                "op": "opaque",
                "text": "r = queue_push(queue, value)",
            },
            {"op": "const", "value": "0"},
        ],
    }
    assert _evaluate_formula(
        scoped_formula,
        {
            "r": 1,
            "queue_push(module::queue,module::value)": 0,
        },
    ) is False


def test_witness_formula_conflict_uses_ssa_versioned_values() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S5-P1:B001",
                "function_name": "internal_set_str",
                "line": 237,
                "condition": "slot == UINT8_MAX",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "slot"},
                        {"op": "const", "value": "255"},
                    ],
                },
                "outcome": "T",
                "symbol_versions": {"slot": "slot#1@g0"},
            },
            {
                "constraint_id": "S5-P1:B002",
                "function_name": "internal_set_str",
                "line": 239,
                "condition": "slot == UINT8_MAX",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "slot"},
                        {"op": "const", "value": "255"},
                    ],
                },
                "outcome": "F",
                "symbol_versions": {"slot": "slot#2@g1"},
            },
        ),
    )

    reason, _ = _witness_formula_conflict(
        path,
        {
            "slot#1@g0": 255,
            "slot#2@g1": 0,
        },
    )

    assert reason == ""


def test_simple_witness_repair_updates_only_conflicting_ssa_version() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S5-P1:B001",
                "function_name": "f",
                "line": 10,
                "condition": "slot == 255",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "slot"},
                        {"op": "const", "value": "255"},
                    ],
                },
                "outcome": "T",
                "symbol_versions": {"slot": "slot#1@g0"},
                "versioned_condition": "slot#1@g0 == 255",
            },
            {
                "constraint_id": "S5-P1:B002",
                "function_name": "f",
                "line": 20,
                "condition": "slot == 255",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "slot"},
                        {"op": "const", "value": "255"},
                    ],
                },
                "outcome": "F",
                "symbol_versions": {"slot": "slot#2@g1"},
                "versioned_condition": "slot#2@g1 == 255",
            },
        ),
    )

    repaired = _repair_simple_formula_witness(
        path,
        {
            "slot#1@g0": 255,
            "slot#2@g1": 255,
            "unrelated": 1,
        },
    )

    assert repaired is not None
    assert repaired["slot#1@g0"] == 255
    assert repaired["slot#2@g1"] != 255
    assert repaired["unrelated"] == 1
    assert _witness_formula_conflict(path, repaired)[0] == ""


def test_simple_witness_repair_normalizes_null_literals() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S5-P1:B006",
                "function_name": "malloc_init_hard",
                "line": 2142,
                "condition": "tsd == __null",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "tsd"},
                        {"op": "symbol", "name": "__null"},
                    ],
                },
                "outcome": "F",
                "symbol_versions": {"tsd": "tsd#2@g7"},
                "versioned_condition": "tsd#2@g7 == __null",
            },
            {
                "constraint_id": "S5-P1:B007",
                "function_name": "tsd_boot1",
                "line": 127,
                "condition": "wrapper == NULL",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "wrapper"},
                        {"op": "symbol", "name": "NULL"},
                    ],
                },
                "outcome": "T",
                "symbol_versions": {"wrapper": "wrapper#2@g1"},
                "versioned_condition": "wrapper#2@g1 == NULL",
            },
        ),
    )
    witness = {
        "tsd#2@g7": 0,
        "wrapper#2@g1": 1,
        "__null": 0,
    }

    assert _witness_formula_conflict(path, witness)[0]
    repaired = _repair_simple_formula_witness(path, witness)

    assert repaired is not None
    assert repaired["tsd#2@g7"] == 1
    assert repaired["wrapper#2@g1"] == 0
    assert _witness_formula_conflict(path, repaired)[0] == ""


def test_named_constants_accept_c_style_octal_literals() -> None:
    constants = _parse_named_constants(
        "#define OLD_MODE 0000400u\n"
        "#define HEX_MODE 0x400\n"
    )

    assert constants["OLD_MODE"] == "256"
    assert constants["HEX_MODE"] == "1024"


def test_witness_formula_conflict_resolves_named_enum_constants(
    tmp_path,
) -> None:
    source = tmp_path / "locale.cpp"
    source.write_text(
        "enum { LOC_UNKNOWN, LOC_ROOT, LOC_GREEK };\n"
        "bool f(int locale) { return locale == LOC_GREEK; }\n",
        encoding="utf-8",
    )
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S5-P1:B001",
                "function_name": "f",
                "file": str(source),
                "line": 2,
                "condition": "locale == LOC_GREEK",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "locale"},
                        {"op": "symbol", "name": "LOC_GREEK"},
                    ],
                },
                "outcome": "T",
                "symbol_versions": {"locale": "locale#0@g0"},
            },
        ),
    )

    reason, _ = _witness_formula_conflict(
        path,
        {"locale#0@g0": 2},
    )

    assert reason == ""


def test_backward_guard_symbols_are_scoped_to_caller_function() -> None:
    fact = SolverFact(
        constraint_id="BR35",
        kind="reported_path",
        text="!wslay_is_ctrl_frame(arg->opcode) is true",
        function_name="on_msg_recv_callback",
        line=266,
        metadata={
            "source": "backward_call_guard",
            "condition": "!wslay_is_ctrl_frame(arg->opcode)",
            "invocation_id": "backward:on_msg_recv_callback:270:266",
        },
    )

    scoped = _scope_condition_for_function(
        "!wslay_is_ctrl_frame(arg->opcode)",
        fact,
    )

    assert scoped == (
        "!wslay_is_ctrl_frame(on_msg_recv_callback::arg->opcode)"
    )


def test_payload_scopes_same_local_name_across_functions() -> None:
    facts = (
        SolverFact(
            "P1",
            "path",
            "r >= 0 is true",
            function_name="first",
            line=10,
            metadata={
                "condition": "r >= 0",
                "truth": True,
                "invocation_id": "first@0",
            },
        ),
        SolverFact(
            "P2",
            "path",
            "r >= 0 is true",
            function_name="second",
            line=20,
            metadata={
                "condition": "r >= 0",
                "truth": True,
                "invocation_id": "second@0",
            },
        ),
    )

    payload = build_stage5_solver_payload(_path(), facts)

    assert {
        branch["cond"] for branch in payload["branches"]
    } == {"first::r >= 0", "second::r >= 0"}


def test_solver_payload_exposes_distinct_ssa_branch_versions() -> None:
    path = _path(
        reported_path_constraints=(
            {
                "constraint_id": "P3",
                "function_name": "internal_set_str",
                "line": 237,
                "condition": "slot == 255",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
                "symbol_versions": {"slot": "slot#1@g0"},
                "versioned_condition": "slot#1@g0 == 255",
            },
            {
                "constraint_id": "P10",
                "function_name": "internal_set_str",
                "line": 239,
                "condition": "slot == 255",
                "value": "false",
                "enforceable": True,
                "status": "resolved",
                "symbol_versions": {"slot": "slot#2@g1"},
                "versioned_condition": "slot#2@g1 == 255",
            },
        ),
    )
    facts = _build_facts(path, None)

    payload = build_stage5_solver_payload(path, facts)

    conditions = {
        branch["cond"]
        for branch in payload["branches"]
    }
    assert "slot#1@g0 == 255" in conditions
    assert "slot#2@g1 == 255" in conditions
    assert {"slot#1@g0", "slot#2@g1"} <= set(payload["witness_keys"])


def test_false_negated_call_constraint_seeds_call_result() -> None:
    seed: dict[str, object] = {}

    _seed_simple_condition(
        "!wslay_event_verify_rsv_bits(ctx, rsv)",
        False,
        seed,
    )

    assert seed == {"wslay_event_verify_rsv_bits(ctx,rsv)": 1}


def test_versioned_call_comparison_seeds_non_failure_result() -> None:
    seed: dict[str, object] = {}

    _seed_simple_condition(
        "pipe(stdin_pipe#1@g0) != -1",
        True,
        seed,
    )

    assert seed == {"pipe(stdin_pipe#1@g0)": 0}


def test_equality_seed_propagates_existing_symbol_value() -> None:
    seed: dict[str, object] = {"off": 1}

    _seed_simple_condition("off == len", True, seed)

    assert seed["len"] == 1


def test_equality_seed_prefers_nonzero_value() -> None:
    seed: dict[str, object] = {"off": 0, "len": 1}

    _seed_simple_condition("off == len", True, seed)

    assert seed == {"off": 1, "len": 1}


def test_inequality_seed_repairs_invalid_existing_value() -> None:
    seed: dict[str, object] = {"r": -302}

    _seed_simple_condition("r >= 0", True, seed)

    assert seed["r"] == 0


def test_not_equal_seed_does_not_assign_forbidden_value() -> None:
    seed: dict[str, object] = {}

    _seed_simple_condition("r != -302", True, seed)

    assert seed["r"] == 0


def test_assignment_call_seed_tracks_target_and_call_result() -> None:
    seed: dict[str, object] = {}

    _seed_simple_condition(
        "(r = queue_push(queue, omsg)) != 0",
        True,
        seed,
    )

    assert seed == {
        "r": 1,
        "queue_push(queue,omsg)": 1,
    }


def test_false_or_formula_excludes_close_opcode_deterministically() -> None:
    path = _path(
        reported_path_constraints=(
            {
                "constraint_id": "P15",
                "function_name": "recv",
                "line": 639,
                "condition": (
                    "(A && opcode == TEXT) || "
                    "opcode == CLOSE"
                ),
                "value": "false",
                "enforceable": True,
                "status": "resolved",
                "formula": {
                    "op": "or",
                    "args": [
                        {
                            "op": "and",
                            "args": [
                                {"op": "opaque", "text": "A"},
                                {
                                    "op": "eq",
                                    "args": [
                                        {"op": "symbol", "name": "opcode"},
                                        {"op": "symbol", "name": "TEXT"},
                                    ],
                                },
                            ],
                        },
                        {
                            "op": "eq",
                            "args": [
                                {"op": "symbol", "name": "opcode"},
                                {"op": "symbol", "name": "CLOSE"},
                            ],
                        },
                    ],
                },
            },
            {
                "constraint_id": "P24",
                "function_name": "recv",
                "line": 704,
                "condition": "opcode == CLOSE",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
                "formula": {
                    "op": "eq",
                    "args": [
                        {"op": "symbol", "name": "opcode"},
                        {"op": "symbol", "name": "CLOSE"},
                    ],
                },
            },
        ),
    )

    result = solve_stage5_path_constraints(path, None, _report(), None)

    assert result.status == "unsat"
    assert result.method == "deterministic"
    assert set(result.constraint_ids) == {"P15", "P24"}


def test_empty_constraint_response_uses_conflict_only_fallback() -> None:
    calls = 0

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal calls
        del max_tokens
        calls += 1
        if calls == 1:
            return ""
        payload = json.loads(prompt.split("\n\n", 1)[1])
        ids = [
            constraint_id
            for branch in payload["branches"]
            for constraint_id in branch["ids"]
        ][:2]
        assert "branch constraints" in system
        return json.dumps({
            "status": "unsat",
            "confidence": "high",
            "constraint_ids": ids,
            "witness": {},
            "conflicts": [{
                "constraint_ids": ids,
                "reason": "direct branch contradiction",
            }],
            "reason": "direct branch contradiction",
        })

    path = _path(
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 10,
                "condition": "first_predicate()",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
            {
                "constraint_id": "P2",
                "function_name": "f",
                "line": 11,
                "condition": "second_predicate()",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
        ),
    )

    result = solve_stage5_path_constraints(
        path,
        None,
        _report(),
        call_llm,
    )

    assert calls == 2
    assert result.status == "unsat"
    assert result.constraint_ids == ("P1", "P2")


def test_new_unsat_core_is_reusable_for_previous_path() -> None:
    first = _path(
        selection_id="S5-P1",
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 10,
                "condition": "x == 1",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
            {
                "constraint_id": "P2",
                "function_name": "f",
                "line": 11,
                "condition": "x == 1",
                "value": "false",
                "enforceable": True,
                "status": "resolved",
            },
        ),
    )
    second = _path(
        selection_id="S5-P2",
        reported_path_constraints=first.reported_path_constraints,
    )
    registry = UnsatCoreRegistry()

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del prompt, max_tokens
        assert "branch constraints" not in system
        return json.dumps({
            "status": "unsat",
            "confidence": "high",
            "constraint_ids": ["P1", "P2"],
            "witness": {},
            "conflicts": [{
                "constraint_ids": ["P1", "P2"],
                "reason": "x must be both one and not one",
            }],
            "reason": "x must be both one and not one",
        })

    solved = solve_stage5_path_constraints(
        second,
        None,
        _report(),
        call_llm,
        registry,
    )
    reused = match_stage5_path_unsat_core(first, None, registry)

    assert solved.status == "unsat"
    assert reused is not None
    assert reused.status == "unsat"
    assert reused.method == "unsat_core_reuse"


def test_compressed_payload_deduplicates_branches_and_shared_evidence() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S5-P1:B001",
                "function_name": "f",
                "line": 10,
                "condition": "x > 0",
                "outcome": "T",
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
            },
        ),
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "value_assignment",
                "target": "x",
                "expression": "1",
                "function_name": "f",
                "line": 8,
                "summary": {
                    "effect": "assignment",
                    "unused_internal_field": "drop me",
                },
            },
            {
                "constraint_id": "S5-P1:SF002",
                "kind": "memory_effect",
                "target": "x",
                "expression": "1",
                "function_name": "f",
                "line": 8,
                "summary": {"effect": "write"},
            },
        ),
        source_context=(
            "// ===== f =====\n"
            "8 | x = 1; // PATH: x > 0\n"
            "// Executed CFG expressions (authoritative):\n"
            "// - block 0: x = 1\n"
        ),
    )
    facts = _build_facts(path, None)

    payload = build_stage5_solver_payload(
        path,
        facts,
        report_metadata=SimpleNamespace(bug_type="null dereference"),
    )

    assert payload["branches"] == [{
        "ids": ["P1"],
        "cond": "x > 0",
        "truth": True,
        "at": "f:10",
    }]
    assert "evidence" not in payload
    assert "source" not in payload
    assert "construction_policy" not in payload
    assert "relevance_filter" not in payload
    assert all("summary" not in item for item in payload["facts"])
    assert "unused_internal_field" not in json.dumps(payload)
    assert all("expr" in item for item in payload["facts"])


def test_stage5_payload_normalizes_and_merges_repeated_constraints() -> None:
    formula = {
        "op": "or",
        "args": [
            {"op": "symbol", "name": "x"},
            {"op": "symbol", "name": "y"},
        ],
    }
    path = _path(
        path_constraints=(
            {
                "constraint_id": "B1",
                "function_name": "f",
                "line": 10,
                "condition": "x || y",
                "outcome": "F",
                "formula": formula,
            },
            {
                "constraint_id": "B2",
                "function_name": "f",
                "line": 11,
                "condition": "x || y",
                "outcome": "F",
                "formula": formula,
            },
            {
                "constraint_id": "B3",
                "function_name": "f",
                "line": 20,
                "condition": "; i < n; ++i",
                "outcome": "T",
            },
        ),
        instantiated_semantic_facts=(
            {
                "constraint_id": "SF1",
                "kind": "value_assignment",
                "target": "x",
                "expression": "int x",
                "function_name": "f",
                "line": 5,
                "memory_state": "initialized",
            },
            {
                "constraint_id": "SF2",
                "kind": "memory_effect",
                "target": "x",
                "expression": "memset(&x, 0, sizeof(x));",
                "function_name": "f",
                "line": 6,
                "memory_access": "write",
                "memory_writes": ["x"],
                "memory_state": "defined",
                "certainty": "possible",
            },
            {
                "constraint_id": "SF3",
                "kind": "memory_effect",
                "target": "x",
                "expression": "memset(&x, 0, sizeof(x));",
                "function_name": "f",
                "line": 6,
                "memory_access": "read_write",
                "memory_writes": ["x"],
                "memory_state": "defined",
                "certainty": "definite",
            },
        ),
    )

    payload = build_stage5_solver_payload(
        path,
        _build_facts(path, None),
    )

    repeated = next(
        branch for branch in payload["branches"]
        if "B1" in branch["ids"]
    )
    assert repeated["ids"] == ["B1", "B2"]
    assert repeated["parts"] == [
        {"expr": "x", "truth": False},
        {"expr": "y", "truth": False},
    ]
    loop_branch = next(
        branch for branch in payload["branches"]
        if "B3" in branch["ids"]
    )
    assert loop_branch["cond"] == "i < n"
    assert all(fact["id"] != "SF1" for fact in payload["facts"])
    memory = next(
        fact for fact in payload["facts"]
        if "SF3" in fact.get("ids", [fact["id"]])
    )
    assert memory["id"] == "SF3"
    assert memory["mem"]["access"] == "read_write"


def test_stage5_payload_preserves_structured_memory_accesses() -> None:
    path = _path(
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "memory_effect",
                "target": "ad.storage",
                "expression": "memcpy(&ad.storage, source, addrlen)",
                "function_name": "f",
                "line": 8,
                "memory_access": "read_write",
                "memory_reads": ["source", "addrlen"],
                "memory_writes": ["ad.storage"],
                "memory_state": "partially_defined",
                "memory_accesses": [
                    {
                        "operation": "write",
                        "target": "ad.storage",
                        "expression": "memcpy(&ad.storage, source, addrlen)",
                        "source": "source",
                        "length": "addrlen",
                        "certainty": "definite",
                    },
                ],
                "summary": {"callee": "memcpy"},
            },
        ),
        source_context="// ===== f =====\n8 | memcpy(&ad.storage, source, addrlen);",
    )

    payload = build_stage5_solver_payload(
        path,
        _build_facts(path, None),
        report_metadata=SimpleNamespace(bug_type="undefined memory read"),
    )

    fact = payload["facts"][0]
    assert fact["mem"]["access"] == "read_write"
    assert fact["mem"]["reads"] == ["source", "addrlen"]
    assert fact["mem"]["writes"] == ["ad.storage"]
    assert fact["mem"]["state"] == "partially_defined"
    assert "ops" not in fact["mem"]


def test_constraint_payload_drops_unrelated_and_duplicate_context() -> None:
    path = _path(
        fault_variables=("msg",),
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 4,
                "condition": "ctx->read_enabled",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
            {
                "constraint_id": "P2",
                "function_name": "f",
                "line": 8,
                "condition": "msg != nullptr",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
            {
                "constraint_id": "P3",
                "function_name": "f",
                "line": 10,
                "condition": "guard_enabled",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
        ),
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "value_assignment",
                "target": "msg",
                "expression": "nullptr",
                "function_name": "f",
                "line": 6,
                "guard": "P3",
                "summary": {},
            },
            {
                "constraint_id": "S5-P1:SF002",
                "kind": "control_effect",
                "target": "guard_enabled",
                "expression": "guard_enabled",
                "function_name": "f",
                "line": 10,
                "guard": "P3",
                "summary": {"condition": "guard_enabled"},
            },
        ),
        callee_information=(
            {
                "callee_id": "CI1",
                "callee": "known_local",
                "line": 7,
                "mode": "expanded_source",
                "explored": True,
                "contract_id": "C:known_local",
            },
        ),
    )

    facts = _build_facts(path, None)
    selected, audit = _select_llm_prompt_facts(
        path,
        facts,
        report_metadata=SimpleNamespace(
            function_name="f",
            bug_line=20,
        ),
    )
    payload = build_stage5_solver_payload(
        path,
        selected,
        report_metadata=SimpleNamespace(),
    )

    branch_ids = [
        constraint_id
        for branch in payload["branches"]
        for constraint_id in branch["ids"]
    ]
    assert "P1" not in branch_ids
    assert {"P2", "P3"}.issubset(branch_ids)
    assert [item["id"] for item in payload["facts"]] == ["S5-P1:SF001"]
    assert payload["facts"][0]["expr"] == "nullptr"
    assert "guard" not in payload["facts"][0]
    assert payload["callees"] == []
    assert audit["excluded_branch_fact_count"] >= 1


def test_sat_witness_is_checked_against_omitted_report_constraint() -> None:
    path = _path(
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 10,
                "condition": "x == 1",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
        ),
    )

    reason, ids = _witness_formula_conflict(path, {"x": "0"})

    assert "report condition" in reason
    assert ids == ("P1",)


def test_local_witness_cache_reuses_identical_component() -> None:
    x_fact = SolverFact(
        constraint_id="P1",
        kind="reported_path",
        text="x == 1 is true",
        function_name="f",
        line=10,
        metadata={
            "condition": "x == 1",
            "truth": True,
            "formula": {
                "op": "eq",
                "args": [
                    {"op": "symbol", "name": "x"},
                    {"op": "const", "value": 1},
                ],
            },
        },
    )
    y_fact = SolverFact(
        constraint_id="P2",
        kind="value_assignment",
        text="y = 2",
        function_name="f",
        line=11,
        metadata={"subject": "y", "expression": "2"},
    )
    components = partition_constraint_components((x_fact, y_fact))
    assert len(components) == 2

    cache = LocalWitnessCache()
    cache.store((x_fact,), {"x": "1"})
    remaining, witness, hits = cache.prepare((x_fact,))

    assert remaining == ()
    assert witness == {"x": "1"}
    assert hits == 1


def test_solver_strategy_uses_full_solve_for_relation_backed_constraints() -> None:
    fact = SolverFact(
        constraint_id="P1",
        kind="reported_path",
        text="state != 0 is true",
        function_name="decode",
        line=92,
        metadata={
            "condition": "state != 0",
            "truth": True,
        },
    )

    strategy, audit = choose_solver_strategy(
        (fact,),
        relation_count=1,
    )

    assert strategy == "full"
    assert audit["relation_count"] == 1
    assert audit["largest_component_size"] == 1


def test_abstract_model_witness_is_split_into_scalar_assignments() -> None:
    witness = _normalize_witness({
        "abstract_model": (
            "state=24; byte=0 and ready=true; "
            "length=4, i=2"
        ),
    })

    assert witness["state"] == "24"
    assert witness["byte"] == "0"
    assert witness["ready"] == "true"
    assert witness["length"] == "4"
    assert witness["i"] == "2"
    assert "abstract_model" not in witness


def test_empty_sat_witness_gets_one_structured_repair_call() -> None:
    calls = 0

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal calls
        del prompt, max_tokens
        calls += 1
        if "Normalize one existing satisfiable constraint witness" in system:
            return json.dumps({
                "status": "sat",
                "confidence": "high",
                "constraint_ids": [],
                "witness": {"flag": "true"},
                "conflicts": [],
                "reason": "normalized",
            })
        return json.dumps({
            "status": "sat",
            "confidence": "high",
            "constraint_ids": ["P1"],
            "witness": {},
            "conflicts": [],
            "reason": "initial witness omitted",
        })

    path = _path(
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 10,
                "condition": "flag",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
        ),
    )

    result = solve_stage5_path_constraints(
        path,
        None,
        _report(),
        call_llm,
        defer_construction=True,
    )

    assert calls == 2
    assert result.status == "sat"
    assert result.witness["flag"] == "true"
    assert result.constraint_solve["witness_repair"]["requested"] is True
    assert result.constraint_solve["witness_repair"]["success"] is True


def test_utf8_dfa_relation_is_added_to_solver_payload(tmp_path) -> None:
    values = [0] * (256 + 108)
    values[256 + 12] = 12
    source = tmp_path / "decode.c"
    source.write_text(
        "#define UTF8_ACCEPT 0\n"
        "#define UTF8_REJECT 12\n"
        "static const uint8_t utf8d[] = {"
        + ",".join(str(value) for value in values)
        + "};\n",
        encoding="utf-8",
    )
    path = _path(
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "decode",
                "file": str(source),
                "line": 90,
                "condition": "decode(state, byte) == UTF8_REJECT",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
        ),
    )

    payload = build_stage5_solver_payload(
        path,
        _build_facts(path, None),
        report_metadata=SimpleNamespace(),
    )

    relation = payload["relations"][0]
    assert relation["name"] == "utf8_dfa"
    assert relation["accept"] == 0
    assert relation["reject"] == 12
    assert 0 in relation["reject_predecessors"]["12"]
    assert relation["byte_type_examples"]["0"] == 0
    assert "input state is a key" in relation["semantics"]


def test_non_unsat_relevant_tier_falls_back_to_full_constraint_tier() -> None:
    calls: list[list[str]] = []

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, max_tokens
        payload = json.loads(prompt.split("\n\n", 1)[1])
        ids = [
            constraint_id
            for branch in payload["branches"]
            for constraint_id in branch["ids"]
        ]
        calls.append(ids)
        if "P1" not in ids:
            return json.dumps({
                "status": "sat",
                "confidence": "high",
                "constraint_ids": ["P2"],
                "witness": {"msg": "non-null"},
                "conflicts": [],
                "reason": "relevant subset is satisfiable",
            })
        return json.dumps({
            "status": "unsat",
            "confidence": "high",
            "constraint_ids": ["P1", "P2"],
            "witness": {},
            "conflicts": [{
                "constraint_ids": ["P1", "P2"],
                "reason": "full path conflict",
            }],
            "reason": "full path conflict",
        })

    path = _path(
        fault_variables=("msg",),
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 5,
                "condition": "ctx->read_enabled",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
            {
                "constraint_id": "P2",
                "function_name": "f",
                "line": 8,
                "condition": "msg != nullptr",
                "value": "true",
                "enforceable": True,
                "status": "resolved",
            },
        ),
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "memory_effect",
                "target": "msg",
                "expression": "use(msg)",
                "function_name": "f",
                "line": 7,
                "memory_access": "read",
                "memory_reads": ["msg"],
                "summary": {},
            },
            *(
                {
                    "constraint_id": f"S5-P1:SF{i + 1:03d}",
                    "kind": "memory_effect",
                    "target": "msg",
                    "expression": "read(msg)",
                    "function_name": "f",
                    "line": 20 + i,
                    "memory_access": "read",
                    "memory_reads": ["msg"],
                    "summary": {},
                }
                for i in range(24)
            ),
        ),
    )

    result = solve_stage5_path_constraints(
        path,
        None,
        _report(),
        call_llm,
    )

    assert len(calls) == 2
    assert "P1" not in calls[0]
    assert "P1" in calls[1]
    assert result.status == "unsat"
    assert result.constraint_solve["solver_tiers"] == ["relevant", "full"]


def test_construction_payload_contains_only_source_and_solver_result() -> None:
    path = _path(
        callee_information=(
            {
                "callee_id": "CI1",
                "callee": "memcpy",
                "line": 8,
                "mode": "external_contract",
                "explored": True,
                "contract_id": "SF1",
            },
        ),
        source_context=(
            "// ===== f =====\n"
            "8 | memcpy(&ad.storage, source, addrlen);\n"
            "// Executed CFG expressions (authoritative):\n"
            "// - block 0: memcpy(&ad.storage, source, addrlen)\n"
            "// ===== SELECTED EXACT CFG PATH =====\n"
            "8 | duplicated exact path line\n"
        ),
    )
    solver_result = {
        "status": "sat",
        "confidence": "high",
        "witness": {"addrlen": "16"},
        "constraint_ids": ["P1", "SF1"],
        "reason": "constraints are satisfiable",
    }

    payload = build_stage5_construction_payload(
        path,
        solver_result,
        report_metadata=SimpleNamespace(
            bug_type="undefined value",
            function_name="f",
            bug_file="f.cc",
            bug_line=8,
        ),
    )

    assert payload["constraint_solve"] == {
        key: value for key, value in solver_result.items()
        if key != "witness"
    }
    assert payload["witness"] == {"addrlen": "16"}
    assert (
        payload["decision_policy"]["nonnull_contract_reports"]
        .startswith("A null argument")
    )
    assert "constraints" not in payload
    assert "facts" not in payload
    assert "memcpy(&ad.storage" in payload["source"]
    assert "Executed CFG expressions" not in payload["source"]
    assert "duplicated exact path line" not in payload["source"]
    assert payload["callees"][0]["mode"] == "external_contract"


def test_solver_payload_carries_witness_state_model() -> None:
    model = WitnessStateModel(
        global_constants=(
            StateOrigin(
                symbol="nindex",
                value="4",
                origin_kind="global_initializer",
                evidence_id="global:nindex",
            ),
        ),
    )

    payload = build_stage5_solver_payload(
        _path(),
        (),
        witness_state=model,
    )

    assert payload["state_model"]["global_constants"][0]["value"] == "4"


def test_null_dereference_effect_is_omitted_from_solver_constraints() -> None:
    fact = SolverFact(
        constraint_id="SF-NULL",
        kind="value_assignment",
        text="pVal.db.errCode = 21",
        function_name="f",
        line=8,
        metadata={
            "subject": "pVal.db.errCode",
            "expression": "21",
            "summary": {
                "null_dereference": True,
                "null_pointer": "pVal",
            },
        },
    )

    payload = build_stage5_solver_payload(_path(), (fact,))

    assert payload["facts"] == []


def test_null_dereference_effect_reaches_construction_validation() -> None:
    path = _path(instantiated_semantic_facts=(
        {
            "constraint_id": "SF-NULL",
            "kind": "value_assignment",
            "target": "pVal.db.errCode",
            "expression": "pVal->db->errCode = 21",
            "function_name": "f",
            "line": 8,
            "pre_state": "pVal.db.errCode#0@g0",
            "post_state": "pVal.db.errCode#1@g0",
            "certainty": "definite",
            "summary": {
                "null_dereference": True,
                "null_pointer": "pVal",
                "null_pointer_version": "pVal#0@g0",
            },
        },
    ))

    payload = build_stage5_construction_payload(
        path,
        {
            "status": "sat",
            "confidence": "high",
            "witness": {"pVal": None},
            "constraint_ids": ["P1"],
            "reason": "constraints are satisfiable",
        },
        report_metadata=SimpleNamespace(
            bug_type="Dereference of null pointer",
            function_name="f",
            bug_file="f.cc",
            bug_line=8,
        ),
    )

    assert payload["local_state_effects"][0]["null_dereference"] is True
    assert payload["local_state_effects"][0]["null_pointer"] == "pVal"


def test_empty_construction_response_retries_without_thinking() -> None:
    calls = 0

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        nonlocal calls
        del system, prompt, max_tokens
        calls += 1
        if calls == 1:
            return ""
        return json.dumps({
            "verdict": "tp",
            "constructible": True,
            "bug_reachable": True,
            "confidence": "high",
            "construction_evidence": [
                "malloc allocates the object and the error return leaks it.",
            ],
            "missing_information": [],
            "reason": "The allocation is leaked.",
        })

    solution = ConstraintSolution(
        status="sat",
        bug_reachable=None,
        confidence="high",
        reason="sat",
        constraint_ids=("P1",),
        witness={"allocated": 1},
        constraint_solve={
            "status": "sat",
            "witness_quality": {"poor": False},
        },
    )

    completed = validate_stage5_path_construction(
        _report(),
        _path(source_context="8 | malloc(sizeof(value));"),
        solution,
        call_llm,
    )

    assert calls == 2
    assert completed.status == "sat"


def test_construction_payload_includes_relevant_executed_assignments() -> None:
    path = _path(
        instantiated_semantic_facts=(
            {
                "kind": "value_assignment",
                "target": "new_frame",
                "expression": "1",
                "function_name": "recv",
                "line": 616,
                "pre_state": "new_frame_1",
                "post_state": "new_frame_2",
                "certainty": "definite",
            },
            {
                "kind": "value_assignment",
                "target": "unrelated",
                "expression": "1",
                "function_name": "recv",
                "line": 617,
            },
        ),
    )

    payload = build_stage5_construction_payload(
        path,
        {
            "status": "sat",
            "witness": {"new_frame": 1},
        },
    )

    assert payload["local_state_effects"] == [{
        "target": "new_frame",
        "expr": "1",
        "at": "recv:616",
        "pre": "new_frame_1",
        "post": "new_frame_2",
        "certainty": "definite",
    }]


def test_nonnull_trigger_can_be_established_by_construction_reason() -> None:
    report = SimpleNamespace(
        metadata=SimpleNamespace(
            bug_type="Argument with 'nonnull' attribute passed null",
        ),
    )
    path = _path(
        source_context=(
            "52 | bitfield_(nullptr),\n"
            "668 | memcpy(bitfield_, bitfield, bitfieldLength_);"
        ),
    )

    assert _witness_supports_reported_bug(
        report,
        {"bitfieldLength_": "0"},
        (
            "The constructor leaves bitfield_ null, so the reported call "
            "passes null to memcpy even with zero length."
        ),
        path,
    )


def test_empty_constraint_prompt_has_no_source_context() -> None:
    source = (
        "// ===== f =====\n"
        "1 | x = 1;\n"
        "// Executed CFG expressions (authoritative):\n"
        "// - block 0: x = 1\n"
        "// ===== SELECTED EXACT CFG PATH =====\n"
        "1 | x = 1;\n"
    )

    compacted = _compact_source_for_prompt(source)

    assert "x = 1;" in compacted
    assert "Executed CFG expressions" not in compacted
    assert "// - block" not in compacted
    assert "SELECTED EXACT CFG PATH" not in compacted


def test_prompt_fact_filter_follows_fault_variable_dependencies() -> None:
    path = _path(
        fault_variables=("ad",),
        path_constraints=(
            {
                "constraint_id": "S5-P1:B001",
                "function_name": "f",
                "line": 10,
                "condition": "ad.storage != 0",
                "outcome": "T",
            },
        ),
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "memory_effect",
                "target": "ad.storage",
                "expression": "memcpy(&ad.storage, source, addrlen)",
                "function_name": "f",
                "line": 4,
                "related_variables": ["ad.storage", "source", "addrlen"],
                "summary": {"effect": "write"},
            },
            {
                "constraint_id": "S5-P1:SF002",
                "kind": "value_assignment",
                "target": "addrlen",
                "expression": "sizeof(sockaddr_in)",
                "function_name": "f",
                "line": 3,
                "related_variables": ["addrlen"],
                "summary": {"effect": "assignment"},
            },
            {
                "constraint_id": "S5-P1:SF003",
                "kind": "function_call",
                "target": "logger->log",
                "expression": "logger->log(status)",
                "function_name": "f",
                "line": 20,
                "related_variables": ["logger", "status"],
                "summary": {"effect": "read"},
            },
        ),
    )
    facts = _build_facts(path, None)

    selected, audit = _select_llm_prompt_facts(path, facts)
    ids = {fact.constraint_id for fact in selected}

    assert "S5-P1:B001" in ids
    assert "S5-P1:SF001" in ids
    assert "S5-P1:SF002" in ids
    assert "S5-P1:SF003" not in ids
    assert audit["excluded_fact_count"] == 1


def test_prompt_fact_filter_excludes_facts_after_bug_anchor() -> None:
    path = _path(
        fault_variables=("ad",),
        callee_information=(
            {
                "callee_id": "CI1",
                "callee": "net::getIPv4AddrConfigured",
                "line": 216,
                "mode": "folded_contract",
                "explored": True,
                "contract_id": "C:getIPv4AddrConfigured",
            },
        ),
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "memory_effect",
                "target": "ad.storage",
                "expression": "memcpy(&ad.storage, source, addrlen)",
                "function_name": "f",
                "line": 20,
                "related_variables": ["ad.storage"],
                "summary": {"effect": "write"},
            },
        ),
    )
    facts = _build_facts(path, None)

    selected, audit = _select_llm_prompt_facts(
        path,
        facts,
        report_metadata=SimpleNamespace(
            function_name="f",
            bug_line=10,
        ),
    )

    assert selected == ()
    assert audit["excluded_after_bug_anchor"] == 1


def test_prompt_fact_filter_follows_structured_memory_dependencies() -> None:
    path = _path(
        fault_variables=("ad",),
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "memory_effect",
                "target": "ad.storage",
                "expression": "memcpy(&ad.storage, source, addrlen)",
                "function_name": "f",
                "line": 4,
                "memory_access": "read_write",
                "memory_reads": ["source", "addrlen"],
                "memory_writes": ["ad.storage"],
                "memory_state": "partially_defined",
                "summary": {"callee": "memcpy"},
            },
            {
                "constraint_id": "S5-P1:SF002",
                "kind": "value_assignment",
                "target": "addrlen",
                "expression": "sizeof(sockaddr_in)",
                "function_name": "f",
                "line": 3,
                "memory_access": "write",
                "memory_writes": ["addrlen"],
                "memory_state": "defined",
                "summary": {},
            },
            {
                "constraint_id": "S5-P1:SF003",
                "kind": "function_call",
                "target": "logger->log",
                "expression": "logger->log(status)",
                "function_name": "f",
                "line": 20,
                "memory_access": "read",
                "memory_reads": ["logger", "status"],
                "summary": {},
            },
        ),
    )

    selected, audit = _select_llm_prompt_facts(
        path,
        _build_facts(path, None),
    )
    ids = {fact.constraint_id for fact in selected}

    assert "S5-P1:SF001" in ids
    assert "S5-P1:SF002" in ids
    assert "S5-P1:SF003" not in ids
    assert audit["included_fact_count"] == 2


def test_path_guard_contract_is_always_sent_to_solver_prompt() -> None:
    path = _path(
        fault_variables=("ad",),
        callee_information=(
            {
                "callee_id": "CI1",
                "callee": "net::getIPv4AddrConfigured",
                "line": 216,
                "mode": "folded_contract",
                "explored": True,
                "contract_id": "C:getIPv4AddrConfigured",
            },
        ),
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "function_return",
                "target": "net::getIPv4AddrConfigured",
                "expression": "ipv4AddrConfigured",
                "function_name": "configure",
                "line": 216,
                "guard": "P1",
                "certainty": "definite",
                "path_guard_contract": True,
                "folded_contract": True,
                "summary": {
                    "folded_contract": True,
                    "path_guard_contract": True,
                    "callee": "aria2::net::getIPv4AddrConfigured",
                },
            },
        ),
    )

    facts = _build_facts(path, None)
    selected, audit = _select_llm_prompt_facts(
        path,
        facts,
    )
    assert [fact.constraint_id for fact in selected] == ["S5-P1:SF001"]
    assert audit["path_guard_contract_count"] == 1

    payload = build_stage5_solver_payload(
        path,
        selected,
        report_metadata=SimpleNamespace(bug_type="undefined value"),
    )
    row = payload["facts"][0]
    assert row["kind"] == "function_return"
    assert row["target"] == "net::getIPv4AddrConfigured"
    assert row["expr"] == "ipv4AddrConfigured"
    assert "guard" not in row
    assert row["folded_contract"] is True
    assert payload["callees"] == []


def test_semantic_fact_ir_replaces_legacy_transitions_and_index_facts() -> None:
    stale = SemanticConstraint(
        constraint_id="SC-STALE",
        kind="guard_effect",
        subject="x",
        expression="x > 0",
        summary={"activation_block": 0},
        function_name="f",
        file="f.cc",
        line=1,
        function_role="dependency",
    )
    path = _path(
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "value_assignment",
                "target": "x",
                "expression": "1",
                "function_name": "f",
                "line": 1,
                "summary": {},
            },
        ),
        reported_state_transitions=(
            {
                "transition_id": "LEGACY",
                "kind": "return",
                "subject": "return",
                "value": "false",
                "function_name": "f",
                "line": 10,
            },
        ),
        witness_blocks_by_function={"f": (0,)},
    )

    facts = _build_facts(path, _index((stale,)))

    assert [fact.constraint_id for fact in facts] == ["S5-P1:SF001"]
    assert facts[0].kind == "value_assignment"


def test_normalized_constant_assignments_ignore_raw_transitions() -> None:
    path = _path(
        instantiated_semantic_facts=(
            {
                "constraint_id": "S5-P1:SF001",
                "kind": "value_assignment",
                "target": "x",
                "expression": "1",
                "summary": {},
            },
        ),
        reported_state_transitions=(
            {
                "transition_id": "RAW",
                "kind": "write",
                "subject": "x",
                "value": "2",
            },
        ),
    )
    facts = _build_facts(path, None)

    assignments, evidence = _constant_assignments(path, facts)

    assert assignments == {"x": "1"}
    assert evidence == {"x": ("S5-P1:SF001",)}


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
                "constraint_id": "S5-P1:B001",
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

    result = solve_stage5_path_constraints(
        path,
        _index((insert_contract, contract)),
        _report(),
        None,
    )

    assert result.status == "unsat"
    assert "contradicting" in result.reason


def test_unsat_core_is_reused_only_when_core_facts_remain() -> None:
    first = _path(
        selection_id="S5-P1",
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

    first_result = solve_stage5_path_constraints(
        first,
        None,
        _report(),
        None,
        unsat_registry=registry,
    )
    second_result = solve_stage5_path_constraints(
        _path(
            selection_id="S5-P2",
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
        selection_id="S5-P3",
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
    changed_result = solve_stage5_path_constraints(
        changed,
        None,
        _report(),
        None,
        unsat_registry=registry,
    )

    assert changed_result.method != "unsat_core_reuse"
    assert changed_result.status == "unknown"


def test_deferred_construction_is_completed_in_second_phase() -> None:
    calls: list[str] = []

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del max_tokens
        if "already known to be satisfiable" in system:
            calls.append("construction")
            return json.dumps({
                "verdict": "not_tp",
                "constructible": True,
                "bug_reachable": False,
                "confidence": "high",
                "construction_evidence": ["witness does not reach bug"],
                "missing_information": [],
                "reason": "reported bug is not reached",
            })
        calls.append("constraint")
        return json.dumps({
            "status": "sat",
            "confidence": "high",
            "constraint_ids": ["S5-P1:B001"],
            "witness": {"x": "1"},
            "conflicts": [],
            "reason": "witness satisfies the constraint",
        })

    path = _path(
        fault_variables=("x",),
        path_constraints=({
            "constraint_id": "S5-P1:B001",
            "condition": "x > 0",
            "outcome": "T",
            "formula": {
                "op": "gt",
                "args": [
                    {"op": "symbol", "name": "x"},
                    {"op": "const", "value": "0"},
                ],
            },
        },),
    )
    pending = solve_stage5_path_constraints(
        path,
        None,
        _report(),
        call_llm,
        defer_construction=True,
    )

    assert calls == ["constraint"]
    assert pending.status == "sat"
    assert pending.construction_validation["status"] == "pending"

    completed = validate_stage5_path_construction(
        _report(),
        path,
        pending,
        call_llm,
    )

    assert calls == ["constraint", "construction"]
    assert completed.status == "sat_no_bug"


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
                "constraint_id": "S5-P1:B001",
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
                "constraint_id": "S5-P1:B002",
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

    result = solve_stage5_path_constraints(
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
                "constraint_id": "S5-P1:B1",
                "function_name": "f",
                "line": 10,
                "condition": "!ps.PushRegexp(re)",
                "outcome": "T",
            },
        ),
    )

    result = solve_stage5_path_constraints(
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
                "constraint_id": "S5-P1:B001",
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
                "constraint_id": "S5-P1:W004",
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
                "constraint_id": "S5-P1:B011",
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
    assert _witness_supports_reported_bug(
        report,
        {"omsg": 1, "queue_push": -500},
        "The queue insertion fails after allocation.",
        path,
        (
            "malloc allocates omsg successfully.",
            "queue_push returns an error and the allocated object is leaked.",
        ),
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


def test_undefined_bug_can_be_supported_by_construction_evidence() -> None:
    report = SimpleNamespace(
        metadata=SimpleNamespace(
            bug_type="Result of operation is garbage or undefined",
        ),
    )
    path = _path(
        source_context=(
            "// ===== SELECTED EXACT CFG PATH =====\n"
            "649 | uint32_t codep;\n"
            "650 | decode(&ctx->imsg->utf8state, &codep, iocb.data[i]);\n"
            " 93 | (byte & 0x3fu) | (*codep << 6);"
        ),
    )

    assert _witness_supports_reported_bug(
        report,
        {
            "ctx->imsg->utf8statebeforedecode": "24",
            "decode(...)": "12",
        },
        "The SAT witness reaches decode with a non-accept UTF-8 state.",
        path,
        (
            "decode line 93 evaluates (*codep << 6), reading the "
            "uninitialized codep value supplied from line 650.",
        ),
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
                "constraint_id": "S5-P1:B001",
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


def test_terminal_fatal_after_allocation_is_a_leak_endpoint() -> None:
    report = SimpleNamespace(
        metadata=SimpleNamespace(bug_type="Memory leak"),
    )
    path = _path(source_context=(
        "// ===== SELECTED EXACT CFG PATH =====\n"
        "313 | char* buffer = (char*)malloc(8);\n"
        "320 | if (child_pid_ == -1) {\n"
        "321 | GOOGLE_LOG(FATAL) << \"fork failed\";\n"
        "322 | }\n"
    ))
    solution = ConstraintSolution(
        status="sat",
        bug_reachable=None,
        confidence="high",
        reason="constraints are satisfiable",
        constraint_ids=("P1",),
        witness={"buffer": "allocated", "child_pid_": "-1"},
        constraint_solve={
            "status": "sat",
            "confidence": "high",
            "constraint_ids": ["P1"],
            "witness": {
                "buffer": "allocated",
                "child_pid_": "-1",
            },
            "witness_quality": {"poor": False},
        },
    )

    def call_llm(system: str, prompt: str, max_tokens: int) -> str:
        del system, prompt, max_tokens
        return json.dumps({
            "verdict": "not_tp",
            "constructible": True,
            "bug_reachable": False,
            "confidence": "high",
            "construction_evidence": [
                "The buffer is allocated at line 313.",
                "GOOGLE_LOG(FATAL) terminates at line 321 before free.",
            ],
            "missing_information": [],
            "reason": (
                "Fatal termination occurs before the function exit and no "
                "free call is executed."
            ),
        })

    completed = validate_stage5_path_construction(
        report,
        path,
        solution,
        call_llm,
    )

    assert completed.status == "sat"
    assert completed.bug_reachable is True
    assert (
        completed.construction_validation["deterministic_override"]
        == "fatal_terminal_leak"
    )


def test_reported_output_not_written_suppresses_exploratory_callee_write() -> None:
    path = _path(instantiated_semantic_facts=(
        {
            "constraint_id": "S5-P1:SF010",
            "kind": "function_call_contract",
            "function_name": "GetRange",
            "line": 852,
            "target": "min",
            "expression": "GetRange returns without writing min",
            "summary": {
                "callee": "GetRange",
                "output_parameter": "min",
                "outputs_not_written": ["min"],
                "caller_function": "InitializeSettings",
                "call_line": 492,
            },
        },
        {
            "constraint_id": "S5-P1:SF011",
            "kind": "value_assignment",
            "function_name": "GetRange",
            "line": 848,
            "target": "min",
            "expression": "0.0f",
            "summary": {},
        },
    ))

    facts = _build_facts(path, None)
    payload = build_stage5_construction_payload(
        path,
        {
            "status": "sat",
            "witness": {"min": "uninitialized"},
            "witness_quality": {"required_keys": ["min"]},
        },
    )

    assert [fact.constraint_id for fact in facts] == ["S5-P1:SF010"]
    assert payload["semantic_contracts"][0]["outputs_not_written"] == ["min"]
    assert payload["decision_policy"]["output_parameter_not_written"]


def test_expanded_branch_is_not_a_report_fixed_construction_fact() -> None:
    path = _path(
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "source": "report_anchor",
                "event_numbers": [2],
                "function_name": "f",
                "line": 10,
                "condition": "trx == nullptr",
                "value": "true",
                "status": "resolved",
                "enforceable": True,
            },
            {
                "constraint_id": "P2",
                "source": "expanded_branch",
                "event_numbers": [],
                "function_name": "helper",
                "line": 20,
                "condition": "fld == nullptr",
                "value": "true",
                "status": "conservative_all_successors",
                "enforceable": False,
            },
            {
                "constraint_id": "RA3",
                "source": "report_assumption",
                "event_numbers": [3],
                "function_name": "f",
                "line": 10,
                "condition": "trx == __null",
                "value": "true",
                "status": "resolved",
                "enforceable": True,
            },
        ),
    )

    facts = _build_facts(path, None)
    payload = build_stage5_construction_payload(
        path,
        {
            "status": "sat",
            "witness": {"trx": "null"},
            "witness_quality": {"required_keys": ["trx"]},
        },
    )

    assert not _is_report_fixed_constraint(
        path.reported_path_constraints[1]
    )
    assert [fact.constraint_id for fact in facts] == ["P1", "RA3"]
    assert [
        item["constraint_id"]
        for item in payload["report_bound_constraints"]
    ] == ["P1", "RA3"]


def test_sat_witness_must_satisfy_selected_branch_formula() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S5-P4:B002",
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
    assert constraint_ids == ("S5-P4:B002",)


def test_missing_formula_symbol_is_unknown_not_false() -> None:
    formula = {
        "op": "not",
        "args": [{"op": "symbol", "name": "logger_"}],
    }

    assert _evaluate_formula(formula, {}) is None


def test_narrative_witness_normalizes_non_null_symbol() -> None:
    witness = _normalize_witness({
        "variable": (
            "logger_ non-null; rv != -1; "
            "logger->levelEnabled(Logger::A2_INFO)=false"
        ),
    })
    formula = {
        "op": "not",
        "args": [{"op": "symbol", "name": "logger_"}],
    }

    assert witness["logger_"] == "non-null"
    assert witness["logger->levelEnabled(Logger::A2_INFO)"] == "false"
    assert _evaluate_formula(formula, witness) is False


def test_witness_normalization_preserves_identifier_case() -> None:
    witness = _normalize_witness({
        "bitfieldLength_": "bitfieldLength",
        "sa_family": "AF_INET",
        "flag": "FALSE",
    })

    assert witness["bitfieldLength_"] == "bitfieldLength"
    assert witness["sa_family"] == "AF_INET"
    assert witness["flag"] == "false"


def test_narrative_logger_witness_does_not_conflict_with_false_branch() -> None:
    path = _path(
        path_constraints=(
            {
                "constraint_id": "S5-P1:B001",
                "condition": "!logger_",
                "outcome": "F",
                "formula": {
                    "op": "not",
                    "args": [{"op": "symbol", "name": "logger_"}],
                },
            },
        ),
    )
    witness = _normalize_witness({
        "variable": "logger_ non-null; levelEnabled=false",
    })

    reason, constraint_ids = _witness_formula_conflict(path, witness)

    assert reason == ""
    assert constraint_ids == ()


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


def test_placeholder_predicates_are_not_treated_as_stable_state() -> None:
    path = _path()
    facts = (
        SolverFact(
            constraint_id="P1",
            kind="path",
            text="!? is true",
            function_name="f",
            line=10,
            metadata={"condition": "!?", "truth": True},
        ),
        SolverFact(
            constraint_id="P2",
            kind="path",
            text="? is true",
            function_name="f",
            line=20,
            metadata={"condition": "?", "truth": True},
        ),
    )

    reason, constraint_ids = _stable_predicate_conflicts(path, facts)

    assert reason == ""
    assert constraint_ids == ()


def test_placeholder_branches_are_not_sent_to_solver() -> None:
    path = _path(
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "function_name": "f",
                "line": 10,
                "condition": "!?",
                "value": "true",
                "enforceable": True,
            },
            {
                "constraint_id": "P2",
                "function_name": "f",
                "line": 20,
                "condition": "?",
                "value": "true",
                "enforceable": True,
            },
        ),
    )

    payload = build_stage5_solver_payload(
        path,
        _build_facts(path, None),
    )

    assert payload["branches"] == []


def test_false_literal_required_true_is_immediately_unsat() -> None:
    reason, constraint_ids = _literal_branch_conflict((
        SolverFact(
            constraint_id="P1",
            kind="reported_path",
            text="false is true",
            function_name="f",
            line=10,
            metadata={
                "condition": "false",
                "truth": True,
                "formula": {"op": "const", "value": "false"},
            },
        ),
    ))

    assert "literal false" in reason
    assert constraint_ids == ("P1",)


def test_asserted_call_result_conflicts_with_selected_return_path() -> None:
    reason, constraint_ids = _return_contract_conflicts(
        (
            SolverFact(
                constraint_id="RET",
                kind="function_return",
                text="false",
                function_name="GroupVarintDecoder::next",
                line=554,
                metadata={
                    "callee": "GroupVarintDecoder::next",
                    "summary": {"value": "false"},
                },
            ),
        ),
        path=_path(
            source_context="206 | EXPECT_TRUE(gv.next(&v));",
        ),
    )

    assert "opposite result" in reason
    assert constraint_ids == ("RET",)


def test_reported_nonnull_call_contract_is_not_a_feasibility_failure() -> None:
    facts = (
        SolverFact(
            constraint_id="CALL",
            kind="function_call_contract",
            text="strcasecmp requires non-null arguments",
            function_name="main",
            line=302,
            metadata={"summary": {"callee": "strcasecmp"}},
        ),
        SolverFact(
            constraint_id="P1",
            kind="reported_path",
            text="call is reported",
            function_name="main",
            line=302,
            metadata={"truth": True},
        ),
    )
    metadata = SimpleNamespace(
        bug_type="Argument with 'nonnull' attribute passed null",
        function_name="main",
        bug_line=302,
    )

    filtered = _filter_reported_contract_violations(facts, metadata)

    assert [fact.constraint_id for fact in filtered] == ["P1"]


def test_member_object_invariant_rejects_impossible_field_pair() -> None:
    reason, constraint_ids = _witness_object_invariant_conflict(
        (
            SolverFact(
                constraint_id="INV",
                kind="object_invariant",
                text="filterEnabled_ -> filterBitfield_ != NULL",
                function_name="BitfieldMan::getCompletedLength",
                line=825,
                metadata={
                    "summary": {
                        "type_name": "BitfieldMan",
                        "antecedent_field": "filterEnabled_",
                        "consequent_field": "filterBitfield_",
                    },
                },
            ),
        ),
        {
            "filterEnabled_": True,
            "filterBitfield_": None,
        },
    )

    assert "filterEnabled_=true" in reason
    assert constraint_ids == ("INV",)


def test_closed_domain_rejects_enum_value_outside_members() -> None:
    facts = (
        SolverFact(
            constraint_id="DOMAIN",
            kind="value_constraint",
            text="in_domain(reader.type)",
            function_name="reader_init",
            line=36,
            metadata={
                "subject": "reader.type",
                "summary": {
                    "domain": ["GRPC_BB_RAW"],
                    "closed_world": True,
                },
            },
        ),
    )

    reason, constraint_ids = _witness_closed_domain_conflict(
        facts,
        {"reader.type": "GRPC_BB_SLICE_BUFFER"},
    )

    assert "closed domain" in reason
    assert constraint_ids == ("DOMAIN",)


def test_member_invariant_conflicts_with_selected_null_branch() -> None:
    facts = (
        SolverFact(
            constraint_id="INV",
            kind="object_invariant",
            text="filterEnabled_ -> filterBitfield_ != NULL",
            metadata={
                "summary": {
                    "antecedent_field": "filterEnabled_",
                    "consequent_field": "filterBitfield_",
                },
            },
        ),
        SolverFact(
            constraint_id="P1",
            kind="path",
            text="filterEnabled_ is true",
            metadata={
                "condition": "useFilter && filterEnabled_",
                "truth": True,
                "formula": {
                    "op": "and",
                    "args": [
                        {"op": "symbol", "name": "useFilter"},
                        {"op": "symbol", "name": "filterEnabled_"},
                    ],
                },
            },
        ),
        SolverFact(
            constraint_id="P2",
            kind="path",
            text="!filterBitfield_ is true",
            metadata={"condition": "!filterBitfield_", "truth": True},
        ),
    )

    reason, constraint_ids = _member_invariant_path_conflict(facts)

    assert "violating object invariant" in reason
    assert constraint_ids == ("INV", "P1", "P2")


def test_witness_cannot_replace_fixed_call_argument_literal() -> None:
    path = _path(source_context=(
        "int\n"
        "ares_getopt(int nargc, char * const nargv[], const char *ostr)\n"
        "{\n"
        "  return 0;\n"
        "}\n"
        "while ((c = ares_getopt(argc, argv, \"df:s:c:t:T:U:\")) != -1)\n"
    ))

    reason, _ = _witness_source_literal_conflict(
        path,
        {"ostr": "A:"},
    )

    assert "passes literal" in reason


def test_call_assignment_propagates_into_simple_return_symbol() -> None:
    bindings = _source_call_return_bindings(
        'while ((c = ares_getopt(argc, argv, "dt:")) != -1)',
        (
            SolverFact(
                constraint_id="RET",
                kind="function_return",
                text="optopt",
                function_name="ares_getopt",
                line=121,
                metadata={"summary": {"value": "optopt"}},
            ),
        ),
        {"c": 116},
    )

    assert bindings == {"optopt": 116}


def test_finite_domains_are_scoped_by_symbol_version() -> None:
    facts = (
        SolverFact(
            constraint_id="P3",
            kind="reported_path",
            text="slot == 255 is true",
            function_name="f",
            line=10,
            metadata={
                "condition": "slot == UINT8_MAX",
                "truth": True,
                "symbol_versions": {"slot": "slot#1@g0"},
            },
        ),
        SolverFact(
            constraint_id="P10",
            kind="reported_path",
            text="slot == 255 is false",
            function_name="f",
            line=20,
            metadata={
                "condition": "slot == UINT8_MAX",
                "truth": False,
                "symbol_versions": {"slot": "slot#0@g2"},
            },
        ),
    )

    assert _finite_domain_conflicts(facts) == ("", ())


def test_same_predicate_in_different_ssa_generations_is_independent() -> None:
    path = _path()
    facts = (
        SolverFact(
            constraint_id="B1",
            kind="path",
            text="condition is false",
            function_name="f",
            line=10,
            metadata={
                "condition": "fd.val < 0",
                "truth": False,
                "invocation_id": "f@region0:<root>@0",
                "symbol_versions": {"fd.val": "fd.val#0@g0"},
            },
        ),
        SolverFact(
            constraint_id="B2",
            kind="path",
            text="condition is true",
            function_name="f",
            line=20,
            metadata={
                "condition": "fd.val < 0",
                "truth": True,
                "invocation_id": "f@region0:<root>@0",
                "symbol_versions": {"fd.val": "fd.val#0@g1"},
            },
        ),
    )

    assert _stable_predicate_conflicts(path, facts) == ("", ())


def test_call_boundary_breaks_textual_predicate_identity() -> None:
    path = _path(reported_state_transitions=(
        {
            "transition_id": "S1",
            "kind": "call",
            "function_name": "f",
            "line": 15,
            "invocation_id": "f@region0:<root>@0",
        },
    ))
    facts = (
        SolverFact(
            constraint_id="B1",
            kind="path",
            text="condition is false",
            function_name="f",
            line=10,
            metadata={
                "condition": "fd.val < 0",
                "truth": False,
                "invocation_id": "f@region0:<root>@0",
            },
        ),
        SolverFact(
            constraint_id="B2",
            kind="path",
            text="condition is true",
            function_name="f",
            line=20,
            metadata={
                "condition": "fd.val < 0",
                "truth": True,
                "invocation_id": "f@region0:<root>@0",
            },
        ),
    )

    assert _stable_predicate_conflicts(path, facts) == ("", ())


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
