"""Tests for source-grounded Stage 5 witness validation."""

from __future__ import annotations

from types import SimpleNamespace

from pipeline.llm_constraint_solver import SolverFact
from pipeline.witness_provenance import (
    audit_witness,
    build_witness_state_model,
)


def _path(
    source,
    *,
    function_lines,
    state_transitions=(),
    semantic_facts=(),
):
    return SimpleNamespace(
        reported_path_constraints=(
            {
                "constraint_id": "P1",
                "file": str(source),
                "function_name": "target",
                "line": 2,
            },
        ),
        state_transitions=state_transitions,
        source_lines_by_function={
            "target": tuple(function_lines),
        },
        instantiated_semantic_facts=semantic_facts,
    )


def test_witness_cannot_overwrite_stable_global_initializer(tmp_path) -> None:
    source = tmp_path / "global.cpp"
    source.write_text(
        "const int nindex = 4;\n"
        "void target() {\n"
        "  (void)nindex;\n"
        "}\n",
        encoding="utf-8",
    )
    path = _path(source, function_lines=(1, 3, 4))

    model = build_witness_state_model(path)
    violations = audit_witness({"TestBody::nindex": 0}, model)

    assert violations
    assert violations[0].kind == "global_initializer_conflict"


def test_mutable_global_does_not_override_later_writes(tmp_path) -> None:
    source = tmp_path / "global.cpp"
    source.write_text(
        "int nindex = 4;\n"
        "void target() {\n"
        "  nindex = 0;\n"
        "}\n",
        encoding="utf-8",
    )
    path = _path(source, function_lines=(1, 3, 4))

    model = build_witness_state_model(path)

    assert model.global_constants == ()


def test_fatal_guard_rejects_null_witness_value(tmp_path) -> None:
    source = tmp_path / "network.cpp"
    source.write_text(
        "void target(int append, Network** network) {\n"
        "  ASSERT_HOST(*network != nullptr);\n"
        "  (*network)->SplitAt(append);\n"
        "}\n",
        encoding="utf-8",
    )
    path = _path(source, function_lines=(1, 3, 4))

    model = build_witness_state_model(path)
    violations = audit_witness(
        {"*network": 0, "append": 0},
        model,
    )

    assert violations
    assert violations[0].kind == "fatal_guard_conflict"


def test_definite_path_definition_rejects_uninitialized_witness() -> None:
    fact = SolverFact(
        constraint_id="SF1",
        kind="value_assignment",
        text="filter_type = entry.first",
        function_name="target",
        line=4,
        metadata={
            "subject": "filter_type",
            "expression": "entry.first",
            "certainty": "definite",
            "summary": {},
        },
    )
    path = _path(
        "missing.cpp",
        function_lines=(),
        semantic_facts=(
            {
                "constraint_id": "SF1",
                "function_name": "target",
                "file": "",
            },
        ),
    )

    model = build_witness_state_model(path, (fact,))
    violations = audit_witness(
        {"filter_type": "uninitialized"},
        model,
    )

    assert violations
    assert violations[0].kind == "defined_state_used_as_uninitialized"


def test_source_member_invariant_rejects_inconsistent_fields() -> None:
    path = _path(
        "target.cpp",
        function_lines=(1,),
    )
    path.witness_blocks_by_function = {
        "BitfieldMan::getCompletedLength": (0,),
    }
    model = build_witness_state_model(path)

    violations = audit_witness(
        {
            "filterEnabled_": True,
            "filterBitfield_": "non-null",
            "filterBitfield_#0@g0": None,
        },
        model,
    )

    assert any(
        item.kind == "object_invariant_conflict"
        for item in violations
    )


def test_latest_ssa_definition_overrides_earlier_declaration() -> None:
    declaration = SolverFact(
        constraint_id="SF1",
        kind="value_assignment",
        text="filter_type declaration",
        function_name="caller",
        line=20,
        metadata={
            "subject": "filter_type",
            "expression": "BlockFilterType filter_type",
            "certainty": "definite",
            "sequence_index": 2,
            "summary": {},
        },
    )
    definition = SolverFact(
        constraint_id="SF2",
        kind="value_assignment",
        text="filter_type = entry.first",
        function_name="callee",
        line=10,
        metadata={
            "subject": "filter_type",
            "expression": "entry.first",
            "certainty": "definite",
            "sequence_index": 3,
            "summary": {},
        },
    )
    path = _path("missing.cpp", function_lines=())

    model = build_witness_state_model(
        path,
        (declaration, definition),
    )
    prompt_state = model.to_prompt_dict()

    assert [
        item["evidence_id"]
        for item in prompt_state["must_defined_or_initialized"]
        if item["symbol"] == "filter_type"
    ] == ["SF2"]
    assert not [
        item
        for item in prompt_state["uninitialized_declarations"]
        if item["symbol"] == "filter_type"
    ]


def test_local_definition_shadows_same_named_global_initializer(
    tmp_path,
) -> None:
    source = tmp_path / "global.cpp"
    source.write_text(
        "const int nindex = 4;\n"
        "void target() {\n"
        "  int nindex = 0;\n"
        "}\n",
        encoding="utf-8",
    )
    path = _path(source, function_lines=(2, 3, 4))
    local = SolverFact(
        constraint_id="SF1",
        kind="value_assignment",
        text="nindex = 0",
        function_name="target",
        line=3,
        metadata={
            "subject": "nindex",
            "expression": "0",
            "file": str(source),
            "certainty": "definite",
            "summary": {},
        },
    )

    model = build_witness_state_model(path, (local,))

    assert audit_witness({"nindex": 0}, model) == ()
