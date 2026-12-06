"""Tests for deterministic Stage 4 report-path consistency checks.

Stage 2 binds each report branch to source, function, line, condition text, and
direction. Stage 4 stores that binding as ``PathConstraint``. These tests build
the constraints directly and pin the soundness guards that keep the check from
pairing unrelated evaluations.
"""

from __future__ import annotations

import pytest

from pipeline.execution_constraints import PathConstraint
from validation import report_consistency as rc

COND = 'h == fourcc("IHNs")'
FN = "faiss::read_index"


def _constraint(
    index: int,
    line: int,
    direction: bool,
    *,
    condition: str = COND,
    function_name: str = FN,
    file: str,
    event_number: int | None = None,
    enforceable: bool = True,
    operator: str = "==",
    value: str | None = None,
    invocation_id: str = "",
    symbol_versions: tuple[tuple[str, str], ...] = (),
) -> PathConstraint:
    return PathConstraint(
        constraint_id=f"P{index}",
        source="report_anchor",
        event_numbers=(event_number if event_number is not None else index,),
        function_name=function_name,
        function_id="fn",
        file=file,
        line=line,
        node_id=f"S_{line}_13",
        control_block=index,
        condition=condition,
        operator=operator,
        value=value if value is not None else (
            "true" if direction else "false"
        ),
        status="resolved" if enforceable else "undirected",
        enforceable=enforceable,
        region_index=0,
        invocation_id=invocation_id,
        symbol_versions=symbol_versions,
    )


def _event(number: int, line: int, description: str = "") -> dict:
    return {
        "path_number": number,
        "line_number": line,
        "description": description,
    }


@pytest.fixture(autouse=True)
def _clear_source_cache():
    rc._SOURCE_CACHE.clear()
    yield
    rc._SOURCE_CACHE.clear()


@pytest.fixture
def source(tmp_path):
    text = "\n".join([
        "void read_index(Index*& idx, IOContext& io) {",
        "  uint32_t h = 0;",
        '  if (h == fourcc("IHNs")) {',
        "    idx = new IndexHNSWSQ();",
        "  }",
        "  // ... dispatch ...",
        "  IndexHNSW* idxhnsw = nullptr;",
        '  if (h == fourcc("IHNs"))',
        "    idxhnsw = new IndexHNSWSQ();",
        "}",
    ]) + "\n"
    path = tmp_path / "index_read.cpp"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_opposite_directions_on_one_path_is_a_contradiction(source):
    constraints = [
        _constraint(1, 3, False, file=source),
        _constraint(2, 8, True, file=source),
    ]
    events = [
        _event(1, 3, "← Assuming the condition is false →"),
        _event(2, 8, "← Assuming the condition is true →"),
    ]

    contradictions = rc.detect_report_contradictions(
        constraints,
        events,
        source_root=None,
    )

    assert len(contradictions) == 1
    contradiction = contradictions[0]
    assert contradiction.condition == COND
    assert (
        contradiction.first.line,
        contradiction.first.direction,
        contradiction.first.event_number,
    ) == (3, False, 1)
    assert (
        contradiction.second.line,
        contradiction.second.direction,
        contradiction.second.event_number,
    ) == (8, True, 2)
    assert "h" in contradiction.variables
    assert "自相矛盾" in contradiction.reason()
    assert "L3" in contradiction.reason()
    assert "L8" in contradiction.reason()
    assert contradiction.variables == ["h", "fourcc"]
    assert rc._display_vars(COND, contradiction.variables) == ["h"]


def test_claims_come_from_stage4_constraints(source):
    constraints = [
        _constraint(1, 3, False, file=source),
        _constraint(2, 8, True, file=source),
    ]

    claims = rc.condition_claims(constraints)

    assert {(claim.line, claim.direction) for claim in claims} == {
        (3, False),
        (8, True),
    }
    assert {claim.constraint_id for claim in claims} == {"P1", "P2"}
    assert all(claim.condition == COND for claim in claims)


def test_same_direction_twice_is_not_a_contradiction(source):
    constraints = [
        _constraint(1, 3, True, file=source),
        _constraint(2, 8, True, file=source),
    ]
    assert rc.detect_report_contradictions(constraints, []) == []


def test_write_between_the_claims_is_not_a_contradiction(tmp_path):
    source = tmp_path / "index_read.cpp"
    source.write_text("\n".join([
        '  if (h == fourcc("IHNs")) {',
        "    return nullptr;",
        "  }",
        '  h = fourcc("IHNs");',
        '  if (h == fourcc("IHNs"))',
        "    idx = new IndexHNSWSQ();",
    ]) + "\n", encoding="utf-8")
    constraints = [
        _constraint(1, 1, False, file=str(source)),
        _constraint(2, 5, True, file=str(source)),
    ]

    assert rc.detect_report_contradictions(constraints, []) == []


def test_same_line_twice_is_a_loop_not_a_contradiction(source):
    constraints = [
        _constraint(1, 3, False, file=source),
        _constraint(2, 3, True, file=source),
    ]
    assert rc.detect_report_contradictions(constraints, []) == []


def test_any_intervening_call_is_not_a_contradiction(source):
    constraints = [
        _constraint(1, 3, False, file=source),
        _constraint(3, 8, True, file=source),
    ]
    events = [
        _event(1, 3, "← Assuming the condition is false →"),
        _event(2, 4, "Calling 'maybe_reinit'"),
        _event(3, 8, "← Assuming the condition is true →"),
    ]

    assert rc.detect_report_contradictions(constraints, events) == []


def test_different_ssa_versions_are_not_a_contradiction(source):
    constraints = [
        _constraint(
            1,
            3,
            False,
            file=source,
            symbol_versions=(("h", "h#0@g0"),),
        ),
        _constraint(
            2,
            8,
            True,
            file=source,
            symbol_versions=(("h", "h#1@g1"),),
        ),
    ]

    assert rc.detect_report_contradictions(constraints, []) == []


def test_different_invocations_are_not_a_contradiction(source):
    constraints = [
        _constraint(
            1,
            3,
            False,
            file=source,
            invocation_id="f@region0:caller@1",
        ),
        _constraint(
            2,
            8,
            True,
            file=source,
            invocation_id="f@region1:caller@2",
        ),
    ]

    assert rc.detect_report_contradictions(constraints, []) == []


def test_reported_store_between_the_claims_is_not_a_contradiction(source):
    constraints = [
        _constraint(1, 3, False, file=source),
        _constraint(3, 8, True, file=source),
    ]
    events = [
        _event(1, 3),
        _event(2, 4, "Value stored to 'h' is never read"),
        _event(3, 8),
    ]

    assert rc.detect_report_contradictions(constraints, events) == []


def test_pointer_field_assignment_counts_as_a_write() -> None:
    assert rc._writes_var(
        "(*err)->arena_capacity = static_cast<uint8_t>(capacity);",
        "arena_capacity",
    )
    assert rc._writes_var(
        "ctx->fd = -1;",
        "fd",
    )


def test_pointer_field_write_blocks_same_condition_contradiction(
    tmp_path,
) -> None:
    source = tmp_path / "error.cc"
    condition = (
        "(*err)->arena_size + slots > (*err)->arena_capacity"
    )
    source.write_text("\n".join([
        f"  if ({condition}) {{",
        "    (*err)->arena_capacity = grow((*err)->arena_capacity);",
        f"    if ({condition}) return UINT8_MAX;",
        "  }",
    ]) + "\n", encoding="utf-8")
    constraints = [
        _constraint(1, 1, True, condition=condition, file=str(source)),
        _constraint(2, 3, False, condition=condition, file=str(source)),
    ]

    assert rc.detect_report_contradictions(constraints, []) == []


def test_different_functions_are_never_paired(source):
    constraints = [
        _constraint(1, 3, False, file=source),
        _constraint(
            2,
            8,
            True,
            function_name="faiss::read_index_header",
            file=source,
        ),
    ]
    assert rc.detect_report_contradictions(constraints, []) == []


def test_unreadable_source_yields_no_claim(tmp_path):
    constraints = [
        _constraint(1, 3, False, file=str(tmp_path / "missing.cpp")),
        _constraint(2, 8, True, file=str(tmp_path / "missing.cpp")),
    ]
    assert rc.detect_report_contradictions(constraints, []) == []


def test_unenforceable_and_non_boolean_constraints_are_not_claims(source):
    constraints = [
        _constraint(1, 3, False, file=source, enforceable=False),
        _constraint(2, 8, True, file=source, operator="switch", value="case 2"),
    ]
    assert rc.condition_claims(constraints) == []


def test_non_conditions_are_not_claims(source):
    constraints = [
        _constraint(1, 3, False, file=source, condition="→ helper()"),
        _constraint(2, 8, True, file=source, condition="branch=True"),
    ]
    assert rc.condition_claims(constraints) == []


def test_multiple_conditions_on_one_line_remain_independent(source):
    constraints = [
        _constraint(
            1, 3, False, file=source, condition='h == fourcc("IHNf")',
        ),
        _constraint(
            2, 3, True, file=source, condition='h == fourcc("IHNs")',
        ),
    ]

    claims = rc.condition_claims(constraints)

    assert [(claim.condition, claim.direction) for claim in claims] == [
        ('h == fourcc("IHNf")', False),
        ('h == fourcc("IHNs")', True),
    ]


def test_condition_variables_drop_string_contents_and_keywords():
    assert rc._condition_variables(
        "if (n > 0 && sizeof(T) == 4)"
    ) == ["n", "T"]


def test_write_detector_ignores_comparisons_but_sees_stores():
    assert rc._writes_var('  if (h == fourcc("IHNs")) {', "h") is False
    assert rc._writes_var('  h = fourcc("IHNs");', "h") is True
    assert rc._writes_var("  h++;", "h") is True
    assert rc._writes_var("  read(&h);", "h") is True
    assert rc._writes_var("  h[0] = 1;", "h") is True
    assert rc._writes_var("  some_other = h;", "h") is False
    assert rc._writes_var("  tags[h] = 1;", "h") is False
