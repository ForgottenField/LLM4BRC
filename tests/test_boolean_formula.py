"""Tests for the typed branch-condition AST."""

from __future__ import annotations

from pipeline.boolean_formula import parse_condition_formula


def test_short_circuit_formula_preserves_comparisons() -> None:
    formula = parse_condition_formula(
        'h == fourcc("PCAm") || h == fourcc("PcAm") || h == fourcc("Pcam")'
    )

    assert formula["op"] == "or"
    assert len(formula["args"]) == 3
    assert formula["args"][0]["op"] == "eq"
    assert formula["args"][0]["args"][1]["op"] == "call"
    assert formula["args"][0]["args"][1]["name"] == "fourcc"


def test_negated_conjunction_preserves_numeric_comparison() -> None:
    formula = parse_condition_formula("!(i != e->levels && enabled)")

    assert formula["op"] == "not"
    inner = formula["args"][0]
    assert inner["op"] == "and"
    assert inner["args"][0]["op"] == "ne"


def test_casts_preserve_nested_comparison() -> None:
    formula = parse_condition_formula(
        "static_cast<bool>(index < nbits)"
    )

    assert formula["op"] == "lt"
    assert formula["args"][1] == {"op": "symbol", "name": "nbits"}
