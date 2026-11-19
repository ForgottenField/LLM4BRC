"""Shared branch-condition and scalar-constraint checks.

These helpers are independent of FPAnalyzer so graph and slicing structures can
use them without creating reverse dependencies on the application facade.
"""

from __future__ import annotations

import re
from typing import Any


def find_variable_in_condition(condition: str) -> str | None:
    """Extract a primary variable from a simple comparison condition."""

    if not condition:
        return None
    text = condition.lstrip("! ")
    if re.match(r"^[a-zA-Z_]\w*\s*\(", text):
        return None
    match = re.match(
        r"^(\*?\s*[a-zA-Z_][\w.]*(?:->[a-zA-Z_][\w.]*)*)"
        r"\s*(==|!=|<=|>=|<|>)\s",
        text,
    )
    if match:
        return match.group(1).strip().lstrip("*").strip()
    return None


def _to_number(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _describe_range(operator: str, value: float) -> str:
    names = {
        "==": "==",
        "!=": "!=",
        "<": "<",
        "<=": "<=",
        ">": ">",
        ">=": ">=",
    }
    return f"{names.get(operator, operator)} {value}"


def _range_intersects(
    op_a: str,
    val_a: float,
    op_b: str,
    val_b: float,
) -> bool:
    if op_a == "!=":
        if op_b == "!=":
            return True
        if op_b == "==":
            return abs(val_a - val_b) > 1e-9
        return True
    if op_b == "!=":
        return _range_intersects(op_b, val_b, op_a, val_a)
    if op_a == "==":
        if op_b == "==":
            return abs(val_a - val_b) < 1e-9
        if op_b == "<":
            return val_a < val_b
        if op_b == "<=":
            return val_a <= val_b
        if op_b == ">":
            return val_a > val_b
        if op_b == ">=":
            return val_a >= val_b
        return False
    if op_b == "==":
        return _range_intersects(op_b, val_b, op_a, val_a)
    if op_a in ("<", "<=") and op_b in ("<", "<="):
        return True
    if op_a in (">", ">=") and op_b in (">", ">="):
        return True

    right_bound = val_a if op_a in ("<", "<=") else val_b
    left_bound = val_b if op_b in (">", ">=") else val_a
    if abs(right_bound - left_bound) < 1e-9:
        return "=" in op_a and "=" in op_b
    return left_bound < right_bound


def _check_range_intersection(
    op_a: str,
    val_a: float,
    op_b: str,
    val_b: float,
    label_a: str,
    label_b: str,
) -> tuple[str, str]:
    if _range_intersects(op_a, val_a, op_b, val_b):
        return (
            "consistent",
            f"Constraint '{label_a}' and required state '{label_b}' "
            "have overlapping ranges — feasible",
        )
    return (
        "contradictory",
        f"Constraint '{label_a}' requires range {_describe_range(op_a, val_a)}, "
        f"but required state '{label_b}' requires "
        f"{_describe_range(op_b, val_b)} — no overlap",
    )


def _check_non_numeric_constraint(
    anchor_branch: bool,
    cond_op: str,
    cond_rhs: str,
    constraint_norm: str,
) -> tuple[str, str]:
    cond_rhs_upper = cond_rhs.upper()
    is_null_check = cond_rhs_upper in ("NULL", "NULLPTR", "0", "FALSE")
    is_nonnull_check = cond_op in ("!=", "==") and is_null_check
    if not is_nonnull_check:
        return (
            "insufficient_info",
            f"Non-numeric constraint '{constraint_norm}' for "
            f"condition '{cond_op} {cond_rhs}' — needs LLM check",
        )

    constraint_lower = constraint_norm.lower().strip()
    if constraint_lower in ("null", "nullptr", "none", "0"):
        constraint_has_null = True
    elif (
        constraint_lower.startswith("non-")
        or "non-null" in constraint_lower
        or "allocated" in constraint_lower
        or "valid" in constraint_lower
    ):
        constraint_has_null = False
    else:
        return (
            "insufficient_info",
            f"Constraint '{constraint_norm}' is ambiguous for "
            f"null check '{cond_op} {cond_rhs}' — needs LLM check",
        )

    if cond_op == "==":
        if anchor_branch:
            if constraint_has_null:
                return "consistent", "constraint indicates NULL"
            return "contradictory", "condition requires NULL"
        if constraint_has_null:
            return "contradictory", "condition is FALSE but constraint is NULL"
        return "consistent", "non-null constraint supports FALSE branch"

    if anchor_branch:
        if constraint_has_null:
            return "contradictory", "TRUE branch requires non-null"
        return "consistent", "non-null constraint supports TRUE branch"
    if constraint_has_null:
        return "consistent", "NULL constraint supports FALSE branch"
    return "contradictory", "FALSE branch requires NULL"


def evaluate_constraint_against_branch(
    anchor_branch: bool,
    condition: str,
    constraint_str: str,
) -> tuple[str, str]:
    """Check a concrete scalar constraint against one branch direction."""

    cond_stripped = condition.strip()
    constraint_norm = constraint_str.strip()
    cond_match = re.match(
        r"^[a-zA-Z_][\w.]*(?:->[a-zA-Z_][\w.]*)*"
        r"\s*(==|!=|<=|>=|<|>)\s*(.+)$",
        cond_stripped,
    )
    if not cond_match:
        return "insufficient_info", f"Cannot parse condition: {condition}"
    cond_op = cond_match.group(1)
    cond_rhs = cond_match.group(2).strip().rstrip(".")

    constraint_match = re.match(
        r"^\s*(!=|==|<=|>=|<|>)\s*(.+)$",
        constraint_norm,
    )
    if not constraint_match:
        plain_number = re.match(r"^\s*(\d+(?:\.\d+)?)\s*$", constraint_norm)
        if plain_number:
            constraint_op = "=="
            constraint_rhs = plain_number.group(1)
        else:
            return _check_non_numeric_constraint(
                anchor_branch,
                cond_op,
                cond_rhs,
                constraint_norm,
            )
    else:
        constraint_op = constraint_match.group(1)
        constraint_rhs = re.sub(
            r"[,\s(].*$",
            "",
            constraint_match.group(2).strip().rstrip("."),
        ).strip()

    cond_value = _to_number(cond_rhs)
    constraint_value = _to_number(constraint_rhs)
    if cond_value is None or constraint_value is None:
        return (
            "insufficient_info",
            f"Cannot parse numeric values: condition '{cond_rhs}' vs "
            f"constraint '{constraint_rhs}'",
        )

    if anchor_branch:
        return _check_range_intersection(
            constraint_op,
            constraint_value,
            cond_op,
            cond_value,
            constraint_norm,
            cond_stripped,
        )
    negation = {
        "==": "!=",
        "!=": "==",
        "<": ">=",
        "<=": ">",
        ">": "<=",
        ">=": "<",
    }
    negated_op = negation.get(cond_op)
    if negated_op is None:
        return "insufficient_info", f"Cannot negate operator '{cond_op}'"
    return _check_range_intersection(
        constraint_op,
        constraint_value,
        negated_op,
        cond_value,
        constraint_norm,
        f"NOT ({cond_stripped})",
    )


def check_anchor_against_constraints(
    anchor_branch: bool,
    condition_text: str,
    variable: str | None,
    concretized_values: dict[str, str],
) -> tuple[str, str]:
    if variable is None:
        return (
            "insufficient_info",
            f"No variable extracted from condition '{condition_text}'",
        )
    constraint = concretized_values.get(variable)
    if constraint is None:
        for key, value in concretized_values.items():
            if key.endswith(variable) or variable.endswith(key):
                constraint = value
                break
    if constraint is None:
        return (
            "insufficient_info",
            f"Variable '{variable}' not found in concretized values",
        )
    return evaluate_constraint_against_branch(
        anchor_branch,
        condition_text,
        constraint,
    )


def negate_constraint(variable: str, operator: str, value: str) -> str | None:
    negated = {
        "==": "!=",
        "!=": "==",
        "<": ">=",
        "<=": ">",
        ">": "<=",
        ">=": "<",
    }.get(operator)
    return f"{variable} {negated} {value}" if negated else None


def _as_interval(
    operator: str,
    value: str,
) -> tuple[float | None, float | None] | None:
    number = _to_number(value)
    if number is None:
        return None
    epsilon = abs(number) * 1e-9 if number else 1e-9
    if operator == "==":
        return number, number
    if operator == "<":
        return None, number - epsilon
    if operator == "<=":
        return None, number
    if operator == ">":
        return number + epsilon, None
    if operator == ">=":
        return number, None
    return None


def _intervals_conflict(left, right) -> bool:
    lo_a, hi_a = left
    lo_b, hi_b = right
    lo = max(
        value for value in (lo_a, lo_b) if value is not None
    ) if any(value is not None for value in (lo_a, lo_b)) else None
    hi = min(
        value for value in (hi_a, hi_b) if value is not None
    ) if any(value is not None for value in (hi_a, hi_b)) else None
    return lo is not None and hi is not None and lo > hi


def constraint_sets_conflict(
    op_a: str,
    val_a: str,
    op_b: str,
    val_b: str,
) -> bool:
    if op_a == "==" and op_b == "!=":
        return _to_number(val_a) == _to_number(val_b)
    if op_a == "!=" and op_b == "==":
        return _to_number(val_a) == _to_number(val_b)
    if op_a == "!=" and op_b == "!=":
        return False
    interval_a = _as_interval(op_a, val_a)
    interval_b = _as_interval(op_b, val_b)
    if interval_a is None or interval_b is None:
        return False
    return _intervals_conflict(interval_a, interval_b)


def constraints_conflict(fact: Any, hard_constraint: str) -> bool:
    negated = negate_constraint(fact.variable, fact.operator, fact.value)
    if (
        negated is not None
        and negated.replace(" ", "") == hard_constraint.replace(" ", "")
    ):
        return True
    match = re.match(
        r"^\s*(\w+(?:\.\w+)*)\s*(==|!=|<=|>=|<|>)\s*(.+?)\s*$",
        hard_constraint,
    )
    if not match or match.group(1) != fact.variable:
        return False
    return constraint_sets_conflict(
        fact.operator,
        fact.value,
        match.group(2),
        match.group(3).strip(),
    )


def merge_state(
    cumulative: dict[str, str],
    new_state_text: str | dict,
) -> None:
    """Merge LLM-established state into a cumulative variable map in place."""

    if not new_state_text:
        return
    if isinstance(new_state_text, dict):
        for variable, value in new_state_text.items():
            cumulative[str(variable).strip()] = f"== {str(value).strip()}"
        return
    if not isinstance(new_state_text, str):
        return
    pattern = re.compile(
        r"([a-zA-Z_][\w.]*)\s*(==|!=|<=|>=|<|>)\s*([^,;.\n]+)"
    )
    for match in pattern.finditer(new_state_text):
        cumulative[match.group(1).strip()] = (
            f"{match.group(2)} {match.group(3).strip().rstrip('.,;')}"
        )
