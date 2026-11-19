"""Shared symbol and call-edge normalization helpers."""

from __future__ import annotations


def short_name(value: object) -> str:
    """Return the last component of a qualified symbol or source name."""

    return str(value or "").split("::")[-1]


def method_component(value: object) -> str:
    """Return a normalized unqualified method name."""

    return short_name(value).strip()


def parse_callee_name(decision: dict) -> str:
    """Extract a callee name from a call-edge branch decision."""

    condition = str(decision.get("condition_expr") or "").strip()
    if condition.startswith("→ ") and "()" in condition:
        name = condition[2:].split("()", 1)[0].strip()
        if name:
            return name
    node_id = str(decision.get("node_id") or "").strip()
    if node_id.startswith("callee_"):
        parts = node_id.split("_")
        for index, part in enumerate(parts):
            if part.startswith("L") and part[1:].isdigit() and index >= 2:
                return "_".join(parts[2:index])
    return ""
