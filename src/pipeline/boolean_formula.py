"""Small typed AST for C/C++ branch predicates.

The parser covers the Boolean/comparison subset needed by path solving without
trying to parse arbitrary C++ expressions.
"""

from __future__ import annotations

import re
from typing import Any

_COMPARISONS = ("==", "!=", "<=", ">=", "<", ">")


def parse_condition_formula(condition: str) -> dict[str, Any]:
    text = (condition or "").strip()
    if not text:
        return {"op": "unknown", "text": ""}
    text = _strip_outer_parens(text)
    cast = re.fullmatch(
        r"(?:static|reinterpret|const|dynamic)_cast\s*<[^>]+>\s*"
        r"\((?P<value>.*)\)",
        text,
    )
    if cast is not None:
        return parse_condition_formula(cast.group("value"))
    parts = _split_top_level(text, "||")
    if len(parts) > 1:
        return {"op": "or", "args": [parse_condition_formula(p) for p in parts]}
    parts = _split_top_level(text, "&&")
    if len(parts) > 1:
        return {"op": "and", "args": [parse_condition_formula(p) for p in parts]}
    if text.startswith("!"):
        return {
            "op": "not",
            "args": [parse_condition_formula(text[1:])],
        }
    for operator in _COMPARISONS:
        split = _split_comparison(text, operator)
        if split is not None:
            left, right = split
            return {
                "op": _comparison_name(operator),
                "args": [_parse_operand(left), _parse_operand(right)],
            }
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return {"op": "const", "value": lowered == "true"}
    if lowered in {"null", "nullptr"}:
        return {"op": "const", "value": None}
    return _parse_operand(text)


def _parse_operand(text: str) -> dict[str, Any]:
    value = _strip_outer_parens(text.strip())
    call = re.fullmatch(
        r"(?P<name>[A-Za-z_]\w*(?:::\w+)*)\s*"
        r"\((?P<args>.*)\)",
        value,
    )
    if call is not None:
        args = _split_top_level(call.group("args"), ",")
        return {
            "op": "call",
            "name": call.group("name"),
            "args": [
                _parse_operand(argument)
                for argument in args if argument.strip()
            ],
        }
    if re.fullmatch(r"-?\d+(?:\.\d+)?[uUlLfF]*", value):
        return {
            "op": "const",
            "value": re.sub(r"[uUlLfF]+$", "", value),
        }
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return {"op": "const", "value": value[1:-1]}
    if re.fullmatch(
        r"[A-Za-z_]\w*(?:(?:->|\.|::)[A-Za-z_]\w*)*",
        value,
    ):
        return {"op": "symbol", "name": value}
    return {"op": "opaque", "text": value}


def _comparison_name(operator: str) -> str:
    return {
        "==": "eq",
        "!=": "ne",
        "<": "lt",
        "<=": "le",
        ">": "gt",
        ">=": "ge",
    }[operator]


def _split_comparison(
    text: str,
    operator: str,
) -> tuple[str, str] | None:
    depth = 0
    quote = ""
    index = 0
    while index <= len(text) - len(operator):
        char = text[index]
        if quote:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = ""
        elif char in {'"', "'"}:
            quote = char
        elif char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(operator, index):
            previous = text[index - 1] if index else ""
            following = (
                text[index + len(operator)]
                if index + len(operator) < len(text) else ""
            )
            if operator in {"<", ">"} and (
                previous in "<>=" or following == "="
            ):
                index += 1
                continue
            return text[:index].strip(), text[index + len(operator):].strip()
        index += 1
    return None


def _split_top_level(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    quote = ""
    index = 0
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = ""
        elif char in {'"', "'"}:
            quote = char
        elif char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(separator, index):
            parts.append(text[start:index].strip())
            index += len(separator)
            start = index
            continue
        index += 1
    parts.append(text[start:].strip())
    return parts


def _strip_outer_parens(text: str) -> str:
    value = text.strip()
    while value.startswith("(") and value.endswith(")"):
        depth = 0
        balanced = True
        quote = ""
        for index, char in enumerate(value):
            if quote:
                if char == quote and (index == 0 or value[index - 1] != "\\"):
                    quote = ""
                continue
            if char in {'"', "'"}:
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and index != len(value) - 1:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        value = value[1:-1].strip()
    return value


__all__ = ["parse_condition_formula"]
