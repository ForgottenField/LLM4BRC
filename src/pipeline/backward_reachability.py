"""Backward caller-guard discovery for report-entry reachability."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_CONTROL_RE = re.compile(
    r"^\s*(?:else\s+)?(?P<kind>if|while|for|switch)\s*"
    r"\((?P<condition>.*)\)\s*\{?\s*$"
)
_CALL_RE = re.compile(
    r"(?<![\w:])(?P<callee>[A-Za-z_]\w*(?:::\w+)*"
    r"(?:(?:->|\.)[A-Za-z_]\w*)?)\s*\("
)
_COMMENT_RE = re.compile(r"//.*$")


@dataclass(frozen=True)
class BackwardGuard:
    """One enclosing control guard required at a caller call site."""

    condition: str
    line: int
    kind: str
    source_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "line": self.line,
            "kind": self.kind,
            "source_excerpt": self.source_excerpt,
        }


@dataclass(frozen=True)
class BackwardCaller:
    """One caller edge discovered by walking toward repository entry points."""

    root_function: str
    caller_function: str
    file: str
    call_line: int
    callee: str
    argument_count: int
    guards: tuple[BackwardGuard, ...] = ()
    call_text: str = ""
    confidence: str = "medium"
    depth: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_function": self.root_function,
            "caller_function": self.caller_function,
            "file": self.file,
            "call_line": self.call_line,
            "callee": self.callee,
            "argument_count": self.argument_count,
            "call_text": self.call_text,
            "guards": [guard.to_dict() for guard in self.guards],
            "confidence": self.confidence,
            "depth": self.depth,
        }


@dataclass(frozen=True)
class BackwardReachability:
    """Backward caller paths and their entry-state obligations."""

    roots: tuple[dict[str, Any], ...] = ()
    callers: tuple[BackwardCaller, ...] = ()
    entry_preconditions: tuple[dict[str, Any], ...] = ()
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "roots": [dict(item) for item in self.roots],
            "callers": [caller.to_dict() for caller in self.callers],
            "entry_preconditions": [
                dict(item) for item in self.entry_preconditions
            ],
            "diagnostics": list(self.diagnostics),
        }


def trace_backward_entry_guards(
    trace,
    code_index,
    *,
    source_root: str | Path,
    max_depth: int = 1,
    max_callers_per_root: int = 12,
    max_callers_total: int = 32,
) -> BackwardReachability:
    """Find production callers and enclosing guards for the trace entry.

    This is intentionally syntax-oriented. A discovered caller is evidence for
    an additional entry obligation, not a proof that the caller is the unique
    runtime dispatcher.
    """
    if code_index is None or not getattr(trace, "anchors", ()):
        return BackwardReachability()
    roots = _root_references(trace, code_index)
    if not roots:
        return BackwardReachability(
            diagnostics=("no resolvable report-entry reference",),
        )

    callers: list[BackwardCaller] = []
    pending = [(root, 1) for root in roots]
    visited: set[tuple[str, int]] = {
        (root["function_name"], int(root["argument_count"])) for root in roots
    }
    root_payloads: list[dict[str, Any]] = []
    diagnostics: list[str] = []
    while pending and len(callers) < max_callers_total:
        root, depth = pending.pop(0)
        root_payloads.append(dict(root))
        incoming = _incoming_calls(
            code_index,
            root["function_name"],
            int(root["argument_count"]),
            max_callers=max_callers_per_root,
        )
        if not incoming:
            diagnostics.append(
                f"no production caller for {root['function_name']}"
            )
            continue
        for call in incoming:
            if len(callers) >= max_callers_total:
                break
            caller_info = code_index.function_for(call.file, call.line)
            guards = _enclosing_guards(
                call.file,
                call.line,
                caller_info.start_line if caller_info is not None else 0,
            )
            callers.append(BackwardCaller(
                root_function=str(root["function_name"]),
                caller_function=(
                    caller_info.qualified_name
                    if caller_info is not None else call.caller
                ),
                file=str(call.file),
                call_line=int(call.line),
                callee=str(call.callee),
                argument_count=int(call.argument_count),
                guards=guards,
                call_text=str(call.text),
                confidence="high" if guards else "medium",
                depth=depth,
            ))
            if depth >= max_depth or caller_info is None:
                continue
            key = (caller_info.qualified_name, len(caller_info.parameters))
            if key in visited:
                continue
            visited.add(key)
            pending.append((
                {
                    "function_name": caller_info.qualified_name,
                    "file": call.file,
                    "line": caller_info.start_line,
                    "argument_count": len(caller_info.parameters),
                    "source": "backward_recursive",
                },
                depth + 1,
            ))

    preconditions = _entry_preconditions(
        callers,
        code_index,
        source_root=source_root,
    )
    if callers and not preconditions:
        diagnostics.append(
            "backward callers were found but no enclosing guard was recovered"
        )
    return BackwardReachability(
        roots=tuple(_dedupe_dicts(root_payloads)),
        callers=tuple(callers),
        entry_preconditions=tuple(preconditions),
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


def _root_references(trace, code_index) -> list[dict[str, Any]]:
    roots: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()

    root_regions = sorted(
        (
            region for region in getattr(trace, "regions", ())
            if int(getattr(region, "call_depth", 0) or 0) == 0
        ),
        key=lambda region: (
            int(getattr(region, "call_line", 0) or 0),
            int(getattr(region, "start_line", 0) or 0),
            str(getattr(region, "function_name", "") or ""),
        ),
    )
    for region in root_regions[:4]:
        info = code_index.function_for(region.file, region.start_line)
        argument_count = len(info.parameters) if info is not None else 0
        key = (
            _tail(region.function_name),
            argument_count,
            str(region.file),
        )
        if key in seen:
            continue
        seen.add(key)
        roots.append({
            "function_name": region.function_name,
            "file": region.file,
            "line": region.start_line,
            "argument_count": argument_count,
            "source": "root_region",
        })

    for anchor in getattr(trace, "anchors", ()):
        callee = str(getattr(anchor, "callee", "") or "")
        if not callee:
            continue
        argument_count = _call_argument_count(
            code_index,
            str(getattr(anchor, "local_file", "") or anchor.file),
            int(getattr(anchor, "line", 0) or 0),
            callee,
        )
        key = (_tail(callee), argument_count, str(anchor.file))
        if key not in seen:
            seen.add(key)
            roots.append({
            "function_name": callee,
            "file": str(getattr(anchor, "local_file", "") or anchor.file),
            "line": int(getattr(anchor, "line", 0) or 0),
            "argument_count": argument_count,
            "source": "report_anchor",
            })
        break
    return roots


def _call_argument_count(
    code_index,
    file: str,
    line: int,
    callee: str,
) -> int:
    wanted = _tail(callee)
    for call in code_index.calls:
        if (
            _same_path(call.file, file)
            and int(call.line) == line
            and _tail(call.callee) == wanted
        ):
            return int(call.argument_count)
    return 0


def _incoming_calls(
    code_index,
    function_name: str,
    argument_count: int,
    *,
    max_callers: int,
):
    wanted = _tail(function_name)
    result = []
    for call in code_index.calls:
        if _tail(call.callee) != wanted:
            continue
        if argument_count and int(call.argument_count) != argument_count:
            continue
        if _tail(call.caller) == wanted:
            continue
        if _is_test_path(call.file):
            continue
        result.append(call)
        if len(result) >= max_callers:
            break
    return result


def _enclosing_guards(
    file: str,
    call_line: int,
    function_start: int,
) -> tuple[BackwardGuard, ...]:
    lines = _source_lines(file)
    if not lines or call_line <= 0:
        return ()
    start = max(1, function_start or 1)
    depth = 0
    frames: list[tuple[str, int, str]] = []
    for line_number in range(start, call_line):
        text = _code_without_comments(lines[line_number - 1])
        match = _CONTROL_RE.match(text)
        if match is not None and "{" in text:
            frames.append((
                _normalise_condition(match.group("condition")),
                depth + 1,
                match.group("kind"),
            ))
        for char in text:
            if char == "{":
                depth += 1
            elif char == "}":
                depth = max(0, depth - 1)
                while frames and frames[-1][1] > depth:
                    frames.pop()
    result: list[BackwardGuard] = []
    for condition, _body_depth, kind in frames:
        if not condition:
            continue
        guard_line = _guard_line(lines, start, call_line, condition)
        result.append(BackwardGuard(
            condition=condition,
            line=guard_line,
            kind=kind,
            source_excerpt=_source_excerpt(
                file,
                guard_line or call_line,
                radius=3,
            ),
        ))
    return tuple(_dedupe_guards(result))


def _entry_preconditions(
    callers: Iterable[BackwardCaller],
    code_index,
    *,
    source_root: str | Path,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    for caller in callers:
        for guard in caller.guards:
            key = (caller.file, guard.line, guard.condition)
            if key in seen:
                continue
            seen.add(key)
            result.append({
                "constraint_id": f"BR{len(result) + 1}",
                "source": "backward_call_guard",
                "root_function": caller.root_function,
                "caller_function": caller.caller_function,
                "file": caller.file,
                "line": guard.line,
                "call_line": caller.call_line,
                "callee": caller.callee,
                "condition": guard.condition,
                "truth": True,
                "guard_kind": guard.kind,
                "source_excerpt": guard.source_excerpt,
                "supporting_sources": _guard_predicate_sources(
                    guard.condition,
                    code_index,
                    source_root=source_root,
                ),
                "confidence": caller.confidence,
                "reason": (
                    f"reaching {caller.root_function} through "
                    f"{caller.caller_function}:{caller.call_line} requires "
                    f"the enclosing guard to be true"
                ),
            })
    return result


def _guard_predicate_sources(
    condition: str,
    code_index,
    *,
    source_root: str | Path,
) -> list[dict[str, Any]]:
    root = Path(source_root).expanduser().resolve()
    callees = {
        _tail(match.group("callee"))
        for match in _CALL_RE.finditer(condition)
        if _tail(match.group("callee"))
    }
    if not callees:
        return []
    functions = []
    for info in code_index.functions.values():
        if info.is_declaration or _tail(info.qualified_name) not in callees:
            continue
        try:
            file = Path(info.file).resolve()
            file.relative_to(root)
        except (OSError, ValueError):
            continue
        functions.append(info)
    functions.sort(key=lambda info: (
        _tail(info.qualified_name),
        info.file,
        info.start_line,
    ))
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for info in functions:
        key = (info.file, info.start_line, info.end_line)
        if key in seen:
            continue
        seen.add(key)
        excerpt = _function_excerpt(info.file, info.start_line, info.end_line)
        if not excerpt:
            continue
        result.append({
            "function": info.qualified_name,
            "file": info.file,
            "start_line": info.start_line,
            "end_line": info.end_line,
            "source": excerpt,
        })
        if len(result) >= 3:
            break
    return result


def _function_excerpt(file: str, start: int, end: int) -> str:
    lines = _source_lines(file)
    if not lines or start <= 0:
        return ""
    limit = min(end or start, start + 79, len(lines))
    return "\n".join(
        f"{number}: {lines[number - 1]}"
        for number in range(start, limit + 1)
    )


def _guard_line(
    lines: list[str],
    start: int,
    call_line: int,
    condition: str,
) -> int:
    for line_number in range(call_line - 1, start - 1, -1):
        text = _code_without_comments(lines[line_number - 1])
        if _normalise_condition(condition) in _normalise_condition(text):
            return line_number
    return 0


def _source_lines(file: str) -> list[str]:
    try:
        return Path(file).read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
    except OSError:
        return []


def _source_excerpt(file: str, line: int, *, radius: int) -> str:
    lines = _source_lines(file)
    if not lines or line <= 0:
        return ""
    lo = max(1, line - radius)
    hi = min(len(lines), line + radius)
    return "\n".join(
        f"{number}: {lines[number - 1]}"
        for number in range(lo, hi + 1)
    )


def _code_without_comments(text: str) -> str:
    return _COMMENT_RE.sub("", text)


def _normalise_condition(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _dedupe_guards(guards: Iterable[BackwardGuard]) -> list[BackwardGuard]:
    result: list[BackwardGuard] = []
    seen: set[tuple[str, int]] = set()
    for guard in guards:
        key = (guard.condition, guard.line)
        if key in seen:
            continue
        seen.add(key)
        result.append(guard)
    return result


def _dedupe_dicts(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item in items:
        key = tuple(sorted((name, str(value)) for name, value in item.items()))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _same_path(left: str, right: str) -> bool:
    if not left or not right:
        return False
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:
        return left == right


def _tail(value: str) -> str:
    return re.split(r"::|->|\.", value.strip())[-1].split("<", 1)[0]


def _is_test_path(file: str) -> bool:
    lower = file.lower().replace("\\", "/")
    parts = Path(lower).parts
    name = parts[-1] if parts else ""
    return (
        any(part in {"test", "tests"} for part in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.cc")
        or name.endswith("_test.cpp")
    )


__all__ = [
    "BackwardCaller",
    "BackwardGuard",
    "BackwardReachability",
    "trace_backward_entry_guards",
]
