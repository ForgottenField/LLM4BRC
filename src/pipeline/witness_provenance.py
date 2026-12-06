"""Deterministic provenance checks for Stage 5 witness assignments."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from validation.entry_state import (
    condition_requires_non_null,
    fatal_guard_condition,
)
from pipeline.object_invariants import member_invariants_for_function

_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')
_GLOBAL_DECL_RE = re.compile(
    r"^\s*(?P<qualifiers>(?:(?:extern|static|inline|constexpr|const|volatile)\s+)*)"
    r"[A-Za-z_]\w*(?:::\w+)*(?:\s*<[^;=]+>)?\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*=\s*"
    r"(?P<value>-?(?:0[xX][0-9A-Fa-f]+|\d+(?:\.\d+)?)|"
    r"true|false|nullptr|NULL|\"(?:[^\"\\]|\\.)*\")\s*;\s*$",
    re.IGNORECASE,
)
_ASSIGNMENT_RE = re.compile(
    r"\b(?P<name>[A-Za-z_]\w*)\b\s*"
    r"(?:=(?!=)|\+=|-=|\+\+|--)"
)
_DECLARATION_ONLY_RE = re.compile(
    r"^\s*(?:(?:const|volatile|static|unsigned|signed|short|long)\s+)*"
    r"(?:[A-Za-z_]\w*(?:::\w+)*(?:\s*<[^;=]+>)?\s*\**\s+)?"
    r"[A-Za-z_]\w*\s*;?\s*$"
)


@dataclass(frozen=True)
class StateOrigin:
    """One source or path fact that can justify a witness value."""

    symbol: str
    value: str
    origin_kind: str
    source_file: str = ""
    source_line: int = 0
    evidence_id: str = ""
    certainty: str = "definite"
    sequence_index: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "value": self.value,
            "origin_kind": self.origin_kind,
            "source_file": self.source_file or None,
            "source_line": self.source_line,
            "evidence_id": self.evidence_id or None,
            "certainty": self.certainty,
            "sequence_index": self.sequence_index,
        }


@dataclass(frozen=True)
class FatalGuard:
    """A fatal assertion that makes later path states inadmissible."""

    function_name: str
    file: str
    line: int
    macro: str
    condition: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name,
            "file": self.file,
            "line": self.line,
            "macro": self.macro,
            "condition": self.condition,
        }


@dataclass(frozen=True)
class ObjectInvariant:
    """A source-level invariant that constrains witness field values."""

    invariant_id: str
    expression: str
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariant_id": self.invariant_id,
            "expression": self.expression,
            "summary": dict(self.summary),
        }


@dataclass(frozen=True)
class WitnessViolation:
    """One witness value that violates a source/provenance fact."""

    kind: str
    symbol: str
    reason: str
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "symbol": self.symbol,
            "reason": self.reason,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class WitnessStateModel:
    """Reusable state-validity facts for one selected path."""

    origins: tuple[StateOrigin, ...] = ()
    global_constants: tuple[StateOrigin, ...] = ()
    fatal_guards: tuple[FatalGuard, ...] = ()
    invariants: tuple[ObjectInvariant, ...] = ()
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "origins": [item.to_dict() for item in self.origins],
            "global_constants": [
                item.to_dict() for item in self.global_constants
            ],
            "fatal_guards": [
                item.to_dict() for item in self.fatal_guards
            ],
            "invariants": [
                item.to_dict() for item in self.invariants
            ],
            "diagnostics": list(self.diagnostics),
        }

    def to_prompt_dict(self) -> dict[str, Any]:
        final_origins = _final_origins(
            self.origins,
            {
                "definition",
                "initializer",
                "call_effect",
                "uninitialized_declaration",
            },
        )
        return {
            "must_defined_or_initialized": [
                item.to_dict()
                for item in final_origins
                if item.origin_kind
                in {"definition", "initializer", "call_effect"}
            ][:48],
            "uninitialized_declarations": [
                item.to_dict()
                for item in final_origins
                if item.origin_kind == "uninitialized_declaration"
            ][:32],
            "global_constants": [
                item.to_dict() for item in self.global_constants
            ][:48],
            "fatal_guards": [
                item.to_dict() for item in self.fatal_guards
            ][:32],
            "object_invariants": [
                item.to_dict() for item in self.invariants
            ][:32],
        }


def build_witness_state_model(
    path,
    facts: Iterable[Any] = (),
) -> WitnessStateModel:
    """Collect source and path facts needed to validate a SAT witness."""
    facts = tuple(facts)
    source_files = _source_files(path)
    source_rows = _read_sources(source_files)
    function_files = _function_files(path, facts)
    origins = _origins_from_facts(facts)
    global_constants = _global_constants(source_rows)
    fatal_guards = _fatal_guards(
        path,
        source_rows,
        function_files,
    )
    invariants = _object_invariants(facts)
    invariants = _deduplicate_invariants((
        *invariants,
        *_source_member_invariants(path),
    ))
    diagnostics: list[str] = []
    if not source_rows:
        diagnostics.append("no readable source file for witness provenance")
    return WitnessStateModel(
        origins=origins,
        global_constants=global_constants,
        fatal_guards=fatal_guards,
        invariants=invariants,
        diagnostics=tuple(diagnostics),
    )


def _source_member_invariants(path) -> tuple[ObjectInvariant, ...]:
    functions = set(
        getattr(path, "witness_blocks_by_function", {}) or {}
    )
    functions.update(
        getattr(path, "source_lines_by_function", {}) or {}
    )
    result = []
    for function in sorted(functions):
        for type_name, invariant in member_invariants_for_function(function):
            antecedent = str(
                invariant.get("antecedent_field") or ""
            )
            consequent = str(
                invariant.get("consequent_field") or ""
            )
            if not antecedent or not consequent:
                continue
            result.append(ObjectInvariant(
                invariant_id=(
                    f"source-invariant:{type_name}:"
                    f"{invariant.get('relation', antecedent)}"
                ),
                expression=(
                    f"{antecedent} -> {consequent} != NULL"
                ),
                summary=invariant,
            ))
    return tuple(result)


def _deduplicate_invariants(
    invariants: Iterable[ObjectInvariant],
) -> tuple[ObjectInvariant, ...]:
    result: dict[tuple[str, str], ObjectInvariant] = {}
    for invariant in invariants:
        result.setdefault(
            (invariant.invariant_id, invariant.expression),
            invariant,
        )
    return tuple(result.values())


def audit_witness(
    witness: dict[str, Any],
    model: WitnessStateModel,
) -> tuple[WitnessViolation, ...]:
    """Return hard contradictions between a witness and the state model."""
    findings: list[WitnessViolation] = []
    normalized_witness = {
        _canonical_symbol(str(name)): value
        for name, value in witness.items()
    }
    defined_symbols = {origin.symbol for origin in model.origins}
    for origin in model.global_constants:
        if origin.symbol in defined_symbols:
            continue
        matched = _matching_witness_value(
            origin.symbol,
            normalized_witness,
        )
        if matched is None:
            continue
        key, value = matched
        if _literal_matches(value, origin.value):
            continue
        findings.append(WitnessViolation(
            kind="global_initializer_conflict",
            symbol=key,
            reason=(
                f"witness assigns {key}={value!r}, but its global/static "
                f"initializer is {origin.value!r} and no path write "
                f"supersedes it"
            ),
            evidence_ids=(origin.evidence_id,),
        ))

    for origin in model.origins:
        matched = _matching_witness_value(
            origin.symbol,
            normalized_witness,
        )
        if matched is None:
            continue
        key, value = matched
        if (
            origin.origin_kind == "uninitialized_declaration"
            and _is_uninitialized_value(value)
        ):
            continue
        if (
            origin.origin_kind == "definition"
            and _is_uninitialized_value(value)
        ):
            findings.append(WitnessViolation(
                kind="defined_state_used_as_uninitialized",
                symbol=key,
                reason=(
                    f"witness treats {key} as uninitialized, but the "
                    f"selected path defines it at "
                    f"{origin.source_file}:{origin.source_line}"
                ),
                evidence_ids=(origin.evidence_id,),
            ))
            continue
        if (
            origin.origin_kind == "initializer"
            and _is_scalar_literal(origin.value)
            and not _literal_matches(value, origin.value)
        ):
            findings.append(WitnessViolation(
                kind="initializer_value_conflict",
                symbol=key,
                reason=(
                    f"witness assigns {key}={value!r}, but its initializer "
                    f"sets {origin.value!r} and the selected path has no "
                    "later definition"
                ),
                evidence_ids=(origin.evidence_id,),
            ))

    for guard in model.fatal_guards:
        for key, value in normalized_witness.items():
            if not condition_requires_non_null(
                guard.condition,
                _raw_witness_symbol(key),
            ):
                continue
            if not _is_null_value(value):
                continue
            findings.append(WitnessViolation(
                kind="fatal_guard_conflict",
                symbol=key,
                reason=(
                    f"witness makes {key} null on a path crossing fatal "
                    f"{guard.macro} at {Path(guard.file).name}:{guard.line}"
                ),
                evidence_ids=(f"fatal:{guard.file}:{guard.line}",),
            ))

    for invariant in model.invariants:
        violation = _invariant_witness_violation(
            invariant,
            normalized_witness,
        )
        if violation is not None:
            findings.append(violation)
    deduplicated: dict[
        tuple[str, str, str, tuple[str, ...]],
        WitnessViolation,
    ] = {}
    for item in findings:
        key = (item.kind, item.symbol, item.reason, item.evidence_ids)
        deduplicated.setdefault(key, item)
    return tuple(deduplicated.values())


def _source_files(path) -> tuple[str, ...]:
    files: set[str] = set()
    for attribute in (
        "reported_state_transitions",
        "state_transitions",
        "path_constraints",
        "reported_path_constraints",
        "semantic_constraints",
        "instantiated_semantic_facts",
    ):
        for item in getattr(path, attribute, ()) or ():
            file = _row_value(item, "file")
            if file and Path(str(file)).is_file():
                files.add(str(file))
    return tuple(sorted(files))


def _function_files(path, facts: Iterable[Any]) -> dict[str, tuple[str, ...]]:
    result: dict[str, set[str]] = {}
    for item in (
        *(getattr(path, "state_transitions", ()) or ()),
        *(getattr(path, "reported_path_constraints", ()) or ()),
        *(getattr(path, "instantiated_semantic_facts", ()) or ()),
    ):
        function = str(_row_value(item, "function_name") or "")
        file = str(_row_value(item, "file") or "")
        if function and file and Path(file).is_file():
            result.setdefault(function, set()).add(file)
    for fact in facts:
        function = str(getattr(fact, "function_name", "") or "")
        summary = getattr(fact, "metadata", {}).get("summary") or {}
        file = str(
            getattr(fact, "metadata", {}).get("file")
            or summary.get("file")
            or ""
        )
        if function and file and Path(file).is_file():
            result.setdefault(function, set()).add(file)
    return {
        function: tuple(sorted(files))
        for function, files in result.items()
    }


def _read_sources(files: Iterable[str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for name in files:
        try:
            result[name] = Path(name).read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines()
        except OSError:
            continue
    return result


def _origins_from_facts(facts: Iterable[Any]) -> tuple[StateOrigin, ...]:
    origins: dict[tuple[str, str], StateOrigin] = {}
    for fact in facts:
        if getattr(fact, "kind", "") not in {
            "value_assignment",
            "memory_effect",
            "object_lifecycle",
        }:
            continue
        metadata = dict(getattr(fact, "metadata", {}) or {})
        summary = metadata.get("summary") or {}
        if metadata.get("null_dereference") or summary.get(
            "null_dereference"
        ):
            continue
        symbol = str(
            metadata.get("subject")
            or metadata.get("target")
            or summary.get("target")
            or ""
        ).strip()
        expression = str(
            metadata.get("expression")
            or metadata.get("value")
            or summary.get("value")
            or ""
        ).strip()
        if not symbol:
            continue
        source_file = str(
            metadata.get("file")
            or summary.get("file")
            or ""
        )
        line = int(
            getattr(fact, "line", 0)
            or metadata.get("line")
            or 0
        )
        certainty = str(
            metadata.get("certainty")
            or summary.get("certainty")
            or "possible"
        )
        origin_kind = (
            "uninitialized_declaration"
            if _is_declaration_only(expression)
            else "definition"
        )
        value = "" if origin_kind == "uninitialized_declaration" else expression
        sequence_index = int(
            metadata.get("sequence_index")
            or summary.get("sequence_index")
            or -1
        )
        origin = StateOrigin(
            symbol=_canonical_symbol(symbol),
            value=value,
            origin_kind=origin_kind,
            source_file=source_file,
            source_line=line,
            evidence_id=str(getattr(fact, "constraint_id", "") or ""),
            certainty=certainty,
            sequence_index=sequence_index,
        )
        origins[(origin.symbol, origin.evidence_id)] = origin
    return tuple(origins.values())


def _final_origins(
    origins: Iterable[StateOrigin],
    kinds: set[str],
) -> list[StateOrigin]:
    latest: dict[str, StateOrigin] = {}
    for origin in origins:
        if origin.origin_kind not in kinds:
            continue
        prior = latest.get(origin.symbol)
        if prior is None or _origin_order(origin) >= _origin_order(prior):
            latest[origin.symbol] = origin
    return sorted(latest.values(), key=_origin_order)


def _origin_order(origin: StateOrigin) -> tuple[int, int, str]:
    return (
        origin.sequence_index if origin.sequence_index >= 0 else 10**9,
        origin.source_line,
        origin.evidence_id,
    )


def _global_constants(
    sources: dict[str, list[str]],
) -> tuple[StateOrigin, ...]:
    result: list[StateOrigin] = []
    for file, lines in sources.items():
        scopes: list[str] = []
        for index, raw in enumerate(lines, 1):
            code = _without_strings_and_line_comment(raw)
            global_scope = all(
                scope in {"namespace", "anonymous_namespace"}
                for scope in scopes
            )
            if global_scope:
                match = _GLOBAL_DECL_RE.match(code)
                if match is not None:
                    name = match.group("name")
                    qualifiers = match.group("qualifiers").lower()
                    stable_scope = (
                        "static" in qualifiers
                        or "const" in qualifiers
                        or any(
                            scope == "anonymous_namespace"
                            for scope in scopes
                        )
                    )
                    writes = [
                        number for number, candidate in enumerate(lines, 1)
                        if number != index
                        and any(
                            item.group("name") == name
                            for item in _ASSIGNMENT_RE.finditer(
                                _without_strings_and_line_comment(candidate)
                            )
                        )
                    ]
                    if stable_scope and not writes:
                        result.append(StateOrigin(
                            symbol=_canonical_symbol(name),
                            value=match.group("value"),
                            origin_kind="global_initializer",
                            source_file=file,
                            source_line=index,
                            evidence_id=f"global:{file}:{index}",
                        ))
            segment_start = 0
            for position, character in enumerate(code):
                if character == "{":
                    prefix = code[segment_start:position]
                    namespace_match = re.search(
                        r"\bnamespace\b(?:\s+([A-Za-z_]\w*))?",
                        prefix,
                    )
                    if namespace_match:
                        scopes.append(
                            "namespace" if namespace_match.group(1)
                            else "anonymous_namespace"
                        )
                    elif re.search(
                        r"\b(?:struct|class|union|enum)\b",
                        prefix,
                    ):
                        scopes.append("type")
                    else:
                        scopes.append("block")
                    segment_start = position + 1
                elif character == "}":
                    if scopes:
                        scopes.pop()
                    segment_start = position + 1
    return tuple(result)


def _fatal_guards(
    path,
    sources: dict[str, list[str]],
    function_files: dict[str, tuple[str, ...]],
) -> tuple[FatalGuard, ...]:
    result: list[FatalGuard] = []
    for function, raw_lines in (
        getattr(path, "source_lines_by_function", {}) or {}
    ).items():
        selected_lines = {
            int(line) for line in raw_lines if int(line) > 0
        }
        for file in function_files.get(function, ()):
            lines = sources.get(file)
            if not lines:
                continue
            start, end = _function_span(lines, function)
            scan_start = start or min(selected_lines, default=1)
            scan_end = end or max(selected_lines, default=len(lines))
            for line in range(scan_start, scan_end + 1):
                if line <= 0 or line > len(lines):
                    continue
                parsed = fatal_guard_condition(lines[line - 1])
                if parsed is None:
                    continue
                macro, condition = parsed
                result.append(FatalGuard(
                    function_name=function,
                    file=file,
                    line=line,
                    macro=macro,
                    condition=condition,
                ))
    return tuple(dict.fromkeys(result))


def _function_span(
    lines: list[str],
    function_name: str,
) -> tuple[int, int]:
    short = function_name.rsplit("::", 1)[-1]
    pattern = re.compile(rf"\b{re.escape(short)}\s*\(")
    for index, line in enumerate(lines):
        if pattern.search(line) is None:
            continue
        brace_line = index
        while brace_line < len(lines) and "{" not in lines[brace_line]:
            if brace_line - index > 2:
                break
            brace_line += 1
        if brace_line >= len(lines) or "{" not in lines[brace_line]:
            continue
        depth = 0
        opened = False
        for end in range(brace_line, len(lines)):
            code = _without_strings_and_line_comment(lines[end])
            depth += code.count("{")
            if "{" in code:
                opened = True
            depth -= code.count("}")
            if opened and depth <= 0:
                return index + 1, end + 1
    return 0, 0


def _object_invariants(facts: Iterable[Any]) -> tuple[ObjectInvariant, ...]:
    result = []
    for fact in facts:
        if getattr(fact, "kind", "") != "object_invariant":
            continue
        metadata = dict(getattr(fact, "metadata", {}) or {})
        summary = dict(metadata.get("summary") or {})
        expression = str(
            metadata.get("expression")
            or metadata.get("condition")
            or getattr(fact, "text", "")
            or ""
        )
        result.append(ObjectInvariant(
            invariant_id=str(getattr(fact, "constraint_id", "") or ""),
            expression=expression,
            summary=summary,
        ))
    return tuple(result)


def _invariant_witness_violation(
    invariant: ObjectInvariant,
    witness: dict[str, Any],
) -> WitnessViolation | None:
    summary = invariant.summary
    antecedent_field = str(
        summary.get("antecedent_field") or ""
    )
    consequent_field = str(
        summary.get("consequent_field") or ""
    )
    if antecedent_field and consequent_field:
        antecedents = _matching_witness_values(
            antecedent_field,
            witness,
        )
        consequents = _matching_witness_values(
            consequent_field,
            witness,
        )
        if not antecedents or not consequents:
            return None
        antecedent = next(
            (
                item for item in antecedents
                if _truth_value(item[1]) is True
            ),
            antecedents[0],
        )
        consequent = next(
            (
                item for item in consequents
                if _is_null_value(item[1])
            ),
            consequents[0],
        )
        antecedent_value = _truth_value(antecedent[1])
        if (
            antecedent_value is True
            and _is_null_value(consequent[1])
        ):
            return WitnessViolation(
                kind="object_invariant_conflict",
                symbol=consequent[0],
                reason=(
                    f"witness violates object invariant "
                    f"{invariant.invariant_id}: "
                    f"{antecedent[0]} is true and requires "
                    f"{consequent[0]} to be non-null"
                ),
                evidence_ids=(invariant.invariant_id,),
            )
        return None
    obj = _canonical_symbol(str(summary.get("object") or ""))
    size_field = str(summary.get("size_field") or "")
    pointer_field = str(summary.get("pointer_field") or "")
    if not obj or not size_field or not pointer_field:
        return None
    size_key = f"{obj}->{size_field}"
    pointer_key = f"{obj}->{pointer_field}"
    size = _matching_witness_value(size_key, witness)
    pointer = _matching_witness_value(pointer_key, witness)
    if size is None or pointer is None:
        return None
    size_value = _numeric_value(size[1])
    if size_value is None or size_value <= 0:
        return None
    if not _is_null_value(pointer[1]):
        return None
    return WitnessViolation(
        kind="object_invariant_conflict",
        symbol=pointer[0],
        reason=(
            f"witness violates object invariant {invariant.invariant_id}: "
            f"{size_key}={size_value} requires {pointer_key} to be non-null"
        ),
        evidence_ids=(invariant.invariant_id,),
    )


def _truth_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "non-null", "non_null"}:
        return True
    if text in {"false", "0", "no", "null", "none", "nullptr"}:
        return False
    return None


def _matching_witness_values(
    symbol: str,
    witness: dict[str, Any],
) -> list[tuple[str, Any]]:
    wanted = _canonical_symbol(symbol)
    result = []
    for key, value in witness.items():
        canonical = re.sub(
            r"#\d+@g\d+$",
            "",
            _canonical_symbol(str(key)),
        )
        if (
            canonical == wanted
            or canonical.endswith("." + wanted)
            or canonical.endswith("->" + wanted)
        ):
            result.append((str(key), value))
    return result


def _matching_witness_value(
    symbol: str,
    witness: dict[str, Any],
) -> tuple[str, Any] | None:
    wanted = _canonical_symbol(symbol)
    tail = _symbol_tail(wanted)
    candidates = []
    for key, value in witness.items():
        canonical = _canonical_symbol(key)
        if canonical == wanted or _symbol_tail(canonical) == tail:
            candidates.append((key, value))
    if len(candidates) == 1:
        return candidates[0]
    return None


def _canonical_symbol(value: str) -> str:
    text = _STRING_RE.sub("", value or "").strip()
    text = re.sub(r"\s*->\s*", ".", text)
    text = re.sub(r"\s*\.\s*", ".", text)
    text = re.sub(r"\s+", "", text)
    if text.startswith("this."):
        text = text[5:]
    return text


def _symbol_tail(value: str) -> str:
    return re.split(r"::|->|\.", value)[-1]


def _raw_witness_symbol(value: str) -> str:
    return value.replace(".", "->")


def _without_strings_and_line_comment(value: str) -> str:
    text = _STRING_RE.sub("", value or "")
    return text.split("//", 1)[0]


def _is_declaration_only(expression: str) -> bool:
    text = (expression or "").strip()
    return bool(text and "=" not in text and _DECLARATION_ONLY_RE.fullmatch(text))


def _is_uninitialized_value(value: Any) -> bool:
    return str(value).strip().lower() in {
        "undefined",
        "uninitialized",
        "unknown",
    }


def _is_null_value(value: Any) -> bool:
    return str(value).strip().lower() in {
        "null",
        "nullptr",
        "none",
        "0",
        "false",
    }


def _is_scalar_literal(value: str) -> bool:
    return bool(re.fullmatch(
        r"\s*(?:true|false|null|NULL|nullptr|-?\d+(?:\.\d+)?|"
        r'"(?:[^"\\]|\\.)*")\s*',
        value or "",
        re.IGNORECASE,
    ))


def _literal_matches(value: Any, expected: str) -> bool:
    left = str(value).strip().strip('"').lower()
    right = str(expected).strip().strip('"').lower()
    aliases = {"nullptr": "null", "none": "null"}
    return aliases.get(left, left) == aliases.get(right, right)


def _numeric_value(value: Any) -> float | None:
    text = str(value).strip().rstrip("uUlL")
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _row_value(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


__all__ = [
    "FatalGuard",
    "ObjectInvariant",
    "StateOrigin",
    "WitnessStateModel",
    "WitnessViolation",
    "audit_witness",
    "build_witness_state_model",
]
