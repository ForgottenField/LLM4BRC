"""Lightweight function-call target resolution for Stage 2 expansion."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from graph.pdg.models import SDG
from tree_sitter_backend import CodeIndex, FunctionInfo

_TYPE_NOISE = frozenset({
    "const", "volatile", "typename", "struct", "class", "enum",
    "mutable", "register", "static", "inline", "extern",
})
_CONTROL_WORDS = frozenset({
    "if", "for", "while", "switch", "catch", "sizeof", "return",
    "static_cast", "dynamic_cast", "reinterpret_cast", "const_cast",
})
_NUMERIC_BASES = frozenset({
    "bool", "char", "short", "int", "long", "float", "double",
    "size_t", "ssize_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "int8_t", "int16_t", "int32_t", "int64_t",
})
_STANDARD_TYPES = frozenset({
    "array", "basic_string", "deque", "function", "list", "map",
    "optional", "set", "shared_ptr", "span", "string", "string_view",
    "unique_ptr", "unordered_map", "unordered_set", "variant", "vector",
})
_IDENTIFIER = r"[A-Za-z_]\w*"
_QUALIFIED = r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*"
_EXTERNAL_PREFIXES = (
    "std::",
    "__builtin_",
    "__",
    "operator new",
    "operator delete",
)
_EXTERNAL_NAMES = frozenset({
    "abort", "calloc", "close", "exit", "fclose", "fopen", "fprintf",
    "free", "fwrite", "getenv", "malloc", "memcmp", "memcpy", "memmove",
    "memset", "open", "printf", "realloc", "snprintf", "sprintf",
    "strcasecmp", "strcmp", "strcpy", "strdup", "strlen", "strncmp",
    "strncpy", "strtol", "vfprintf", "vsnprintf",
})


@dataclass(frozen=True)
class TypeInfo:
    text: str = ""
    base: str = ""
    pointer_depth: int = 0
    is_reference: bool = False

    @property
    def known(self) -> bool:
        return bool(self.base)


@dataclass(frozen=True)
class FormalParameter:
    text: str
    type_info: TypeInfo
    name: str = ""
    has_default: bool = False


@dataclass(frozen=True)
class FunctionSignature:
    parameters: tuple[FormalParameter, ...] = ()
    variadic: bool = False
    is_virtual: bool = False


@dataclass(frozen=True)
class ResolutionCandidate:
    function: FunctionInfo
    score: float
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class CallResolution:
    candidates: tuple[ResolutionCandidate, ...] = ()
    strategy: str = "unresolved"
    confidence: str = "low"
    receiver_type: TypeInfo = TypeInfo()
    diagnostics: tuple[str, ...] = ()

    @property
    def functions(self) -> tuple[FunctionInfo, ...]:
        return tuple(candidate.function for candidate in self.candidates)

    @property
    def ambiguous(self) -> bool:
        return len(self.candidates) > 1


class CallResolver:
    """Resolve common direct, member, virtual, and function-pointer calls."""

    def __init__(
        self,
        code_index: CodeIndex,
        sdg: SDG,
        source_root: str | Path,
        *,
        project_index: CodeIndex | None = None,
    ) -> None:
        self.code_index = code_index
        self.project_index = project_index
        self.sdg = sdg
        self.source_root = Path(source_root).resolve()
        self._line_cache: dict[Path, list[str]] = {}
        self._signature_cache: dict[str, FunctionSignature] = {}
        self._function_text_cache: dict[str, str] = {}
        self._environment_cache: dict[
            tuple[str, int], tuple[dict[str, TypeInfo], dict[str, list[str]]],
        ] = {}
        self._hierarchy: tuple[dict[str, set[str]], dict[str, set[str]]] | None = None
        self._function_indexes: tuple[
            tuple[FunctionInfo, ...],
            dict[str, tuple[FunctionInfo, ...]],
            dict[str, tuple[FunctionInfo, ...]],
            dict[str, tuple[FunctionInfo, ...]],
        ] | None = None
        self._type_context_cache = None
        self._member_type_cache: dict[
            tuple[str, str], TypeInfo,
        ] = {}
        self._class_fields_cache: dict[
            str, dict[str, TypeInfo],
        ] = {}

    def resolve(
        self,
        *,
        caller: str,
        callee: str,
        actual_params: Iterable[str],
        call_file: str,
        call_line: int,
    ) -> CallResolution:
        actuals = tuple(actual_params)
        aliases = self._callable_aliases(caller, call_line)
        target_name, member_pointer = _member_pointer_target(callee)
        alias_used = False
        if member_pointer and member_pointer in aliases:
            target_name = aliases[member_pointer][-1]
            alias_used = True
        elif not member_pointer and callee in aliases:
            target_name = aliases[callee][-1]
            alias_used = True
        elif not target_name:
            member_name = _member_name(callee)
            if member_name in aliases:
                target_name = aliases[member_name][-1]
                alias_used = True

        if is_obviously_external_call(callee):
            return CallResolution(
                strategy="external",
                confidence="high",
                diagnostics=(f"known external call {callee}",),
            )

        lookup_name = target_name or callee
        method_name = _short_name(lookup_name)
        receiver_type = self._receiver_type(
            caller,
            callee,
            call_line,
        )
        argument_types = tuple(
            self._infer_expression_type(caller, value, call_line)
            for value in actuals
        )
        if (
            receiver_type.base in _STANDARD_TYPES
            and "std::" in receiver_type.text
        ):
            return CallResolution(
                strategy="standard_library",
                confidence="high",
                receiver_type=receiver_type,
                diagnostics=(
                    f"member call on standard type {receiver_type.text}",
                ),
            )
        candidates = self._name_candidates(lookup_name)
        if not candidates:
            if receiver_type.base in _STANDARD_TYPES:
                return CallResolution(
                    strategy="standard_library",
                    confidence="high",
                    receiver_type=receiver_type,
                    diagnostics=(
                        f"member call on standard type {receiver_type.base}",
                    ),
                )
            return CallResolution(
                strategy="name_lookup",
                receiver_type=receiver_type,
                diagnostics=(f"no candidate function for {lookup_name}",),
            )

        scored: list[ResolutionCandidate] = []
        for function in candidates:
            signature = self.signature(function)
            score, reasons = self._score_candidate(
                function,
                signature,
                lookup_name,
                receiver_type,
                argument_types,
                allow_free_target=alias_used,
            )
            if score is None:
                continue
            scored.append(ResolutionCandidate(function, score, reasons))
        if not scored:
            return CallResolution(
                strategy="name_and_signature",
                receiver_type=receiver_type,
                diagnostics=(f"all candidates rejected for {lookup_name}",),
            )

        scored.sort(
            key=lambda item: (
                -item.score,
                item.function.qualified_name,
                item.function.function_id,
            )
        )
        best_score = scored[0].score
        best = [item for item in scored if item.score >= best_score - 0.5]
        best = self._add_cha_targets(
            best,
            method_name,
            argument_types,
        )
        best.sort(key=lambda item: (
            -item.score,
            item.function.qualified_name,
            item.function.function_id,
        ))
        merged: dict[str, ResolutionCandidate] = {}
        for candidate in best:
            merge_key = _resolution_identity(candidate.function)
            previous = merged.get(merge_key)
            if previous is not None and previous.score >= candidate.score:
                continue
            merged[merge_key] = candidate
        unique = sorted(
            merged.values(),
            key=lambda item: (
                -item.score,
                item.function.qualified_name,
                item.function.function_id,
            ),
        )
        gap = (
            unique[0].score - scored[1].score
            if len(scored) > 1 else unique[0].score
        )
        confidence = (
            "high" if len(unique) == 1 and gap >= 3 else
            "medium" if len(unique) == 1 else "low"
        )
        strategy = (
            "member_pointer_alias" if member_pointer else
            "function_pointer_alias" if alias_used else
            "member_virtual_cha" if any(
                self.signature(candidate.function).is_virtual
                for candidate in unique
            ) else
            "member_signature" if receiver_type.known else
            "signature"
        )
        return CallResolution(
            candidates=tuple(unique),
            strategy=strategy,
            confidence=confidence,
            receiver_type=receiver_type,
        )

    def signature(self, function: FunctionInfo) -> FunctionSignature:
        cached = self._signature_cache.get(function.function_id)
        if cached is not None:
            return cached
        text = self._function_text(function)
        signature_text = _signature_text(text, function)
        params_text = signature_text[1:-1] if signature_text else ""
        parameters = tuple(
            self._parse_parameter(parameter)
            for parameter in _split_top_level(params_text)
            if parameter.strip() and parameter.strip() != "void"
        )
        signature = FunctionSignature(
            parameters=parameters,
            variadic="..." in params_text,
            is_virtual=(
                function.is_virtual
                or function.is_pure_virtual
                or self._is_virtual(function, text)
            ),
        )
        self._signature_cache[function.function_id] = signature
        return signature

    def compatible_receiver(
        self,
        function: FunctionInfo,
        receiver_type: TypeInfo,
    ) -> bool:
        owner = _owner_class(function.qualified_name)
        if not receiver_type.known or not owner:
            return True
        return _class_relation(
            receiver_type.base,
            owner,
            self._hierarchy_maps(),
        ) != -1

    def _score_candidate(
        self,
        function: FunctionInfo,
        signature: FunctionSignature,
        lookup_name: str,
        receiver_type: TypeInfo,
        argument_types: tuple[TypeInfo, ...],
        *,
        allow_free_target: bool = False,
    ) -> tuple[float | None, tuple[str, ...]]:
        reasons: list[str] = []
        score = 0.0
        if function.qualified_name == lookup_name:
            score += 8
            reasons.append("exact_name")
        elif _short_name(function.qualified_name) == _short_name(lookup_name):
            score += 2
            reasons.append("short_name")
        else:
            return None, ()
        score += -0.5 if function.is_declaration else 1.0
        reasons.append(
            "declaration_only" if function.is_declaration else "definition"
        )

        signature_result = self._signature_score(
            signature,
            argument_types,
        )
        if signature_result is None:
            return None, ()
        signature_score, signature_reasons = signature_result
        score += signature_score
        reasons.extend(signature_reasons)

        owner = _owner_class(function.qualified_name)
        if receiver_type.known and not owner and not allow_free_target:
            return None, ()
        if receiver_type.known and owner:
            relation = _class_relation(
                receiver_type.base,
                owner,
                self._hierarchy_maps(),
            )
            if relation == 2:
                score += 6
                reasons.append("receiver_exact")
            elif relation == 1:
                score += 4
                reasons.append("receiver_ancestor")
            elif relation == -2 and signature.is_virtual:
                score += 2
                reasons.append("virtual_override")
            elif relation == -1:
                return None, ()
        return score, tuple(reasons)

    def _name_candidates(self, name: str) -> list[FunctionInfo]:
        wanted = _short_name(name)
        _all, by_exact, by_name, by_short = self._function_index()
        candidates = list(dict.fromkeys((
            *by_exact.get(name, ()),
            *by_name.get(wanted, ()),
            *by_short.get(wanted, ()),
        )))
        if candidates:
            return sorted(
                candidates,
                key=lambda function: (
                    function.view != "configured",
                    function.is_declaration,
                    function.qualified_name,
                    function.function_id,
                ),
            )
        return [
            _function_info_from_pdg(pdg)
            for pdg in self.sdg.pdgs.values()
            if _short_name(pdg.function_name) == wanted
        ]

    def _all_functions(self) -> tuple[FunctionInfo, ...]:
        return self._function_index()[0]

    def _function_index(self) -> tuple[
        tuple[FunctionInfo, ...],
        dict[str, tuple[FunctionInfo, ...]],
        dict[str, tuple[FunctionInfo, ...]],
        dict[str, tuple[FunctionInfo, ...]],
    ]:
        if self._function_indexes is not None:
            return self._function_indexes
        local = (
            *self.code_index.functions.values(),
            *self.code_index.raw_functions.values(),
        )
        project = (
            *(
                self.project_index.functions.values()
                if self.project_index is not None else ()
            ),
            *(
                self.project_index.raw_functions.values()
                if self.project_index is not None else ()
            ),
        )
        seen: set[tuple[str, str, int, int, tuple[str, ...]]] = set()
        result: list[FunctionInfo] = []
        for function in (*local, *project):
            key = (
                function.qualified_name,
                _path_key(function.file),
                function.start_line,
                function.end_line,
                function.parameters,
            )
            if key in seen:
                continue
            seen.add(key)
            result.append(function)
        by_exact: dict[str, list[FunctionInfo]] = {}
        by_name: dict[str, list[FunctionInfo]] = {}
        by_short: dict[str, list[FunctionInfo]] = {}
        for function in result:
            by_exact.setdefault(function.qualified_name, []).append(function)
            by_name.setdefault(function.name, []).append(function)
            by_short.setdefault(
                _short_name(function.qualified_name),
                [],
            ).append(function)
        self._function_indexes = (
            tuple(result),
            {key: tuple(values) for key, values in by_exact.items()},
            {key: tuple(values) for key, values in by_name.items()},
            {key: tuple(values) for key, values in by_short.items()},
        )
        return self._function_indexes

    def _all_type_contexts(self):
        if self._type_context_cache is not None:
            return self._type_context_cache
        result = list(self.code_index.type_contexts)
        if self.project_index is not None:
            result.extend(self.project_index.type_contexts)
        self._type_context_cache = tuple(result)
        return self._type_context_cache

    def _receiver_type(
        self,
        caller: str,
        callee: str,
        call_line: int,
    ) -> TypeInfo:
        temporary = re.match(
            rf"\s*({_QUALIFIED})\s*\([^()]*\)\s*(?:->|\.)",
            callee,
        )
        if temporary is not None:
            return _parse_type(temporary.group(1))
        if re.match(r"\s*this\s*(?:->|\.)", callee):
            owner = _owner_class(caller)
            if owner:
                return TypeInfo(owner, owner, 1)
        member = re.match(
            rf"^(?P<receiver>.+?)\s*(?:->|\.)\s*{_IDENTIFIER}$",
            callee.strip(),
        )
        if member is None:
            owner = _owner_class(caller)
            if (
                owner
                and "::" not in callee
                and self._has_member_candidate(owner, callee)
            ):
                return TypeInfo(owner, owner, 1)
            return TypeInfo()
        return self._infer_expression_type(
            caller,
            member.group("receiver"),
            call_line,
        )

    def _has_member_candidate(self, owner: str, callee: str) -> bool:
        wanted = _short_name(callee)
        if not wanted:
            return False
        bases, _children = self._hierarchy_maps()
        owners = {owner, *_ancestors(owner, bases)}
        return any(
            _short_name(function.qualified_name) == wanted
            and _owner_class(function.qualified_name) in owners
            for function in self._function_index()[3].get(wanted, ())
        )

    def _infer_expression_type(
        self,
        caller: str,
        expression: str,
        call_line: int,
    ) -> TypeInfo:
        value = expression.strip()
        if not value:
            return TypeInfo()
        env, _aliases = self._caller_environment(caller, call_line)
        return self._infer_from_environment(value, env)

    def _infer_from_environment(
        self,
        value: str,
        env: dict[str, TypeInfo],
    ) -> TypeInfo:
        cast = re.search(
            r"(?:static_cast|reinterpret_cast|const_cast)\s*<\s*"
            r"([^>]+)\s*>\s*\(",
            value,
        )
        if cast is None:
            cast = re.search(r"^\(\s*([A-Za-z_][\w:<>*&\s]+)\s*\)", value)
        if cast is not None:
            return _parse_type(cast.group(1))
        moved = re.fullmatch(rf"std::move\(\s*({_IDENTIFIER})\s*\)", value)
        if moved is not None:
            return env.get(moved.group(1), TypeInfo())
        if re.match(r'^(?:u8|u|U|L)?"', value):
            return TypeInfo('const char*', 'char', 1)
        if re.match(r"^'(?:\\.|[^'])+'$", value):
            return TypeInfo("char", "char")
        if value in {"true", "false"}:
            return TypeInfo("bool", "bool")
        if value in {"nullptr", "NULL", "0"}:
            return TypeInfo("nullptr_t", "", 1)
        if re.fullmatch(r"[-+]?\d+[uUlL]*", value):
            return TypeInfo("int", "int")
        if re.fullmatch(r"[-+]?(?:\d+\.\d*|\d*\.\d+)", value):
            return TypeInfo("double", "double")
        new_match = re.match(r"new\s+([A-Za-z_][\w:<>]*)", value)
        if new_match is not None:
            return _parse_type(new_match.group(1) + "*")
        address = re.match(rf"&\s*({_IDENTIFIER})", value)
        if address is not None:
            found = env.get(address.group(1), TypeInfo())
            return TypeInfo(
                found.text + "*",
                found.base,
                found.pointer_depth + 1,
                found.is_reference,
            )
        chain = re.match(
            rf"\s*({_IDENTIFIER})"
            rf"((?:\s*(?:->|\.)\s*{_IDENTIFIER})*)\s*$",
            value,
        )
        if chain is not None:
            inferred = env.get(chain.group(1), TypeInfo())
            for member in re.findall(
                rf"(?:->|\.)\s*({_IDENTIFIER})",
                chain.group(2),
            ):
                inferred = self._member_type(inferred, member)
                if not inferred.known:
                    break
            return inferred
        return TypeInfo()

    def _member_type(self, owner: TypeInfo, member: str) -> TypeInfo:
        if not owner.known:
            return TypeInfo()
        base = owner.base or _short_name(owner.text)
        if not base:
            return TypeInfo()
        key = (base, member)
        if key in self._member_type_cache:
            return self._member_type_cache[key]
        bases, _children = self._hierarchy_maps()
        for candidate in (base, *_ancestors(base, bases)):
            fields = self._class_fields(candidate)
            if member in fields:
                inferred = fields[member]
                self._member_type_cache[key] = inferred
                return inferred
        self._member_type_cache[key] = TypeInfo()
        return TypeInfo()

    def _class_fields(self, class_name: str) -> dict[str, TypeInfo]:
        cached = self._class_fields_cache.get(class_name)
        if cached is not None:
            return cached
        fields: dict[str, TypeInfo] = {}
        contexts = [
            context for context in self._all_type_contexts()
            if (
                _short_name(context.qualified_name) == class_name
                or context.qualified_name == class_name
            )
        ]
        if contexts:
            context = min(
                contexts,
                key=lambda item: item.end_line - item.start_line,
            )
            lines = self._lines(Path(context.file))
            text = "\n".join(
                lines[context.start_line - 1:context.end_line]
            )
            declaration = re.compile(
                rf"^\s*(?:const\s+)?"
                rf"(?P<type>[A-Za-z_]\w*(?:::\w+)*(?:\s*<[^;{{}}]+>)?)"
                rf"\s*(?P<mods>[*&]*)\s+"
                rf"(?P<name>{_IDENTIFIER})\s*(?:;|=|\()",
                re.MULTILINE,
            )
            for match in declaration.finditer(text):
                name = match.group("name")
                type_text = match.group("type") + match.group("mods")
                fields.setdefault(name, _parse_type(type_text))
        self._class_fields_cache[class_name] = fields
        return fields

    def _caller_environment(
        self,
        caller: str,
        call_line: int,
    ) -> tuple[dict[str, TypeInfo], dict[str, list[str]]]:
        cache_key = (caller, call_line)
        cached = self._environment_cache.get(cache_key)
        if cached is not None:
            return cached
        function = next(
            iter(self._function_index()[1].get(caller, ())),
            None,
        )
        env: dict[str, TypeInfo] = {}
        aliases: dict[str, list[str]] = {}
        if function is None:
            self._environment_cache[cache_key] = env, aliases
            return env, aliases
        owner = _owner_class(function.qualified_name)
        if owner:
            bases, _children = self._hierarchy_maps()
            for class_name in reversed((owner, *_ancestors(owner, bases))):
                env.update(self._class_fields(class_name))
        signature = self.signature(function)
        for parameter in signature.parameters:
            if parameter.name:
                env[parameter.name] = parameter.type_info
        lines = self._lines(Path(function.file))
        end = min(max(call_line, function.start_line), function.end_line)
        for line in lines[function.start_line - 1:end]:
            pointer_alias = re.search(
                rf"\(?\s*({_QUALIFIED})\s*::\s*\*\s*({_IDENTIFIER})\s*\)?"
                rf"\s*(?:\([^)]*\))?\s*=\s*&\s*({_QUALIFIED})",
                line,
            )
            if pointer_alias is not None:
                aliases.setdefault(pointer_alias.group(2), []).append(
                    pointer_alias.group(3),
                )
            function_alias = re.search(
                rf"({_IDENTIFIER})\s*=\s*&?\s*({_QUALIFIED})\s*;",
                line,
            )
            if function_alias is not None:
                aliases.setdefault(function_alias.group(1), []).append(
                    function_alias.group(2),
                )
            function_pointer_alias = re.search(
                rf"\(\s*\*\s*({_IDENTIFIER})\s*\)"
                rf"\s*\([^)]*\)\s*=\s*&?\s*({_QUALIFIED})\s*;",
                line,
            )
            if function_pointer_alias is not None:
                aliases.setdefault(function_pointer_alias.group(1), []).append(
                    function_pointer_alias.group(2),
                )
            field_alias = re.search(
                rf"(?:{_IDENTIFIER}\s*(?:->|\.)\s*)?"
                rf"({_IDENTIFIER})\s*=\s*&?\s*({_QUALIFIED})\s*;",
                line,
            )
            if field_alias is not None:
                aliases.setdefault(field_alias.group(1), []).append(
                    field_alias.group(2),
                )
            declaration = re.match(
                rf"\s*(?:const\s+)?([A-Za-z_][\w:<>]*)\s*([*&]*)\s+"
                rf"({_IDENTIFIER})\s*(?:=|;|\()",
                line,
            )
            if declaration is not None:
                type_text = (
                    declaration.group(1)
                    + declaration.group(2)
                )
                env[declaration.group(3)] = _parse_type(type_text)
                continue
            auto_decl = re.match(
                rf"\s*auto\s*([*&]*)\s*({_IDENTIFIER})\s*=\s*(.+);",
                line,
            )
            if auto_decl is not None:
                inferred = self._infer_from_environment(
                    auto_decl.group(3),
                    env,
                )
                if inferred.known:
                    env[auto_decl.group(2)] = TypeInfo(
                        inferred.text + auto_decl.group(1),
                        inferred.base,
                        inferred.pointer_depth + auto_decl.group(1).count("*"),
                        "&" in auto_decl.group(1),
                    )
        self._environment_cache[cache_key] = env, aliases
        return env, aliases

    def _is_virtual(self, function: FunctionInfo, text: str) -> bool:
        if re.search(r"\bvirtual\b|\boverride\b", text[:800]):
            return True
        owner = _owner_class(function.qualified_name)
        method = _short_name(function.qualified_name)
        if not owner or not method:
            return False
        for context in self._all_type_contexts():
            if _short_name(context.qualified_name) != owner:
                continue
            lines = self._lines(Path(context.file))
            class_text = "\n".join(
                lines[
                    max(0, context.start_line - 1):
                    min(len(lines), context.end_line)
                ]
            )
            if re.search(
                rf"(?:\bvirtual\b[^;{{}}]*\b{re.escape(method)}\s*\("
                rf"|\b{re.escape(method)}\s*\([^;{{}}]*"
                rf"\b(?:override|final)\b)",
                class_text,
            ):
                return True
        return False

    def _callable_aliases(
        self,
        caller: str,
        call_line: int,
    ) -> dict[str, list[str]]:
        return self._caller_environment(caller, call_line)[1]

    def _add_cha_targets(
        self,
        candidates: list[ResolutionCandidate],
        method_name: str,
        argument_types: tuple[TypeInfo, ...],
    ) -> list[ResolutionCandidate]:
        bases, children = self._hierarchy_maps()
        roots = {
            _owner_class(candidate.function.qualified_name)
            for candidate in candidates
            if self.signature(candidate.function).is_virtual
        }
        roots.discard("")
        if not roots:
            return candidates
        bases, children = self._hierarchy_maps()
        for root in tuple(roots):
            roots.update(
                ancestor
                for ancestor in _ancestors(root, bases)
            )
        dispatch_classes: set[str] = set(roots)
        for root in list(roots):
            dispatch_classes.update(self._descendants(root, children))
        expanded = list(candidates)
        seen = {
            (candidate.function.qualified_name, candidate.function.function_id)
            for candidate in expanded
        }
        for function in self._name_candidates(method_name):
            owner = _owner_class(function.qualified_name)
            if owner not in dispatch_classes:
                continue
            signature_result = self._signature_score(
                self.signature(function),
                argument_types,
            )
            if signature_result is None:
                continue
            _signature_score, _signature_reasons = signature_result
            key = (function.qualified_name, function.function_id)
            if key in seen:
                continue
            seen.add(key)
            expanded.append(ResolutionCandidate(
                function,
                candidates[0].score - (
                    1.0 if function.is_declaration else 0.2
                ),
                ("virtual_cha",),
            ))
        return expanded

    def _signature_score(
        self,
        signature: FunctionSignature,
        argument_types: tuple[TypeInfo, ...],
    ) -> tuple[float, tuple[str, ...]] | None:
        required = sum(not parameter.has_default for parameter in signature.parameters)
        total = len(signature.parameters)
        if len(argument_types) < required or (
            len(argument_types) > total and not signature.variadic
        ):
            return None
        reasons: list[str] = []
        score = (
            4.0
            if len(argument_types) == len(signature.parameters)
            else 1.0
        )
        reasons.append(
            "arity_exact"
            if len(argument_types) == len(signature.parameters)
            else "arity_compatible"
        )
        for actual, formal in zip(argument_types, signature.parameters):
            compatibility = _type_compatibility(
                actual,
                formal.type_info,
                self._hierarchy_maps(),
            )
            score += compatibility
            reasons.append(f"arg:{compatibility:+.1f}")
        return score, tuple(reasons)

    def _hierarchy_maps(
        self,
    ) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        if self._hierarchy is not None:
            return self._hierarchy
        bases: dict[str, set[str]] = {}
        children: dict[str, set[str]] = {}
        for context in self._all_type_contexts():
            if not context.file:
                continue
            lines = self._lines(Path(context.file))
            window = " ".join(lines[
                max(0, context.start_line - 1):
                min(len(lines), context.start_line + 7)
            ])
            header = re.search(
                rf"\b(?:class|struct)\s+{_IDENTIFIER}[^{{;]*"
                rf":\s*([^{{]+)\{{",
                window,
            )
            if header is None:
                continue
            derived = _short_name(context.qualified_name)
            for base in _split_top_level(header.group(1)):
                base = re.sub(
                    r"\b(?:public|protected|private|virtual)\b",
                    " ",
                    base,
                )
                base_name = _short_name(base.strip())
                if not base_name:
                    continue
                bases.setdefault(derived, set()).add(base_name)
                children.setdefault(base_name, set()).add(derived)
        self._hierarchy = bases, children
        return self._hierarchy

    @staticmethod
    def _descendants(
        root: str,
        children: dict[str, set[str]],
    ) -> set[str]:
        result: set[str] = set()
        queue = list(children.get(root, ()))
        while queue:
            name = queue.pop()
            if name in result:
                continue
            result.add(name)
            queue.extend(children.get(name, ()))
        return result

    def _parse_parameter(self, text: str) -> FormalParameter:
        clean = text.strip()
        has_default = "=" in clean
        clean = clean.split("=", 1)[0].strip()
        names = re.findall(_IDENTIFIER, clean)
        name = names[-1] if len(names) >= 2 else ""
        type_text = (
            clean[:clean.rfind(name)].strip()
            if name else clean
        )
        return FormalParameter(
            text=clean,
            type_info=_parse_type(type_text),
            name=name,
            has_default=has_default,
        )

    def _function_text(self, function: FunctionInfo) -> str:
        cached = self._function_text_cache.get(function.function_id)
        if cached is not None:
            return cached
        lines = self._lines(Path(function.file))
        text = "\n".join(
            lines[function.start_line - 1:function.end_line]
        )
        self._function_text_cache[function.function_id] = text
        return text

    def _lines(self, path: Path) -> list[str]:
        resolved = path.expanduser().resolve()
        cached = self._line_cache.get(resolved)
        if cached is None:
            try:
                cached = resolved.read_text(
                    encoding="utf-8",
                    errors="replace",
                ).splitlines()
            except OSError:
                cached = []
            self._line_cache[resolved] = cached
        return cached


def _signature_text(text: str, function: FunctionInfo) -> str:
    name = function.name
    match = re.search(
        rf"(?:{re.escape(name)}|{re.escape(function.qualified_name)})"
        r"\s*\(",
        text,
    )
    if match is None:
        match = re.search(r"\(", text)
    if match is None:
        return ""
    start = match.end() - 1
    end = _balanced_end(text, start)
    return text[start:end + 1] if end >= 0 else ""


def _balanced_end(text: str, start: int) -> int:
    depth = 0
    quote = ""
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _split_top_level(text: str) -> list[str]:
    result: list[str] = []
    current: list[str] = []
    depth = 0
    quote = ""
    escaped = False
    for char in text or "":
        if quote:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
        elif char in "<([{":
            depth += 1
            current.append(char)
        elif char in ">)]}":
            depth = max(0, depth - 1)
            current.append(char)
        elif char == "," and depth == 0:
            result.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        result.append(tail)
    return result


def _parse_type(text: str) -> TypeInfo:
    value = " ".join((text or "").strip().split())
    if not value:
        return TypeInfo()
    pointer_depth = value.count("*")
    is_reference = "&" in value
    cleaned = value.replace("*", " ").replace("&", " ")
    cleaned = re.sub(r"<.*?>", " ", cleaned)
    tokens = [
        token.strip("(),;")
        for token in re.split(r"\s+", cleaned)
        if token.strip("(),;")
    ]
    tokens = [token for token in tokens if token not in _TYPE_NOISE]
    if not tokens:
        return TypeInfo(value, "", pointer_depth, is_reference)
    base = tokens[-1].split("::")[-1]
    return TypeInfo(value, base, pointer_depth, is_reference)


def _type_compatibility(
    actual: TypeInfo,
    formal: TypeInfo,
    hierarchy: tuple[dict[str, set[str]], dict[str, set[str]]],
) -> float:
    if not actual.known or not formal.known:
        return 0.0
    actual_base = actual.base
    formal_base = formal.base
    if actual_base == formal_base:
        if actual.pointer_depth == formal.pointer_depth:
            return 4.0 if actual.is_reference == formal.is_reference else 3.0
        return 2.0
    relation = _class_relation(actual_base, formal_base, hierarchy)
    if relation > 0:
        return 3.0 if actual.pointer_depth or formal.pointer_depth else 2.0
    if actual_base in _NUMERIC_BASES and formal_base in _NUMERIC_BASES:
        return 1.0
    if actual_base == "nullptr" and (
        formal.pointer_depth or formal.is_reference
    ):
        return 2.0
    return -4.0


def _class_relation(
    candidate: str,
    base: str,
    hierarchy: tuple[dict[str, set[str]], dict[str, set[str]]],
) -> int:
    if candidate == base:
        return 2
    bases, _children = hierarchy
    if base in _ancestors(candidate, bases):
        return 1
    if candidate in _ancestors(base, bases):
        return -2
    return -1


def _ancestors(
    name: str,
    bases: dict[str, set[str]],
) -> set[str]:
    result: set[str] = set()
    queue = list(bases.get(name, ()))
    while queue:
        current = queue.pop()
        if current in result:
            continue
        result.add(current)
        queue.extend(bases.get(current, ()))
    return result


def _descendants(
    name: str,
    children: dict[str, set[str]],
) -> set[str]:
    result: set[str] = set()
    queue = list(children.get(name, ()))
    while queue:
        current = queue.pop()
        if current in result:
            continue
        result.add(current)
        queue.extend(children.get(current, ()))
    return result


def _short_name(value: str) -> str:
    value = value.split("<", 1)[0].strip()
    value = re.sub(r"^[&*]+", "", value)
    return value.split("::")[-1].split("->")[-1].split(".")[-1]


def _path_key(value: str) -> str:
    return os.path.normcase(os.path.normpath(value or ""))


def is_obviously_external_call(callee: str) -> bool:
    """Return whether *callee* names a known libc/compiler boundary."""
    text = (callee or "").strip()
    if not text:
        return False
    if any(text.startswith(prefix) for prefix in _EXTERNAL_PREFIXES):
        return True
    if "->" in text or "." in text:
        return False
    return _short_name(text) in _EXTERNAL_NAMES


def _owner_class(value: str) -> str:
    parts = value.split("::")
    if len(parts) < 2:
        return ""
    return parts[-2]


def _resolution_identity(function: FunctionInfo) -> str:
    owner = _owner_class(function.qualified_name)
    if owner:
        return f"{owner}::{_short_name(function.qualified_name)}"
    return function.qualified_name


def _member_pointer_target(callee: str) -> tuple[str, str]:
    match = re.search(
        rf"\(\s*({_IDENTIFIER})\s*(?:->\*|\.\*)\s*({_IDENTIFIER})\s*\)",
        callee,
    )
    if match is None:
        match = re.search(
            rf"({_IDENTIFIER})\s*(?:->\*|\.\*)\s*({_IDENTIFIER})",
            callee,
        )
    return (match.group(1), match.group(2)) if match else ("", "")


def _member_name(callee: str) -> str:
    match = re.search(
        rf"(?:->|\.)\s*({_IDENTIFIER})\s*(?:\(|$)",
        callee,
    )
    return match.group(1) if match else ""


def _function_info_from_pdg(pdg) -> FunctionInfo:
    lines = [
        node.source_line for node in pdg.nodes.values()
        if node.source_line > 0
    ]
    return FunctionInfo(
        function_id=f"sdg:{pdg.function_name}",
        name=_short_name(pdg.function_name),
        qualified_name=pdg.function_name,
        file=pdg.source_file,
        start_line=min(lines, default=0),
        end_line=max(lines, default=0),
        parameters=tuple(pdg.summary.input_variables),
    )


__all__ = [
    "CallResolution",
    "CallResolver",
    "FormalParameter",
    "FunctionSignature",
    "ResolutionCandidate",
    "TypeInfo",
    "is_obviously_external_call",
]
