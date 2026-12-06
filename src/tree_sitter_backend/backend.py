"""Fast configured C/C++ AST and PDG-Lite construction with Tree-sitter."""

from __future__ import annotations

import hashlib
import re
import bisect
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from tree_sitter import Language, Node, Parser
import tree_sitter_c
import tree_sitter_cpp

from tree_sitter_backend.cfg import build_cfg
from tree_sitter_backend.compile_db import (
    CompileDatabase,
    SourceMap,
    SourcePosition,
    raw_source_map,
)
from tree_sitter_backend.models import (
    CallRef,
    CodeIndex,
    FunctionGraph,
    FunctionInfo,
    GraphNode,
    MacroInvocation,
    TypeContext,
)
from tree_sitter_backend.syntax import SyntaxNode, snapshot_tree

_SOURCE_SUFFIXES = {
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".ic",
    ".inl", ".ipp", ".tcc",
}
_CAST_NAMES = {
    "reinterpret_cast", "static_cast", "const_cast", "dynamic_cast",
    "bit_cast", "duration_cast", "time_point_cast",
}
_TYPE_CALLEE_NAMES = {
    "bool", "char", "double", "float", "int", "long", "short",
    "signed", "size_t", "ssize_t", "ubool", "u8", "unsigned", "void",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "socklen_t",
}
_KNOWN_LOWERCASE_MACROS = {
    "assert",
    "container_of",
    "offsetof",
}


class TreeSitterBackend:
    """Parse a bounded file set, optionally through a compile database."""

    def __init__(self) -> None:
        # Parsers borrow their Language object.  Keep both alive to avoid
        # native lifetime corruption on large translation units.
        self._languages = {
            "c": Language(tree_sitter_c.language()),
            "cpp": Language(tree_sitter_cpp.language()),
        }
        self._parsers = {
            "c": Parser(self._languages["c"]),
            "cpp": Parser(self._languages["cpp"]),
        }
        self._requested_path = Path()
        self._allowed_files: set[str] = set()
        self._source_map: SourceMap | None = None
        self._line_starts: tuple[int, ...] = ()
        self._allowed_origin_prefix: tuple[int, ...] = ()
        self._parse_errors: list[dict[str, str]] = []
        self._active_view = "configured"

    def build_index(
        self,
        source_files: Iterable[str | Path],
        source_root: str | Path,
        *,
        compile_commands: str | Path | None = None,
        preprocess_timeout: float = 30.0,
        build_analysis: bool = True,
    ) -> CodeIndex:
        """Build a bounded index.

        When ``compile_commands`` is supplied, each requested source is
        preprocessed with its exact compile-database entry before parsing.
        ``build_analysis=False`` builds a syntax-only index and skips CFG,
        dependency, and lambda-body analysis.
        """
        root = Path(source_root).resolve()
        database = (
            CompileDatabase.load(compile_commands, project_root=root)
            if compile_commands is not None and build_analysis
            else None
        )
        self._active_view = "configured" if database is not None else "raw"
        index = CodeIndex(
            root=root,
            compile_commands=str(database.path) if database is not None else "",
            preprocessor_mode="configured" if database is not None else "raw",
        )
        raw_index = CodeIndex(root=root, preprocessor_mode="raw")
        unique_files = dict.fromkeys(
            Path(path).resolve() for path in source_files
        )
        for source_file in unique_files:
            if (
                source_file.suffix.lower() not in _SOURCE_SUFFIXES
                and source_file.suffix
            ):
                continue
            try:
                if database is not None:
                    prepared = database.preprocess(
                        source_file, timeout=preprocess_timeout,
                    )
                    text = prepared.text
                    source_map = prepared.source_map
                    compiler = prepared.compiler
                    language = prepared.language
                else:
                    text = source_file.read_text(encoding="utf-8", errors="replace")
                    source_map = raw_source_map(source_file, text)
                    compiler = ""
                    language = (
                        "c" if source_file.suffix.lower() == ".c" else "cpp"
                    )
            except (OSError, RuntimeError) as exc:
                index.errors.append({
                    "file": str(source_file),
                    "kind": "preprocess",
                    "error": str(exc),
                })
                continue
            self._parse_source(
                index,
                source_file,
                text,
                source_map=source_map,
                compiler=compiler,
                language=language,
                build_analysis=build_analysis,
            )
            if database is not None and build_analysis:
                try:
                    raw_text = source_file.read_text(
                        encoding="utf-8", errors="replace",
                    )
                except OSError:
                    pass
                else:
                    self._active_view = "raw"
                    self._parse_source(
                        raw_index,
                        source_file,
                        raw_text,
                        source_map=raw_source_map(source_file, raw_text),
                        compiler="",
                        language=(
                            "c" if source_file.suffix.lower() == ".c" else "cpp"
                        ),
                        build_analysis=False,
                    )
                    self._active_view = "configured"
        if database is not None:
            _normalise_raw_macro_functions(raw_index)
            index.raw_functions = dict(raw_index.functions)
            index.macro_invocations = list(raw_index.macro_invocations)
            index.type_contexts.extend(raw_index.type_contexts)
            _mark_macro_generated(index)
        self._resolve_calls(index)
        return index

    def _parse_source(
        self,
        index: CodeIndex,
        path: Path,
        text: str,
        *,
        source_map: SourceMap,
        compiler: str,
        language: str,
        build_analysis: bool = True,
    ) -> None:
        self._requested_path = path
        self._allowed_files = {str(path)}
        self._source_map = source_map
        self._parse_errors = []
        self._line_starts = source_map.line_starts
        allowed_origin_count = 0
        allowed_origin_prefix = [0]
        for origin in source_map.origins:
            if origin is not None and origin.file in self._allowed_files:
                allowed_origin_count += 1
            allowed_origin_prefix.append(allowed_origin_count)
        self._allowed_origin_prefix = tuple(allowed_origin_prefix)
        parse_text = _mask_explicit_template_declarations(text)
        data = parse_text.encode("utf-8", errors="replace")
        tree = self._parsers[language].parse(data)
        self._collect_diagnostics(tree.root_node, data)
        root = snapshot_tree(tree.root_node)
        metadata = {
            "language": language,
            "bytes": len(data),
            "preprocessed_bytes": len(data),
            "preprocessor_mode": index.preprocessor_mode,
            "compiler": compiler,
            "has_error": bool(self._parse_errors),
            "node_count": self._count_nodes(root),
            "parse_errors": list(self._parse_errors),
        }
        index.files[str(path)] = metadata
        includes = [
            self._node_text(node.children[0] if node.children else None, data)
            for node in self._walk(root)
            if node.type == "preproc_include"
        ]
        index.includes[str(path)] = [
            value.strip().strip('<>"') for value in includes if value.strip()
        ]
        self._collect_scopes(index, root, data, path, (), build_analysis)
        if self._active_view == "raw":
            index.macro_invocations.extend(
                self._collect_macro_invocations(root, data, text, path)
            )
        index.errors.extend(self._parse_errors)

    def _collect_diagnostics(self, root: Node, data: bytes) -> None:
        cursor = root.walk()
        while True:
            node = cursor.node
            if node.type == "ERROR" or node.is_missing:
                position = self._position(node.start_byte)
                if position is not None and position.file in self._allowed_files:
                    snippet = " ".join(
                        data[node.start_byte:node.end_byte]
                        .decode("utf-8", errors="replace")
                        .split()
                    )[:160]
                    self._parse_errors.append({
                        "file": position.file,
                        "line": str(position.line),
                        "column": str(position.column),
                        "kind": "missing" if node.is_missing else "error",
                        "node": node.type,
                        "text": snippet,
                    })
            if cursor.goto_first_child():
                continue
            while not cursor.goto_next_sibling():
                if not cursor.goto_parent():
                    return

    def _collect_scopes(
        self,
        index: CodeIndex,
        root: SyntaxNode,
        data: bytes,
        path: Path,
        initial_scope: tuple[str, ...],
        build_analysis: bool,
    ) -> None:
        stack: list[tuple[SyntaxNode, tuple[str, ...], bool]] = [
            (root, initial_scope, True)
        ]
        while stack:
            node, scope, is_root = stack.pop()
            if not is_root and not self._node_touches_allowed_origin(node):
                continue
            children = list(reversed(node.children))
            for child in children:
                if child.type == "namespace_definition":
                    name = self._first_named_text(
                        child, {"identifier", "namespace_identifier"}, data,
                    )
                    body = self._first_child(
                        child, {"declaration_list", "compound_statement"},
                    )
                    stack.append((
                        body or child,
                        scope + ((name,) if name else ()),
                        False,
                    ))
                elif child.type in {"class_specifier", "struct_specifier"}:
                    name = self._first_named_text(
                        child, {"type_identifier"}, data,
                    )
                    self._add_type_context(
                        index, child, path, scope, name,
                    )
                    body = self._first_child(child, {"field_declaration_list"})
                    stack.append((
                        body or child,
                        scope + ((name,) if name else ()),
                        False,
                    ))
                elif child.type == "function_definition":
                    self._add_function(
                        index, child, data, path, scope, build_analysis,
                    )
                elif child.type in {"declaration", "field_declaration"}:
                    self._add_function_declaration(
                        index, child, data, path, scope,
                    )
                else:
                    stack.append((child, scope, False))

    def _add_function_declaration(
        self,
        index: CodeIndex,
        node: SyntaxNode,
        data: bytes,
        path: Path,
        scope: tuple[str, ...],
    ) -> None:
        declarator = self._find_descendant(node, "function_declarator")
        if declarator is None:
            return
        text = self._node_text(node, data)
        if re.search(r"\(\s*[*&]", text) and "operator" not in text:
            return
        name = self._declarator_name(declarator, data)
        if not name:
            return
        qualified = (
            name if "::" in name
            else "::".join((*scope, name)) if scope else name
        )
        start = self._position(node.start_byte)
        if start is None or start.file not in self._allowed_files:
            return
        end = self._position(max(node.start_byte, node.end_byte - 1)) or start
        if any(
            function.file == start.file
            and function.qualified_name == qualified
            and function.start_line == start.line
            for function in index.functions.values()
        ):
            return
        params_node = self._find_descendant(declarator, "parameter_list")
        params = tuple(self._parameter_names(params_node, data))
        function_id = self._node_id("fndecl", path, node)
        index.functions[function_id] = FunctionInfo(
            function_id=function_id,
            name=name.split("::")[-1],
            qualified_name=qualified,
            file=start.file,
            start_line=start.line,
            end_line=end.line,
            parameters=params,
            origin_lines=self._origin_lines(node, start),
            view=self._active_view,
            is_declaration=True,
            is_virtual=bool(re.search(r"\bvirtual\b", text)),
            is_pure_virtual=bool(re.search(r"=\s*0\s*;", text)),
        )

    def _add_function(
        self,
        index: CodeIndex,
        node: SyntaxNode,
        data: bytes,
        path: Path,
        scope: tuple[str, ...],
        build_analysis: bool,
    ) -> None:
        start = self._position(node.start_byte)
        if start is None or start.file not in self._allowed_files:
            return
        declarator = self._first_child(
            node,
            {
                "function_declarator", "pointer_declarator",
                "reference_declarator",
            },
        )
        name = self._declarator_name(declarator, data)
        if not name:
            return
        qualified = (
            name if "::" in name
            else "::".join((*scope, name)) if scope else name
        )
        end = self._position(max(node.start_byte, node.end_byte - 1)) or start
        function_id = self._node_id("fn", path, node)
        params_node = (
            self._find_descendant(declarator, "parameter_list")
            if declarator is not None else None
        )
        params = tuple(self._parameter_names(params_node, data))
        origin_lines = self._origin_lines(node, start)
        index.functions[function_id] = FunctionInfo(
            function_id=function_id,
            name=name.split("::")[-1],
            qualified_name=qualified,
            file=start.file,
            start_line=start.line,
            end_line=end.line,
            parameters=params,
            origin_lines=origin_lines,
            view=self._active_view,
        )

        body = self._first_child(node, {"compound_statement"}) or node
        initializers = self._first_child(node, {"field_initializer_list"})
        self._collect_lambdas(
            index, body, data, path, qualified,
            build_analysis=build_analysis,
        )
        if initializers is not None:
            self._collect_lambdas(
                index, initializers, data, path, qualified,
                build_analysis=build_analysis,
            )
        call_sources = []
        if initializers is not None:
            call_sources.append(initializers)
        call_sources.append(body)
        for call_source in call_sources:
            index.calls.extend(
                self._collect_calls(
                    call_source,
                    caller=qualified,
                    default_file=start.file,
                    data=data,
                )
            )
        if not build_analysis:
            return

        graph = FunctionGraph(
            function=qualified,
            file=start.file,
            start_line=start.line,
            end_line=end.line,
        )
        entry = GraphNode(
            node_id=self._node_id("entry", path, node),
            function=qualified,
            kind="entry",
            file=start.file,
            line=start.line,
            end_line=start.line,
            text="function entry",
            variables=params,
            block_id=0,
            defines=params,
            preprocessed_line=self._output_line(node.start_byte),
            preprocessed_end_line=self._output_line(
                max(node.start_byte, node.end_byte - 1)
            ),
        )

        def make_node(
            syntax: SyntaxNode,
            kind: str,
            block_id: int,
            *,
            text_override: str | None = None,
            defines: tuple[str, ...] = (),
            uses: tuple[str, ...] = (),
            statement_syntax: SyntaxNode | None = None,
        ) -> GraphNode:
            position = self._position(syntax.start_byte) or start
            end_position = (
                self._position(max(syntax.start_byte, syntax.end_byte - 1))
                or position
            )
            preprocessed_line = self._output_line(syntax.start_byte)
            preprocessed_end_line = self._output_line(
                max(syntax.start_byte, syntax.end_byte - 1)
            )
            statement_position = (
                self._position(statement_syntax.start_byte)
                if statement_syntax is not None else position
            )
            statement_end_position = (
                self._position(max(
                    statement_syntax.start_byte,
                    statement_syntax.end_byte - 1,
                ))
                if statement_syntax is not None else end_position
            )
            text = (
                text_override
                if text_override is not None
                else self._node_text(syntax, data)
            )
            return GraphNode(
                node_id=self._node_id(kind, path, syntax),
                function=qualified,
                kind=kind,
                file=position.file,
                line=position.line,
                end_line=end_position.line,
                text=" ".join(text.split())[:240],
                variables=tuple(dict.fromkeys((*defines, *uses))),
                block_id=block_id,
                defines=defines,
                uses=uses,
                preprocessed_line=preprocessed_line,
                preprocessed_end_line=preprocessed_end_line,
                statement_kind=(
                    statement_syntax.type
                    if statement_syntax is not None else ""
                ),
                statement_start_line=(
                    statement_position.line
                    if statement_position is not None else position.line
                ),
                statement_end_line=(
                    statement_end_position.line
                    if statement_end_position is not None else end_position.line
                ),
            )

        build_cfg(
            graph,
            body,
            entry,
            text_of=lambda syntax: self._node_text(syntax, data),
            make_node=make_node,
            initializers=initializers,
        )
        index.graphs[function_id] = graph

    def _add_type_context(
        self,
        index: CodeIndex,
        node: SyntaxNode,
        path: Path,
        scope: tuple[str, ...],
        name: str,
    ) -> None:
        if not name:
            return
        start = self._position(node.start_byte)
        if start is None or start.file not in self._allowed_files:
            return
        end = self._position(max(node.start_byte, node.end_byte - 1)) or start
        qualified = "::".join((*scope, name)) if scope else name
        index.type_contexts.append(TypeContext(
            file=start.file,
            qualified_name=qualified,
            start_line=start.line,
            end_line=end.line,
            view=self._active_view,
        ))

    def _collect_calls(
        self,
        node: SyntaxNode,
        *,
        caller: str,
        default_file: str,
        data: bytes,
    ) -> list[CallRef]:
        calls: list[CallRef] = []
        for child in self._walk(node):
            if child.type != "call_expression" or not child.children:
                continue
            target = child.children[0]
            callee = self._node_text(target, data).strip()
            if not callee or _is_language_cast(callee):
                continue
            args = next(
                (item for item in child.children if item.type == "argument_list"),
                None,
            )
            position = self._position(child.start_byte)
            calls.append(CallRef(
                caller=caller,
                callee=callee,
                file=position.file if position is not None else default_file,
                line=position.line if position is not None else 0,
                argument_count=len(args.children) if args else 0,
                text=" ".join(self._node_text(child, data).split())[:180],
            ))
        return calls

    def _collect_lambdas(
        self,
        index: CodeIndex,
        body: SyntaxNode,
        data: bytes,
        path: Path,
        outer_qualified: str,
        *,
        build_analysis: bool,
    ) -> None:
        for node in self._walk(body):
            if node.type != "lambda_expression":
                continue
            start = self._position(node.start_byte)
            if start is None or start.file not in self._allowed_files:
                continue
            end = self._position(max(node.start_byte, node.end_byte - 1)) or start
            params_node = self._find_descendant(node, "parameter_list")
            params = tuple(self._parameter_names(params_node, data))
            qualified = (
                f"{outer_qualified}::<lambda>@L{start.line}"
            )
            function_id = self._node_id("lambda", path, node)
            function_info = FunctionInfo(
                function_id=function_id,
                name="operator()",
                qualified_name=qualified,
                file=start.file,
                start_line=start.line,
                end_line=end.line,
                parameters=params,
                origin_lines=self._origin_lines(node, start),
                view=self._active_view,
                is_lambda=True,
            )
            index.functions[function_id] = function_info
            lambda_body = self._first_child(node, {"compound_statement"})
            if lambda_body is not None:
                index.calls.extend(self._collect_calls(
                    lambda_body,
                    caller=qualified,
                    default_file=start.file,
                    data=data,
                ))
                self._collect_lambdas(
                    index,
                    lambda_body,
                    data,
                    path,
                    qualified,
                    build_analysis=build_analysis,
                )
            if not build_analysis:
                continue

            graph = FunctionGraph(
                function=qualified,
                file=start.file,
                start_line=start.line,
                end_line=end.line,
            )
            entry = GraphNode(
                node_id=self._node_id("lambda_entry", path, node),
                function=qualified,
                kind="entry",
                file=start.file,
                line=start.line,
                end_line=start.line,
                text="lambda entry",
                variables=params,
                block_id=0,
                defines=params,
                preprocessed_line=self._output_line(node.start_byte),
                preprocessed_end_line=self._output_line(
                    max(node.start_byte, node.end_byte - 1)
                ),
            )

            def make_node(
                syntax: SyntaxNode,
                kind: str,
                block_id: int,
                *,
                text_override: str | None = None,
                defines: tuple[str, ...] = (),
                uses: tuple[str, ...] = (),
                statement_syntax: SyntaxNode | None = None,
            ) -> GraphNode:
                position = self._position(syntax.start_byte) or start
                end_position = (
                    self._position(max(syntax.start_byte, syntax.end_byte - 1))
                    or position
                )
                text = (
                    text_override
                    if text_override is not None
                    else self._node_text(syntax, data)
                )
                return GraphNode(
                    node_id=self._node_id(kind, path, syntax),
                    function=qualified,
                    kind=kind,
                    file=position.file,
                    line=position.line,
                    end_line=end_position.line,
                    text=" ".join(text.split())[:240],
                    variables=tuple(dict.fromkeys((*defines, *uses))),
                    block_id=block_id,
                    defines=defines,
                    uses=uses,
                    preprocessed_line=self._output_line(syntax.start_byte),
                    preprocessed_end_line=self._output_line(
                        max(syntax.start_byte, syntax.end_byte - 1)
                    ),
                    statement_kind=(
                        statement_syntax.type
                        if statement_syntax is not None else ""
                    ),
                    statement_start_line=position.line,
                    statement_end_line=end_position.line,
                )

            if lambda_body is not None:
                build_cfg(
                    graph,
                    lambda_body,
                    entry,
                    text_of=lambda syntax: self._node_text(syntax, data),
                    make_node=make_node,
                )
            index.graphs[function_id] = graph

    def _collect_macro_invocations(
        self,
        root: SyntaxNode,
        data: bytes,
        text: str,
        path: Path,
    ) -> list[MacroInvocation]:
        found: dict[tuple[int, str, tuple[str, ...]], MacroInvocation] = {}
        for node in self._walk(root):
            if node.type != "call_expression" or not node.children:
                continue
            macro = self._node_text(node.children[0], data).strip()
            if (
                not re.fullmatch(r"[A-Z_][A-Z0-9_]{2,}", macro)
                and macro not in _KNOWN_LOWERCASE_MACROS
            ):
                continue
            args_node = next(
                (child for child in node.children if child.type == "argument_list"),
                None,
            )
            arguments = []
            if args_node is not None:
                for child in args_node.children:
                    if child.type in {
                        "identifier", "qualified_identifier", "type_identifier",
                    }:
                        arguments.append(self._node_text(child, data).strip())
            position = self._position(node.start_byte)
            if position is None:
                continue
            found[(position.line, macro, tuple(arguments))] = MacroInvocation(
                file=str(path.resolve()),
                line=position.line,
                macro=macro,
                arguments=tuple(arguments),
                text=" ".join(
                    self._node_text(node, data).split()
                )[:180],
            )

        # Tree-sitter may parse a test framework macro as a declaration rather
        # than a call expression.  A conservative line-level pass recovers the
        # macro name and top-level identifier arguments without inventing code.
        line_starts = [0]
        line_starts.extend(
            index + 1 for index, char in enumerate(text) if char == "\n"
        )
        macro_re = re.compile(
            r"(?m)^[ \t]*([A-Z_][A-Z0-9_]{2,})[ \t]*\(([^\n;{}]*)\)"
        )
        for match in macro_re.finditer(text):
            line = bisect.bisect_right(line_starts, match.start())
            macro = match.group(1)
            arguments = tuple(
                value
                for value in re.findall(
                    r"\b[A-Za-z_][A-Za-z0-9_:<>]*\b", match.group(2),
                )
            )
            found.setdefault((line, macro, arguments), MacroInvocation(
                file=str(path.resolve()),
                line=line,
                macro=macro,
                arguments=arguments,
                text=" ".join(match.group(0).split())[:180],
            ))
        return list(found.values())

    @staticmethod
    def _resolve_calls(index: CodeIndex) -> None:
        by_short: dict[str, list[FunctionInfo]] = {}
        for function in index.functions.values():
            by_short.setdefault(function.name, []).append(function)
        resolved: list[CallRef] = []
        for call in index.calls:
            short = re.split(r"::|->|\.", call.callee.split("<", 1)[0])[-1].strip()
            matches = by_short.get(short, [])
            resolved.append(CallRef(
                caller=call.caller,
                callee=call.callee,
                file=call.file,
                line=call.line,
                argument_count=call.argument_count,
                resolved_function_id=(
                    matches[0].function_id if len(matches) == 1 else ""
                ),
                confidence="syntactic" if len(matches) == 1 else "candidate",
                text=call.text,
            ))
        index.calls = resolved

    def _position(self, byte_offset: int) -> SourcePosition | None:
        if self._source_map is None:
            return None
        return self._source_map.locate(byte_offset)

    def _output_line(self, byte_offset: int) -> int:
        """One-based line in preprocessed text before source-map lookup."""
        if not self._line_starts:
            return 0
        clamped = max(0, byte_offset)
        return bisect.bisect_right(self._line_starts, clamped)

    def _node_touches_allowed_origin(self, node: SyntaxNode) -> bool:
        """Whether any generated line spanned by *node* comes from a target file."""
        if not self._line_starts:
            return False
        start_line = max(
            0,
            bisect.bisect_right(self._line_starts, node.start_byte) - 1,
        )
        end_offset = max(node.start_byte, node.end_byte - 1)
        end_line = max(
            0,
            bisect.bisect_right(self._line_starts, end_offset) - 1,
        )
        if not self._allowed_origin_prefix:
            return False
        start_line = min(start_line, len(self._allowed_origin_prefix) - 1)
        end_line = min(end_line, len(self._allowed_origin_prefix) - 2)
        if end_line < start_line:
            return False
        return (
            self._allowed_origin_prefix[end_line + 1]
            > self._allowed_origin_prefix[start_line]
        )

    def _origin_lines(
        self,
        node: SyntaxNode,
        fallback: SourcePosition,
    ) -> tuple[int, ...]:
        lines: set[int] = {fallback.line}
        for child in self._walk(node):
            for offset in (child.start_byte, max(child.start_byte, child.end_byte - 1)):
                position = self._position(offset)
                if position is not None and position.file in self._allowed_files:
                    lines.add(position.line)
        return tuple(sorted(lines))

    @staticmethod
    def _walk(node: SyntaxNode):
        stack = [node]
        while stack:
            current = stack.pop()
            yield current
            stack.extend(reversed(current.children))

    @classmethod
    def _parameter_names(
        cls, params: SyntaxNode | None, data: bytes,
    ) -> list[str]:
        if params is None:
            return []
        names: list[str] = []
        for param in params.children:
            if param.type not in {"parameter_declaration", "optional_parameter_declaration"}:
                continue
            declarator = next(
                (
                    child for child in reversed(param.children)
                    if child.type == "identifier"
                    or child.type.endswith("declarator")
                ),
                None,
            )
            name = cls._declarator_name(declarator, data)
            if name and not name.startswith("__"):
                names.append(name)
        return list(dict.fromkeys(names))

    @classmethod
    def _declarator_name(cls, node: SyntaxNode | None, data: bytes) -> str:
        if node is None:
            return ""
        if node.type in {
            "identifier", "field_identifier", "qualified_identifier",
            "operator_name", "destructor_name",
        }:
            return cls._node_text(node, data)
        for child in node.children:
            if child.type.endswith("declarator") or child.type in {
                "identifier", "field_identifier", "qualified_identifier",
                "operator_name", "destructor_name",
            }:
                found = cls._declarator_name(child, data)
                if found:
                    return found
        return ""

    @staticmethod
    def _find_descendant(
        node: SyntaxNode | None, kind: str,
    ) -> SyntaxNode | None:
        if node is None:
            return None
        stack = list(reversed(node.children))
        while stack:
            child = stack.pop()
            if child.type == kind:
                return child
            stack.extend(reversed(child.children))
        return None

    @staticmethod
    def _first_child(
        node: SyntaxNode, kinds: set[str],
    ) -> SyntaxNode | None:
        return next((child for child in node.children if child.type in kinds), None)

    @staticmethod
    def _first_named_text(
        node: SyntaxNode, kinds: set[str], data: bytes,
    ) -> str:
        target = TreeSitterBackend._first_child(node, kinds)
        return TreeSitterBackend._node_text(target, data)

    @staticmethod
    def _node_text(node: SyntaxNode | None, data: bytes) -> str:
        if node is None:
            return ""
        return data[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    @staticmethod
    def _count_nodes(root: SyntaxNode) -> int:
        stack = [root]
        count = 0
        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children)
        return count

    def _node_id(self, kind: str, path: Path, node: SyntaxNode) -> str:
        raw = (
            f"{self._active_view}:{path}:{node.start_byte}:"
            f"{node.end_byte}:{kind}"
        ).encode()
        return "ts_" + hashlib.sha1(raw).hexdigest()[:16]


def _is_language_cast(callee: str) -> bool:
    base = callee.split("<", 1)[0].strip()
    if base in _CAST_NAMES:
        return True
    parenthesized = re.fullmatch(r"\(\s*([A-Za-z_]\w*)\s*\)", base)
    if parenthesized is not None:
        return True
    short = base.split("::")[-1].strip()
    return (
        short.lower() in _TYPE_CALLEE_NAMES
        or short.endswith("_t")
    )


def _mask_explicit_template_declarations(text: str) -> str:
    """Mask ``extern template ...;`` for Tree-sitter without moving offsets.

    The C++ grammar used by the backend does not recognize explicit
    instantiation declarations.  In large preprocessed files one such
    declaration can absorb subsequent namespaces and function definitions into
    an ERROR subtree.  The declarations emit no executable body, so replacing
    their non-newline characters with spaces preserves source-map offsets while
    allowing the remaining translation unit to parse normally.
    """
    chars = list(text)
    offset = 0
    pattern = re.compile(r"^[ \t]*extern[ \t]+template\b")
    for line in text.splitlines(keepends=True):
        match = pattern.match(line)
        if match is None:
            offset += len(line)
            continue
        end = _declaration_end(text, offset + match.start())
        for index in range(offset + match.start(), end):
            if chars[index] not in "\r\n":
                chars[index] = " "
        offset += len(line)
    return "".join(chars)


def _declaration_end(text: str, start: int) -> int:
    """Return the semicolon ending a declaration, respecting comments/strings."""
    index = start
    quote = ""
    escaped = False
    line_comment = False
    block_comment = False
    while index < len(text):
        char = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        if line_comment:
            if char in "\r\n":
                line_comment = False
        elif block_comment:
            if char == "*" and following == "/":
                block_comment = False
                index += 1
        elif quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char == "/" and following == "/":
            line_comment = True
            index += 1
        elif char == "/" and following == "*":
            block_comment = True
            index += 1
        elif char in {'"', "'"}:
            quote = char
        elif char == ";":
            return index + 1
        index += 1
    return len(text)


def _mark_macro_generated(index: CodeIndex) -> None:
    """Mark configured functions absent from the raw syntax view as macro output."""
    raw_names = {
        (function.file, function.name)
        for function in index.raw_functions.values()
    }
    functions: dict[str, FunctionInfo] = {}
    for function_id, function in index.functions.items():
        if (
            function.is_lambda
            or (function.file, function.name) in raw_names
        ):
            functions[function_id] = function
            continue
        functions[function_id] = replace(
            function,
            generated_by_macro=True,
            macro_origin_lines=function.origin_lines,
        )
    index.functions = functions


def _normalise_raw_macro_functions(index: CodeIndex) -> None:
    """Name raw test-framework functions after their first macro argument."""
    macros = {
        (invocation.file, invocation.line, invocation.macro): invocation
        for invocation in index.macro_invocations
        if invocation.arguments
    }
    functions: dict[str, FunctionInfo] = {}
    for function_id, function in index.functions.items():
        invocation = macros.get(
            (function.file, function.start_line, function.name),
        )
        if invocation is None:
            functions[function_id] = function
            continue
        name = invocation.arguments[0].split("::")[-1]
        prefix = (
            function.qualified_name.rsplit("::", 1)[0]
            if "::" in function.qualified_name else ""
        )
        functions[function_id] = replace(
            function,
            name=name,
            qualified_name=f"{prefix}::{name}" if prefix else name,
            generated_by_macro=True,
            macro_origin_lines=tuple(sorted({
                *function.macro_origin_lines,
                invocation.line,
            })),
        )
    index.functions = functions
