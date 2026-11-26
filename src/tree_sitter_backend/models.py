"""Data model for the lightweight Tree-sitter analysis backend."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    function: str
    kind: str
    file: str
    line: int
    end_line: int
    text: str
    variables: tuple[str, ...] = ()
    block_id: int = 0
    defines: tuple[str, ...] = ()
    uses: tuple[str, ...] = ()
    #: One-based line in the compiler-preprocessed translation unit.
    preprocessed_line: int = 0
    preprocessed_end_line: int = 0
    statement_kind: str = ""
    statement_start_line: int = 0
    statement_end_line: int = 0


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    kind: str
    confidence: str = "syntactic"
    variable: str = ""


@dataclass
class FunctionGraph:
    function: str
    file: str
    start_line: int
    end_line: int
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    basic_blocks: list[BasicBlock] = field(default_factory=list)
    cfg_edges: list[CFGEdge] = field(default_factory=list)
    entry_block: int = 0
    exit_block: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FunctionGraph:
        return _graph_from_dict(data)


@dataclass(frozen=True)
class BasicBlock:
    block_id: int
    kind: str
    start_line: int
    end_line: int
    node_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CFGEdge:
    source_block: int
    target_block: int
    kind: str
    label: str = ""


@dataclass(frozen=True)
class FunctionInfo:
    function_id: str
    name: str
    qualified_name: str
    file: str
    start_line: int
    end_line: int
    parameters: tuple[str, ...] = ()
    #: Every original-source line reached by a syntax node in this function.
    #: This is stronger than start/end containment for macro-generated code.
    origin_lines: tuple[int, ...] = ()
    view: str = "configured"
    generated_by_macro: bool = False
    macro_origin_lines: tuple[int, ...] = ()
    is_lambda: bool = False
    is_implicit: bool = False
    is_declaration: bool = False
    is_virtual: bool = False
    is_pure_virtual: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FunctionInfo:
        return cls(
            function_id=str(data.get("function_id", "")),
            name=str(data.get("name", "")),
            qualified_name=str(data.get("qualified_name", "")),
            file=str(data.get("file", "")),
            start_line=int(data.get("start_line", 0) or 0),
            end_line=int(data.get("end_line", 0) or 0),
            parameters=tuple(data.get("parameters") or ()),
            origin_lines=tuple(data.get("origin_lines") or ()),
            view=str(data.get("view", "configured")),
            generated_by_macro=bool(data.get("generated_by_macro", False)),
            macro_origin_lines=tuple(data.get("macro_origin_lines") or ()),
            is_lambda=bool(data.get("is_lambda", False)),
            is_implicit=bool(data.get("is_implicit", False)),
            is_declaration=bool(data.get("is_declaration", False)),
            is_virtual=bool(data.get("is_virtual", False)),
            is_pure_virtual=bool(data.get("is_pure_virtual", False)),
        )


@dataclass(frozen=True)
class FunctionResolution:
    """Layered attribution of a report location to a function context."""

    status: str
    function: FunctionInfo | None = None
    candidates: tuple[FunctionInfo, ...] = ()
    evidence: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        return self.status not in {"ambiguous", "unresolved"}

    @property
    def exact(self) -> bool:
        return self.status in {"exact", "lambda", "macro_match", "implicit"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "function": self.function.to_dict() if self.function else None,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class MacroInvocation:
    """A function-like macro call that can generate a named function."""

    file: str
    line: int
    macro: str
    arguments: tuple[str, ...] = ()
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TypeContext:
    """A class/struct scope retained for implicit-function attribution."""

    file: str
    qualified_name: str
    start_line: int
    end_line: int
    view: str = "configured"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CallRef:
    caller: str
    callee: str
    file: str
    line: int
    argument_count: int = 0
    resolved_function_id: str = ""
    confidence: str = "syntactic"
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CodeIndex:
    """Index for a bounded set of source files."""

    root: Path
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    functions: dict[str, FunctionInfo] = field(default_factory=dict)
    #: Functions parsed directly from the original source without preprocessing.
    raw_functions: dict[str, FunctionInfo] = field(default_factory=dict)
    macro_invocations: list[MacroInvocation] = field(default_factory=list)
    type_contexts: list[TypeContext] = field(default_factory=list)
    graphs: dict[str, FunctionGraph] = field(default_factory=dict)
    calls: list[CallRef] = field(default_factory=list)
    includes: dict[str, list[str]] = field(default_factory=dict)
    errors: list[dict[str, str]] = field(default_factory=list)
    compile_commands: str = ""
    preprocessor_mode: str = "raw"

    def merge(self, other: CodeIndex) -> None:
        """Merge another bounded index into this one."""
        self.files.update(other.files)
        self.functions.update(other.functions)
        self.raw_functions.update(other.raw_functions)
        seen_macros = {
            (inv.file, inv.line, inv.macro, inv.arguments)
            for inv in self.macro_invocations
        }
        self.macro_invocations.extend(
            inv for inv in other.macro_invocations
            if (inv.file, inv.line, inv.macro, inv.arguments) not in seen_macros
        )
        seen_types = {
            (item.file, item.qualified_name, item.start_line, item.end_line)
            for item in self.type_contexts
        }
        self.type_contexts.extend(
            item for item in other.type_contexts
            if (item.file, item.qualified_name, item.start_line, item.end_line)
            not in seen_types
        )
        self.graphs.update(other.graphs)
        seen_calls = {
            (call.caller, call.file, call.line, call.callee)
            for call in self.calls
        }
        self.calls.extend(
            call for call in other.calls
            if (call.caller, call.file, call.line, call.callee) not in seen_calls
        )
        self.includes.update(other.includes)
        self.errors.extend(other.errors)
        if other.compile_commands:
            self.compile_commands = other.compile_commands
        if other.preprocessor_mode != "raw":
            self.preprocessor_mode = other.preprocessor_mode

    def function_for(self, file: str, line: int) -> FunctionInfo | None:
        """Backward-compatible function lookup without a reported name."""
        return self.resolve_function(file, line).function

    def resolve_function(
        self,
        file: str,
        line: int,
        reported_name: str = "",
    ) -> FunctionResolution:
        """Resolve a report location through raw and preprocessed views.

        Precedence follows the pipeline contract: exact reported-name plus line
        evidence, configured macro-generated context, raw source context,
        lambda context, unique name-only evidence, then an explicit ambiguity
        rather than guessing between different functions.
        """
        requested = str(Path(file).expanduser().resolve())
        functions = self._function_candidates(requested, line)
        wanted = _normalise_function_name(reported_name)
        if not functions:
            implicit = self._resolve_implicit_function(requested, line, wanted)
            if implicit is not None:
                return FunctionResolution(
                    "implicit",
                    implicit,
                    (implicit,),
                    ("implicit_member_function", "type_context"),
                )
            return FunctionResolution("unresolved")

        named = [
            function for function in functions
            if wanted and _function_name_matches(function, wanted)
        ]
        named_in_context = [
            function for function in named
            if _function_contains_line(function, line)
        ]
        selected = self._select_best_context(named_in_context, line)
        if selected is not None:
            status = _matching_status(selected)
            return FunctionResolution(
                status,
                selected,
                (selected,),
                ("reported_function_name", "source_line"),
            )
        if len({_function_identity(fn) for fn in named_in_context}) > 1:
            return FunctionResolution(
                "ambiguous",
                candidates=tuple(named_in_context),
                evidence=("reported_function_name", "source_line"),
            )

        if wanted:
            lambda_context = [
                function for function in functions
                if function.is_lambda and _function_contains_line(function, line)
            ]
            selected_lambda = self._select_unique(lambda_context)
            if wanted in {"operator()", "operator"} and selected_lambda is not None:
                return FunctionResolution(
                    "lambda",
                    selected_lambda,
                    (selected_lambda,),
                    ("lambda_context", "source_line"),
                )

            macro_context = self._resolve_macro_invocation(
                functions, line, wanted,
            )
            if macro_context is not None:
                return FunctionResolution(
                    "macro_match",
                    macro_context,
                    (macro_context,),
                    ("macro_invocation", "reported_function_name"),
                )

            named_in_file = self._select_unique(named)
            if named_in_file is not None:
                return FunctionResolution(
                    "name_only",
                    named_in_file,
                    (named_in_file,),
                    ("reported_function_name", "same_file"),
                )

            implicit = self._resolve_implicit_function(requested, line, wanted)
            if implicit is not None:
                return FunctionResolution(
                    "implicit",
                    implicit,
                    (implicit,),
                    ("implicit_member_function", "type_context"),
                )

        in_context = [
            function for function in functions
            if _function_contains_line(function, line)
        ]
        selected_context = self._select_best_context(in_context, line)
        if selected_context is not None:
            status = (
                _matching_status(selected_context)
                if selected_context.generated_by_macro
                else (
                    "outer_only"
                    if wanted and not _function_name_matches(
                        selected_context, wanted,
                    )
                    else _matching_status(selected_context)
                )
            )
            return FunctionResolution(
                status,
                selected_context,
                (selected_context,),
                ("source_line",),
            )
        if len({_function_identity(fn) for fn in in_context}) > 1:
            return FunctionResolution(
                "ambiguous",
                candidates=tuple(in_context),
                evidence=("source_line",),
            )
        return FunctionResolution(
            "unresolved",
            candidates=tuple(functions),
        )

    def _function_candidates(self, file: str, line: int) -> list[FunctionInfo]:
        candidates = [
            function
            for function in (*self.raw_functions.values(), *self.functions.values())
            if function.file == file
            and (
                function.start_line <= line <= function.end_line
                or line in function.origin_lines
                or line in function.macro_origin_lines
            )
        ]
        if candidates:
            return candidates
        # Name-only fallback needs functions from the same file even when the
        # report line does not fall in their mapped ranges.
        return [
            function
            for function in (*self.raw_functions.values(), *self.functions.values())
            if function.file == file
        ]

    def _resolve_macro_invocation(
        self,
        functions: list[FunctionInfo],
        line: int,
        wanted: str,
    ) -> FunctionInfo | None:
        """Promote an unambiguous macro argument to a generated function."""
        file = functions[0].file if functions else ""
        invocations = [
            invocation
            for invocation in self.macro_invocations
            if invocation.file == file
            and any(
                _normalise_function_name(argument) == wanted
                for argument in invocation.arguments
            )
        ]
        identities = {
            (macro.file, macro.line, macro.macro, macro.arguments)
            for macro in invocations
        }
        if len(identities) != 1:
            return None
        invocation = invocations[0]
        base = self._select_unique([
            function for function in functions
            if _function_contains_line(function, line)
        ])
        if base is None:
            base = FunctionInfo(
                function_id=(
                    f"macro:{invocation.file}:{invocation.line}:{wanted}"
                ),
                name=wanted,
                qualified_name=wanted,
                file=invocation.file,
                start_line=invocation.line,
                end_line=invocation.line,
                origin_lines=(invocation.line,),
                view="raw",
                generated_by_macro=True,
                macro_origin_lines=(invocation.line,),
            )
            return base
        return replace(
            base,
            name=wanted,
            qualified_name=wanted,
            generated_by_macro=True,
            macro_origin_lines=tuple(
                sorted({*base.macro_origin_lines, invocation.line})
            ),
        )

    def _resolve_implicit_function(
        self,
        file: str,
        line: int,
        wanted: str,
    ) -> FunctionInfo | None:
        """Model compiler-generated member functions with explicit contexts."""
        if wanted != "operator=":
            return None
        contexts = [
            context
            for context in self.type_contexts
            if context.file == file and context.start_line <= line <= context.end_line
        ]
        if not contexts:
            return None
        grouped: dict[str, list[TypeContext]] = {}
        for context in contexts:
            grouped.setdefault(context.qualified_name, []).append(context)
        if not grouped:
            return None
        ranked = sorted(
            grouped.items(),
            key=lambda item: min(
                context.end_line - context.start_line
                for context in item[1]
            ),
        )
        smallest = min(
            context.end_line - context.start_line
            for contexts_for_type in grouped.values()
            for context in contexts_for_type
        )
        best = [
            item for item in ranked
            if min(
                context.end_line - context.start_line
                for context in item[1]
            ) == smallest
        ]
        if len(best) != 1:
            return None
        qualified, group = best[0]
        representative = next(
            (context for context in group if context.view == "configured"),
            group[0],
        )
        name = f"{qualified}::operator="
        return FunctionInfo(
            function_id=f"implicit:{file}:{name}:{line}",
            name="operator=",
            qualified_name=name,
            file=file,
            start_line=representative.start_line,
            end_line=representative.end_line,
            origin_lines=tuple(range(
                representative.start_line, representative.end_line + 1,
            )),
            view=representative.view,
            is_implicit=True,
        )

    @staticmethod
    def _select_unique(functions: list[FunctionInfo]) -> FunctionInfo | None:
        if not functions:
            return None
        identities = {
            _function_identity(function) for function in functions
        }
        if len(identities) != 1:
            return None
        # Prefer configured functions because they retain the PDG-Lite graph.
        return next(
            (fn for fn in functions if fn.view == "configured"),
            functions[0],
        )

    @staticmethod
    def _select_best_context(
        functions: list[FunctionInfo],
        line: int,
    ) -> FunctionInfo | None:
        """Choose a unique best-scoring context without guessing on ties."""
        if not functions:
            return None
        grouped: dict[tuple, list[FunctionInfo]] = {}
        for function in functions:
            grouped.setdefault(_function_identity(function), []).append(function)
        representatives: list[tuple[tuple, FunctionInfo, tuple[int, ...]]] = []
        for identity, group in grouped.items():
            representative = next(
                (fn for fn in group if fn.view == "configured"),
                group[0],
            )
            score = (
                1 if any(line in fn.origin_lines for fn in group) else 0,
                1 if any(line in fn.macro_origin_lines for fn in group) else 0,
                1 if representative.view == "configured" else 0,
                -(representative.end_line - representative.start_line),
                -abs(line - representative.start_line),
            )
            representatives.append((identity, representative, score))
        representatives.sort(key=lambda item: item[2], reverse=True)
        if len(representatives) == 1:
            return representatives[0][1]
        if representatives[0][2] == representatives[1][2]:
            return None
        return representatives[0][1]

    def focus_graphs(self, function_names: set[str] | None = None) -> list[FunctionGraph]:
        names = {name.split("::")[-1] for name in (function_names or set()) if name}
        graphs = list(self.graphs.values())
        if not names:
            return graphs
        return [
            graph for graph in graphs
            if graph.function in names
            or graph.function.split("::")[-1] in names
        ]

    def render_evidence(
        self,
        function_names: set[str] | None = None,
        max_functions: int = 6,
    ) -> str:
        graphs = self.focus_graphs(function_names)
        if not graphs:
            return ""
        lines = [
            "## Tree-sitter AST / PDG-Lite Evidence",
            f"Preprocessor mode: {self.preprocessor_mode}. This evidence is "
            "syntax-derived; calls may remain incomplete around templates, "
            "overloads, and external APIs.",
        ]
        for graph in graphs[:max_functions]:
            lines.append(
                f"- Function `{graph.function}` at {Path(graph.file).name}:"
                f"{graph.start_line}-{graph.end_line}"
            )
            control_nodes = [n for n in graph.nodes if n.kind == "control"]
            call_edges = [e for e in graph.edges if e.kind == "call"]
            data_edges = [e for e in graph.edges if e.kind == "data"]
            for node in control_nodes[:8]:
                lines.append(
                    f"  - branch L{node.line}: {node.text[:180]}"
                )
            for edge in call_edges[:10]:
                source = next((n for n in graph.nodes if n.node_id == edge.source), None)
                if source:
                    lines.append(
                        f"  - call L{source.line}: {source.text[:180]} "
                        f"({edge.confidence})"
                    )
            graph_calls = [
                call for call in self.calls
                if call.caller == graph.function
                and graph.start_line <= call.line <= graph.end_line
            ]
            rendered_call_lines = {
                line.rsplit("L", 1)[-1].split(":", 1)[0]
                for line in lines if line.lstrip().startswith("- call L")
            }
            for call in graph_calls[:10]:
                if str(call.line) in rendered_call_lines:
                    continue
                lines.append(
                    f"  - call L{call.line}: "
                    f"{call.text or call.callee + '()'} "
                    f"({call.confidence})"
                )
            if data_edges:
                lines.append(
                    f"  - reaching-definition dependencies: {len(data_edges)} "
                    f"(CFG-based)"
                )
            lines.append(
                f"  - CFG: {len(graph.basic_blocks)} blocks, "
                f"{len(graph.cfg_edges)} edges; "
                f"graph nodes: {len(graph.nodes)}, dependencies: "
                f"{len(graph.edges)}"
            )
        if len(graphs) > max_functions:
            lines.append(f"- … {len(graphs) - max_functions} more function graph(s)")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": "tree-sitter",
            "version": "1",
            "precision": "syntax",
            "root": str(self.root),
            "files": self.files,
            "functions": [fn.to_dict() for fn in self.functions.values()],
            "raw_functions": [
                fn.to_dict() for fn in self.raw_functions.values()
            ],
            "macro_invocations": [
                invocation.to_dict() for invocation in self.macro_invocations
            ],
            "type_contexts": [context.to_dict() for context in self.type_contexts],
            "calls": [call.to_dict() for call in self.calls],
            "graphs": {
                function_id: graph.to_dict()
                for function_id, graph in self.graphs.items()
            },
            "includes": self.includes,
            "errors": self.errors,
            "compile_commands": self.compile_commands,
            "preprocessor_mode": self.preprocessor_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CodeIndex:
        """Reconstruct a cached index and all nested graph objects."""
        functions = {
            str(item["function_id"]): FunctionInfo(
                function_id=str(item["function_id"]),
                name=str(item.get("name", "")),
                qualified_name=str(item.get("qualified_name", "")),
                file=str(item.get("file", "")),
                start_line=int(item.get("start_line", 0) or 0),
                end_line=int(item.get("end_line", 0) or 0),
                parameters=tuple(item.get("parameters") or ()),
                origin_lines=tuple(item.get("origin_lines") or ()),
                view=str(item.get("view", "configured")),
                generated_by_macro=bool(item.get("generated_by_macro", False)),
                macro_origin_lines=tuple(item.get("macro_origin_lines") or ()),
                is_lambda=bool(item.get("is_lambda", False)),
                is_implicit=bool(item.get("is_implicit", False)),
                is_declaration=bool(item.get("is_declaration", False)),
                is_virtual=bool(item.get("is_virtual", False)),
                is_pure_virtual=bool(item.get("is_pure_virtual", False)),
            )
            for item in data.get("functions") or []
        }
        raw_functions = {
            str(item["function_id"]): FunctionInfo(
                function_id=str(item["function_id"]),
                name=str(item.get("name", "")),
                qualified_name=str(item.get("qualified_name", "")),
                file=str(item.get("file", "")),
                start_line=int(item.get("start_line", 0) or 0),
                end_line=int(item.get("end_line", 0) or 0),
                parameters=tuple(item.get("parameters") or ()),
                origin_lines=tuple(item.get("origin_lines") or ()),
                view=str(item.get("view", "raw")),
                generated_by_macro=bool(item.get("generated_by_macro", False)),
                macro_origin_lines=tuple(item.get("macro_origin_lines") or ()),
                is_lambda=bool(item.get("is_lambda", False)),
                is_implicit=bool(item.get("is_implicit", False)),
                is_declaration=bool(item.get("is_declaration", False)),
                is_virtual=bool(item.get("is_virtual", False)),
                is_pure_virtual=bool(item.get("is_pure_virtual", False)),
            )
            for item in data.get("raw_functions") or []
        }
        graphs = {
            str(function_id): _graph_from_dict(item)
            for function_id, item in (data.get("graphs") or {}).items()
        }
        return cls(
            root=Path(str(data.get("root", ""))),
            files=dict(data.get("files") or {}),
            functions=functions,
            raw_functions=raw_functions,
            macro_invocations=[
                MacroInvocation(
                    file=str(item.get("file", "")),
                    line=int(item.get("line", 0) or 0),
                    macro=str(item.get("macro", "")),
                    arguments=tuple(item.get("arguments") or ()),
                    text=str(item.get("text", "")),
                )
                for item in data.get("macro_invocations") or []
            ],
            type_contexts=[
                TypeContext(
                    file=str(item.get("file", "")),
                    qualified_name=str(item.get("qualified_name", "")),
                    start_line=int(item.get("start_line", 0) or 0),
                    end_line=int(item.get("end_line", 0) or 0),
                    view=str(item.get("view", "configured")),
                )
                for item in data.get("type_contexts") or []
            ],
            graphs=graphs,
            calls=[
                CallRef(
                    caller=str(item.get("caller", "")),
                    callee=str(item.get("callee", "")),
                    file=str(item.get("file", "")),
                    line=int(item.get("line", 0) or 0),
                    argument_count=int(item.get("argument_count", 0) or 0),
                    resolved_function_id=str(item.get("resolved_function_id", "")),
                    confidence=str(item.get("confidence", "syntactic")),
                    text=str(item.get("text", "")),
                )
                for item in data.get("calls") or []
            ],
            includes=dict(data.get("includes") or {}),
            errors=list(data.get("errors") or []),
            compile_commands=str(data.get("compile_commands", "")),
            preprocessor_mode=str(data.get("preprocessor_mode", "raw")),
        )


def _normalise_function_name(value: str) -> str:
    text = (value or "").strip()
    if "::" in text:
        text = text.split("::")[-1]
    if "<" in text:
        text = text.split("<", 1)[0]
    if text.startswith("operator"):
        return text.strip()
    return text.split("(", 1)[0].strip()


def _graph_from_dict(data: dict[str, Any]) -> FunctionGraph:
    return FunctionGraph(
        function=str(data.get("function", "")),
        file=str(data.get("file", "")),
        start_line=int(data.get("start_line", 0) or 0),
        end_line=int(data.get("end_line", 0) or 0),
        nodes=[
            GraphNode(
                node_id=str(item.get("node_id", "")),
                function=str(item.get("function", "")),
                kind=str(item.get("kind", "")),
                file=str(item.get("file", "")),
                line=int(item.get("line", 0) or 0),
                end_line=int(item.get("end_line", 0) or 0),
                text=str(item.get("text", "")),
                variables=tuple(item.get("variables") or ()),
                block_id=int(item.get("block_id", 0) or 0),
                defines=tuple(item.get("defines") or ()),
                uses=tuple(item.get("uses") or ()),
                preprocessed_line=int(
                    item.get("preprocessed_line", 0) or 0
                ),
                preprocessed_end_line=int(
                    item.get("preprocessed_end_line", 0) or 0
                ),
                statement_kind=str(item.get("statement_kind", "")),
                statement_start_line=int(
                    item.get("statement_start_line", 0) or 0
                ),
                statement_end_line=int(
                    item.get("statement_end_line", 0) or 0
                ),
            )
            for item in data.get("nodes") or []
        ],
        edges=[
            GraphEdge(
                source=str(item.get("source", "")),
                target=str(item.get("target", "")),
                kind=str(item.get("kind", "")),
                confidence=str(item.get("confidence", "syntactic")),
                variable=str(item.get("variable", "")),
            )
            for item in data.get("edges") or []
        ],
        basic_blocks=[
            BasicBlock(
                block_id=int(item.get("block_id", 0) or 0),
                kind=str(item.get("kind", "")),
                start_line=int(item.get("start_line", 0) or 0),
                end_line=int(item.get("end_line", 0) or 0),
                node_ids=tuple(item.get("node_ids") or ()),
            )
            for item in data.get("basic_blocks") or []
        ],
        cfg_edges=[
            CFGEdge(
                source_block=int(item.get("source_block", 0) or 0),
                target_block=int(item.get("target_block", 0) or 0),
                kind=str(item.get("kind", "")),
                label=str(item.get("label", "")),
            )
            for item in data.get("cfg_edges") or []
        ],
        entry_block=int(data.get("entry_block", 0) or 0),
        exit_block=int(data.get("exit_block", 1) or 1),
    )


def _function_name_matches(function: FunctionInfo, wanted: str) -> bool:
    return _normalise_function_name(function.name) == wanted or (
        _normalise_function_name(function.qualified_name) == wanted
    )


def _function_contains_line(function: FunctionInfo, line: int) -> bool:
    return (
        function.start_line <= line <= function.end_line
        or line in function.origin_lines
        or line in function.macro_origin_lines
    )


def _function_identity(function: FunctionInfo) -> tuple:
    return (
        function.file,
        function.qualified_name,
        function.parameters,
        function.is_lambda,
    )


def _matching_status(function: FunctionInfo) -> str:
    if function.is_lambda:
        return "lambda"
    if function.generated_by_macro:
        return "macro_match"
    return "exact"
