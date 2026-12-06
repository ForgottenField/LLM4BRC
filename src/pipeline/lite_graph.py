"""Application adapter for the independent Tree-sitter analysis backend."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from graph.pdg.models import (
    ControlDepEdge,
    DefUseEdge,
    FunctionPDG,
    FunctionSummary,
    PDGNode,
    SDG,
)
from pipeline.layout import get_logger
from tree_sitter_backend import (
    CodeIndex,
    build_index_isolated,
    default_compile_commands,
    get_graph_cache,
)

logger = get_logger()


@dataclass(frozen=True)
class LiteGraphEvidence:
    enabled: bool
    prompt_text: str
    summary: dict[str, Any]
    error: str = ""
    index: CodeIndex | None = field(default=None, repr=False)
    sdg: SDG | None = field(default=None, repr=False)
    graph_cache_context: Any = field(default=None, repr=False)

    @property
    def available(self) -> bool:
        return bool(self.sdg and self.sdg.pdgs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": "tree-sitter",
            "enabled": self.enabled,
            "precision": "syntax",
            **self.summary,
            "error": self.error or None,
            "prompt_evidence": self.prompt_text or None,
        }


def build_lite_graph(
    loaded,
    source_root: str | Path,
    *,
    enabled: bool = True,
    max_files: int | None = None,
    timeout: float = 30.0,
    compile_commands: str | Path | None = None,
) -> LiteGraphEvidence:
    """Build a bounded syntax graph in an isolated worker.

    The pipeline consumes the returned approximate SDG as its fast-path graph.
    It remains explicitly lower-confidence than the Clang/LibTooling artifact,
    which callers can choose as a fallback when syntax evidence is unavailable.
    """
    if not enabled:
        return LiteGraphEvidence(False, "", {"reason": "disabled"})

    root = Path(source_root).resolve()
    compile_db_path = (
        Path(compile_commands).expanduser().resolve()
        if compile_commands is not None
        else default_compile_commands(root)
    )
    try:
        finding = loaded.finding
        source_files: list[Path] = []
        unresolved = 0
        for reference in loaded.code.references(finding):
            resolution = reference.resolution
            usable = getattr(
                resolution,
                "is_usable",
                getattr(resolution, "local", None) is not None,
            )
            if not usable:
                unresolved += 1
                continue
            source_files.append(resolution.local)

        source_files = list(dict.fromkeys(source_files))
        if max_files is not None:
            source_files = source_files[:max(0, int(max_files))]
        if not source_files:
            return LiteGraphEvidence(
                True, "", {"source_files": 0},
                error="no report source files resolved",
            )
        graph_cache = get_graph_cache()
        graph_context = graph_cache.prepare_index(
            root, source_files, compile_db_path,
        )
        index = graph_cache.get_index(graph_context)
        cached_missing_files = [
            path for path in source_files
            if index is not None
            and str(path.resolve()) not in {
                str(Path(item).resolve()) for item in index.files
            }
        ]
        if index is not None and cached_missing_files:
            logger.warning(
                "Ignoring incomplete index cache; %d source file(s) missing: %s",
                len(cached_missing_files),
                ", ".join(path.name for path in cached_missing_files[:4]),
            )
            index = None
        graph_cache_status = (
            "hit" if index is not None
            else (
                "incomplete" if cached_missing_files else
                "miss" if graph_context is not None else "disabled"
            )
        )
        cached_parts: list[CodeIndex] = []
        missing_files: list[Path] = []
        file_contexts = {}
        for source_file in source_files:
            file_context = graph_cache.prepare_index(
                root,
                [source_file],
                compile_db_path,
            )
            cached_part = graph_cache.get_index(file_context)
            if cached_part is None:
                missing_files.append(source_file)
                file_contexts[source_file] = file_context
            else:
                cached_parts.append(cached_part)
        worker_error = ""
        if index is None and not missing_files and cached_parts:
            index = CodeIndex(root=root)
            for cached_part in cached_parts:
                index.merge(cached_part)
        elif index is None and len(source_files) <= 3:
            index, worker_error = build_index_isolated(
                source_files,
                root,
                compile_commands=compile_db_path,
                timeout=timeout,
            )
        failures: list[str] = []
        if index is None:
            # A native parser failure affects only one report file.  Retry the
            # bounded file set one at a time so one pathological TU cannot
            # discard evidence from every other source file in the report.
            index = CodeIndex(root=root)
            for cached_part in cached_parts:
                index.merge(cached_part)
            per_file_timeout = max(5.0, min(timeout, 45.0))
            for source_file in missing_files:
                partial, error = build_index_isolated(
                    [source_file],
                    root,
                    compile_commands=compile_db_path,
                    timeout=per_file_timeout,
                )
                if partial is None:
                    failures.append(f"{source_file.name}: {error}")
                    index.errors.append({
                        "file": str(source_file),
                        "kind": "worker_timeout",
                        "error": error,
                    })
                    continue
                index.merge(partial)
                graph_cache.put_index(
                    file_contexts.get(source_file),
                    partial,
                )
            if not index.files:
                raise RuntimeError(worker_error or "; ".join(failures))
            if failures:
                logger.warning(
                    "Tree-sitter isolated recovery skipped %d of %d file(s): %s",
                    len(failures),
                    len(source_files),
                    "; ".join(failures),
                )
        preprocess_errors = [
            error for error in index.errors
            if error.get("kind") == "preprocess"
        ]
        if preprocess_errors:
            detail = "; ".join(
                f"{Path(error.get('file', '')).name}: {error.get('error', '')}"
                for error in preprocess_errors[:4]
            )
            raise RuntimeError(
                f"preprocessing failed for {len(preprocess_errors)} source "
                f"file(s): {detail}"
            )
        if not index.files:
            raise RuntimeError("Tree-sitter parsed no source files")
        if graph_context is None:
            graph_context = graph_cache.prepare_index(
                root, source_files, compile_db_path,
            )
        if graph_cache_status != "hit":
            graph_cache.put_index(graph_context, index)
        sdg = _build_lite_sdg(index)
        focus = {
            finding.function,
            *(step.function for step in finding.steps if step.function),
            *(step.callee for step in finding.steps if step.callee),
        }
        text = index.render_evidence(focus)
    except Exception as exc:  # noqa: BLE001 - advisory backend must not block exact PDG
        logger.warning("Tree-sitter graph unavailable; using exact graph only: %s", exc)
        return LiteGraphEvidence(
            True, "", {"source_files": 0},
            error=str(exc),
        )

    summary = {
        "source_files": len(source_files),
        "parsed_files": len(index.files),
        "parsed_functions": len(index.functions),
        "call_sites": len(index.calls),
        "parse_error_files": sum(1 for info in index.files.values() if info["has_error"]),
        "unresolved_references": unresolved,
        "includes": sum(len(paths) for paths in index.includes.values()),
        "graph_functions": len(sdg.pdgs),
        "worker_failures": [
            *failures,
            *[
                f"{Path(error.get('file', '')).name}: "
                f"{error.get('error', '')}"
                for error in index.errors
                if error.get("kind") == "worker_timeout"
            ],
        ],
        "compile_commands": str(compile_db_path),
        "preprocessor_mode": index.preprocessor_mode,
        "graph_cache": {
            "status": graph_cache_status,
            "key": graph_context.key if graph_context is not None else None,
            "directory": (
                str(graph_context.project_dir)
                if graph_context is not None else None
            ),
        },
    }
    return LiteGraphEvidence(
        True,
        text,
        summary,
        index=index,
        sdg=sdg,
        graph_cache_context=graph_context,
    )


def _build_lite_sdg(index: CodeIndex) -> SDG:
    """Adapt the independent syntax graph to the pipeline's PDG contract."""
    pdgs: dict[str, FunctionPDG] = {}
    calls_by_function: dict[str, list] = {}
    for call in index.calls:
        calls_by_function.setdefault(call.caller, []).append(call)

    for graph in index.graphs.values():
        function_name = graph.function
        if function_name in pdgs:
            function_name = f"{function_name}#L{graph.start_line}"
        nodes: dict[str, PDGNode] = {}
        for graph_node in graph.nodes:
            node_kind = _pdg_node_kind(graph_node)
            nodes[graph_node.node_id] = PDGNode(
                id=graph_node.node_id,
                kind=node_kind,
                variable=graph_node.variables[0] if graph_node.variables else "",
                expression=graph_node.text,
                source_line=graph_node.line,
                source_col=0,
                block_id=graph_node.block_id,
                uses=list(graph_node.uses),
            )

        data_edges = [
            DefUseEdge(edge.source, edge.target, edge.variable)
            for edge in graph.edges
            if edge.kind == "data" and edge.variable
            and edge.source in nodes and edge.target in nodes
        ]
        control_edges = [
            ControlDepEdge(edge.source, edge.target)
            for edge in graph.edges
            if edge.kind == "control"
            and edge.source in nodes and edge.target in nodes
        ]

        calls_by_line: dict[int, list] = {}
        for call in calls_by_function.get(graph.function, []):
            if not (graph.start_line <= call.line <= graph.end_line):
                continue
            calls_by_line.setdefault(call.line, []).append(call)
        for line, line_calls in calls_by_line.items():
            candidates = [
                node for node in nodes.values()
                if node.source_line == line
            ]
            if candidates:
                target = candidates[-1]
            else:
                node_id = (
                    "ts_call_"
                    + hashlib.sha1(
                        f"{graph.file}:{line}:{line_calls[0].callee}".encode()
                    ).hexdigest()[:16]
                )
                target = PDGNode(
                    id=node_id,
                    kind="call_expr",
                    expression=line_calls[0].callee,
                    source_line=line,
                )
                nodes[node_id] = target
            target.is_call = True
            target.callees = [call.callee for call in line_calls]
            target.call_actual_params = [
                _call_actual_params(call.text) for call in line_calls
            ]
            target.callee = target.callees[0]
            target.actual_params = list(target.call_actual_params[0])

        entry = next((node for node in graph.nodes if node.kind == "entry"), None)
        parameters = list(entry.defines) if entry is not None else []
        pdgs[function_name] = FunctionPDG(
            function_name=function_name,
            source_file=graph.file,
            nodes=nodes,
            def_use_edges=data_edges,
            control_dep_edges=control_edges,
            summary=FunctionSummary(input_variables=parameters),
        )
    return SDG(pdgs=pdgs)


def _pdg_node_kind(node) -> str:
    if node.kind == "control":
        return "binary_op"
    text = node.text.lstrip()
    if text.startswith("return"):
        return "return"
    if text.startswith(("case ", "default:")):
        return "call_expr"
    if "=" in text:
        return "assign"
    if "(" in text:
        return "call_expr"
    return "decl"


def _call_actual_params(text: str) -> list[str]:
    start = text.find("(")
    end = text.rfind(")")
    if start < 0 or end <= start:
        return []
    return _split_call_arguments(text[start + 1:end])


def _split_call_arguments(arguments: str) -> list[str]:
    """Split one call's arguments without losing positional alignment."""
    if not arguments.strip():
        return []
    result: list[str] = []
    current: list[str] = []
    depths = {"(": 0, "[": 0, "{": 0, "<": 0}
    closes = {")": "(", "]": "[", "}": "{", ">": "<"}
    quote = ""
    escaped = False
    for char in arguments:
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
            continue
        if char in depths:
            depths[char] += 1
        elif char in closes:
            opener = closes[char]
            depths[opener] = max(0, depths[opener] - 1)
        if char == "," and not any(depths.values()):
            result.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    value = "".join(current).strip()
    if value:
        result.append(value)
    return result
