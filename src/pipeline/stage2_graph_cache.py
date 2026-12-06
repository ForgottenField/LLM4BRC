"""Sharded project cache for Stage 2 expanded function and call-edge data."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tree_sitter_backend.compile_db import CompileDatabase, CompileDatabaseError
from tree_sitter_backend.graph_cache import get_graph_cache
from tree_sitter_backend.models import (
    CallRef,
    CodeIndex,
    FunctionGraph,
    FunctionInfo,
)

# Bump when call-resolution semantics change so stale call-site shards are not
# reused against a newer resolver.
SCHEMA_VERSION = 13
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PAYLOAD_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


@dataclass
class Stage2GraphCacheStats:
    function_hits: int = 0
    function_misses: int = 0
    function_writes: int = 0
    callsite_hits: int = 0
    callsite_misses: int = 0
    callsite_writes: int = 0
    symbol_index_hits: int = 0
    symbol_index_misses: int = 0
    symbol_index_writes: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "function_hits": self.function_hits,
            "function_misses": self.function_misses,
            "function_writes": self.function_writes,
            "callsite_hits": self.callsite_hits,
            "callsite_misses": self.callsite_misses,
            "callsite_writes": self.callsite_writes,
            "symbol_index_hits": self.symbol_index_hits,
            "symbol_index_misses": self.symbol_index_misses,
            "symbol_index_writes": self.symbol_index_writes,
        }


class Stage2GraphCache:
    """Function shards plus per-call-site edge records under one project key."""

    def __init__(
        self,
        source_root: str | Path,
        compile_commands: str | Path | None,
    ) -> None:
        self.source_root = Path(source_root).expanduser().resolve()
        self.compile_commands = (
            Path(compile_commands).expanduser().resolve()
            if compile_commands is not None else None
        )
        graph_cache = get_graph_cache()
        self.enabled = graph_cache.settings.enabled
        self.project_dir = graph_cache.project_directory(self.source_root)
        self.stats = Stage2GraphCacheStats()
        self._source_keys: dict[Path, str] = {}
        self._database: CompileDatabase | None = None

    @property
    def functions_root(self) -> Path:
        return self.project_dir / "cfg" / "functions"

    @property
    def edges_root(self) -> Path:
        return self.project_dir / "callgraph" / "edges"

    @property
    def symbols_root(self) -> Path:
        return self.project_dir / "symbols"

    def source_key(self, source_file: str | Path) -> str:
        path = Path(source_file).expanduser().resolve()
        cached = self._source_keys.get(path)
        if cached is not None:
            return cached
        fingerprint = ""
        has_compile_entry = False
        if self.compile_commands is not None:
            try:
                if self._database is None:
                    self._database = CompileDatabase.load(
                        self.compile_commands,
                        project_root=self.source_root,
                    )
                self._database.command_for(path)
                has_compile_entry = True
                fingerprint = (
                    self._database.preprocess_cache_key(path) or ""
                )
            except (CompileDatabaseError, OSError, ValueError):
                fingerprint = ""
        if has_compile_entry and not fingerprint:
            # A missing dependency-sensitive fingerprint means the current
            # preprocessing state cannot be proven compatible with old shards.
            fingerprint = f"uncached:{time.time_ns()}"
        if not fingerprint:
            try:
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                fingerprint = f"raw:{digest.hexdigest()}"
            except OSError:
                fingerprint = f"missing:{path}"
        value = hashlib.sha256(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "project_root": str(self.source_root),
                    "source_file": str(path),
                    "fingerprint": fingerprint,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if not fingerprint.startswith("uncached:"):
            self._source_keys[path] = value
        return value

    def load_functions(
        self,
        name: str,
        source_file: str | Path,
    ) -> CodeIndex | None:
        if not self.enabled:
            return None
        path = Path(source_file).expanduser().resolve()
        source_key = self.source_key(path)
        root = self.functions_root / _short_name(name)
        if not root.is_dir():
            self.stats.function_misses += 1
            return None
        selected: list[dict[str, Any]] = []
        for meta_path in sorted(root.glob("*.meta.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (
                meta.get("schema_version") != SCHEMA_VERSION
                or meta.get("kind") != "stage2-function"
                or meta.get("source_key") != source_key
                or Path(str(meta.get("file", ""))).resolve() != path
                or not _names_match(str(meta.get("qualified_name", "")), name)
            ):
                continue
            payload_path = meta_path.with_name(
                meta_path.name.replace(".meta.json", ".json.gz")
            )
            payload = _load_payload(payload_path)
            if payload is not None:
                selected.append(payload)
        if not selected:
            self.stats.function_misses += 1
            return None
        self.stats.function_hits += 1
        return _payloads_to_code_index(self.source_root, selected)

    def store_function(
        self,
        *,
        function: FunctionInfo,
        raw_function: FunctionInfo | None,
        graph: FunctionGraph,
        raw_graph: FunctionGraph | None,
        calls: Iterable[CallRef],
    ) -> None:
        if not self.enabled:
            return
        file = Path(function.file).expanduser().resolve()
        source_key = self.source_key(file)
        identity = {
            "schema_version": SCHEMA_VERSION,
            "source_key": source_key,
            "qualified_name": function.qualified_name,
            "file": str(file),
            "start_line": function.start_line,
            "end_line": function.end_line,
            "parameters": function.parameters,
            "view": function.view,
        }
        key = hashlib.sha256(
            json.dumps(
                identity,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        directory = self.functions_root / _short_name(function.qualified_name)
        payload_path = directory / f"{key}.json.gz"
        functions = [function.to_dict()]
        raw_functions = (
            [raw_function.to_dict()] if raw_function is not None else []
        )
        graphs = [{
            "function_id": function.function_id,
            "graph": graph.to_dict(),
        }]
        raw_graphs = (
            [{
                "function_id": raw_function.function_id,
                "graph": raw_graph.to_dict(),
            }]
            if raw_function is not None and raw_graph is not None
            else []
        )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "kind": "stage2-function",
            "source_key": source_key,
            "file": str(file),
            "qualified_name": function.qualified_name,
            "functions": functions,
            "raw_functions": raw_functions,
            "graphs": graphs,
            "raw_graphs": raw_graphs,
            "calls": [call.to_dict() for call in calls],
        }
        _write_payload(payload_path, payload)
        _write_json(payload_path.with_name(f"{key}.meta.json"), {
            "schema_version": SCHEMA_VERSION,
            "kind": "stage2-function",
            "source_key": source_key,
            "file": str(file),
            "qualified_name": function.qualified_name,
        })
        self.stats.function_writes += 1

    def load_callsite(
        self,
        *,
        caller: str,
        callee: str,
        line: int,
        file: str | Path,
        actual_params: Iterable[str],
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path, key = self._callsite_paths(
            caller=caller,
            callee=callee,
            line=line,
            file=file,
            actual_params=actual_params,
        )
        payload = _load_payload(path)
        if (
            payload is None
            or payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("kind") != "stage2-callsite"
            or payload.get("key") != key
        ):
            self.stats.callsite_misses += 1
            return None
        self.stats.callsite_hits += 1
        return payload

    def store_callsite(
        self,
        *,
        caller: str,
        callee: str,
        line: int,
        file: str | Path,
        actual_params: Iterable[str],
        fact: dict[str, Any],
        resolution: dict[str, Any],
    ) -> None:
        if not self.enabled:
            return
        path, key = self._callsite_paths(
            caller=caller,
            callee=callee,
            line=line,
            file=file,
            actual_params=actual_params,
        )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "kind": "stage2-callsite",
            "key": key,
            "caller": caller,
            "callee": callee,
            "file": str(Path(file).expanduser().resolve()),
            "line": line,
            "actual_params": list(actual_params),
            "fact": fact,
            "resolution": resolution,
        }
        _write_payload(path, payload)
        self.stats.callsite_writes += 1

    def load_symbol_index(
        self,
        source_snapshot: str,
    ) -> tuple[list[Path], dict[str, set[Path]]] | None:
        if not self.enabled:
            return None
        path = self.symbols_root / f"{source_snapshot}.json.gz"
        payload = _load_payload(path)
        if (
            payload is None
            or payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("kind") != "stage2-symbol-index"
            or payload.get("source_snapshot") != source_snapshot
        ):
            self.stats.symbol_index_misses += 1
            return None
        source_files = [
            self.source_root / str(item)
            for item in payload.get("source_files") or ()
        ]
        symbols = {
            str(name): {self.source_root / str(item) for item in paths}
            for name, paths in (payload.get("symbols") or {}).items()
        }
        self.stats.symbol_index_hits += 1
        return source_files, symbols

    def store_symbol_index(
        self,
        source_snapshot: str,
        source_files: Iterable[Path],
        symbols: dict[str, set[Path]],
    ) -> None:
        if not self.enabled:
            return
        path = self.symbols_root / f"{source_snapshot}.json.gz"
        payload = {
            "schema_version": SCHEMA_VERSION,
            "kind": "stage2-symbol-index",
            "source_snapshot": source_snapshot,
            "source_files": [
                str(item.relative_to(self.source_root))
                for item in sorted(source_files)
                if _is_relative_to(item, self.source_root)
            ],
            "symbols": {
                name: [
                    str(item.relative_to(self.source_root))
                    for item in sorted(paths)
                    if _is_relative_to(item, self.source_root)
                ]
                for name, paths in sorted(symbols.items())
            },
        }
        _write_payload(path, payload)
        self.stats.symbol_index_writes += 1

    def _callsite_paths(
        self,
        *,
        caller: str,
        callee: str,
        line: int,
        file: str | Path,
        actual_params: Iterable[str],
    ) -> tuple[Path, str]:
        source_key = self.source_key(file)
        actuals = list(actual_params)
        key = hashlib.sha256(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "source_key": source_key,
                    "caller": caller,
                    "callee": callee,
                    "line": int(line),
                    "actual_params": actuals,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        path = self.edges_root / _short_name(caller) / f"{key}.json.gz"
        return path, key


def _payloads_to_code_index(
    root: Path,
    payloads: Iterable[dict[str, Any]],
) -> CodeIndex:
    index = CodeIndex(root=root)
    for payload in payloads:
        for item in payload.get("functions") or ():
            function = FunctionInfo.from_dict(item)
            index.functions[function.function_id] = function
        for item in payload.get("raw_functions") or ():
            function = FunctionInfo.from_dict(item)
            index.raw_functions[function.function_id] = function
        for item in [
            *(payload.get("graphs") or ()),
            *(payload.get("raw_graphs") or ()),
        ]:
            function_id = str(item.get("function_id", ""))
            if not function_id:
                continue
            index.graphs[function_id] = FunctionGraph.from_dict(
                item.get("graph") or {}
            )
        for item in payload.get("calls") or ():
            call = CallRef(
                caller=str(item.get("caller", "")),
                callee=str(item.get("callee", "")),
                file=str(item.get("file", "")),
                line=int(item.get("line", 0) or 0),
                argument_count=int(item.get("argument_count", 0) or 0),
                resolved_function_id=str(
                    item.get("resolved_function_id", "")
                ),
                confidence=str(item.get("confidence", "syntactic")),
                text=str(item.get("text", "")),
            )
            index.calls.append(call)
    return index


def _load_payload(path: Path) -> dict[str, Any] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    cache_key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _PAYLOAD_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        payload = json.loads(gzip.decompress(path.read_bytes()))
    except (OSError, EOFError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    _PAYLOAD_CACHE[cache_key] = payload
    return payload


def _write_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    _atomic_write(path, gzip.compress(raw, compresslevel=3, mtime=0))
    try:
        stat = path.stat()
    except OSError:
        return
    _PAYLOAD_CACHE[(str(path), stat.st_mtime_ns, stat.st_size)] = payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        path,
        (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
    )


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _short_name(name: str) -> str:
    value = name.split("<", 1)[0].strip()
    value = re.split(r"::|->|\.", value)[-1] or "unknown"
    return _SAFE_NAME_RE.sub("-", value).strip("-._") or "unknown"


def _names_match(candidate: str, wanted: str) -> bool:
    if candidate == wanted:
        return True
    return _short_name(candidate) == _short_name(wanted)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


__all__ = [
    "SCHEMA_VERSION",
    "Stage2GraphCache",
    "Stage2GraphCacheStats",
]
