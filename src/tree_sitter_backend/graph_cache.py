"""Persistent cache for configured Tree-sitter graphs and call graphs."""

from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from csa_analysis.callgraph_models import CallGraph
from tree_sitter_backend.compile_db import CompileDatabase
from tree_sitter_backend.models import CodeIndex

SCHEMA_VERSION = 9
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CACHE_BASE = Path(
    os.environ.get("LLM4BRC_CACHE_DIR", str(_REPO_ROOT / "cache")),
)
_DEFAULT_CACHE_ROOT = _DEFAULT_CACHE_BASE / "graph" / f"v{SCHEMA_VERSION}"
_SAFE_PROJECT_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class GraphCacheSettings:
    enabled: bool = True
    root: Path = _DEFAULT_CACHE_ROOT
    max_bytes: int | None = None
    max_age_days: float | None = None


@dataclass(frozen=True)
class GraphCacheContext:
    cache: GraphCache
    key: str
    project_root: Path
    project_dir: Path
    backend: str
    source_files: tuple[Path, ...] = ()


@dataclass
class GraphCacheStats:
    index_hits: int = 0
    index_misses: int = 0
    callgraph_hits: int = 0
    callgraph_misses: int = 0
    writes: int = 0
    invalidations: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class GraphCache:
    """Content-addressed graph cache scoped by project and source root."""

    def __init__(self, settings: GraphCacheSettings) -> None:
        self.settings = settings
        self.stats = GraphCacheStats()

    @property
    def projects_root(self) -> Path:
        return self.settings.root / "projects"

    def project_directory(self, source_root: str | Path) -> Path:
        return self.projects_root / _project_directory(
            Path(source_root).expanduser().resolve()
        )

    def prepare_index(
        self,
        source_root: str | Path,
        source_files: Iterable[str | Path],
        compile_commands: str | Path,
    ) -> GraphCacheContext | None:
        if not self.settings.enabled:
            return None
        root = Path(source_root).expanduser().resolve()
        files = tuple(sorted(
            {Path(path).expanduser().resolve() for path in source_files},
            key=str,
        ))
        if not files:
            return None
        database = CompileDatabase.load(
            compile_commands, project_root=root,
        )
        preprocess_keys = []
        for source in files:
            try:
                key = database.preprocess_cache_key(source)
            except RuntimeError:
                return None
            if not key:
                return None
            preprocess_keys.append((str(source), key))
        payload = {
            "schema_version": SCHEMA_VERSION,
            "namespace": "tree-sitter-index",
            "project_root": str(root),
            "files": preprocess_keys,
            "compile_commands": str(Path(compile_commands).resolve()),
            "tree_sitter": _tree_sitter_versions(),
        }
        return self._context(root, "tree-sitter", payload, files)

    def prepare_sdg(
        self,
        source_root: str | Path,
        sdg,
        *,
        backend: str,
    ) -> GraphCacheContext | None:
        if not self.settings.enabled:
            return None
        root = Path(source_root).expanduser().resolve()
        payload = {
            "schema_version": SCHEMA_VERSION,
            "namespace": "sdg-callgraph",
            "project_root": str(root),
            "backend": backend,
            "sdg": _sdg_fingerprint(sdg),
        }
        return self._context(root, backend, payload, ())

    def prepare_syntax_index(
        self,
        source_root: str | Path,
        source_files: Iterable[str | Path],
    ) -> GraphCacheContext | None:
        """Prepare a cache context for a project-wide syntax-only index."""
        if not self.settings.enabled:
            return None
        root = Path(source_root).expanduser().resolve()
        files = tuple(sorted(
            {Path(path).expanduser().resolve() for path in source_files},
            key=str,
        ))
        if not files:
            return None
        file_state = []
        for source in files:
            try:
                stat = source.stat()
                relative = source.relative_to(root)
            except (OSError, ValueError):
                continue
            file_state.append({
                "file": str(relative),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
        payload = {
            "schema_version": SCHEMA_VERSION,
            "namespace": "tree-sitter-project-syntax",
            "project_root": str(root),
            "analysis": "syntax-only",
            "files": file_state,
            "tree_sitter": _tree_sitter_versions(),
        }
        return self._context(
            root,
            "tree-sitter-syntax",
            payload,
            files,
        )

    def _context(
        self,
        root: Path,
        backend: str,
        payload: dict[str, Any],
        files: tuple[Path, ...],
    ) -> GraphCacheContext:
        key = hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        project_dir = self.projects_root / _project_directory(root)
        return GraphCacheContext(
            cache=self,
            key=key,
            project_root=root,
            project_dir=project_dir,
            backend=backend,
            source_files=files,
        )

    def get_index(self, context: GraphCacheContext | None) -> CodeIndex | None:
        if context is None:
            return None
        payload = self._load(context, "cfg")
        if payload is None:
            self.stats.index_misses += 1
            return None
        try:
            index = CodeIndex.from_dict(payload["index"])
        except (KeyError, TypeError, ValueError):
            self.stats.invalidations += 1
            return None
        if index.root.resolve() != context.project_root:
            self.stats.invalidations += 1
            return None
        self.stats.index_hits += 1
        return index

    def put_index(
        self,
        context: GraphCacheContext | None,
        index: CodeIndex,
    ) -> None:
        if context is None:
            return
        self._store(context, "cfg", {
            "schema_version": SCHEMA_VERSION,
            "kind": "tree-sitter-index",
            "backend": context.backend,
            "project": self._project_metadata(context.project_root),
            "source_files": [str(path) for path in context.source_files],
            "index": index.to_dict(),
        })

    def get_callgraph(
        self,
        context: GraphCacheContext | None,
    ) -> CallGraph | None:
        if context is None:
            return None
        payload = self._load(context, "callgraph")
        if payload is None:
            self.stats.callgraph_misses += 1
            return None
        try:
            graph = CallGraph.from_dict(payload["callgraph"])
        except (KeyError, TypeError, ValueError):
            self.stats.invalidations += 1
            return None
        self.stats.callgraph_hits += 1
        return graph

    def put_callgraph(
        self,
        context: GraphCacheContext | None,
        graph: CallGraph,
    ) -> None:
        if context is None:
            return
        self._store(context, "callgraph", {
            "schema_version": SCHEMA_VERSION,
            "kind": "callgraph",
            "backend": context.backend,
            "project": self._project_metadata(context.project_root),
            "callgraph": _callgraph_to_dict(graph),
        })

    def list_entries(
        self,
        source_root: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        roots: list[tuple[Path, str]]
        if source_root is not None:
            roots = [(
                self.projects_root / _project_directory(
                    Path(source_root).expanduser().resolve(),
                ),
                "",
            )]
        else:
            roots = [(self.projects_root, "*/*/")]
        entries: list[dict[str, Any]] = []
        for root, prefix in roots:
            for kind in ("cfg", "callgraph"):
                pattern = (
                    f"{prefix}{kind}/*.meta.json"
                    if prefix else f"{kind}/*.meta.json"
                )
                for meta in root.glob(pattern):
                    try:
                        entries.append(json.loads(meta.read_text(encoding="utf-8")))
                    except (OSError, json.JSONDecodeError):
                        continue
        return entries

    def clear(self) -> None:
        if self.projects_root.exists():
            shutil.rmtree(self.projects_root)

    def _load(
        self,
        context: GraphCacheContext,
        kind: str,
    ) -> dict[str, Any] | None:
        meta_path, payload_path = _entry_paths(context, kind)
        if not meta_path.is_file() or not payload_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw = gzip.decompress(payload_path.read_bytes())
            payload = json.loads(raw)
        except (OSError, EOFError, json.JSONDecodeError):
            self.stats.invalidations += 1
            return None
        if (
            meta.get("schema_version") != SCHEMA_VERSION
            or meta.get("key") != context.key
            or meta.get("backend") != context.backend
        ):
            self.stats.invalidations += 1
            return None
        _touch(meta_path)
        return payload

    def _store(
        self,
        context: GraphCacheContext,
        kind: str,
        payload: dict[str, Any],
    ) -> None:
        meta_path, payload_path = _entry_paths(context, kind)
        payload_path.parent.mkdir(parents=True, exist_ok=True)
        compressed = gzip.compress(
            json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            compresslevel=6,
            mtime=0,
        )
        meta = {
            "schema_version": SCHEMA_VERSION,
            "key": context.key,
            "kind": kind,
            "backend": context.backend,
            "project": self._project_metadata(context.project_root),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "payload_bytes": len(compressed),
        }
        _atomic_write(payload_path, compressed)
        _atomic_write(
            meta_path,
            (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode(),
        )
        self._write_manifest(context)
        self.stats.writes += 1
        self._enforce_limits()

    def _write_manifest(self, context: GraphCacheContext) -> None:
        project_dir = context.project_dir
        manifest_path = project_dir / "project.json"
        existing = {}
        if manifest_path.is_file():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = {}
        manifest = {
            **existing,
            "schema_version": SCHEMA_VERSION,
            "cache_kind": "analysis_graphs",
            "last_used_at_utc": datetime.now(timezone.utc).isoformat(),
            "project": self._project_metadata(context.project_root),
            "directories": {
                "cfg": "Tree-sitter AST, PDG-Lite and CFG",
                "callgraph": "SDG-derived call graph",
            },
        }
        _atomic_write(
            manifest_path,
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
        )

    @staticmethod
    def _project_metadata(root: Path) -> dict[str, str]:
        return {
            "name": root.name,
            "source_root": str(root),
            "root_fingerprint": _root_fingerprint(root),
        }

    def _enforce_limits(self) -> None:
        now = datetime.now(timezone.utc).timestamp()
        max_age = (
            self.settings.max_age_days * 86400
            if self.settings.max_age_days is not None else None
        )
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for meta in self.projects_root.glob("*/*/*/*.meta.json"):
            try:
                mtime = meta.stat().st_mtime
                data = meta.with_name(meta.name.replace(".meta.json", ".json.gz"))
                size = meta.stat().st_size + (
                    data.stat().st_size if data.exists() else 0
                )
            except OSError:
                continue
            if max_age is not None and now - mtime > max_age:
                _remove_entry(meta)
                continue
            entries.append((mtime, size, meta))
            total += size
        if self.settings.max_bytes is None:
            return
        for _, size, meta in sorted(entries):
            if total <= self.settings.max_bytes:
                break
            _remove_entry(meta)
            total -= size


_CACHE = GraphCache(GraphCacheSettings())


def configure_graph_cache(
    *,
    enabled: bool,
    cache_dir: str | Path | None = None,
    max_gb: float | None = None,
    max_age_days: float | None = None,
) -> GraphCache:
    global _CACHE
    root = (
        (
            Path(cache_dir).expanduser().resolve()
            / "graph" / f"v{SCHEMA_VERSION}"
        )
        if cache_dir is not None
        else _DEFAULT_CACHE_ROOT
    )
    _CACHE = GraphCache(GraphCacheSettings(
        enabled=enabled,
        root=root,
        max_bytes=(
            int(max_gb * 1024 ** 3) if max_gb is not None and max_gb > 0 else None
        ),
        max_age_days=max_age_days if max_age_days and max_age_days > 0 else None,
    ))
    if enabled:
        _CACHE.projects_root.mkdir(parents=True, exist_ok=True)
        _CACHE._enforce_limits()
    return _CACHE


def get_graph_cache() -> GraphCache:
    return _CACHE


def clear_graph_cache() -> None:
    _CACHE.clear()


def graph_cache_stats() -> dict[str, int]:
    return _CACHE.stats.to_dict()


def _entry_paths(
    context: GraphCacheContext,
    kind: str,
) -> tuple[Path, Path]:
    directory = context.project_dir / kind
    return (
        directory / f"{context.key}.meta.json",
        directory / f"{context.key}.json.gz",
    )


def _project_directory(root: Path) -> Path:
    slug = _SAFE_PROJECT_RE.sub("-", root.name).strip("-._") or "project"
    return Path(slug) / _root_fingerprint(root)


def _root_fingerprint(root: Path) -> str:
    return hashlib.sha256(
        str(root.resolve()).encode("utf-8")
    ).hexdigest()[:12]


def _tree_sitter_versions() -> dict[str, str]:
    versions = {}
    for package in ("tree-sitter", "tree-sitter-c", "tree-sitter-cpp"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def _sdg_fingerprint(sdg) -> str:
    functions = []
    for name, pdg in sorted(sdg.pdgs.items()):
        nodes = [
            (
                node.id,
                node.kind,
                node.expression,
                node.source_line,
                bool(node.is_call),
                node.callee,
            )
            for node in sorted(pdg.nodes.values(), key=lambda item: item.id)
        ]
        functions.append((name, pdg.source_file, nodes))
    return hashlib.sha256(
        json.dumps(
            functions, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _callgraph_to_dict(graph: CallGraph) -> dict[str, Any]:
    return {
        "functions": {
            name: asdict(node) for name, node in graph.functions.items()
        },
        "calls": [
            site.to_dict() for site in graph.call_sites.values()
        ],
        "unresolved_calls": [
            asdict(call) for call in graph.unresolved_calls
        ],
        "metadata": dict(graph.metadata),
    }


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _touch(path: Path) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


def _remove_entry(meta: Path) -> None:
    data = meta.with_name(meta.name.replace(".meta.json", ".json.gz"))
    meta.unlink(missing_ok=True)
    data.unlink(missing_ok=True)


__all__ = [
    "GraphCache",
    "GraphCacheContext",
    "clear_graph_cache",
    "configure_graph_cache",
    "get_graph_cache",
    "graph_cache_stats",
]
