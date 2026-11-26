"""Persistent cache for compiler-preprocessed C/C++ sources.

The cache stores the exact preprocessor output plus a compressed source map.
Entries are scoped by project root and invalidated by source content, compiler
identity, preprocessing arguments, relevant environment variables, and the
files that contributed line markers to the result.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tree_sitter_backend.compile_db import (
        CompileCommand,
        PreprocessedSource,
        SourceMap,
    )

SCHEMA_VERSION = 1
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CACHE_BASE = Path(
    os.environ.get("LLM4BRC_CACHE_DIR", str(_REPO_ROOT / "cache")),
)
_DEFAULT_CACHE_ROOT = (
    _DEFAULT_CACHE_BASE / "preprocess" / f"v{SCHEMA_VERSION}"
)
_ENV_KEYS = (
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "OBJC_INCLUDE_PATH",
    "LANG",
    "LC_ALL",
    "SOURCE_DATE_EPOCH",
    "SDKROOT",
    "MACOSX_DEPLOYMENT_TARGET",
)
_SAFE_PROJECT_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class CacheSettings:
    enabled: bool = False
    root: Path = _DEFAULT_CACHE_ROOT
    max_bytes: int | None = None
    max_age_days: float | None = None


@dataclass(frozen=True)
class CacheContext:
    cache: PreprocessCache
    key: str
    project_root: Path
    project_dir: Path
    source_file: Path
    source_sha256: str
    compiler_identity: dict[str, str]
    environment: dict[str, str]


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    invalidations: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "invalidations": self.invalidations,
        }


class PreprocessCache:
    """Filesystem cache with compressed text payloads and atomic metadata."""

    def __init__(self, settings: CacheSettings) -> None:
        self.settings = settings
        self.stats = CacheStats()

    @property
    def projects_root(self) -> Path:
        return self.settings.root / "projects"

    def prepare(
        self,
        command: CompileCommand,
        invocation: list[str],
        project_root: str | Path,
    ) -> CacheContext | None:
        if not self.settings.enabled:
            return None
        root = Path(project_root).expanduser().resolve()
        source_file = Path(command.file).resolve()
        source_sha256 = _sha256_file(source_file)
        compiler = _compiler_fingerprint(invocation[0])
        environment = {
            key: os.environ.get(key, "")
            for key in _ENV_KEYS
            if os.environ.get(key, "")
        }
        identity = {
            "schema_version": SCHEMA_VERSION,
            "project_root": str(root),
            "source_file": str(source_file),
            "source_sha256": source_sha256,
            "directory": str(Path(command.directory).resolve()),
            "arguments": invocation,
            "compiler": compiler,
            "environment": environment,
        }
        key = hashlib.sha256(
            json.dumps(
                identity,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        project_dir = self.projects_root / _project_directory(root)
        return CacheContext(
            cache=self,
            key=key,
            project_root=root,
            project_dir=project_dir,
            source_file=source_file,
            source_sha256=source_sha256,
            compiler_identity=compiler,
            environment=environment,
        )

    def get(self, context: CacheContext | None) -> PreprocessedSource | None:
        if context is None:
            return None
        from tree_sitter_backend.compile_db import PreprocessedSource

        meta_path, text_path = _entry_paths(context)
        if not meta_path.is_file() or not text_path.is_file():
            self.stats.misses += 1
            return None
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.stats.invalidations += 1
            return None
        if not self._valid_metadata(context, metadata):
            self.stats.invalidations += 1
            return None
        try:
            compressed = text_path.read_bytes()
            text = gzip.decompress(compressed).decode("utf-8")
        except (OSError, EOFError, UnicodeDecodeError):
            self.stats.invalidations += 1
            return None
        result = metadata.get("result") or {}
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != result.get(
            "text_sha256"
        ):
            self.stats.invalidations += 1
            return None
        source_map = _decode_source_map(text, result.get("source_map") or {})
        if source_map is None:
            self.stats.invalidations += 1
            return None
        self.stats.hits += 1
        _touch(meta_path)
        return PreprocessedSource(
            source_file=context.source_file,
            text=text,
            source_map=source_map,
            compiler=str(result.get("compiler", "")),
            language=str(result.get("language", "cpp")),
            dependencies=tuple(
                Path(str(item.get("path", "")))
                for item in metadata.get("dependencies") or []
                if item.get("path")
            ),
        )

    def fingerprint(self, context: CacheContext | None) -> str | None:
        """Return a dependency-sensitive fingerprint for a cached preprocess."""
        if context is None:
            return None
        meta_path, text_path = _entry_paths(context)
        if not meta_path.is_file() or not text_path.is_file():
            return None
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not self._valid_metadata(context, metadata):
            return None
        dependency_state = [
            (
                str(item.get("path", "")),
                item.get("mtime_ns"),
                item.get("size"),
            )
            for item in metadata.get("dependencies") or []
        ]
        payload = {
            "preprocess_key": context.key,
            "dependencies": dependency_state,
        }
        return hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def put(
        self,
        context: CacheContext | None,
        prepared: PreprocessedSource,
        *,
        elapsed_sec: float,
    ) -> None:
        if context is None:
            return
        meta_path, text_path = _entry_paths(context)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        compressed = gzip.compress(
            prepared.text.encode("utf-8"),
            compresslevel=6,
            mtime=0,
        )
        dependencies = _dependency_state(
            prepared.source_map,
            context.project_root,
            prepared.dependencies,
        )
        files, origin_runs = _encode_source_map(prepared.source_map)
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "cache_key": context.key,
            "status": "ok",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(elapsed_sec, 6),
            "project": {
                "name": context.project_root.name,
                "source_root": str(context.project_root),
                "root_fingerprint": _root_fingerprint(context.project_root),
            },
            "source": {
                "path": str(context.source_file),
                "relative_path": _relative_or_absolute(
                    context.source_file, context.project_root,
                ),
                "sha256": context.source_sha256,
                "mtime_ns": context.source_file.stat().st_mtime_ns,
                "size": context.source_file.stat().st_size,
            },
            "compiler": context.compiler_identity,
            "environment": context.environment,
            "dependencies": dependencies,
            "result": {
                "text_file": text_path.name,
                "text_sha256": hashlib.sha256(
                    prepared.text.encode("utf-8")
                ).hexdigest(),
                "compiler": prepared.compiler,
                "language": prepared.language,
                "line_count": len(prepared.source_map.origins),
                "source_map": {
                    "files": files,
                    "origin_runs": origin_runs,
                },
            },
        }
        _atomic_write(text_path, compressed)
        _atomic_write(
            meta_path,
            (
                json.dumps(metadata, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8"),
        )
        self._write_project_manifest(context)
        self.stats.writes += 1
        self._enforce_limits()

    def _valid_metadata(
        self,
        context: CacheContext,
        metadata: dict[str, Any],
    ) -> bool:
        if metadata.get("schema_version") != SCHEMA_VERSION:
            return False
        if metadata.get("cache_key") != context.key:
            return False
        source = metadata.get("source") or {}
        if source.get("sha256") != context.source_sha256:
            return False
        try:
            current = context.source_file.stat()
        except OSError:
            return False
        if (
            source.get("mtime_ns") != current.st_mtime_ns
            or source.get("size") != current.st_size
        ):
            return False
        for dependency in metadata.get("dependencies") or []:
            path = Path(str(dependency.get("path", "")))
            try:
                current = path.stat()
            except OSError:
                return False
            if (
                dependency.get("mtime_ns") != current.st_mtime_ns
                or dependency.get("size") != current.st_size
            ):
                return False
        return True

    def _write_project_manifest(self, context: CacheContext) -> None:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "cache_kind": "preprocessed_source",
            "last_used_at_utc": datetime.now(timezone.utc).isoformat(),
            "project": {
                "name": context.project_root.name,
                "source_root": str(context.project_root),
                "root_fingerprint": _root_fingerprint(context.project_root),
            },
        }
        path = context.project_dir / "project.json"
        _atomic_write(
            path,
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
        )

    def clear(self) -> None:
        if self.projects_root.exists():
            shutil.rmtree(self.projects_root)

    def _enforce_limits(self) -> None:
        now = datetime.now(timezone.utc).timestamp()
        max_age = (
            self.settings.max_age_days * 86400
            if self.settings.max_age_days is not None else None
        )
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for meta in self.projects_root.glob("*/*/entries/*/*.meta.json"):
            try:
                mtime = meta.stat().st_mtime
                text = meta.with_name(meta.name.replace(".meta.json", ".txt.gz"))
                size = meta.stat().st_size + (
                    text.stat().st_size if text.exists() else 0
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


_CACHE = PreprocessCache(CacheSettings())


def configure_preprocess_cache(
    *,
    enabled: bool,
    cache_dir: str | Path | None = None,
    max_gb: float | None = None,
    max_age_days: float | None = None,
) -> PreprocessCache:
    global _CACHE
    root = (
        (
            Path(cache_dir).expanduser().resolve()
            / "preprocess" / f"v{SCHEMA_VERSION}"
        )
        if cache_dir is not None
        else _DEFAULT_CACHE_ROOT
    )
    _CACHE = PreprocessCache(CacheSettings(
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


def get_preprocess_cache() -> PreprocessCache:
    return _CACHE


def clear_preprocess_cache() -> None:
    _CACHE.clear()


def preprocess_cache_stats() -> dict[str, int]:
    return _CACHE.stats.to_dict()


def _entry_paths(context: CacheContext) -> tuple[Path, Path]:
    directory = context.project_dir / "entries" / context.key[:2]
    return (
        directory / f"{context.key}.meta.json",
        directory / f"{context.key}.txt.gz",
    )


def _project_directory(root: Path) -> Path:
    slug = _SAFE_PROJECT_RE.sub("-", root.name).strip("-._") or "project"
    return Path(slug) / _root_fingerprint(root)


def _root_fingerprint(root: Path) -> str:
    return hashlib.sha256(
        str(root.resolve()).encode("utf-8")
    ).hexdigest()[:12]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=64)
def _compiler_fingerprint_cached(
    realpath: str,
    mtime_ns: int,
    size: int,
) -> dict[str, str]:
    del mtime_ns, size
    try:
        result = subprocess.run(
            [realpath, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        version = ""
    else:
        version = result.stdout.splitlines()[0].strip() if result.stdout else ""
    return {"realpath": realpath, "version": version}


def _compiler_fingerprint(compiler: str) -> dict[str, str]:
    executable = shutil.which(compiler) or compiler
    try:
        path = Path(executable).resolve()
        info = path.stat()
    except OSError:
        return {"realpath": executable, "version": ""}
    return _compiler_fingerprint_cached(
        str(path), info.st_mtime_ns, info.st_size,
    )


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _dependency_state(
    source_map: SourceMap,
    project_root: Path,
    explicit_dependencies: tuple[Path, ...] = (),
) -> list[dict[str, Any]]:
    dependencies: list[dict[str, Any]] = []
    seen: set[Path] = set()
    paths = list(explicit_dependencies)
    paths.extend(
        Path(origin.file)
        for origin in source_map.origins
        if origin is not None
    )
    for path in paths:
        if not path.is_absolute() or path in seen:
            continue
        seen.add(path)
        try:
            info = path.stat()
        except OSError:
            continue
        dependencies.append({
            "path": str(path),
            "scope": "project" if _is_relative_to(path, project_root) else "system",
            "mtime_ns": info.st_mtime_ns,
            "size": info.st_size,
        })
    return dependencies


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _encode_source_map(
    source_map: SourceMap,
) -> tuple[list[str], list[list[int]]]:
    files: list[str] = []
    file_ids: dict[str, int] = {}
    runs: list[list[int]] = []
    index = 0
    origins = source_map.origins
    while index < len(origins):
        origin = origins[index]
        if origin is None:
            count = 1
            while index + count < len(origins) and origins[index + count] is None:
                count += 1
            runs.append([count, -1, 0])
            index += count
            continue
        file_id = file_ids.setdefault(origin.file, len(files))
        if file_id == len(files):
            files.append(origin.file)
        count = 1
        while (
            index + count < len(origins)
            and origins[index + count] is not None
            and origins[index + count].file == origin.file
            and origins[index + count].line == origin.line + count
        ):
            count += 1
        runs.append([count, file_id, origin.line])
        index += count
    return files, runs


def _decode_source_map(
    text: str,
    payload: dict[str, Any],
) -> SourceMap | None:
    from tree_sitter_backend.compile_db import SourceMap, SourcePosition

    files = [str(value) for value in payload.get("files") or []]
    origins: list[SourcePosition | None] = []
    try:
        for count, file_id, start_line in payload.get("origin_runs") or []:
            count = int(count)
            file_id = int(file_id)
            if count <= 0:
                return None
            if file_id == -1:
                origins.extend([None] * count)
                continue
            file = files[file_id]
            origins.extend(
                SourcePosition(file, int(start_line) + offset)
                for offset in range(count)
            )
    except (IndexError, TypeError, ValueError):
        return None
    lines = text.splitlines(keepends=True)
    if len(origins) != len(lines):
        return None
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line.encode("utf-8", errors="replace"))
    return SourceMap(tuple(line_starts), tuple(origins))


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
    text = meta.with_name(meta.name.replace(".meta.json", ".txt.gz"))
    meta.unlink(missing_ok=True)
    text.unlink(missing_ok=True)


__all__ = [
    "CacheContext",
    "PreprocessCache",
    "clear_preprocess_cache",
    "configure_preprocess_cache",
    "get_preprocess_cache",
    "preprocess_cache_stats",
]
