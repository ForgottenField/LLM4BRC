"""Project-wide, syntax-only Tree-sitter index construction."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from tree_sitter_backend.graph_cache import get_graph_cache
from tree_sitter_backend.models import CodeIndex
from tree_sitter_backend.worker import build_index_isolated

PROJECT_SOURCE_SUFFIXES = frozenset({
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl",
})

# Version-control and cache directories are not repository source. Other
# directories, including build, generated, vendor, and third-party trees, are
# indexed so call resolution is not bounded by naming conventions.
PROJECT_SKIP_DIRECTORIES = frozenset({
    ".git", ".hg", ".svn", "__pycache__", "cache",
})


@dataclass(frozen=True)
class ProjectSyntaxIndex:
    """A project-wide syntax index and its cache provenance."""

    index: CodeIndex
    source_files: tuple[Path, ...]
    cache_status: str
    cache_key: str = ""
    elapsed_sec: float = 0.0
    diagnostics: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.diagnostics

    def summary(self) -> dict[str, object]:
        return {
            "scope": "project",
            "analysis": "syntax-only",
            "source_files": len(self.source_files),
            "parsed_files": len(self.index.files),
            "functions": len(self.index.functions),
            "type_contexts": len(self.index.type_contexts),
            "call_sites": len(self.index.calls),
            "cache_status": self.cache_status,
            "cache_key": self.cache_key or None,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "complete": self.complete,
            "diagnostics": list(self.diagnostics),
        }


def discover_project_source_files(
    source_root: str | Path,
) -> tuple[Path, ...]:
    """Return every C/C++ source file in the project without a count cap."""
    root = Path(source_root).expanduser().resolve()
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in PROJECT_SOURCE_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if any(part in PROJECT_SKIP_DIRECTORIES for part in relative.parts):
            continue
        files.append(path.resolve())
    return tuple(sorted(files, key=str))


def build_project_syntax_index(
    source_root: str | Path,
    *,
    timeout: float = 300.0,
    chunk_size: int = 256,
    parallelism: int = 8,
) -> ProjectSyntaxIndex:
    """Load or build a cached index over all project C/C++ source files."""
    started = time.perf_counter()
    root = Path(source_root).expanduser().resolve()
    source_files = discover_project_source_files(root)
    if not source_files:
        return ProjectSyntaxIndex(
            index=CodeIndex(root=root, preprocessor_mode="raw"),
            source_files=(),
            cache_status="empty",
            elapsed_sec=time.perf_counter() - started,
        )

    graph_cache = get_graph_cache()
    context = graph_cache.prepare_syntax_index(root, source_files)
    cached = graph_cache.get_index(context)
    if cached is not None:
        return ProjectSyntaxIndex(
            index=cached,
            source_files=source_files,
            cache_status="hit",
            cache_key=context.key if context is not None else "",
            elapsed_sec=time.perf_counter() - started,
        )

    index = CodeIndex(root=root, preprocessor_mode="raw")
    diagnostics: list[str] = []
    batch_size = max(1, int(chunk_size))

    def build_batch(
        batch: tuple[Path, ...],
    ) -> tuple[tuple[CodeIndex, ...], tuple[str, ...]]:
        partial, error = build_index_isolated(
            batch,
            root,
            compile_commands=None,
            timeout=timeout,
            build_analysis=False,
            start_method="spawn",
        )
        if partial is not None:
            return (partial,), ()
        if len(batch) > 1:
            middle = len(batch) // 2
            left_indexes, left_errors = build_batch(batch[:middle])
            right_indexes, right_errors = build_batch(batch[middle:])
            return (
                (*left_indexes, *right_indexes),
                (*left_errors, *right_errors),
            )
        if batch:
            return (), (
                f"syntax index failed for {batch[0]}: {error}",
            )
        return (), ()

    batches = tuple(
        source_files[offset:offset + batch_size]
        for offset in range(0, len(source_files), batch_size)
    )
    worker_count = max(1, min(int(parallelism), len(batches)))
    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="project-syntax-index",
    ) as executor:
        for partial_indexes, batch_errors in executor.map(
            build_batch,
            batches,
        ):
            for partial in partial_indexes:
                index.merge(partial)
            diagnostics.extend(batch_errors)

    if index.files and context is not None:
        graph_cache.put_index(context, index)
    return ProjectSyntaxIndex(
        index=index,
        source_files=source_files,
        cache_status=(
            "disabled" if context is None else
            "partial" if diagnostics else
            "miss"
        ),
        cache_key=context.key if context is not None else "",
        elapsed_sec=time.perf_counter() - started,
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "PROJECT_SKIP_DIRECTORIES",
    "PROJECT_SOURCE_SUFFIXES",
    "ProjectSyntaxIndex",
    "build_project_syntax_index",
    "discover_project_source_files",
]
