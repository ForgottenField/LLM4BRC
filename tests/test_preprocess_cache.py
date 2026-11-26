"""Persistent compiler-preprocessing cache behavior."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tree_sitter_backend import (
    CompileDatabase,
    configure_preprocess_cache,
    get_preprocess_cache,
    preprocess_cache_stats,
)
import tree_sitter_backend.compile_db as compile_db_module


@pytest.fixture
def preprocess_cache(tmp_path: Path):
    configure_preprocess_cache(
        enabled=True,
        cache_dir=tmp_path / "cache",
        max_gb=1,
        max_age_days=30,
    )
    yield get_preprocess_cache().settings.root
    configure_preprocess_cache(enabled=False)


def _database(root: Path, source: Path) -> CompileDatabase:
    database = root / "compile_commands.json"
    database.write_text(json.dumps([{
        "directory": str(root),
        "file": str(source),
        "arguments": [
            "g++", "-std=c++17", "-I", str(root), "-c", str(source),
        ],
    }]), encoding="utf-8")
    return CompileDatabase.load(database, project_root=root)


def test_second_preprocess_reuses_persistent_entry(
    tmp_path: Path,
    preprocess_cache: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "sample-project"
    root.mkdir()
    source = root / "sample.cpp"
    source.write_text("#define VALUE 7\nint value() { return VALUE; }\n")
    database = _database(root, source)

    first = database.preprocess(source)
    monkeypatch.setattr(
        compile_db_module.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("compiler should not be invoked"),
    )
    second = database.preprocess(source)

    assert second.text == first.text
    assert second.source_map.origins == first.source_map.origins
    assert preprocess_cache_stats() == {
        "hits": 1,
        "misses": 1,
        "writes": 1,
        "invalidations": 0,
    }
    project_dirs = list((preprocess_cache / "projects").iterdir())
    assert len(project_dirs) == 1
    assert project_dirs[0].name == "sample-project"
    roots = list(project_dirs[0].iterdir())
    assert len(roots) == 1
    assert (roots[0] / "project.json").is_file()


def test_header_change_invalidates_cached_preprocessing(
    tmp_path: Path,
    preprocess_cache: Path,
) -> None:
    del preprocess_cache
    root = tmp_path / "sample-project"
    root.mkdir()
    header = root / "value.h"
    header.write_text("#define VALUE 1\n")
    source = root / "sample.cpp"
    source.write_text('#include "value.h"\nint value() { return VALUE; }\n')
    database = _database(root, source)

    first = database.preprocess(source)
    header.write_text("#define VALUE 2\n")
    second = database.preprocess(source)

    assert "return 1" in first.text
    assert "return 2" in second.text
    assert preprocess_cache_stats()["invalidations"] == 1


def test_source_change_uses_a_new_cache_key(
    tmp_path: Path,
    preprocess_cache: Path,
) -> None:
    del preprocess_cache
    root = tmp_path / "sample-project"
    root.mkdir()
    source = root / "sample.cpp"
    source.write_text("int value() { return 1; }\n")
    database = _database(root, source)

    database.preprocess(source)
    source.write_text("int value() { return 2; }\n")
    second = database.preprocess(source)

    assert "return 2" in second.text
    assert preprocess_cache_stats()["misses"] == 2
    assert preprocess_cache_stats()["writes"] == 2
