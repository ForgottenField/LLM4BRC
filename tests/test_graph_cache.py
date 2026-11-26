"""Persistent Tree-sitter graph and call-graph cache tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from graph.callgraph.builder import ensure_callgraph
from pipeline.lite_graph import _build_lite_sdg, build_lite_graph
from tree_sitter_backend import (
    TreeSitterBackend,
    configure_graph_cache,
    configure_preprocess_cache,
    get_graph_cache,
)


def _configure(tmp_path: Path) -> Path:
    configure_preprocess_cache(
        enabled=True,
        cache_dir=tmp_path / "cache",
        max_gb=1,
        max_age_days=30,
    )
    configure_graph_cache(
        enabled=True,
        cache_dir=tmp_path / "cache",
        max_gb=1,
        max_age_days=30,
    )
    return get_graph_cache().settings.root


def _database(root: Path, source: Path) -> Path:
    (root / "dep.h").write_text("#define DEP 1\n")
    database = root / "compile_commands.json"
    database.write_text(json.dumps([{
        "directory": str(root),
        "file": str(source),
        "arguments": [
            "g++", "-std=c++17", "-I", str(root),
            "-c", str(source), "-o", str(root / "sample.o"),
        ],
    }]), encoding="utf-8")
    return database


def test_index_cache_round_trips_cfg_functions_and_calls(
    tmp_path: Path,
) -> None:
    graph_root = _configure(tmp_path)
    root = tmp_path / "project"
    root.mkdir()
    source = root / "sample.cpp"
    source.write_text(
        '#include "dep.h"\n'
        "int helper() { return DEP; }\n"
        "int target() { return helper(); }\n",
    )
    compile_db = _database(root, source)
    index = TreeSitterBackend().build_index(
        [source], root, compile_commands=compile_db,
    )
    cache = get_graph_cache()
    context = cache.prepare_index(root, [source], compile_db)

    cache.put_index(context, index)
    restored = cache.get_index(context)

    assert restored is not None
    assert {fn.name for fn in restored.functions.values()} >= {
        "helper", "target",
    }
    assert any(graph.nodes for graph in restored.graphs.values())
    assert any(
        node.preprocessed_line > 0
        for graph in restored.graphs.values()
        for node in graph.nodes
    )
    assert [call.callee for call in restored.calls] == ["helper"]
    project_dir = graph_root / "projects" / "project"
    assert len(list(project_dir.iterdir())) == 1
    fingerprint_dir = next(project_dir.iterdir())
    assert (fingerprint_dir / "cfg").is_dir()


def test_lite_graph_uses_index_cache_without_worker(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _configure(tmp_path)
    root = tmp_path / "project"
    root.mkdir()
    source = root / "sample.cpp"
    source.write_text("int target() { return 1; }\n")
    compile_db = _database(root, source)
    finding = SimpleNamespace(
        location=SimpleNamespace(file=str(source), line=1),
        function="target",
        steps=[],
    )
    loaded = SimpleNamespace(
        finding=finding,
        code=SimpleNamespace(references=lambda _finding: [
            SimpleNamespace(resolution=SimpleNamespace(local=source)),
        ]),
    )

    first = build_lite_graph(
        loaded, root, compile_commands=compile_db,
    )
    assert first.available
    assert first.summary["graph_cache"]["status"] in {"disabled", "miss"}

    def _must_not_run(*args, **kwargs):
        raise AssertionError("Tree-sitter worker should not run on a graph hit")

    monkeypatch.setattr(
        "pipeline.lite_graph.build_index_isolated", _must_not_run,
    )
    second = build_lite_graph(
        loaded, root, compile_commands=compile_db,
    )

    assert second.available
    assert second.summary["graph_cache"]["status"] == "hit"


def test_callgraph_cache_reuses_same_sdg(tmp_path: Path, monkeypatch) -> None:
    graph_root = _configure(tmp_path)
    root = tmp_path / "project"
    root.mkdir()
    source = root / "sample.cpp"
    source.write_text("int target() { return 1; }\n")
    compile_db = _database(root, source)
    index = TreeSitterBackend().build_index(
        [source], root, compile_commands=compile_db,
    )
    cache = get_graph_cache()
    sdg = _build_lite_sdg(index)
    context = cache.prepare_sdg(root, sdg, backend="tree-sitter")

    first = ensure_callgraph(
        sdg, source="tree-sitter", cache_context=context,
    )
    assert "target" in first.functions

    def _must_not_run(*args, **kwargs):
        raise AssertionError("call graph builder should not run on a cache hit")

    monkeypatch.setattr(
        "graph.callgraph.builder.build_callgraph_from_sdg", _must_not_run,
    )
    second_sdg = _build_lite_sdg(index)
    second_context = cache.prepare_sdg(
        root, second_sdg, backend="tree-sitter",
    )
    second = ensure_callgraph(
        second_sdg, source="tree-sitter", cache_context=second_context,
    )

    assert set(second.functions) == set(first.functions)
    project_dir = graph_root / "projects" / "project" / next(
        (graph_root / "projects" / "project").iterdir()
    ).name
    assert (project_dir / "callgraph").is_dir()
    kinds = {entry["kind"] for entry in cache.list_entries(root)}
    assert kinds == {"callgraph"}


def test_header_change_invalidates_graph_index_key(tmp_path: Path) -> None:
    _configure(tmp_path)
    root = tmp_path / "project"
    root.mkdir()
    header = root / "dep.h"
    source = root / "sample.cpp"
    source.write_text('#include "dep.h"\nint target() { return DEP; }\n')
    compile_db = _database(root, source)
    TreeSitterBackend().build_index(
        [source], root, compile_commands=compile_db,
    )
    cache = get_graph_cache()
    first = cache.prepare_index(root, [source], compile_db)
    assert first is not None

    header.write_text("#define DEP 2\n")
    stale = cache.prepare_index(root, [source], compile_db)
    assert stale is None

    TreeSitterBackend().build_index(
        [source], root, compile_commands=compile_db,
    )
    refreshed = cache.prepare_index(root, [source], compile_db)
    assert refreshed is not None
    assert refreshed.key != first.key
