"""Sharded Stage 2 interprocedural graph-cache tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from csa_analysis import BugPath, EventKind, PathEvent
from pipeline import graph_expansion, stage2_graph_cache
from pipeline.critical_branches import analyze_critical_branches
from pipeline.function_catalog import build_function_catalog
from pipeline.lite_graph import _build_lite_sdg
from pipeline.trace_path import build_trace_execution
from report.models import ParsedReport, ReportMetadata
from tree_sitter_backend import (
    TreeSitterBackend,
    configure_graph_cache,
    configure_preprocess_cache,
)


class _CodeModel:
    def __init__(self, source: Path) -> None:
        self.source = source

    def resolve_strong(self, reported: str):
        return self.source if Path(reported).name == self.source.name else None

    def lines(self, path: Path):
        return path.read_text(encoding="utf-8").splitlines()


def _compile_database(root: Path, sources: list[Path]) -> Path:
    database = root / "compile_commands.json"
    database.write_text(
        json.dumps([
            {
                "directory": str(root),
                "file": str(source),
                "arguments": [
                    "g++",
                    "-std=c++17",
                    "-I",
                    str(root),
                    "-c",
                    str(source),
                    "-o",
                    str(root / f"{source.stem}.o"),
                ],
            }
            for source in sources
        ]),
        encoding="utf-8",
    )
    return database


def _analysis_context(root: Path, *, write_sources: bool = True):
    source = root / "target.cpp"
    helper = root / "helper.cpp"
    if write_sources:
        source.write_text(
            "int helper(int value);\n"
            "int target(int value) {\n"
            "  if (value > 0) {\n"
            "    return helper(value);\n"
            "  }\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        helper.write_text(
            "int helper(int value) {\n"
            "  if (value > 2) return 2;\n"
            "  return value;\n"
            "}\n",
            encoding="utf-8",
        )
    compile_db = _compile_database(root, [source, helper])
    index = TreeSitterBackend().build_index(
        [source],
        root,
        compile_commands=compile_db,
    )
    sdg = _build_lite_sdg(index)
    events = [
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(source),
            line_number=3,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=4,
            description="Calling 'helper'",
            callee="helper",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=4,
            description="Value stored to 'value' is never read",
        ),
    ]
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Dead store",
            bug_description="value is never read",
            bug_file=str(source),
            bug_line=4,
            function_name="target",
            path_length=len(events),
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(root / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Dead store",
        category="Logic error",
        issue_context="target",
        events=events,
    )
    model = _CodeModel(source)
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        root,
        code_model=model,
    )
    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        root,
        model,
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )
    return parsed, trace, sdg, catalog, index, compile_db


def test_stage2_expansion_cache_reuses_project_graph(
    tmp_path: Path,
    monkeypatch,
) -> None:
    configure_graph_cache(
        enabled=True,
        cache_dir=tmp_path / "cache",
    )
    configure_preprocess_cache(
        enabled=True,
        cache_dir=tmp_path / "cache",
    )
    root = tmp_path / "project"
    root.mkdir()

    first_context = _analysis_context(root)
    parsed, trace, sdg, catalog, index, compile_db = first_context
    first = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=root,
        compile_commands=compile_db,
        max_call_depth=3,
    )

    assert first.graph_expansion is not None
    assert first.graph_expansion.cache_status == "sharded-miss"
    assert first.graph_expansion.cache_stats is not None
    assert first.graph_expansion.cache_stats["function_writes"] >= 1
    assert first.graph_expansion.cache_stats["callsite_writes"] >= 1
    assert first.graph_expansion.cache_stats["symbol_index_writes"] == 0
    assert any(
        function.file.endswith("helper.cpp")
        for function in first.graph_expansion.expanded_functions
    )
    function_shards = list(
        (tmp_path / "cache" / "graph").glob(
            "*/projects/project/*/cfg/functions/helper/*.json.gz"
        )
    )
    edge_shards = list(
        (tmp_path / "cache" / "graph").glob(
            "*/projects/project/*/callgraph/edges/target/*.json.gz"
        )
    )
    assert len(function_shards) == 1
    assert len(edge_shards) == 1
    assert not list(
        (tmp_path / "cache" / "graph").glob(
            "*/projects/project/*/expanded/*"
        )
    )

    graph_expansion._SOURCE_FILE_CACHE.clear()
    graph_expansion._SOURCE_SYMBOL_CACHE.clear()
    graph_expansion._SOURCE_SNAPSHOT_CACHE.clear()
    stage2_graph_cache._PAYLOAD_CACHE.clear()
    monkeypatch.setattr(
        graph_expansion,
        "build_index_isolated",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("on-demand parser must not run on a cache hit")
        ),
    )

    parsed, trace, sdg, catalog, index, compile_db = _analysis_context(
        root,
        write_sources=False,
    )
    second = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=root,
        compile_commands=compile_db,
        max_call_depth=3,
    )

    assert second.graph_expansion is not None
    assert second.graph_expansion.cache_status == "sharded-hit"
    assert second.graph_expansion.cache_stats is not None
    assert second.graph_expansion.cache_stats["function_hits"] >= 1
    assert second.graph_expansion.cache_stats["callsite_hits"] >= 1
    assert second.path_branch_count == first.path_branch_count
    assert second.critical_branch_count == first.critical_branch_count


def test_stage2_expansion_cache_invalidates_on_source_change(
    tmp_path: Path,
) -> None:
    configure_graph_cache(
        enabled=True,
        cache_dir=tmp_path / "cache",
    )
    configure_preprocess_cache(
        enabled=True,
        cache_dir=tmp_path / "cache",
    )
    root = tmp_path / "project"
    root.mkdir()

    parsed, trace, sdg, catalog, index, compile_db = _analysis_context(root)
    first = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=root,
        compile_commands=compile_db,
        max_call_depth=3,
    )
    assert first.graph_expansion is not None
    assert first.graph_expansion.cache_status == "sharded-miss"

    helper = root / "helper.cpp"
    helper.write_text(
        "int helper(int value) {\n"
        "  if (value > 2) return 2;\n"
        "  return value + 1;\n"
        "}\n",
        encoding="utf-8",
    )
    graph_expansion._SOURCE_SNAPSHOT_CACHE.clear()
    parsed, trace, sdg, catalog, index, compile_db = _analysis_context(
        root,
        write_sources=False,
    )
    second = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=root,
        compile_commands=compile_db,
        max_call_depth=3,
    )

    assert second.graph_expansion is not None
    assert second.graph_expansion.cache_status == "sharded-miss"
    function_shards = list(
        (tmp_path / "cache" / "graph").glob(
            "*/projects/project/*/cfg/functions/helper/*.json.gz"
        )
    )
    assert len(function_shards) == 2
