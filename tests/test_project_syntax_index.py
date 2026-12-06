"""Project-wide syntax-only index and global call-resolution tests."""

from __future__ import annotations

from pathlib import Path

from pipeline.call_resolution import CallResolver
from pipeline.lite_graph import _build_lite_sdg
from tree_sitter_backend import TreeSitterBackend, configure_graph_cache
from tree_sitter_backend.project_index import build_project_syntax_index


def test_project_syntax_index_covers_all_files_and_reuses_cache(
    tmp_path: Path,
    monkeypatch,
) -> None:
    configure_graph_cache(
        enabled=True,
        cache_dir=tmp_path / "cache",
    )
    root = tmp_path / "project"
    root.mkdir()
    for index in range(80):
        (root / f"unit_{index:03d}.cpp").write_text(
            f"int function_{index}(int value) {{ return value + {index}; }}\n",
            encoding="utf-8",
        )

    first = build_project_syntax_index(root)

    assert first.cache_status == "miss"
    assert len(first.source_files) == 80
    assert len(first.index.files) == 80
    assert len(first.index.functions) == 80
    assert not first.index.graphs
    assert len(first.index.calls) == 0
    assert first.complete

    def unexpected_parse(*args, **kwargs):
        raise AssertionError(
            f"cached syntax index rebuilt the project: {args!r} {kwargs!r}"
        )

    monkeypatch.setattr(
        "tree_sitter_backend.project_index.build_index_isolated",
        unexpected_parse,
    )
    second = build_project_syntax_index(root)

    assert second.cache_status == "hit"
    assert len(second.index.functions) == 80

    monkeypatch.undo()
    changed = root / "unit_000.cpp"
    changed.write_text(
        "int changed_function(int value) { return value; }\n",
        encoding="utf-8",
    )
    third = build_project_syntax_index(root)

    assert third.cache_status == "miss"
    assert any(
        function.qualified_name == "changed_function"
        for function in third.index.functions.values()
    )


def test_call_resolver_queries_project_index_beyond_report_tu(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    caller = root / "caller.cpp"
    caller.write_text(
        "int helper(int value);\n"
        "int target(int value) { return helper(value); }\n",
        encoding="utf-8",
    )
    for index in range(40):
        (root / f"filler_{index:03d}.cpp").write_text(
            f"int filler_{index}(int value) {{ return value; }}\n",
            encoding="utf-8",
        )
    helper = root / "zz_helper.cpp"
    helper.write_text(
        "int helper(int value) { return value + 1; }\n",
        encoding="utf-8",
    )

    project = build_project_syntax_index(root)
    assert any(
        call.callee == "helper"
        for call in project.index.calls
    )
    local = TreeSitterBackend().build_index([caller], root)
    resolver = CallResolver(
        local,
        _build_lite_sdg(local),
        root,
        project_index=project.index,
    )

    resolution = resolver.resolve(
        caller="target",
        callee="helper",
        actual_params=("value",),
        call_file=str(caller),
        call_line=2,
    )

    assert [
        candidate.function.qualified_name
        for candidate in resolution.candidates
    ] == ["helper"]
    assert Path(
        resolution.candidates[0].function.file
    ).name == "zz_helper.cpp"
