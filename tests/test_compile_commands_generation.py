"""Compile-database discovery and report-driven reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_client.base import LLMResponse
from pipeline.compile_commands import (
    CompileCommandsError,
    _filter_valid_entries,
    _map_project_path,
    _parse_llm_proposal,
    _with_project_include_roots,
    compile_commands_for_root,
    discover_compile_commands,
    ensure_compile_commands,
    generate_compile_commands,
)
from report_frontend import ReportRef
from report_frontend.adapters.csa_html import CsaHtmlAdapter
from tree_sitter_backend import CompileDatabase, TreeSitterBackend


def _project_and_report(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "widget"
    (root / "src" / "include").mkdir(parents=True)
    (root / "src" / "include" / "config.h").write_text(
        "#define CONFIG_VALUE 7\n",
        encoding="utf-8",
    )
    source = root / "src" / "sample.cpp"
    source.write_text(
        '#include "config.h"\n'
        "#ifdef USE_MACRO\n"
        "#define MAKE_TARGET(name) void name() { int value = CONFIG_VALUE; }\n"
        "MAKE_TARGET(target)\n"
        "#else\n"
        "void wrong_target() {}\n"
        "#endif\n",
        encoding="utf-8",
    )
    report = tmp_path / "report-sample.cpp-target-4-1.html"
    report.write_text(
        "<!doctype html>\n"
        "<!-- BUGTYPE Dead store -->\n"
        "<!-- BUGCATEGORY Logic error -->\n"
        "<!-- BUGFILE /analysis-host/widget/src/sample.cpp -->\n"
        "<!-- BUGLINE 4 -->\n"
        "<!-- BUGCOLUMN 1 -->\n"
        "<!-- BUGDESC test -->\n"
        "<!-- FUNCTIONNAME target -->\n"
        "<input type=checkbox class=spoilerhider id=showinvocation>\n"
        "<div class=spoiler>"
        "clang -cc1 -analyzer-checker=core "
        "-D USE_MACRO "
        "-I /analysis-host/widget/src/include "
        "-std=c++17 "
        "-fdebug-compilation-dir=/analysis-host/widget/build "
        "-x c++ /analysis-host/widget/src/sample.cpp"
        "</div>\n",
        encoding="utf-8",
    )
    return root, report


def test_csa_adapter_extracts_the_full_invocation() -> None:
    html = (
        '<div class="spoiler">clang -cc1 -D USE_FIRST '
        "-I /host/include -x c++ /host/source.cpp</div>"
    )

    command = CsaHtmlAdapter.extract_compile_command(html)

    assert command.startswith("clang -cc1")
    assert "-D USE_FIRST" in command
    assert command.endswith("/host/source.cpp")


def test_missing_database_is_generated_and_macro_function_is_visible(
    tmp_path: Path,
) -> None:
    root, report = _project_and_report(tmp_path)

    result = ensure_compile_commands(
        root,
        [ReportRef(report)],
        auto_generate=True,
        allow_llm=False,
    )

    assert result.generated is True
    assert result.path == root / "compile_commands.json"
    payload = json.loads(result.path.read_text(encoding="utf-8"))
    arguments = payload[0]["arguments"]
    assert "-D" in arguments and "USE_MACRO" in arguments
    assert "-std=c++17" in arguments
    assert str(root / "src" / "include") in arguments

    source = root / "src" / "sample.cpp"
    index = TreeSitterBackend().build_index(
        [source], root, compile_commands=result.path,
    )
    assert "target" in {fn.name for fn in index.functions.values()}
    assert "wrong_target" not in {fn.name for fn in index.functions.values()}


def test_existing_database_is_reused_without_overwrite(tmp_path: Path) -> None:
    root, report = _project_and_report(tmp_path)
    source = root / "src" / "sample.cpp"
    database = root / "compile_commands.json"
    database.write_text(json.dumps([{
        "directory": str(root),
        "file": str(source),
        "arguments": [
            "clang++", "-DUSE_MACRO", "-I", str(root / "src" / "include"),
            "-std=c++17", "-x", "c++", str(source), "-c",
        ],
    }]), encoding="utf-8")
    before = database.read_bytes()

    result = ensure_compile_commands(
        root,
        [ReportRef(report)],
        auto_generate=True,
        allow_llm=False,
    )

    assert result.generated is False
    assert result.source == "project-root"
    assert database.read_bytes() == before


def test_force_generation_replaces_an_existing_database_atomically(
    tmp_path: Path,
) -> None:
    root, report = _project_and_report(tmp_path)
    database = root / "compile_commands.json"
    database.write_text("[]", encoding="utf-8")

    result = generate_compile_commands(
        root,
        [ReportRef(report)],
        overwrite=True,
        allow_llm=False,
    )

    assert result.entry_count == 1
    assert len(json.loads(database.read_text(encoding="utf-8"))) == 1
    assert not (root / ".compile_commands.json.generated.json").exists()


def test_failed_force_generation_preserves_the_previous_database(
    tmp_path: Path,
) -> None:
    root, report = _project_and_report(tmp_path)
    source = root / "src" / "sample.cpp"
    source.write_text('#include "missing.h"\nvoid target() {}\n', encoding="utf-8")
    database = root / "compile_commands.json"
    original = b'[{"original": true}]\n'
    database.write_bytes(original)

    with pytest.raises(CompileCommandsError):
        generate_compile_commands(
            root,
            [ReportRef(report)],
            overwrite=True,
            allow_llm=False,
        )

    assert database.read_bytes() == original
    assert not (root / ".compile_commands.json.generated.json").exists()


def test_partial_filter_keeps_only_preprocessable_entries(tmp_path: Path) -> None:
    good = tmp_path / "good.cpp"
    good.write_text("int good() { return 1; }\n", encoding="utf-8")
    bad = tmp_path / "bad.cpp"
    bad.write_text('#include "missing.h"\n', encoding="utf-8")
    compiler = "clang++"
    entries = [
        {
            "directory": str(tmp_path),
            "file": str(path),
            "arguments": [compiler, "-x", "c++", str(path), "-c"],
        }
        for path in (good, bad)
    ]

    valid, dropped = _filter_valid_entries(
        entries,
        tmp_path / ".candidate.json",
        tmp_path,
        timeout=10,
    )

    assert [entry["file"] for entry in valid] == [str(good)]
    assert [path for path, _ in dropped] == [bad.resolve()]
    assert not (tmp_path / ".candidate.json").exists()


def test_manual_only_mode_reports_the_missing_database(tmp_path: Path) -> None:
    root, report = _project_and_report(tmp_path)

    with pytest.raises(CompileCommandsError, match="--no-auto-compile-commands"):
        ensure_compile_commands(
            root,
            [ReportRef(report)],
            auto_generate=False,
            allow_llm=False,
        )


def test_llm_fallback_only_contributes_a_validated_include_path(
    tmp_path: Path,
) -> None:
    root = tmp_path / "widget"
    (root / "src" / "special").mkdir(parents=True)
    (root / "src" / "other").mkdir(parents=True)
    source = root / "src" / "sample.cpp"
    source.write_text(
        '#include "extra.h"\n'
        "void target() { int value = EXTRA_VALUE; }\n",
        encoding="utf-8",
    )
    (root / "src" / "special" / "extra.h").write_text(
        "#define EXTRA_VALUE 3\n",
        encoding="utf-8",
    )
    (root / "src" / "other" / "extra.h").write_text(
        "#define EXTRA_VALUE 4\n",
        encoding="utf-8",
    )
    report = tmp_path / "report-sample.cpp-target-2-1.html"
    report.write_text(
        "<!doctype html>\n"
        "<!-- BUGTYPE Dead store -->\n"
        "<!-- BUGCATEGORY Logic error -->\n"
        "<!-- BUGFILE /old/widget/src/sample.cpp -->\n"
        "<!-- BUGLINE 2 -->\n"
        "<!-- BUGDESC test -->\n"
        "<!-- FUNCTIONNAME target -->\n"
        "<div class=spoiler>"
        "clang -cc1 -I /old/widget/generated "
        "-x c++ /old/widget/src/sample.cpp"
        "</div>\n",
        encoding="utf-8",
    )

    class FakeProvider:
        def send(self, request):
            assert "preprocessing_error" in request.normalized_messages()[-1]["content"]
            return LLMResponse(
                content=json.dumps({
                    "compiler": "clang++",
                    "std": "c++17",
                    "defines": [],
                    "undefines": [],
                    "include_paths": ["src/special"],
                    "force_includes": [],
                }),
                model="fake",
                provider="fake",
            )

    result = ensure_compile_commands(
        root,
        [ReportRef(report)],
        llm_provider=FakeProvider(),
        allow_llm=True,
    )

    assert result.source == "report-command+llm"
    index = TreeSitterBackend().build_index(
        [source], root, compile_commands=result.path,
    )
    assert "target" in {fn.name for fn in index.functions.values()}


def test_nested_database_is_discovered_deterministically(tmp_path: Path) -> None:
    root = tmp_path / "project"
    nested = root / "build"
    nested.mkdir(parents=True)
    database = nested / "compile_commands.json"
    database.write_text("[]", encoding="utf-8")

    found, source, warnings = discover_compile_commands(root)

    assert found == database.resolve()
    assert source == "discovered"
    assert warnings == ()


def test_existing_database_is_relocated_with_the_project_tree(
    tmp_path: Path,
) -> None:
    root, report = _project_and_report(tmp_path)
    source = root / "src" / "sample.cpp"
    database = root / "compile_commands.json"
    database.write_text(json.dumps([{
        "directory": "/old/checkout/widget/build",
        "file": "/old/checkout/widget/src/sample.cpp",
        "arguments": [
            "clang++", "-DUSE_MACRO",
            "-I/old/checkout/widget/src/include",
            "-std=c++17", "-x", "c++",
            "/old/checkout/widget/src/sample.cpp", "-c",
        ],
    }]), encoding="utf-8")

    loaded = CompileDatabase.load(database)
    command = loaded.command_for(source)

    assert command.file == source
    assert command.directory == root
    assert f"-I{root / 'src' / 'include'}" in command.arguments


def test_host_project_root_maps_to_the_selected_source_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "widget"
    root.mkdir()

    assert _map_project_path(
        root,
        "/old/checkout/widget",
        root,
        allow_system=True,
    ) == root.resolve()


def test_project_include_root_is_inferred_for_a_missing_include_dir(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    source = root / "src" / "sample.cpp"
    header = root / "tools" / "include" / "generated" / "helper.h"
    source.parent.mkdir(parents=True)
    header.parent.mkdir(parents=True)
    source.write_text('#include "generated/helper.h"\n', encoding="utf-8")
    header.write_text("#define VALUE 1\n", encoding="utf-8")

    flags = _with_project_include_roots(root, source, ())

    assert "-I" in flags
    assert str(root / "tools" / "include") in flags


def test_llm_paths_cannot_escape_the_project(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    with pytest.raises(CompileCommandsError, match="escapes"):
        _parse_llm_proposal(json.dumps({
            "compiler": "clang++",
            "std": "c++17",
            "defines": [],
            "undefines": [],
            "include_paths": ["../outside"],
            "force_includes": [],
        }), root)


def test_invalid_llm_flag_shape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    with pytest.raises(CompileCommandsError, match="defines"):
        _parse_llm_proposal(json.dumps({
            "compiler": "clang++",
            "std": "c++17",
            "defines": ["-include /tmp/escape"],
            "undefines": [],
            "include_paths": [],
            "force_includes": [],
        }), root)


def test_generated_database_is_available_by_source_root(tmp_path: Path) -> None:
    root, _ = _project_and_report(tmp_path)
    db = root / "compile_commands.json"
    db.write_text("[]", encoding="utf-8")
    args = type("Args", (), {
        "compile_commands": None,
        "compile_commands_by_root": {root: db},
    })()

    assert compile_commands_for_root(args, root) == db


def test_generated_command_entries_can_be_loaded(tmp_path: Path) -> None:
    root, report = _project_and_report(tmp_path)
    result = ensure_compile_commands(
        root, [ReportRef(report)], allow_llm=False,
    )

    database = CompileDatabase.load(result.path)

    assert database.command_for(root / "src" / "sample.cpp")
