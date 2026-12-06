"""Global report-trace anchoring and branch-pruned code extraction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from csa_analysis import BugPath, EventKind, PathEvent
from pipeline import trace_path as trace_path_module
from pipeline.function_catalog import (
    FunctionCatalog,
    FunctionTarget,
    SourceCFGBinding,
    _merge_source_bindings,
    _source_cfg_bindings,
    build_function_catalog,
)
from pipeline.lite_graph import _build_lite_sdg
from pipeline.trace_render import render_trace_execution
from pipeline.trace_path import (
    BranchAnchor,
    ExecutedCodeRegion,
    TraceExecution,
    _coalesce_branch_anchors,
    _coalesce_bound_branch_anchors,
    build_trace_execution,
)
from report.models import ParsedReport, ReportMetadata
from tree_sitter_backend import TreeSitterBackend


class _CodeModel:
    def __init__(self, source: Path) -> None:
        self.source = source
        self._lines: list[str] | None = None

    def resolve_strong(self, reported: str):
        return self.source if Path(reported).name == self.source.name else None

    def lines(self, path: Path):
        del path
        if self._lines is None:
            self._lines = self.source.read_text().splitlines()
        return self._lines


def test_false_branch_anchor_prunes_true_branch_code(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "target.cpp"
    source.write_text(
        "int target(int flag) {\n"
        "  int x = 0;\n"
        "  if (flag) { x = 1; } else { x = 2; }\n"
        "  return x;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Dead store",
            bug_file=str(source),
            bug_line=4,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Dead store",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=3,
                description="Taking false branch",
                branch_condition=False,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=4,
                description="dead store",
            ),
        ],
    )
    lite_graph = SimpleNamespace(index=index)
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        tmp_path,
        code_model=_CodeModel(source),
    )

    def unexpected_resolver(*args, **kwargs):
        raise AssertionError(
            f"catalog path used a legacy resolver: {args!r} {kwargs!r}"
        )

    monkeypatch.setattr(
        trace_path_module,
        "find_pdg_nodes_for_event",
        unexpected_resolver,
    )
    monkeypatch.setattr(
        trace_path_module,
        "build_dense_path_annotations",
        unexpected_resolver,
    )

    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=lite_graph,
        function_catalog=catalog,
    )

    assert catalog.summary()["bound"] == 2
    assert catalog.binding_for_event(0).control_sites[0].true_blocks
    assert trace.has_path
    assert trace.anchor_coverage["total"] == 2
    assert trace.anchor_coverage["exact"] == 2
    assert trace.origin_coverage["source_to_function"] == 2
    assert trace.origin_coverage["source_to_cfg"] == 2
    assert trace.branch_anchors[0].direction is False
    assert trace.branch_anchors[0].cfg_matched
    assert trace.branch_anchors[0].function_id
    fragments = trace.regions[0].code_fragments
    assert any("x = 2;" in text for text in fragments)
    assert not any("x = 1;" in text for text in fragments)
    assert trace.branch_decisions == {"target@3": False}
    rendered = render_trace_execution(
        trace,
        catalog,
        include_cfg_fragments=True,
    )
    assert "int target(int flag)" in rendered
    assert "if (flag)" in rendered
    assert "x = 2;" in rendered
    assert "x = 1;" not in rendered
    assert "/* pruned */" in rendered
    assert "Executed CFG expressions" in rendered
    assert "Report path (ordered)" not in rendered
    assert "CFG branch resolution" not in rendered
    assert "step 1 (control): Taking false branch" in rendered
    assert "step 2 (report): dead store" in rendered
    compact = render_trace_execution(trace, catalog)
    assert "Executed CFG expressions" not in compact
    path_trace = replace(
        trace,
        connectivity={
            "unknown_branches": [{
                "function_name": "target",
                "line": 3,
                "condition": "flag",
                "cfg_status": "undirected",
            }],
        },
    )
    path_rendered = render_trace_execution(
        path_trace,
        catalog,
        selected_branch_outcomes=({
            "branch_id": "target@3",
            "function_name": "target",
            "line": 3,
            "condition": "flag",
            "outcome": "F",
        },),
    )
    assert "Unresolved branch conditions" not in path_rendered
    assert "Selected-path branch outcomes" in path_rendered
    assert "target:3 F flag" in path_rendered
    assert "global Stage 2 unknown-branch diagnostics omitted" in path_rendered


def test_control_statement_span_does_not_make_unselected_body_reachable(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target.cpp"
    source.write_text(
        "int target(int flag) {\n"
        "  int x = 0;\n"
        "  if (flag) {\n"
        "    x = 1;\n"
        "    x += 10;\n"
        "  } else {\n"
        "    x = 2;\n"
        "  }\n"
        "  return x;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Dead store",
            bug_file=str(source),
            bug_line=9,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Dead store",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=3,
                description="Taking false branch",
                branch_condition=False,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=9,
                description="dead store",
            ),
        ],
    )
    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
    )

    region = next(
        region for region in trace.regions
        if region.function_name == "target"
    )
    assert 7 in region.reachable_lines
    assert 4 not in region.reachable_lines
    assert 5 not in region.reachable_lines
    assert 4 in region.pruned_lines
    assert 5 in region.pruned_lines
    assert any("x = 2;" in text for text in region.code_fragments)
    assert not any("x = 1;" in text for text in region.code_fragments)


def test_switch_case_target_selects_the_reported_case_edge(
    tmp_path: Path,
) -> None:
    source = tmp_path / "switch.cpp"
    source.write_text(
        "int target(int value) {\n"
        "  switch (value) {\n"
        "  case 1:\n"
        "    return 10;\n"
        "  case 2:\n"
        "    return 20;\n"
        "  default:\n"
        "    return 0;\n"
        "  }\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Logic error",
            bug_file=str(source),
            bug_line=6,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Logic error",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=2,
                description="Control jumps to 'case 2:' at line 5",
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=6,
                description="logic error",
            ),
        ],
    )
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        tmp_path,
        code_model=_CodeModel(source),
    )

    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )

    branch = trace.branch_anchors[0]
    assert branch.direction is None
    assert branch.switch_target is not None
    assert branch.switch_target.expression == "2"
    assert branch.switch_target.target_line == 5
    assert branch.cfg_status == "selected"
    assert branch.cfg_matched is True
    assert branch.selected_blocks
    region = trace.regions[0]
    assert 6 in region.reachable_lines
    assert 4 not in region.reachable_lines
    assert 8 not in region.reachable_lines
    assert trace.branch_decisions == {
        "target@2": {
            "kind": "switch_case",
            "label": "case 2",
            "expression": "2",
            "target_line": 5,
        }
    }
    bare_target = trace_path_module._event_direction(PathEvent(
        event_kind=EventKind.CONTROL,
        file_path=str(source),
        line_number=2,
        description="case 2:",
    ))
    assert bare_target is not None
    assert bare_target.expression == "2"
    assert bare_target.target_line is None


def test_conditional_expression_creates_true_false_cfg(
    tmp_path: Path,
) -> None:
    source = tmp_path / "ternary.cpp"
    source.write_text(
        "int target(int flag, int left, int right) {\n"
        "  int value = flag ? left : right;\n"
        "  return value;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Logic error",
            bug_file=str(source),
            bug_line=3,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Logic error",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=2,
                description="'?' condition is false",
                branch_condition=False,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=3,
                description="logic error",
            ),
        ],
    )
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        tmp_path,
        code_model=_CodeModel(source),
    )

    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )

    branch = trace.branch_anchors[0]
    assert branch.direction is False
    assert branch.cfg_matched is True
    fragments = trace.regions[0].code_fragments
    assert any("int value = right;" in fragment for fragment in fragments)
    assert not any("int value = left;" in fragment for fragment in fragments)


def test_multiline_condition_anchor_matches_condition_range(
    tmp_path: Path,
) -> None:
    source = tmp_path / "multiline_if.cpp"
    source.write_text(
        "int target(int left, int right) {\n"
        "  if (left > 0 &&\n"
        "      right > 0) {\n"
        "    return 1;\n"
        "  }\n"
        "  return 0;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Logic error",
            bug_file=str(source),
            bug_line=4,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Logic error",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=3,
                description="Taking true branch",
                branch_condition=True,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=4,
                description="logic error",
            ),
        ],
    )
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        tmp_path,
        code_model=_CodeModel(source),
    )

    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )

    branch = trace.branch_anchors[0]
    assert branch.cfg_matched is True
    assert branch.control_block is not None
    assert 4 in trace.regions[0].reachable_lines
    assert 6 not in trace.regions[0].reachable_lines


def test_do_loop_start_anchor_maps_to_bottom_condition(
    tmp_path: Path,
) -> None:
    source = tmp_path / "do_loop.cpp"
    source.write_text(
        "int target(int value) {\n"
        "  do {\n"
        "    value--;\n"
        "  } while (value > 0);\n"
        "  return value;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Logic error",
            bug_file=str(source),
            bug_line=5,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Logic error",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=2,
                description="Loop condition is false. Exiting loop",
                branch_condition=False,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=5,
                description="logic error",
            ),
        ],
    )
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        tmp_path,
        code_model=_CodeModel(source),
    )

    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )

    binding = catalog.binding_for_event(0)
    assert binding is not None
    assert binding.control_sites
    branch = trace.branch_anchors[0]
    assert branch.direction is False
    assert branch.cfg_matched is True
    assert 3 in trace.regions[0].reachable_lines
    assert 5 in trace.regions[0].reachable_lines


def test_reported_line_jump_selects_goto_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "goto.cpp"
    source.write_text(
        "int target(int value) {\n"
        "  if (value)\n"
        "    goto err;\n"
        "  return 0;\n"
        "err:\n"
        "  return 1;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Logic error",
            bug_file=str(source),
            bug_line=6,
            function_name="target",
            path_length=3,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Logic error",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=2,
                description="Taking true branch",
                branch_condition=True,
            ),
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=3,
                description="Control jumps to line 5",
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=6,
                description="logic error",
            ),
        ],
    )
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        tmp_path,
        code_model=_CodeModel(source),
    )

    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )

    jump = next(
        branch for branch in trace.branch_anchors
        if branch.line == 3
    )
    assert jump.direction is None
    assert jump.line_jump_target is not None
    assert jump.line_jump_target.target_line == 5
    assert jump.cfg_status == "selected"
    assert jump.cfg_matched is True
    region = trace.regions[0]
    assert 3 in region.reachable_lines
    assert 5 in region.reachable_lines
    assert 6 in region.reachable_lines
    assert 4 not in region.reachable_lines


def test_conditional_expression_branch_is_reported_as_selected(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target.cpp"
    source.write_text(
        "int target(int flag) {\n"
        "  flag = flag ? 1 : 2;\n"
        "  return flag;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Logic error",
            bug_file=str(source),
            bug_line=3,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Logic error",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=2,
                description="Taking true branch",
                branch_condition=True,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=3,
                description="logic error",
            ),
        ],
    )
    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
    )

    anchor = next(
        anchor for anchor in trace.branch_anchors
        if anchor.line == 2
    )
    assert anchor.cfg_status == "selected"
    assert anchor.cfg_matched
    assert anchor.selected_blocks
    assert anchor.excluded_blocks
    assert trace.branch_coverage["unmatched"] == 0
    assert trace.unknown_branches == 0


def test_overloaded_function_uses_the_report_line_to_select_its_cfg(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target.cpp"
    source.write_text(
        "int target(int flag) {\n"
        "  return flag;\n"
        "}\n"
        "\n"
        "int target(double flag) {\n"
        "  if (flag > 0) {\n"
        "    return 1;\n"
        "  }\n"
        "  return 0;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Logic error",
            bug_file=str(source),
            bug_line=9,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Logic error",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=6,
                description="Taking false branch",
                branch_condition=False,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=9,
                description="logic error",
            ),
        ],
    )
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        tmp_path,
        code_model=_CodeModel(source),
    )
    binding = catalog.binding_for_event(0)
    assert binding is not None
    assert binding.target is not None
    assert binding.target.start_line == 5
    assert binding.target.graph is not None

    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )

    assert len(trace.regions) == 1
    region = trace.regions[0]
    assert region.start_line == 5
    assert region.end_line == 10
    assert trace.branch_anchors[0].cfg_matched
    assert 7 not in region.reachable_lines
    assert 9 in region.reachable_lines


def test_catalog_links_source_line_to_processed_node_and_cfg(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target.cpp"
    source.write_text(
        "int target(int flag) {\n"
        "  assert(flag > 0);\n"
        "  int result = flag + 1;\n"
        "  return result;\n"
        "}\n",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Logic error",
            bug_file=str(source),
            bug_line=4,
            function_name="target",
            path_length=2,
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type="Logic error",
        category="Logic error",
        issue_context="target",
        events=[
            PathEvent(
                event_kind=EventKind.ASSUME,
                file_path=str(source),
                line_number=2,
                description="assertion",
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=4,
                description="logic error",
            ),
        ],
    )

    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        tmp_path,
        code_model=_CodeModel(source),
    )

    binding = catalog.binding_for_event(0)
    assert binding is not None
    assert binding.target is not None
    assert binding.target.raw_function_id
    source_binding = binding.source_bindings[0]
    assert source_binding.source_line == 2
    assert source_binding.raw_function_id == binding.target.raw_function_id
    assert source_binding.graph_node_ids
    assert source_binding.cfg_block_ids
    assert source_binding.preprocessed_lines
    assert "assert" in source_binding.macro_names
    assert any("assert" in text for text in source_binding.configured_texts)


def test_near_line_binding_keeps_matched_cfg_source() -> None:
    source = SourceCFGBinding(
        source_file="/tmp/source.cpp",
        source_line=10,
        configured_function_id="configured",
        raw_function_id="raw",
    )
    matched = SourceCFGBinding(
        source_file="/tmp/source.cpp",
        source_line=9,
        configured_function_id="configured",
        raw_function_id="raw",
        preprocessed_lines=(100,),
        graph_node_ids=("node",),
        cfg_block_ids=(2,),
    )

    merged = _merge_source_bindings((source,), (matched,))

    assert merged == (source, matched)


def test_renderer_keeps_multiline_function_signature() -> None:
    target = FunctionTarget(
        function_id="target",
        qualified_name="target",
        local_file="/tmp/source.cpp",
        start_line=10,
        end_line=15,
        view="configured",
        source_lines=(
            "int target(",
            "    int value)",
            "{",
            "  if (value > 0) {",
            "    return 1;",
            "  }",
        ),
    )
    region = ExecutedCodeRegion(
        file=target.local_file,
        function_name=target.qualified_name,
        function_id=target.function_id,
        start_line=target.start_line,
        end_line=target.end_line,
        reachable_lines=(10, 13, 14),
        pruned_lines=(11, 12, 15),
        code={13: "  if (value > 0) {", 14: "    return 1;"},
        reachable_blocks=(0, 2),
        block_order=(0, 2, 1),
        code_fragments=("value > 0", "return 1;"),
        cfg_matched=True,
    )
    catalog = FunctionCatalog(targets={"target": target})

    rendered = render_trace_execution(
        TraceExecution(
            has_path=True,
            anchors=(),
            branch_anchors=(),
            regions=(region,),
            executed_code={},
            executed_fragments={},
            branch_decisions={},
        ),
        catalog,
    )

    assert "int target(" in rendered
    assert "    int value)" in rendered
    assert "return 1;" in rendered


def test_configured_origin_lines_map_without_raw_counterpart() -> None:
    bindings = _source_cfg_bindings(
        "/tmp/source.cpp",
        "configured",
        (40,),
        None,
        None,
        {},
        [],
    )

    assert bindings[40][0].source_line == 40
    assert bindings[40][0].configured_function_id == "configured"
    assert bindings[40][0].raw_function_id == ""
    assert bindings[40][0].cfg_block_ids == ()


def test_renderer_explains_ambiguous_branches_without_regions() -> None:
    branch = BranchAnchor(
        event_number=7,
        file="/tmp/source.cpp",
        line=52,
        function_name="target",
        function_id="target",
        condition="condition",
        direction=False,
        cfg_status="control_ambiguous",
        candidate_blocks=(2, 3, 9),
        event_kinds=("control",),
    )
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(branch,),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    rendered = render_trace_execution(trace, FunctionCatalog())

    assert "No executable source regions were selected" in rendered
    assert "status=control_ambiguous" in rendered
    assert "candidates=[2, 3, 9]" in rendered
    assert "all successors retained" in rendered


def test_empty_trace_is_explicit_for_location_only_report(tmp_path: Path) -> None:
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="issue",
            bug_file="target.cpp",
            bug_line=1,
            path_evidence="location",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
    )

    trace = build_trace_execution(
        parsed, None, SimpleNamespace(), tmp_path, None,
    )

    assert not trace.has_path
    assert trace.anchors == ()
    assert trace.anchor_coverage["total"] == 0


def test_branch_coalescing_prefers_control_direction_over_assume() -> None:
    assume = BranchAnchor(
        event_number=1,
        file="/tmp/source.cpp",
        line=46,
        function_name="f",
        function_id="fid",
        condition="condition",
        direction=True,
        event_kinds=("assume",),
    )
    control = BranchAnchor(
        event_number=2,
        file="/tmp/source.cpp",
        line=46,
        function_name="f",
        function_id="fid",
        condition="condition",
        direction=False,
        event_kinds=("control",),
    )

    anchors = _coalesce_branch_anchors([assume, control])

    assert len(anchors) == 1
    assert anchors[0].direction is False
    assert anchors[0].event_kinds == ("assume", "control")


def test_bound_branch_coalescing_keeps_complete_compound_condition() -> None:
    complete = BranchAnchor(
        event_number=5,
        file="/tmp/source.cpp",
        line=392,
        function_name="f",
        function_id="fid",
        condition="flag || !verify(ctx, rsv)",
        direction=False,
        event_kinds=("assume", "control"),
        control_block=4,
        cfg_matched=True,
        selected_blocks=(6,),
        excluded_blocks=(5,),
        candidate_blocks=(5, 6),
    )
    fragment = BranchAnchor(
        event_number=4,
        file="/tmp/source.cpp",
        line=393,
        function_name="f",
        function_id="fid",
        condition="verify(ctx, rsv)",
        direction=False,
        event_kinds=("assume",),
        control_block=4,
        cfg_matched=True,
        selected_blocks=(6,),
        excluded_blocks=(5,),
        candidate_blocks=(5, 6),
    )

    anchors = _coalesce_bound_branch_anchors([complete, fragment])

    assert len(anchors) == 1
    assert anchors[0].condition == "flag || !verify(ctx, rsv)"
    assert anchors[0].event_kinds == ("assume", "control")
