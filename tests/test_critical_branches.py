"""Critical branch extraction over Stage 2 traces."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from csa_analysis import BugPath, EventKind, PathEvent
from pipeline.call_resolution import CallResolver
from pipeline.critical_branches import analyze_critical_branches
from pipeline.function_catalog import build_function_catalog
from pipeline.lite_graph import _build_lite_sdg
from pipeline.trace_path import build_trace_execution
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


def _build_trace_context(
    source: Path,
    events: list[PathEvent],
    bug_line: int,
    *,
    bug_type: str = "Dead store",
    bug_description: str = "",
    index_sources: list[Path] | None = None,
):
    index = TreeSitterBackend().build_index(
        index_sources or [source],
        source.parent,
    )
    sdg = _build_lite_sdg(index)
    model = _CodeModel(source)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type=bug_type,
            bug_description=bug_description,
            bug_file=str(source),
            bug_line=bug_line,
            function_name="target",
            path_length=len(events),
            path_evidence="trace",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path=str(source.parent / "report.html"),
    )
    bug_path = BugPath(
        path_id="p1",
        bug_type=bug_type,
        category="Logic error",
        issue_context="target",
        events=events,
    )
    catalog = build_function_catalog(
        parsed,
        bug_path,
        index,
        sdg,
        source.parent,
        code_model=model,
    )
    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        source.parent,
        model,
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )
    return parsed, trace, sdg, catalog, index


def _build_trace(*args, **kwargs):
    return _build_trace_context(*args, **kwargs)[:4]


def test_path_branch_count_exceeds_critical_branch_count(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target.cpp"
    source.write_text(
        "int target(int mode, int value) {\n"
        "  int result = 0;\n"
        "  if (mode > 0) {\n"
        "    int unrelated = 1;\n"
        "  }\n"
        "  if (value > 0) {\n"
        "    result = 1;\n"
        "  }\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(source),
            line_number=3,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(source),
            line_number=6,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=9,
            description="Value stored to 'result' is never read",
        ),
    ]

    parsed, trace, sdg, catalog = _build_trace(source, events, 9)
    analysis = analyze_critical_branches(
        parsed, trace, sdg, catalog,
    )

    assert [variable.name for variable in analysis.fault_variables] == [
        "result",
    ]
    assert analysis.path_branch_count == 2
    assert analysis.critical_branch_count == 1
    assert analysis.critical_branches[0].condition == "value > 0"
    assert analysis.dependency_only_branch_count == 0


def test_critical_closure_crosses_call_parameters(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cross.cpp"
    source.write_text(
        "int helper(int input) {\n"
        "  if (input > 0) return 1;\n"
        "  return 0;\n"
        "}\n"
        "int target(int value) {\n"
        "  int result = helper(value);\n"
        "  if (result > 0) {\n"
        "    return result;\n"
        "  }\n"
        "  return 0;\n"
        "}\n",
    )
    events = [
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
            line_number=7,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=8,
            description="Value stored to 'result' is never read",
        ),
    ]

    parsed, trace, sdg, catalog = _build_trace(source, events, 8)
    analysis = analyze_critical_branches(
        parsed, trace, sdg, catalog,
    )

    assert analysis.path_branch_count == 2
    assert analysis.critical_branch_count == 2
    assert {
        branch.condition for branch in analysis.critical_branches
    } == {"input > 0", "result > 0"}
    assert {
        branch.function_name for branch in analysis.critical_branches
    } == {"helper", "target"}


def test_null_dereference_uses_only_the_reported_pointer(
    tmp_path: Path,
) -> None:
    source = tmp_path / "null.cpp"
    source.write_text(
        "int read(int* t, int index, bool enabled) {\n"
        "  if (enabled) return t[index];\n"
        "  return 0;\n"
        "}\n",
    )
    events = [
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
            line_number=2,
            description="Array access (via field 't') is null",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        2,
        bug_type="Dereference of null pointer",
        bug_description="Array access (via field 't') is null",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == ["t"]
    assert analysis.path_branch_count == 1
    assert analysis.critical_branch_count == 1
    assert analysis.critical_branches[0].condition == "enabled"


def test_pointer_member_write_seeds_fault_variable_branch(
    tmp_path: Path,
) -> None:
    source = tmp_path / "pointer_write.cpp"
    source.write_text(
        "struct Wrapper { int initialized; };\n"
        "void target(Wrapper* wrapper) {\n"
        "  if (wrapper == 0) return;\n"
        "  wrapper->initialized = 0;\n"
        "}\n",
    )
    events = [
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
            description=(
                "Access to field 'initialized' results in a dereference "
                "of a null pointer (loaded from variable 'wrapper')"
            ),
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        4,
        bug_type="Dereference of null pointer",
        bug_description=(
            "Access to field 'initialized' results in a dereference "
            "of a null pointer (loaded from variable 'wrapper')"
        ),
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == [
        "initialized",
        "wrapper",
    ]
    assert analysis.path_branch_count == 1
    assert analysis.critical_branch_count == 1
    assert analysis.critical_branches[0].condition == "wrapper == 0"


def test_lambda_anchor_uses_enclosing_function_graph(
    tmp_path: Path,
) -> None:
    source = tmp_path / "lambda.cpp"
    source.write_text(
        "int target(int value) {\n"
        "  int result = 0;\n"
        "  auto update = [&]() {\n"
        "    if (value > 0) result = value;\n"
        "  };\n"
        "  update();\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(source),
            line_number=4,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=4,
            description="Assigned value is garbage or undefined",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        4,
        bug_type="Assigned value is garbage or undefined",
        bug_description="Assigned value is garbage or undefined",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert analysis.fault_variables
    assert analysis.dependency_nodes
    assert analysis.path_branch_count == 1
    assert analysis.critical_branch_count == 1


def test_uninitialized_argument_reads_multiline_call(
    tmp_path: Path,
) -> None:
    source = tmp_path / "format.cpp"
    source.write_text(
        "const char* format(int count, const char* first) {\n"
        "  return print(count,\n"
        "               first);\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=2,
            description="2nd function call argument is an uninitialized value",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        2,
        bug_type="Uninitialized argument value",
        bug_description=(
            "2nd function call argument is an uninitialized value"
        ),
    )

    variables = {
        variable.name
        for variable in analyze_critical_branches(
            parsed, trace, sdg, catalog,
        ).fault_variables
    }

    assert variables == {"first"}


def test_nonnull_argument_skips_control_parentheses(
    tmp_path: Path,
) -> None:
    source = tmp_path / "nonnull.cpp"
    source.write_text(
        "void copy(void* dst, const void* src) {\n"
        "  if (!memcpy(dst, src, 1)) return;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=2,
            description=(
                "Null pointer passed to 2nd parameter expecting 'nonnull'"
            ),
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        2,
        bug_type="Argument with 'nonnull' attribute passed null",
        bug_description=(
            "Null pointer passed to 2nd parameter expecting 'nonnull'"
        ),
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == ["src"]


def test_null_store_event_supplies_missing_report_variable(
    tmp_path: Path,
) -> None:
    source = tmp_path / "null_store.cpp"
    source.write_text(
        "void write(char* target) {\n"
        "  *target++ = '$';\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.EVENT,
            file_path=str(source),
            line_number=2,
            description="Null pointer value stored to 'target'",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=2,
            description="Dereference of null pointer",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        2,
        bug_type="Dereference of null pointer",
        bug_description="Dereference of null pointer",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == [
        "target",
    ]


def test_garbage_operand_uses_the_reported_side(
    tmp_path: Path,
) -> None:
    source = tmp_path / "operand.cpp"
    source.write_text(
        "int extend(const char* p) {\n"
        "  int l = 0;\n"
        "  return (l & 0xff) ^ *p++;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=3,
            description="The right operand of '^' is a garbage value",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        3,
        bug_type="Result of operation is garbage or undefined",
        bug_description="The right operand of '^' is a garbage value",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == ["p"]


def test_double_free_uses_the_freed_argument(tmp_path: Path) -> None:
    source = tmp_path / "double_free.cpp"
    source.write_text(
        "void target(char* buffer) {\n"
        "  free(buffer);\n"
        "  free(buffer);\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=3,
            description="Attempting to free an already freed memory",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        3,
        bug_type="Double free",
        bug_description="Attempting to free an already freed memory",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == [
        "buffer",
    ]


def test_out_of_bounds_uses_the_array_receiver(tmp_path: Path) -> None:
    source = tmp_path / "bounds.cpp"
    source.write_text(
        "int target(int* values, int index) {\n"
        "  return values[index];\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=2,
            description="Out-of-bound array access",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        2,
        bug_type="Out-of-bound array access",
        bug_description="Out-of-bound array access",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == [
        "values",
    ]


def test_branch_garbage_uses_the_condition_variable(tmp_path: Path) -> None:
    source = tmp_path / "condition.cpp"
    source.write_text(
        "void target(bool should_stop) {\n"
        "  if (should_stop) return;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=2,
            description="Branch condition evaluates to a garbage value",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        2,
        bug_type="Branch condition evaluates to a garbage value",
        bug_description="Branch condition evaluates to a garbage value",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == [
        "should_stop",
    ]


def test_called_object_uses_the_arrow_receiver(tmp_path: Path) -> None:
    source = tmp_path / "called_object.cpp"
    source.write_text(
        "struct Obj { int value; };\n"
        "int target(Obj* object) {\n"
        "  return object->value;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=3,
            description="Called C++ object pointer is null",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        3,
        bug_type="Called C++ object pointer is null",
        bug_description="Called C++ object pointer is null",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == [
        "object",
    ]


def test_memory_leak_uses_the_allocation_target(tmp_path: Path) -> None:
    source = tmp_path / "leak.cpp"
    source.write_text(
        "void* target() {\n"
        "  void* buffer = malloc(4);\n"
        "  return buffer;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.EVENT,
            file_path=str(source),
            line_number=2,
            description="Memory is allocated",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=3,
            description="Potential memory leak",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        3,
        bug_type="Memory leak",
        bug_description="Potential memory leak",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == [
        "buffer",
    ]


def test_assigned_garbage_uses_the_assignment_target(tmp_path: Path) -> None:
    source = tmp_path / "assigned.cpp"
    source.write_text(
        "void target(int source) {\n"
        "  int result = 0;\n"
        "  result = source;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=3,
            description="Assigned value is garbage or undefined",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        3,
        bug_type="Assigned value is garbage or undefined",
        bug_description="Assigned value is garbage or undefined",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    assert [variable.name for variable in analysis.fault_variables] == [
        "result",
    ]


def test_null_call_result_is_preserved_without_a_named_variable(
    tmp_path: Path,
) -> None:
    source = tmp_path / "null_call.cpp"
    source.write_text(
        "struct Obj { int value; };\n"
        "Obj* get();\n"
        "int target(bool flag) {\n"
        "  return flag ? get()->value : 0;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=4,
            description="Forming reference to null pointer",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        4,
        bug_type="Dereference of null pointer",
        bug_description="Forming reference to null pointer",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    variable = analysis.fault_variables[0]
    assert variable.name == "get()"
    assert variable.kind == "call_result"


def test_temporary_allocation_is_preserved_without_a_named_variable(
    tmp_path: Path,
) -> None:
    source = tmp_path / "temporary_alloc.cpp"
    source.write_text(
        "void* target() {\n"
        "  return new int;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.EVENT,
            file_path=str(source),
            line_number=2,
            description="Memory is allocated",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=2,
            description="Potential memory leak",
        ),
    ]
    parsed, trace, sdg, catalog = _build_trace(
        source,
        events,
        2,
        bug_type="Memory leak",
        bug_description="Potential memory leak",
    )

    analysis = analyze_critical_branches(parsed, trace, sdg, catalog)

    variable = analysis.fault_variables[0]
    assert variable.name == "new int"
    assert variable.kind == "allocation"


def test_stage3_expands_local_callee_missing_execution_region(
    tmp_path: Path,
) -> None:
    source = tmp_path / "local.cpp"
    source.write_text(
        "int helper(int input) {\n"
        "  if (input > 0) return 1;\n"
        "  return 0;\n"
        "}\n"
        "int target(int value) {\n"
        "  int result = helper(value);\n"
        "  if (result > 0) return result;\n"
        "  return 0;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(source),
            line_number=7,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=8,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        8,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
        max_call_depth=3,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    assert {
        function.function_name
        for function in expansion.expanded_functions
    } == {"helper"}
    assert any(
        call.callee == "helper" and call.status == "expanded"
        for call in expansion.call_sites
    )
    assert any(
        branch.function_name == "helper"
        and branch.status == "expanded"
        for branch in analysis.path_branches
    )


def test_stage3_parses_cross_file_internal_callee(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.cpp"
    helper = tmp_path / "helper.cpp"
    target.write_text(
        "int helper(int value);\n"
        "int target(int value) {\n"
        "  int result = helper(value);\n"
        "  if (result > 0) return result;\n"
        "  return 0;\n"
        "}\n",
    )
    helper.write_text(
        "int helper(int value) {\n"
        "  if (value > 0) return value;\n"
        "  return 0;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(target),
            line_number=4,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(target),
            line_number=5,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        target,
        events,
        5,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=tmp_path,
        max_call_depth=3,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    call = next(
        call for call in expansion.call_sites
        if call.callee == "helper"
    )
    assert call.kind == "internal"
    assert call.status == "expanded"
    assert Path(call.resolved_file).name == "helper.cpp"


def test_stage3_call_depth_limit_marks_expansion_truncated(
    tmp_path: Path,
) -> None:
    source = tmp_path / "depth.cpp"
    source.write_text(
        "int leaf(int value) {\n"
        "  if (value > 0) return value;\n"
        "  return 0;\n"
        "}\n"
        "int middle(int value) {\n"
        "  return leaf(value);\n"
        "}\n"
        "int target(int value) {\n"
        "  int result = middle(value);\n"
        "  if (result > 0) return result;\n"
        "  return 0;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(source),
            line_number=10,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=11,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        11,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
        max_call_depth=1,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    assert expansion.truncated
    assert {
        function.function_name
        for function in expansion.expanded_functions
    } == {"middle"}
    assert any(
        call.callee == "leaf" and call.status == "depth_limited"
        for call in expansion.call_sites
    )


def test_stage3_labels_external_call(tmp_path: Path) -> None:
    source = tmp_path / "external.cpp"
    source.write_text(
        "int target(int value) {\n"
        "  int result = std::move(value);\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=3,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        3,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    assert any(
        call.callee.endswith("std::move") and call.kind == "external"
        for call in expansion.call_sites
    )


def test_stage3_labels_vendored_call_without_expanding_it(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.cpp"
    vendored = tmp_path / "third_party" / "vendored.cpp"
    vendored.parent.mkdir()
    target.write_text(
        "int vendored(int value);\n"
        "int target(int value) {\n"
        "  int result = vendored(value);\n"
        "  return result;\n"
        "}\n",
    )
    vendored.write_text(
        "int vendored(int value) {\n"
        "  return value + 1;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(target),
            line_number=4,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        target,
        events,
        4,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=tmp_path,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    call = next(
        call for call in expansion.call_sites
        if call.callee == "vendored"
    )
    assert call.kind == "vendored"
    assert call.status == "vendored_skipped"
    assert not expansion.expanded_functions


def test_trace_calls_are_expanded_before_dependency_closure(
    tmp_path: Path,
) -> None:
    source = tmp_path / "all_calls.cpp"
    source.write_text(
        "int unrelated(int value) {\n"
        "  return value + 1;\n"
        "}\n"
        "int target(int value) {\n"
        "  int result = value;\n"
        "  if (value > 0) unrelated(value);\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(source),
            line_number=6,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=7,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        7,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    assert {
        function.function_name
        for function in expansion.expanded_functions
    } == {"unrelated"}
    assert any(
        call.callee == "unrelated" and call.status == "expanded"
        for call in expansion.call_sites
    )


def test_call_resolver_uses_actual_types_to_select_overload(
    tmp_path: Path,
) -> None:
    source = tmp_path / "overload.cpp"
    source.write_text(
        "int choose(int value) { return value; }\n"
        "int choose(double value) { return (int)value; }\n"
        "int target(double value) {\n"
        "  int result = choose(value);\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=4,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        4,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )
    resolver = CallResolver(index, sdg, source.parent)

    resolution = resolver.resolve(
        caller="target",
        callee="choose",
        actual_params=("value",),
        call_file=str(source),
        call_line=4,
    )

    assert len(resolution.candidates) == 1
    assert resolution.candidates[0].function.start_line == 2
    assert "arg:+4.0" in resolution.candidates[0].reasons


def test_call_resolver_uses_receiver_type_for_member_method(
    tmp_path: Path,
) -> None:
    source = tmp_path / "member.cpp"
    source.write_text(
        "struct A { int run(int value); };\n"
        "int A::run(int value) { return value; }\n"
        "struct B { int run(int value); };\n"
        "int B::run(int value) { return value; }\n"
        "int target(B& object) { return object.run(1); }\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=5,
            description="Result of operation is garbage or undefined",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        5,
        bug_type="Result of operation is garbage or undefined",
        bug_description="Result of operation is garbage or undefined",
    )
    resolver = CallResolver(index, sdg, source.parent)

    resolution = resolver.resolve(
        caller="target",
        callee="object.run",
        actual_params=("1",),
        call_file=str(source),
        call_line=5,
    )

    assert [
        candidate.function.qualified_name
        for candidate in resolution.candidates
    ] == ["B::run"]


def test_call_resolver_uses_implicit_this_receiver(
    tmp_path: Path,
) -> None:
    source = tmp_path / "implicit_this.cpp"
    source.write_text(
        "struct Other { int run(int value); };\n"
        "int Other::run(int value) { return value; }\n"
        "struct Current { int run(int value); int target(int value); };\n"
        "int Current::run(int value) { return value + 1; }\n"
        "int Current::target(int value) { return run(value); }\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=5,
            description="Result of operation is garbage or undefined",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        5,
        bug_type="Result of operation is garbage or undefined",
        bug_description="Result of operation is garbage or undefined",
    )
    resolver = CallResolver(index, sdg, source.parent)

    resolution = resolver.resolve(
        caller="Current::target",
        callee="run",
        actual_params=("value",),
        call_file=str(source),
        call_line=5,
    )

    assert [
        candidate.function.qualified_name
        for candidate in resolution.candidates
    ] == ["Current::run"]


def test_call_resolver_cha_expands_virtual_overrides(
    tmp_path: Path,
) -> None:
    source = tmp_path / "virtual.cpp"
    source.write_text(
        "class Base { public: virtual int run(int value); };\n"
        "class ChildA : public Base { public: int run(int value) override; };\n"
        "class ChildB : public Base { public: int run(int value) override; };\n"
        "int Base::run(int value) { return value; }\n"
        "int ChildA::run(int value) { return value + 1; }\n"
        "int ChildB::run(int value) { return value + 2; }\n"
        "int target(Base* object) { return object->run(1); }\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=7,
            description="Called C++ object pointer is null",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        7,
        bug_type="Called C++ object pointer is null",
        bug_description="Called C++ object pointer is null",
    )
    resolver = CallResolver(index, sdg, source.parent)

    resolution = resolver.resolve(
        caller="target",
        callee="object->run",
        actual_params=("1",),
        call_file=str(source),
        call_line=7,
    )

    assert {
        candidate.function.qualified_name
        for candidate in resolution.candidates
    } == {"Base::run", "ChildA::run", "ChildB::run"}
    assert resolution.strategy == "member_virtual_cha"


def test_call_resolver_tracks_function_pointer_alias(
    tmp_path: Path,
) -> None:
    source = tmp_path / "function_pointer.cpp"
    source.write_text(
        "int add(int value) { return value + 1; }\n"
        "int sub(int value) { return value - 1; }\n"
        "int target(int value) {\n"
        "  int (*operation)(int) = &add;\n"
        "  return operation(value);\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=5,
            description="Result of operation is garbage or undefined",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        5,
        bug_type="Result of operation is garbage or undefined",
        bug_description="Result of operation is garbage or undefined",
    )
    resolver = CallResolver(index, sdg, source.parent)

    resolution = resolver.resolve(
        caller="target",
        callee="operation",
        actual_params=("value",),
        call_file=str(source),
        call_line=5,
    )

    assert [
        candidate.function.qualified_name
        for candidate in resolution.candidates
    ] == ["add"]
    assert resolution.strategy == "function_pointer_alias"


def test_call_resolver_tracks_member_function_pointer_alias(
    tmp_path: Path,
) -> None:
    source = tmp_path / "member_pointer.cpp"
    source.write_text(
        "class Base { public: virtual int run(int value); };\n"
        "class Child : public Base { public: int run(int value) override; };\n"
        "int Base::run(int value) { return value; }\n"
        "int Child::run(int value) { return value + 1; }\n"
        "int target(Base* object) {\n"
        "  int (Base::*operation)(int) = &Base::run;\n"
        "  return (object->*operation)(1);\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=7,
            description="Called C++ object pointer is null",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        7,
        bug_type="Called C++ object pointer is null",
        bug_description="Called C++ object pointer is null",
    )
    resolver = CallResolver(index, sdg, source.parent)

    resolution = resolver.resolve(
        caller="target",
        callee="(object->*operation)",
        actual_params=("1",),
        call_file=str(source),
        call_line=7,
    )

    assert {
        candidate.function.qualified_name
        for candidate in resolution.candidates
    } == {"Base::run", "Child::run"}
    assert resolution.strategy == "member_pointer_alias"


def test_stage3_expands_all_virtual_cha_candidates(
    tmp_path: Path,
) -> None:
    source = tmp_path / "virtual_expand.cpp"
    source.write_text(
        "class Base { public: virtual int run(int value); };\n"
        "class ChildA : public Base { public: int run(int value) override; };\n"
        "class ChildB : public Base { public: int run(int value) override; };\n"
        "int Base::run(int value) { return value; }\n"
        "int ChildA::run(int value) { return value + 1; }\n"
        "int ChildB::run(int value) { return value + 2; }\n"
        "int target(Base* object) { return object->run(1); }\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=7,
            description="Called C++ object pointer is null",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        7,
        bug_type="Called C++ object pointer is null",
        bug_description="Called C++ object pointer is null",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    assert {
        function.function_name
        for function in expansion.expanded_functions
    } == {"Base::run", "ChildA::run", "ChildB::run"}
    call = next(
        call for call in expansion.call_sites
        if call.callee == "object->run"
    )
    assert call.resolution_strategy == "member_virtual_cha"


def test_stage3_recovers_multiline_call_arguments_for_resolution(
    tmp_path: Path,
) -> None:
    source = tmp_path / "multiline.cpp"
    source.write_text(
        "int helper(int first, int second) {\n"
        "  return first + second;\n"
        "}\n"
        "int target(int value) {\n"
        "  int result = helper(value,\n"
        "                       1);\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=7,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        7,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    call = next(
        call for call in expansion.call_sites
        if call.callee == "helper"
    )
    assert call.status == "expanded"
    assert call.actual_params == ("value", "1")


def test_call_resolver_tracks_function_pointer_field_alias(
    tmp_path: Path,
) -> None:
    source = tmp_path / "field_pointer.cpp"
    source.write_text(
        "struct Operations { int (*operation)(int); };\n"
        "int add(int value) { return value + 1; }\n"
        "int target(int value) {\n"
        "  Operations operations;\n"
        "  operations.operation = &add;\n"
        "  return operations.operation(value);\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=6,
            description="Result of operation is garbage or undefined",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        6,
        bug_type="Result of operation is garbage or undefined",
        bug_description="Result of operation is garbage or undefined",
    )
    resolver = CallResolver(index, sdg, source.parent)

    resolution = resolver.resolve(
        caller="target",
        callee="operations.operation",
        actual_params=("value",),
        call_file=str(source),
        call_line=6,
    )

    assert [
        candidate.function.qualified_name
        for candidate in resolution.candidates
    ] == ["add"]
    assert resolution.strategy == "function_pointer_alias"


def test_call_resolver_marks_standard_library_member_call_external(
    tmp_path: Path,
) -> None:
    source = tmp_path / "standard_library.cpp"
    source.write_text(
        "unsigned long target(const std::string& value) {\n"
        "  return value.size();\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=2,
            description="Result of operation is garbage or undefined",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        2,
        bug_type="Result of operation is garbage or undefined",
        bug_description="Result of operation is garbage or undefined",
    )
    resolver = CallResolver(index, sdg, source.parent)

    resolution = resolver.resolve(
        caller="target",
        callee="value.size",
        actual_params=(),
        call_file=str(source),
        call_line=2,
    )

    assert resolution.strategy == "standard_library"
    assert not resolution.candidates
