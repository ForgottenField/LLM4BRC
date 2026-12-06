"""Critical branch extraction over Stage 2 traces."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from csa_analysis import BugPath, EventKind, PathEvent
from pipeline.call_resolution import CallResolver, TypeInfo
from pipeline.critical_branches import (
    BranchFact,
    DependencyNode,
    FaultVariable,
    _prune_post_sink_branches,
    _stage3_dependency_variables,
    analyze_critical_branches,
)
from pipeline.function_catalog import FunctionCatalog
from pipeline.function_catalog import build_function_catalog
from pipeline.lite_graph import _build_lite_sdg
from pipeline.trace_expansion import expand_trace_execution
from pipeline.trace_path import TraceAnchor, TraceExecution, build_trace_execution
from pipeline.trace_render import render_trace_execution
from report.models import ParsedReport, ReportMetadata
from tree_sitter_backend import TreeSitterBackend
from tree_sitter_backend.project_index import build_project_syntax_index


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


def test_stage3_loop_dependency_variables_come_from_closure() -> None:
    variables = _stage3_dependency_variables(
        (
            FaultVariable(
                name="msg",
                category="null_argument",
                confidence="high",
                evidence="null assignment",
                function_name="recv",
                line=20,
            ),
        ),
        (
            DependencyNode(
                function_name="recv",
                source_file="event.c",
                node_id="d1",
                line=21,
                kind="definition",
                variable="ctx.imsg",
                reason="data_dep",
            ),
            DependencyNode(
                function_name="frame",
                source_file="frame.c",
                node_id="d2",
                line=30,
                kind="definition",
                variable="ctx.ibufmark",
                reason="data_dep",
            ),
        ),
    )

    assert variables == {
        "recv": {"msg", "ctx.imsg"},
        "frame": {"ctx.ibufmark"},
    }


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
            line_number=4,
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
    assert analysis.path_space is not None
    obligation = next(
        branch for branch in analysis.path_space.critical_branches
        if branch.condition == "value > 0"
    )
    assert obligation.true_in_bdef
    assert not obligation.false_in_bdef
    assert obligation.fixed_outcome == "T"
    assert obligation.cover_groups == ()
    assert obligation.coverage_status == "fixed"
    assert analysis.path_space.coverage_obligation_count == 0
    assert analysis.path_space.candidate_pattern_count == 1


def test_stage3_consumes_call_candidate_guards(
    tmp_path: Path,
) -> None:
    source = tmp_path / "call_guard.cpp"
    source.write_text(
        "int helper(int value) { return value + 1; }\n"
        "int target(int mode, int value) {\n"
        "  int result = 0;\n"
        "  if (mode > 0) {\n"
        "    result = helper(value);\n"
        "  }\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=5,
            description="Calling 'helper'",
            callee="helper",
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

    candidate = next(
        call for call in analysis.call_candidates
        if call.callee == "helper"
    )
    assert candidate.status == "accepted"
    assert candidate.execution_certainty == "reported"
    assert candidate.guard_branch_ids
    guard = next(
        branch for branch in analysis.path_branches
        if f"{branch.function_name}::{branch.node_id}"
        in candidate.guard_branch_ids
    )
    assert guard.line == 4
    assert guard.condition == "mode > 0"
    assert guard.execution_certainty == "reported"
    assert "connectivity.call_candidates.guards" in guard.source
    assert analysis.candidate_sources["connectivity_call_guard_branches"] >= 1
    assert (
        analysis.candidate_sources["merged_path_branches"]
        == analysis.path_branch_count
    )


def test_stage3_prunes_call_condition_after_report_sink() -> None:
    branch = BranchFact(
        function_id="caller",
        function_name="TextFormat::Parser::MergeFromString",
        file="src/text_format.cc",
        line=1658,
        end_line=1658,
        node_id="branch-check-size",
        block_id=0,
        condition="CheckParseInputSize(input, error_collector_)",
        direction=None,
        status="unobserved",
    )
    trace = TraceExecution(
        has_path=True,
        anchors=(
            TraceAnchor(
                event_number=1,
                event_kind="call",
                file="src/text_format.cc",
                line=1658,
                description="Calling 'CheckParseInputSize'",
                function_name="TextFormat::Parser::MergeFromString",
            ),
            TraceAnchor(
                event_number=2,
                event_kind="report",
                file="src/text_format.cc",
                line=1609,
                description="Called C++ object pointer is null",
                function_name="google::protobuf::CheckParseInputSize",
            ),
        ),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
        connectivity={
            "anchor_links": ({
                "source_event": 1,
                "target_event": 2,
                "kind": "call_transition",
                "source_function": "TextFormat::Parser::MergeFromString",
                "target_function": "google::protobuf::CheckParseInputSize",
            },),
        },
    )

    pruned = _prune_post_sink_branches(
        (branch,),
        trace,
        FunctionCatalog(),
    )

    assert len(pruned) == 1
    assert pruned[0].reason == "branch_evaluated_after_report_sink"
    assert "report events 2" in pruned[0].detail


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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=6,
            description="Calling 'helper'",
            callee="helper",
        ),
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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=6,
            description="Calling 'helper'",
            callee="helper",
        ),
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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=5,
            description="Calling 'helper'",
            callee="helper",
        ),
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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=6,
            description="Calling 'helper'",
            callee="helper",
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
    helper_branch = next(
        branch for branch in analysis.path_branches
        if branch.function_name == "helper"
    )
    assert helper_branch.condition == "input > 0"
    assert helper_branch.execution_scope == "callee"
    assert helper_branch.execution_certainty in {"must", "reported"}
    assert "connectivity.unknown_branches" in helper_branch.source
    assert analysis.path_space is not None


def test_stage2_expansion_adds_callee_to_complete_trace(
    tmp_path: Path,
) -> None:
    source = tmp_path / "stage2.cpp"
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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=6,
            description="Calling 'helper'",
            callee="helper",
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
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        8,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )

    expansion = expand_trace_execution(
        trace,
        sdg=sdg,
        function_catalog=catalog,
        code_index=index,
        source_root=source.parent,
        max_call_depth=3,
    )

    assert expansion.graph_expansion is not None
    assert [region.function_name for region in expansion.trace.regions] == [
        "target",
        "helper",
    ]
    expanded = expansion.trace.regions[-1]
    assert expanded.discovered_by_call
    assert expanded.caller_function == "target"
    assert expanded.call_line == 6
    assert expansion.trace.graph_expansion is not None
    assert expansion.trace.to_dict()["graph_expansion"]["call_sites"]

    rendered = render_trace_execution(
        expansion.trace,
        catalog,
        include_cfg_fragments=True,
    )
    assert "Interprocedural expansion:" in rendered
    assert "// - target:6 -> helper [internal/expanded;" in rendered
    assert "called from target:6, depth=1" in rendered
    assert "int helper(int input)" in rendered


def test_stage3_consumes_stage2_expansion_without_rebuilding_graphs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "stage2_reuse.cpp"
    source.write_text(
        "int helper(int value) {\n"
        "  return value + 1;\n"
        "}\n"
        "int target(int value) {\n"
        "  int result = helper(value);\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=5,
            description="Calling 'helper'",
            callee="helper",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=6,
            description="Value stored to 'result' is never read",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        6,
        bug_type="Dead store",
        bug_description="Value stored to 'result' is never read",
    )
    expansion = expand_trace_execution(
        trace,
        sdg=sdg,
        function_catalog=catalog,
        code_index=index,
        source_root=source.parent,
    )

    def unexpected_expansion(*args, **kwargs):
        raise AssertionError(
            f"Stage 3 must consume Stage 2 expansion, got {args!r} {kwargs!r}"
        )

    monkeypatch.setattr(
        "pipeline.critical_branches.expand_trace_execution",
        unexpected_expansion,
    )
    analysis = analyze_critical_branches(
        parsed,
        expansion.trace,
        sdg,
        catalog,
        trace_expansion=expansion,
    )

    assert analysis.graph_expansion is expansion.graph_expansion
    assert any(
        region.function_name == "helper"
        for region in analysis.execution_regions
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
            event_kind=EventKind.CALL,
            file_path=str(target),
            line_number=3,
            description="Calling 'helper'",
            callee="helper",
        ),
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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=9,
            description="Calling 'middle'",
            callee="middle",
        ),
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=6,
            description="Calling 'leaf'",
            callee="leaf",
        ),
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
    assert any(
        call.callee == "middle" and call.status == "existing"
        for call in expansion.call_sites
    )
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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=2,
            description="Calling 'std::move'",
            callee="std::move",
        ),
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


def test_stage3_expands_vendored_call_when_source_is_available(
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
            event_kind=EventKind.CALL,
            file_path=str(target),
            line_number=3,
            description="Calling 'vendored'",
            callee="vendored",
        ),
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
    assert call.status in {"expanded", "existing"}
    assert expansion.expanded_functions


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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=6,
            description="Calling 'unrelated'",
            callee="unrelated",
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


def test_call_resolver_handles_temporary_receiver_and_free_function(
    tmp_path: Path,
) -> None:
    source = tmp_path / "temporary_receiver.cpp"
    source.write_text(
        "struct Parser {\n"
        "  Parser();\n"
        "  int Merge(int value);\n"
        "  int MergeFromString(int value);\n"
        "};\n"
        "int checkInput(int value) { return value; }\n"
        "struct TextFormat {\n"
        "  static int Merge(int value);\n"
        "  static int MergeFromString(int value);\n"
        "};\n"
        "Parser::Parser() {}\n"
        "int Parser::Merge(int value) { return checkInput(value); }\n"
        "int Parser::MergeFromString(int value) { return Merge(value); }\n"
        "int TextFormat::Merge(int value) { return Parser().Merge(value); }\n"
        "int TextFormat::MergeFromString(int value) {\n"
        "  return Parser().MergeFromString(value);\n"
        "}\n"
        "int target(int value) { return TextFormat::MergeFromString(value); }\n",
    )
    lines = source.read_text().splitlines()
    target_line = lines.index(
        "int target(int value) { return TextFormat::MergeFromString(value); }"
    ) + 1
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=target_line,
            description="Result of operation is garbage or undefined",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        target_line,
        bug_type="Result of operation is garbage or undefined",
    )
    resolver = CallResolver(index, sdg, source.parent)

    temporary = resolver.resolve(
        caller="TextFormat::MergeFromString",
        callee="Parser().MergeFromString",
        actual_params=("value",),
        call_file=str(source),
        call_line=16,
    )
    free_function = resolver.resolve(
        caller="Parser::Merge",
        callee="checkInput",
        actual_params=("value",),
        call_file=str(source),
        call_line=12,
    )

    assert temporary.receiver_type.base == "Parser"
    assert [
        candidate.function.qualified_name
        for candidate in temporary.candidates
    ] == ["Parser::MergeFromString"]
    assert free_function.receiver_type == TypeInfo()
    assert [
        candidate.function.qualified_name
        for candidate in free_function.candidates
    ] == ["checkInput"]


def test_call_resolver_infers_chained_member_receiver_type(
    tmp_path: Path,
) -> None:
    source = tmp_path / "member_chain.cpp"
    source.write_text(
        "struct ELIST2 {\n"
        "  bool empty() const;\n"
        "};\n"
        "struct ELIST2_ITERATOR {\n"
        "  ELIST2* list;\n"
        "  bool empty();\n"
        "  bool exchange(ELIST2_ITERATOR* other_it);\n"
        "};\n"
        "bool ELIST2::empty() const { return true; }\n"
        "bool ELIST2_ITERATOR::empty() { return false; }\n"
        "bool ELIST2_ITERATOR::exchange(ELIST2_ITERATOR* other_it) {\n"
        "  return list->empty() || other_it->list->empty();\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=12,
            description="reported bug",
        ),
    ]
    parsed, _trace, sdg, _catalog, index = _build_trace_context(
        source,
        events,
        12,
        bug_type="Dead store",
        bug_description="reported bug",
    )
    resolver = CallResolver(index, sdg, source.parent)

    direct = resolver.resolve(
        caller="ELIST2_ITERATOR::exchange",
        callee="list->empty",
        actual_params=(),
        call_file=str(source),
        call_line=12,
    )
    chained = resolver.resolve(
        caller="ELIST2_ITERATOR::exchange",
        callee="other_it->list->empty",
        actual_params=(),
        call_file=str(source),
        call_line=12,
    )

    assert [
        candidate.function.qualified_name
        for candidate in direct.candidates
    ] == ["ELIST2::empty"]
    assert [
        candidate.function.qualified_name
        for candidate in chained.candidates
    ] == ["ELIST2::empty"]


def test_stage2_binds_expanded_call_to_exact_function_id(
    tmp_path: Path,
) -> None:
    source = tmp_path / "exact_expansion.cpp"
    source.write_text(
        "struct Parser {\n"
        "  Parser();\n"
        "  int Merge(int value);\n"
        "  int MergeFromString(int value);\n"
        "};\n"
        "int checkInput(int value) { return value; }\n"
        "struct TextFormat {\n"
        "  static int Merge(int value);\n"
        "  static int MergeFromString(int value);\n"
        "};\n"
        "Parser::Parser() {}\n"
        "int Parser::Merge(int value) { return checkInput(value); }\n"
        "int Parser::MergeFromString(int value) { return Merge(value); }\n"
        "int TextFormat::Merge(int value) { return Parser().Merge(value); }\n"
        "int TextFormat::MergeFromString(int value) {\n"
        "  return Parser().MergeFromString(value);\n"
        "}\n"
        "int target(int value) { return TextFormat::MergeFromString(value); }\n",
    )
    lines = source.read_text().splitlines()
    target_line = lines.index(
        "int target(int value) { return TextFormat::MergeFromString(value); }"
    ) + 1
    events = [
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=target_line,
            description="Calling 'TextFormat::MergeFromString'",
            callee="TextFormat::MergeFromString",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=target_line,
            description="Result of operation is garbage or undefined",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        target_line,
        bug_type="Result of operation is garbage or undefined",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
        max_call_depth=4,
    )

    expansion = analysis.graph_expansion
    assert expansion is not None
    by_callee = {call.callee: call for call in expansion.call_sites}
    call = by_callee["TextFormat::MergeFromString"]
    assert call.resolved_function == "TextFormat::MergeFromString"
    assert call.status == "expanded"
    assert any(
        region.caller_function == "target"
        and region.function_name == "TextFormat::MergeFromString"
        for region in analysis.execution_regions
    )


def test_strict_trace_stops_at_terminal_report(
    tmp_path: Path,
) -> None:
    source = tmp_path / "strict_trace.cpp"
    source.write_text(
        "int checked(int value) {\n"
        "  if (value > 0) {\n"
        "    return -1;\n"
        "  }\n"
        "  return 1;\n"
        "}\n"
        "int after(int value) { return value + 1; }\n"
        "int target(int value) {\n"
        "  int result = checked(value);\n"
        "  int later = after(value);\n"
        "  return result + later;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=9,
            description="Calling 'checked'",
            callee="checked",
        ),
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
            description="reported bug",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        3,
        bug_type="Dead store",
        bug_description="reported bug",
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
    assert not any(
        call.callee == "after"
        for call in expansion.call_sites
    )
    assert {
        region.function_name
        for region in analysis.execution_regions
    } == {"target", "checked"}
    assert {
        (branch.function_name, branch.line)
        for branch in analysis.path_branches
    } == {("checked", 2)}


def test_call_refs_recover_nested_same_line_calls(
    tmp_path: Path,
) -> None:
    source = tmp_path / "nested_calls.cpp"
    source.write_text(
        "struct ELIST2 {\n"
        "  bool empty() const;\n"
        "};\n"
        "struct ELIST2_ITERATOR {\n"
        "  ELIST2* list;\n"
        "  bool empty();\n"
        "  bool exchange(ELIST2_ITERATOR* other_it);\n"
        "};\n"
        "bool ELIST2::empty() const { return true; }\n"
        "bool ELIST2_ITERATOR::empty() { return false; }\n"
        "bool ELIST2_ITERATOR::exchange(ELIST2_ITERATOR* other_it) {\n"
        "  return list->empty() || other_it->list->empty();\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=12,
            description="Calling 'ELIST2::empty'",
            callee="ELIST2::empty",
        ),
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=12,
            description="Calling 'ELIST2::empty'",
            callee="ELIST2::empty",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=13,
            description="reported bug",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        13,
        bug_type="Dead store",
        bug_description="reported bug",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
    )

    calls = [
        call for call in analysis.graph_expansion.call_sites
        if call.callee in {"list->empty", "other_it->list->empty"}
    ]
    assert {call.callee for call in calls} == {
        "list->empty",
        "other_it->list->empty",
    }
    assert {
        call.resolved_function
        for call in calls
    } == {"ELIST2::empty"}


def test_obvious_libc_call_precedes_project_same_name(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    source = root / "target.cpp"
    source.write_text(
        "void* memset(void* value, int, unsigned long);\n"
        "void target(char* buffer) {\n"
        "  memset(buffer, 0, 4);\n"
        "}\n",
    )
    fake = root / "unrelated.cpp"
    fake.write_text(
        "void* memset(void* value, int, unsigned long) { return value; }\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=3,
            description="Calling 'memset'",
            callee="memset",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=4,
            description="reported bug",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        4,
        bug_type="Dead store",
        bug_description="reported bug",
    )
    project = build_project_syntax_index(root)
    expansion = expand_trace_execution(
        trace,
        sdg=sdg,
        function_catalog=catalog,
        code_index=index,
        source_root=root,
        project_index=project.index,
    )

    call = next(
        item for item in expansion.graph_expansion.call_sites
        if item.callee == "memset"
    )
    assert call.kind == "external"
    assert call.status == "external_skipped"
    assert not call.resolved_function


def test_true_branch_prunes_unresolved_false_branch_call(
    tmp_path: Path,
) -> None:
    source = tmp_path / "false_branch_call.cpp"
    source.write_text(
        "int unresolved_call(int value);\n"
        "int reachable_call(int value) { return value + 1; }\n"
        "int target(int cond, int value) {\n"
        "  int result = 0;\n"
        "  if (cond > 0) {\n"
        "    result = reachable_call(value);\n"
        "  } else {\n"
        "    result = unresolved_call(value);\n"
        "  }\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=6,
            description="Calling 'reachable_call'",
            callee="reachable_call",
        ),
        PathEvent(
            event_kind=EventKind.CONTROL,
            file_path=str(source),
            line_number=5,
            description="Taking true branch",
            branch_condition=True,
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=10,
            description="reported bug",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        10,
        bug_type="Dead store",
        bug_description="reported bug",
    )

    analysis = analyze_critical_branches(
        parsed,
        trace,
        sdg,
        catalog,
        code_index=index,
        source_root=source.parent,
    )

    branch = trace.branch_anchors[0]
    assert branch.selected_blocks
    assert branch.excluded_blocks
    assert not any(
        call.callee == "unresolved_call"
        for call in analysis.graph_expansion.call_sites
    )
    assert any(
        call.callee == "reachable_call"
        and call.status == "expanded"
        for call in analysis.graph_expansion.call_sites
    )
    assert not any(
        region.function_name == "unresolved_call"
        for region in analysis.execution_regions
    )


def test_trace_connectivity_records_links_and_uncertain_calls(
    tmp_path: Path,
) -> None:
    source = tmp_path / "connectivity.cpp"
    source.write_text(
        "int unresolved_call(int value);\n"
        "int after(int value);\n"
        "int target(int cond) {\n"
        "  if (cond > 0) {\n"
        "    return unresolved_call(1);\n"
        "  }\n"
        "  return after(1);\n"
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
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=5,
            description="Calling 'unresolved_call'",
            callee="unresolved_call",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=5,
            description="reported bug",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        5,
        bug_type="Dead store",
        bug_description="reported bug",
    )

    expansion = expand_trace_execution(
        trace,
        sdg=sdg,
        function_catalog=catalog,
        code_index=index,
        source_root=source.parent,
    )

    connectivity = expansion.trace.connectivity
    assert connectivity is not None
    assert len(connectivity["anchor_links"]) == 2
    assert all(
        link["status"] in {
            "same_block",
            "connected",
            "connected_with_unknown_branches",
        }
        for link in connectivity["anchor_links"]
    )
    assert any(
        call["callee"] == "unresolved_call"
        for call in connectivity["uncertain_calls"]
    )
    candidates = expansion.candidate_analysis["call_candidates"]
    assert any(
        item["callee"] == "unresolved_call"
        and item["status"] == "accepted"
        for item in candidates
    )
    assert any(
        item["callee"] == "after"
        and item["status"] == "rejected"
        for item in candidates
    )
    assert expansion.trace.to_dict()["connectivity"] == connectivity


def test_unknown_branch_calls_are_conditional_not_expanded(
    tmp_path: Path,
) -> None:
    source = tmp_path / "conditional_calls.cpp"
    source.write_text(
        "int alpha(int value) { return value + 1; }\n"
        "int beta(int value) { return value + 2; }\n"
        "int target(int cond, int value) {\n"
        "  if (cond) alpha(value); else beta(value);\n"
        "  return 0;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=5,
            description="reported bug",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        5,
        bug_type="Dead store",
        bug_description="reported bug",
    )

    expansion = expand_trace_execution(
        trace,
        sdg=sdg,
        function_catalog=catalog,
        code_index=index,
        source_root=source.parent,
    )

    candidates = expansion.candidate_analysis["call_candidates"]
    assert {
        (item["callee"], item["execution_certainty"])
        for item in candidates
    } == {
        ("alpha", "may"),
        ("beta", "may"),
    }
    assert not [
        region for region in expansion.trace.regions
        if region.discovered_by_call
    ]
    assert {
        item["callee"]
        for item in expansion.trace.connectivity["uncertain_calls"]
        if item["uncertainty"] == "conditional_execution"
    } == {"alpha", "beta"}


def test_callee_internal_unknown_branch_is_promoted_to_connectivity(
    tmp_path: Path,
) -> None:
    source = tmp_path / "callee_branch.cpp"
    source.write_text(
        "int alpha(int value) {\n"
        "  if (value > 0) return 1;\n"
        "  return 2;\n"
        "}\n"
        "int target(int value) {\n"
        "  int result = alpha(value);\n"
        "  return result;\n"
        "}\n",
    )
    events = [
        PathEvent(
            event_kind=EventKind.CALL,
            file_path=str(source),
            line_number=6,
            description="Calling 'alpha'",
            callee="alpha",
        ),
        PathEvent(
            event_kind=EventKind.REPORT,
            file_path=str(source),
            line_number=7,
            description="reported bug",
        ),
    ]
    parsed, trace, sdg, catalog, index = _build_trace_context(
        source,
        events,
        7,
        bug_type="Dead store",
        bug_description="reported bug",
    )

    expansion = expand_trace_execution(
        trace,
        sdg=sdg,
        function_catalog=catalog,
        code_index=index,
        source_root=source.parent,
    )

    unknown = expansion.trace.connectivity["unknown_branches"]
    assert any(
        item["function_name"] == "alpha"
        and item["execution_scope"] == "callee"
        and item["caller_function"] == "target"
        and item["call_line"] == 6
        and item["inherited_execution_certainty"] == "reported"
        for item in unknown
    )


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
    assert not expansion.expanded_functions
    call = next(
        call for call in expansion.call_sites
        if call.callee == "object->run"
    )
    assert call.resolution_strategy == "member_virtual_cha"
    assert call.status == "unresolved"
    assert set(call.resolved_candidates) == {
        "Base::run", "ChildA::run", "ChildB::run",
    }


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
