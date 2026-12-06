"""Tests for the trace-derived Stage 4 constraint representation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from csa_analysis import BugPath, EventKind, PathEvent
from pipeline.critical_branches import CriticalBranchAnalysis
from pipeline.execution_constraints import (
    ConstraintSequenceStep,
    PathConstraint,
    StateTransition,
    _anchor_assumption_condition,
    _annotate_ssa_versions,
    _find_conflicts,
    build_constraint_representation,
)
from pipeline.function_catalog import build_function_catalog
from pipeline.lite_graph import _build_lite_sdg
from pipeline.trace_path import (
    BranchAnchor,
    ExecutedCodeRegion,
    LineJumpTarget,
    SwitchTarget,
    TraceExecution,
    build_trace_execution,
)
from report.models import ParsedReport, ReportMetadata
from tree_sitter_backend import TreeSitterBackend


class _CodeModel:
    def __init__(self, source: Path) -> None:
        self.source = source

    def resolve_strong(self, reported: str):
        return self.source if Path(reported).name == self.source.name else None

    def lines(self, path: Path):
        del path
        return self.source.read_text(encoding="utf-8").splitlines()


def _ssa_constraint(
    constraint_id: str,
    line: int,
    condition: str,
) -> PathConstraint:
    return PathConstraint(
        constraint_id=constraint_id,
        source="report_anchor",
        event_numbers=(line,),
        function_name="target",
        function_id="fn",
        file="target.cpp",
        line=line,
        node_id=f"n{line}",
        control_block=line,
        condition=condition,
        operator="==",
        value="true",
        status="resolved",
        enforceable=True,
        region_index=0,
        invocation_id="target@region0:<root>@0",
    )


def _ssa_sequence(
    *items: PathConstraint | StateTransition,
) -> list[ConstraintSequenceStep]:
    result = []
    for index, item in enumerate(items, 1):
        is_constraint = isinstance(item, PathConstraint)
        result.append(ConstraintSequenceStep(
            sequence_index=index,
            step_id=(
                item.constraint_id
                if is_constraint else item.transition_id
            ),
            kind=(
                "path_constraint" if is_constraint
                else "state_transition"
            ),
            function_name=item.function_name,
            file=item.file,
            line=item.line,
            description=item.render(),
            region_index=item.region_index,
            call_depth=item.call_depth,
        ))
    return result


def test_ssa_versions_change_across_call_boundaries() -> None:
    first = _ssa_constraint("P1", 5, "fd.val < 0")
    call = StateTransition(
        transition_id="S1",
        function_name="target",
        file="target.cpp",
        line=8,
        node_id="call",
        block_id=1,
        kind="call",
        subject="call:init",
        value="init()",
        expression="init();",
        region_index=0,
        invocation_id="target@region0:<root>@0",
    )
    second = _ssa_constraint("P2", 12, "fd.val < 0")

    constraints, _ = _annotate_ssa_versions(
        (first, second),
        (call,),
        _ssa_sequence(first, call, second),
    )

    first_version = dict(constraints[0].symbol_versions)["fd.val"]
    second_version = dict(constraints[1].symbol_versions)["fd.val"]
    assert first_version != second_version
    assert constraints[0].versioned_condition != (
        constraints[1].versioned_condition
    )


def test_call_assignment_creates_post_call_ssa_version() -> None:
    first = _ssa_constraint("P1", 5, "slot == UINT8_MAX")
    call = StateTransition(
        transition_id="S1",
        function_name="target",
        file="target.cpp",
        line=8,
        node_id="call",
        block_id=1,
        kind="call",
        subject="slot",
        value="slot = get_placement(err, size)",
        expression="slot = get_placement(err, size);",
        region_index=0,
        invocation_id="target@region0:<root>@0",
    )
    second = _ssa_constraint("P2", 12, "slot == UINT8_MAX")

    constraints, transitions = _annotate_ssa_versions(
        (first, second),
        (call,),
        _ssa_sequence(first, call, second),
    )

    first_version = dict(constraints[0].symbol_versions)["slot"]
    second_version = dict(constraints[1].symbol_versions)["slot"]
    assert first_version != second_version
    assert transitions[0].pre_state == first_version
    assert transitions[0].post_state == second_version


def test_pointer_assume_event_binds_the_base_pointer() -> None:
    anchor = BranchAnchor(
        event_number=2,
        file="src/f.cc",
        line=190,
        function_name="C::C",
        function_id="fn",
        condition="c_arg_ != nullptr && c_arg_->context != nullptr",
        direction=None,
        description="← Assuming pointer value is null →",
        event_kinds=("assume",),
    )

    assert _anchor_assumption_condition(anchor) == "!c_arg_"


def test_quoted_boolean_assume_event_binds_the_named_field() -> None:
    anchor = BranchAnchor(
        event_number=3,
        file="src/f.cc",
        line=1484,
        function_name="TessBaseAPI::GetBoxText",
        function_id="fn",
        condition="!recognition_done_ && Recognize(nullptr) < 0",
        direction=None,
        description="← Assuming field 'recognition_done_' is true →",
        event_kinds=("assume",),
    )

    assert _anchor_assumption_condition(anchor) == "recognition_done_"


def test_ssa_parent_write_invalidates_nested_field_version() -> None:
    first = _ssa_constraint("P1", 5, "(*err)->arena_size > 0")
    write = StateTransition(
        transition_id="S1",
        function_name="target",
        file="target.cpp",
        line=8,
        node_id="write",
        block_id=1,
        kind="write",
        subject="err",
        value="replacement",
        expression="err = replacement;",
        region_index=0,
        invocation_id="target@region0:<root>@0",
    )
    second = _ssa_constraint("P2", 12, "(*err)->arena_size > 0")

    constraints, transitions = _annotate_ssa_versions(
        (first, second),
        (write,),
        _ssa_sequence(first, write, second),
    )

    first_version = dict(constraints[0].symbol_versions)[
        "(*err)->arena_size"
    ]
    second_version = dict(constraints[1].symbol_versions)[
        "(*err)->arena_size"
    ]
    assert first_version == "*err.arena_size#0@g0"
    assert second_version == "err#1@g0"
    assert transitions[0].pre_state
    assert transitions[0].post_state == second_version


def test_write_through_pointer_under_null_guard_is_bug_effect() -> None:
    null_check = _ssa_constraint("P1", 5, "!pVal")
    write = StateTransition(
        transition_id="S1",
        function_name="target",
        file="target.cpp",
        line=8,
        node_id="write",
        block_id=1,
        kind="write",
        subject="pVal.db.errCode",
        value="21",
        expression="pVal->db->errCode = 21;",
        region_index=0,
        invocation_id="target@region0:<root>@0",
    )

    constraints, transitions = _annotate_ssa_versions(
        (null_check,),
        (write,),
        _ssa_sequence(null_check, write),
    )

    assert dict(constraints[0].null_symbols)["pVal"] is True
    assert transitions[0].null_dereference
    assert transitions[0].null_pointer == "pVal"
    assert transitions[0].null_pointer_version == "pVal#0@g0"


def test_same_source_branch_in_distinct_ssa_versions_has_no_conflict() -> None:
    first = replace(
        _ssa_constraint("P1", 5, "flag"),
        symbol_versions=(("flag", "flag#0@g0"),),
    )
    second = replace(
        _ssa_constraint("P2", 5, "flag"),
        value="false",
        symbol_versions=(("flag", "flag#1@g1"),),
    )

    assert _find_conflicts((first, second)) == []


def test_trace_constraints_capture_direction_and_branch_state(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target.cpp"
    source.write_text(
        "int target(int flag) {\n"
        "  int x = 0;\n"
        "  if (flag) {\n"
        "    x = 1;\n"
        "  } else {\n"
        "    x = 2;\n"
        "  }\n"
        "  if (x > 0) {\n"
        "    return x;\n"
        "  }\n"
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Dead store",
            bug_file=str(source),
            bug_line=9,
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
                event_kind=EventKind.CONTROL,
                file_path=str(source),
                line_number=8,
                description="Taking true branch",
                branch_condition=True,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=9,
                description="dead store",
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

    representation = build_constraint_representation(
        trace,
        sdg=sdg,
        function_catalog=catalog,
    )

    assert len(representation.path_constraints) == 2
    constraints = {
        item.condition: item for item in representation.path_constraints
    }
    assert constraints["flag"].value == "false"
    assert constraints["x > 0"].value == "true"
    assert all(item.enforceable for item in constraints.values())
    assert representation.hard_constraints() == [
        "flag == false",
        "x > 0",
    ]

    branch_state = [
        item for item in representation.state_transitions
        if item.branch_induced
    ]
    assert any(
        item.subject == "x"
        and item.value == "2"
        and constraints["flag"].constraint_id
        in item.guard_constraint_ids
        for item in branch_state
    )
    assert not any(
        item.subject == "x" and item.value == "1"
        for item in representation.state_transitions
    )
    x_definition = next(
        item for item in representation.state_transitions
        if item.subject == "x" and item.value == "2"
    )
    assert any(
        relation.source_id == constraints["x > 0"].constraint_id
        and relation.target_id == x_definition.transition_id
        and relation.kind == "depends_on_state"
        for relation in representation.relations
    )
    sequence_ids = [item.step_id for item in representation.sequence]
    assert representation.sequence_complete
    assert sequence_ids.index(
        constraints["flag"].constraint_id
    ) < sequence_ids.index(x_definition.transition_id)
    assert sequence_ids.index(
        x_definition.transition_id
    ) < sequence_ids.index(constraints["x > 0"].constraint_id)
    assert any(
        relation.kind == "precedes"
        for relation in representation.relations
    )
    assert representation.cumulative_state()[
        "branch:target@L3"
    ] == "not (flag)"


def test_conflicting_and_undirected_anchor_constraints() -> None:
    common = {
        "file": "target.cpp",
        "line": 7,
        "function_name": "target",
        "function_id": "fn",
        "condition": "flag",
        "event_kinds": ("control",),
        "cfg_status": "selected",
        "control_block": 1,
        "cfg_matched": True,
    }
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(
            BranchAnchor(event_number=1, direction=True, **common),
            BranchAnchor(event_number=2, direction=False, **common),
            BranchAnchor(
                event_number=3,
                direction=None,
                **{
                    **common,
                    "line": 9,
                    "cfg_status": "undirected",
                    "cfg_matched": False,
                },
            ),
        ),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    representation = build_constraint_representation(trace)

    assert len(representation.path_constraints) == 3
    assert len(representation.enforceable_path_constraints()) == 2
    assert len(representation.conflicts) == 1
    assert set(representation.conflicts[0].values) == {"true", "false"}


def test_switch_and_line_jump_anchors_share_representation() -> None:
    base = {
        "file": "target.cpp",
        "function_name": "target",
        "function_id": "fn",
        "condition": "mode",
        "event_kinds": ("control",),
        "cfg_status": "selected",
        "control_block": 1,
        "cfg_matched": True,
    }
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(
            BranchAnchor(
                event_number=1,
                line=5,
                direction=None,
                switch_target=SwitchTarget(
                    label="case 2:",
                    expression="mode",
                    target_line=9,
                ),
                **base,
            ),
            BranchAnchor(
                event_number=2,
                line=11,
                direction=None,
                line_jump_target=LineJumpTarget(target_line=17),
                **base,
            ),
        ),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    representation = build_constraint_representation(trace)

    assert [
        (item.operator, item.value)
        for item in representation.path_constraints
    ] == [
        ("switch", "case 2:"),
        ("jump", "17"),
    ]
    assert all(
        item.enforceable for item in representation.path_constraints
    )


def test_sequence_places_callee_constraints_before_caller_continuation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cross.cpp"
    source.write_text(
        "int helper(int value) {\n"
        "  int result = value + 1;\n"
        "  return result;\n"
        "}\n"
        "int target(int flag) {\n"
        "  int x = 0;\n"
        "  if (flag) {\n"
        "    x = helper(2);\n"
        "  } else {\n"
        "    x = 3;\n"
        "  }\n"
        "  return x;\n"
        "}\n",
        encoding="utf-8",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="Dead store",
            bug_file=str(source),
            bug_line=12,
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
                line_number=7,
                description="Taking true branch",
                branch_condition=True,
            ),
            PathEvent(
                event_kind=EventKind.REPORT,
                file_path=str(source),
                line_number=12,
                description="dead store",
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
    helper_info = next(
        function for function in index.functions.values()
        if function.qualified_name.endswith("helper")
    )
    helper_target = catalog.register_function(helper_info, index, sdg)
    trace = build_trace_execution(
        parsed,
        bug_path,
        sdg,
        tmp_path,
        _CodeModel(source),
        lite_graph=SimpleNamespace(index=index),
        function_catalog=catalog,
    )
    helper_graph = helper_target.graph
    assert helper_graph is not None
    helper_region = ExecutedCodeRegion(
        file=str(source),
        function_name=helper_target.pdg_function_name,
        function_id=helper_target.function_id,
        start_line=helper_target.start_line,
        end_line=helper_target.end_line,
        reachable_lines=tuple(sorted({
            node.line for node in helper_graph.nodes if node.line > 0
        })),
        pruned_lines=(),
        code={},
        reachable_blocks=tuple(
            block.block_id for block in helper_graph.basic_blocks
        ),
        block_order=tuple(
            block.block_id for block in helper_graph.basic_blocks
        ),
        cfg_matched=True,
        discovered_by_call=True,
        caller_function="target",
        call_line=8,
        call_depth=1,
        branch_interpretation="expanded_all_successors",
    )
    trace = replace(
        trace,
        regions=(*trace.regions, helper_region),
    )
    analysis = CriticalBranchAnalysis(
        bug_type="Dead store",
        fault_variables=(),
        path_branches=(),
        critical_branches=(),
        dependency_only_branches=(),
        dependency_nodes=(),
        dependency_functions=(),
        input_variables=(),
        execution_regions=trace.regions,
    )

    representation = build_constraint_representation(
        trace,
        critical_analysis=analysis,
        sdg=sdg,
        function_catalog=catalog,
    )

    sequence = representation.sequence
    helper_steps = [
        index for index, step in enumerate(sequence)
        if step.function_name == helper_target.pdg_function_name
    ]
    caller_return = next(
        index for index, step in enumerate(sequence)
        if (
            step.function_name == "target"
            and step.line == 12
        )
    )
    assert representation.sequence_complete
    assert helper_steps
    assert max(helper_steps) < caller_return
    assert any(
        relation.kind == "calls" for relation in representation.relations
    )
    assert any(
        relation.kind == "returns_to"
        for relation in representation.relations
    )
