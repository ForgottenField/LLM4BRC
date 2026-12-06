"""Tests for backward caller-guard reachability discovery."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from pipeline.backward_reachability import trace_backward_entry_guards
from pipeline.execution_constraints import build_path_constraint_ir
from pipeline.trace_path import TraceAnchor, TraceExecution
from pipeline.trace_render import render_trace_execution
from tree_sitter_backend.models import CallRef, CodeIndex, FunctionInfo


def _fixture(tmp_path: Path) -> tuple[Path, CodeIndex]:
    source = tmp_path / "source.cc"
    source.write_text(
        "\n".join((
            "bool ready(int value) { return value > 0; }",
            "void target() {}",
            "void caller(int value) {",
            "  if (ready(value)) {",
            "    target();",
            "  }",
            "}",
            "void unguarded_caller() {",
            "  target();",
            "}",
            "",
        )),
        encoding="utf-8",
    )
    ready = FunctionInfo(
        function_id="ready",
        name="ready",
        qualified_name="ready",
        file=str(source),
        start_line=1,
        end_line=1,
        parameters=("value",),
    )
    target = FunctionInfo(
        function_id="target",
        name="target",
        qualified_name="target",
        file=str(source),
        start_line=2,
        end_line=2,
    )
    caller = FunctionInfo(
        function_id="caller",
        name="caller",
        qualified_name="caller",
        file=str(source),
        start_line=3,
        end_line=7,
        parameters=("value",),
    )
    unguarded = FunctionInfo(
        function_id="unguarded",
        name="unguarded_caller",
        qualified_name="unguarded_caller",
        file=str(source),
        start_line=8,
        end_line=10,
    )
    index = CodeIndex(
        root=tmp_path,
        functions={
            ready.function_id: ready,
            target.function_id: target,
            caller.function_id: caller,
            unguarded.function_id: unguarded,
        },
        calls=[
            CallRef(
                caller="caller",
                callee="target",
                file=str(source),
                line=5,
                argument_count=0,
            ),
            CallRef(
                caller="unguarded_caller",
                callee="target",
                file=str(source),
                line=9,
                argument_count=0,
            ),
        ],
    )
    return source, index


def test_backward_reachability_finds_enclosing_entry_guard(
    tmp_path: Path,
) -> None:
    source, index = _fixture(tmp_path)
    trace = SimpleNamespace(
        anchors=(
            TraceAnchor(
                event_number=1,
                event_kind="call",
                file=str(source),
                local_file=str(source),
                line=5,
                description="Calling target",
                callee="target",
                function_name="caller",
            ),
        ),
        regions=(),
    )

    result = trace_backward_entry_guards(
        trace,
        index,
        source_root=tmp_path,
    )

    assert len(result.callers) == 2
    guarded = next(
        item for item in result.callers
        if item.caller_function == "caller"
    )
    assert guarded.call_line == 5
    assert [guard.condition for guard in guarded.guards] == [
        "ready(value)"
    ]
    assert result.entry_preconditions[0]["condition"] == "ready(value)"
    assert result.entry_preconditions[0]["supporting_sources"][0][
        "function"
    ] == "ready"
    assert result.entry_preconditions[0]["root_function"] == "target"


def test_backward_entry_guard_becomes_path_constraint() -> None:
    trace = SimpleNamespace(
        branch_anchors=(),
        regions=(),
        connectivity={
            "backward_reachability": {
                "entry_preconditions": ({
                    "constraint_id": "BR1",
                    "source": "backward_call_guard",
                    "root_function": "target",
                    "caller_function": "caller",
                    "file": "source.cc",
                    "line": 3,
                    "call_line": 4,
                    "condition": "ready",
                    "truth": True,
                    "confidence": "high",
                    "reason": "caller guard is required",
                },),
            },
        },
    )

    result = build_path_constraint_ir(trace)

    assert len(result.entry_preconditions) == 1
    constraint = next(
        item for item in result.path_constraints
        if item.source == "backward_call_guard"
    )
    assert constraint.condition == "ready"
    assert constraint.enforceable is True
    assert "caller:4 -> target requires ready == true" in result.render()


def test_backward_entry_guard_is_rendered_in_execution_trace() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
        connectivity={
            "backward_reachability": {
                "entry_preconditions": ({
                    "root_function": "target",
                    "caller_function": "caller",
                    "call_line": 4,
                    "line": 3,
                    "condition": "ready",
                    "confidence": "high",
                },),
            },
        },
    )

    rendered = render_trace_execution(trace, SimpleNamespace(
        target=lambda function_id: None,
    ))

    assert "Backward reachability entry guards" in rendered
    assert "caller:4 -> target requires (ready)" in rendered
