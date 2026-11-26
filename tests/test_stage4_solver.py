"""Global Stage 4 constraint-sequence solver tests."""

from __future__ import annotations

import json
from pathlib import Path

from pipeline import stage4_solver as stage4_module
from pipeline.execution_constraints import (
    ConstraintConflict,
    ConstraintRepresentation,
    ConstraintSequenceStep,
    PathConstraint,
    StateTransition,
)
from pipeline.stage4_solver import Stage4ConstraintSolver
from pipeline.stage1_7 import _stage4_is_decisive
from report.models import ParsedReport, ReportMetadata
from validation.entry_state import EntryStateFinding


def _parsed() -> ParsedReport:
    return ParsedReport(
        metadata=ReportMetadata(
            bug_type="Dead store",
            bug_file="target.cpp",
            bug_line=8,
            function_name="target",
        ),
        path_events=[],
        source_snippets={},
        raw_html_path="report.html",
    )


def test_stage4_loop_write_makes_pointer_contradiction_non_decisive() -> None:
    from types import SimpleNamespace

    stage4 = SimpleNamespace(
        status="unsat",
        report_contradictions=[],
        entry_finding=None,
        contradictions=({
            "subject": "pindexWalk",
            "basis_ids": ["P12", "F13"],
        },),
        constraint_solution=SimpleNamespace(bundle={
            "facts": [
                {"fact_id": "P12", "event_numbers": [36]},
                {"fact_id": "F13", "event_numbers": [41]},
            ],
            "state_bindings": {
                "state:L2108": "pindexWalk = pindexWalk->pprev",
            },
        }),
    )

    assert _stage4_is_decisive(stage4) is False


def _representation(
    *,
    conflict: bool = False,
) -> ConstraintRepresentation:
    path = PathConstraint(
        constraint_id="P1",
        source="report_anchor",
        event_numbers=(1,),
        function_name="target",
        function_id="fn",
        file="target.cpp",
        line=3,
        node_id="n1",
        control_block=0,
        condition="flag",
        operator="==",
        value="false",
        status="resolved",
        enforceable=True,
        region_index=0,
    )
    state = StateTransition(
        transition_id="S1",
        function_name="target",
        file="target.cpp",
        line=4,
        node_id="n2",
        block_id=1,
        kind="write",
        subject="x",
        value="2",
        expression="x = 2;",
        guard_constraint_ids=("P1",),
        branch_induced=True,
        region_index=0,
    )
    representation = ConstraintRepresentation(
        path_constraints=[path],
        state_transitions=[state],
        sequence=[
            ConstraintSequenceStep(
                sequence_index=1,
                step_id="P1",
                kind="path_constraint",
                function_name="target",
                file="target.cpp",
                line=3,
                description="not (flag)",
                region_index=0,
                call_depth=0,
                report_event_number=1,
            ),
            ConstraintSequenceStep(
                sequence_index=2,
                step_id="S1",
                kind="state_transition",
                function_name="target",
                file="target.cpp",
                line=4,
                description="x = 2 when P1",
                region_index=0,
                call_depth=0,
            ),
        ],
        sequence_complete=True,
    )
    if conflict:
        representation.conflicts.append(ConstraintConflict(
            subject="target@3:n1",
            constraint_ids=("P1", "P2"),
            values=("true", "false"),
            reason="opposite directions",
        ))
    return representation


class _Analyzer:
    _provider = object()
    _global_constraint_bundle = None
    _global_constraint_solution = None

    def __init__(self, payload):
        self.payloads = list(payload) if isinstance(payload, list) else None
        self.payload = None if self.payloads is not None else payload
        self.call_index = 0
        self.prompts: list[str] = []

    def _call_llm(self, system_prompt, prompt, max_tokens=None):
        del system_prompt, max_tokens
        self.prompts.append(prompt)
        if self.payloads is None:
            payload = self.payload
        else:
            payload = self.payloads[min(self.call_index, len(self.payloads) - 1)]
            self.call_index += 1
        return json.dumps(payload)

    @staticmethod
    def _parse_json_response(raw, context):
        del context
        return json.loads(raw)


def test_deterministic_conflict_does_not_call_llm() -> None:
    analyzer = _Analyzer({"status": "sat"})
    solver = Stage4ConstraintSolver(analyzer, _parsed(), ".")

    result = solver.solve(_representation(conflict=True))

    assert result.status == "unsat"
    assert result.deterministic
    assert analyzer.prompts == []


def test_same_variable_disjunction_exhaustion_is_unsat() -> None:
    representation = _representation()
    representation.path_constraints = [
        PathConstraint(
            constraint_id=f"P{index}",
            source="report_anchor",
            event_numbers=(index,),
            function_name="target",
            function_id="fn",
            file="target.cpp",
            line=line,
            node_id=f"n{index}",
            control_block=index,
            condition=condition,
            operator="==",
            value=value,
            status="resolved",
            enforceable=True,
            region_index=0,
            formula=condition_formula,
        )
        for index, (line, condition, value, condition_formula) in enumerate(
            (
                (
                    10,
                    'h == "a" || h == "b"',
                    "true",
                    {
                        "op": "or",
                        "args": [
                            {
                                "op": "eq",
                                "args": [
                                    {"op": "symbol", "name": "h"},
                                    {"op": "const", "value": "a"},
                                ],
                            },
                            {
                                "op": "eq",
                                "args": [
                                    {"op": "symbol", "name": "h"},
                                    {"op": "const", "value": "b"},
                                ],
                            },
                        ],
                    },
                ),
                (
                    11,
                    'h != "a"',
                    "true",
                    {
                        "op": "ne",
                        "args": [
                            {"op": "symbol", "name": "h"},
                            {"op": "const", "value": "a"},
                        ],
                    },
                ),
                (
                    12,
                    'h != "b"',
                    "true",
                    {
                        "op": "ne",
                        "args": [
                            {"op": "symbol", "name": "h"},
                            {"op": "const", "value": "b"},
                        ],
                    },
                ),
            ),
            1,
        )
    ]

    contradiction = Stage4ConstraintSolver._simple_path_conflict(
        representation
    )

    assert contradiction is not None
    assert "every candidate is excluded" in contradiction["reason"]


def test_report_path_contradiction_is_solved_in_stage4(
    tmp_path: Path,
) -> None:
    source = tmp_path / "target.cpp"
    source.write_text(
        "void target(int h) {\n"
        '  if (h == 7) { return; }\n'
        '  if (h == 7) { return; }\n'
        "}\n",
        encoding="utf-8",
    )
    representation = _representation()
    representation.path_constraints = [
        PathConstraint(
            constraint_id="P1",
            source="report_anchor",
            event_numbers=(1,),
            function_name="target",
            function_id="fn",
            file=str(source),
            line=2,
            node_id="n1",
            control_block=0,
            condition="h == 7",
            operator="==",
            value="false",
            status="resolved",
            enforceable=True,
            region_index=0,
        ),
        PathConstraint(
            constraint_id="P2",
            source="report_anchor",
            event_numbers=(2,),
            function_name="target",
            function_id="fn",
            file=str(source),
            line=3,
            node_id="n2",
            control_block=1,
            condition="h == 7",
            operator="==",
            value="true",
            status="resolved",
            enforceable=True,
            region_index=0,
        ),
    ]
    analyzer = _Analyzer({"status": "sat"})
    solver = Stage4ConstraintSolver(
        analyzer,
        _parsed(),
        tmp_path,
    )

    result = solver.solve(representation)

    assert result.status == "unsat"
    assert result.deterministic
    assert result.report_contradictions
    assert analyzer.prompts == []


def test_entry_state_finding_is_solved_in_stage4(
    monkeypatch,
) -> None:
    finding = EntryStateFinding(
        function="SimpleAtob",
        file="numbers.cc",
        parameter="out",
        guard_macro="ABSL_RAW_CHECK",
        guard_condition="out != nullptr",
        guard_line=109,
        guard_source="ABSL_RAW_CHECK(out != nullptr, ...)",
        guard_semantics="abort",
        assumption_event_number=1,
        branch_event_number=3,
        deref_line=113,
        bug_type="Dereference of null pointer",
        call_sites=0,
    )
    monkeypatch.setattr(
        stage4_module,
        "detect_fabricated_entry_state",
        lambda *args, **kwargs: finding,
    )
    analyzer = _Analyzer({"status": "sat"})
    solver = Stage4ConstraintSolver(analyzer, _parsed(), ".")

    result = solver.solve(_representation())

    assert result.status == "unsat"
    assert result.deterministic
    assert result.entry_finding is finding
    assert analyzer.prompts == []


def test_llm_receives_sequence_and_validates_unsat_citations() -> None:
    analyzer = _Analyzer({
        "status": "unsat",
        "contradictions": [{
            "subject": "x",
            "values": ["1", "2"],
            "basis_ids": ["P1", "S1"],
            "reason": "state contradicts the branch",
        }],
        "derived_facts": [],
        "missing_information": [],
        "resolved_constraint_ids": ["P1", "S1"],
        "reason": "inconsistent",
    })
    solver = Stage4ConstraintSolver(analyzer, _parsed(), ".")

    result = solver.solve(
        _representation(),
        project_constraints="field 'x' initial_value '1' (confidence: high)",
    )

    assert result.status == "unsat"
    assert result.vote_consensus == "unsat-majority"
    assert result.vote_counts == {"sat": 0, "unsat": 3, "unknown": 0}
    assert len(result.votes) == 3
    assert result.contradictions[0]["basis_ids"] == ["P1", "S1"]
    assert "P1" in analyzer.prompts[0]
    assert "S1" in analyzer.prompts[0]
    assert "Rendered Execution Trace" in analyzer.prompts[0]
    assert "Report-Mandatory Path Conditions" in analyzer.prompts[0]


def test_unsupported_unsat_downgrades_to_unknown() -> None:
    analyzer = _Analyzer({
        "status": "unsat",
        "contradictions": [{
            "subject": "x",
            "values": ["1", "2"],
            "basis_ids": ["invented"],
            "reason": "unsupported",
        }],
    })
    solver = Stage4ConstraintSolver(analyzer, _parsed(), ".")

    result = solver.solve(_representation())

    assert result.status == "unknown"


def test_unsat_requires_strict_vote_majority() -> None:
    unsat = {
        "status": "unsat",
        "contradictions": [{
            "subject": "x",
            "values": ["1", "2"],
            "basis_ids": ["P1", "S1"],
            "reason": "state contradicts the branch",
        }],
        "derived_facts": [],
        "missing_information": [],
        "resolved_constraint_ids": ["P1", "S1"],
        "reason": "inconsistent",
    }
    unknown = {
        "status": "unknown",
        "contradictions": [],
        "derived_facts": [],
        "missing_information": ["missing semantic fact"],
        "reason": "insufficient evidence",
    }
    solver = Stage4ConstraintSolver(
        _Analyzer([unsat, unknown, unknown]),
        _parsed(),
        ".",
    )

    result = solver.solve(_representation())

    assert result.status == "unknown"
    assert result.vote_consensus == "no-majority"
    assert result.vote_counts == {"sat": 0, "unsat": 1, "unknown": 2}


def test_unsat_majority_aggregates_reason_and_contradictions() -> None:
    unsat = {
        "status": "unsat",
        "contradictions": [{
            "subject": "x",
            "values": ["1", "2"],
            "basis_ids": ["P1", "S1"],
            "reason": "state contradicts the branch",
        }],
        "derived_facts": [],
        "missing_information": [],
        "resolved_constraint_ids": ["P1", "S1"],
        "reason": "inconsistent",
    }
    sat = {
        "status": "sat",
        "contradictions": [],
        "derived_facts": [],
        "missing_information": [],
        "reason": "feasible",
    }
    solver = Stage4ConstraintSolver(
        _Analyzer([unsat, unsat, sat]),
        _parsed(),
        ".",
    )

    result = solver.solve(_representation())

    assert result.status == "unsat"
    assert result.vote_counts == {"sat": 1, "unsat": 2, "unknown": 0}
    assert "2/3" in result.reason
    assert result.contradictions
