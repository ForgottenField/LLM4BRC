"""Tests for the unified constraint IR."""

from __future__ import annotations

from pipeline.execution_constraints import (
    ConstraintRepresentation,
    PathConstraint,
    StateTransition,
)
from pipeline.models import ReportPathAnalysis, Stage5FinalAnalysis
from pipeline.path_constraint_ir import PathConstraintIRSet
from pipeline.semantic_constraints import SemanticConstraintRecovery
from pipeline.semantic_dependencies import BugRelevantSemanticDependencySet
from pipeline.semantic_facts import SemanticFactSet
from pipeline.unified_constraints import build_unified_constraint_ir


def test_unified_ir_projects_path_and_state_atoms() -> None:
    representation = ConstraintRepresentation(
        path_constraints=[
            PathConstraint(
                constraint_id="P1",
                source="report_anchor",
                event_numbers=(1,),
                function_name="f",
                function_id="fn",
                file="src/f.cc",
                line=10,
                node_id="branch",
                control_block=1,
                condition="x > 0",
                operator="==",
                value="true",
                status="resolved",
                enforceable=True,
            ),
        ],
        state_transitions=[
            StateTransition(
                transition_id="S1",
                function_name="f",
                file="src/f.cc",
                line=8,
                node_id="assign",
                block_id=0,
                kind="write",
                subject="x",
                value="1",
                expression="x = 1",
                guard_constraint_ids=("P1",),
            ),
            StateTransition(
                transition_id="S2",
                function_name="f",
                file="src/f.cc",
                line=8,
                node_id="assign",
                block_id=0,
                kind="write",
                subject="x",
                value="1",
                expression="x = 1",
                guard_constraint_ids=("P1",),
            ),
        ],
    )
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(),
        constraints=(),
        prompt_text="",
        dependency_set=BugRelevantSemanticDependencySet(),
    )

    ir = build_unified_constraint_ir(representation, recovery)

    assert ir.counts() == {
        "path_decision": 1,
        "state_effect": 2,
    }
    assert ir.report_path_atom_ids == ("P1", "S1", "S2")
    assert ir.canonical_duplicate_count == 1
    assert ir.canonical_atom_id("S2") == "S1"
    assert ir.atom("P1").modality == "must"
    assert ir.atom("S1").source_atom_ids == ("P1",)


def test_unified_ir_projects_semantic_scope() -> None:
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(),
        constraints=(),
        prompt_text="",
        dependency_set=BugRelevantSemanticDependencySet(),
    )

    ir = build_unified_constraint_ir(
        ConstraintRepresentation(),
        recovery,
    )

    assert ir.atoms == ()
    assert ir.report_path_atom_ids == ()
    assert ir.semantic_atom_ids == ()


def test_stage5_output_serializes_path_precheck_and_selection() -> None:
    report_path = ReportPathAnalysis(
        hard_constraints=[],
        cumulative_state={},
        elapsed_sec=0.0,
        num_hard_constraints=0,
        num_state_bindings=0,
        path_constraint_ir=PathConstraintIRSet(),
        status="sat",
    )
    analysis = Stage5FinalAnalysis(
        verdict="UNKNOWN",
        reason="selection-only",
        report_path_solution=report_path,
    )

    payload = analysis.to_dict()

    assert payload["path_constraint_precheck"]["status"] == "sat"
    assert payload["path_selection"] is None
