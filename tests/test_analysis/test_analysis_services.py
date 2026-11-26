"""Service-layer and legacy-adapter tests."""

from __future__ import annotations

from constraints.report_bundle import (
    ConstraintEffect,
    ConstraintEvidence,
    ConstraintFact,
    GlobalConstraintBundle,
)
from constraints.legacy_adapter import merge_legacy_constraints
from semantic.ir import InvariantScope, SemanticContext


def test_legacy_constraint_adapter_merges_into_semantic_context():
    bundle = GlobalConstraintBundle(
        facts=[ConstraintFact(
            fact_id="F1",
            subject="flag",
            operator="==",
            value="true",
            event_numbers=(1,),
            source_file="/tmp/a.cpp",
            source_line=3,
            provenance="report_explicit",
        )],
        effects=[ConstraintEffect(
            effect_id="S1",
            subject="flag",
            operator="=",
            value="false",
            condition="unconditional",
            source_file="/tmp/a.cpp",
            source_line=2,
            source_text="flag = false;",
        )],
        evidence=[ConstraintEvidence(
            evidence_id="E1",
            kind="report_path",
            source_file="/tmp/a.cpp",
            source_line=3,
            text="Assuming flag",
        )],
    )
    context = SemanticContext(
        report_id="r",
        scope=InvariantScope(kind="report_scope", name="tmp"),
    )

    merged = merge_legacy_constraints(context, bundle)

    assert merged.facts[0].fact_id == "F1"
    assert merged.facts[0].predicate.render() == 'flag == "true"'
    assert merged.effects[0].modality == "must"
    assert merged.evidence[0].evidence_id == "E1"
