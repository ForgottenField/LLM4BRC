"""Service-layer and legacy-adapter tests."""

from __future__ import annotations

import json

from constraints.report_bundle import (
    ConstraintEffect,
    ConstraintEvidence,
    ConstraintFact,
    GlobalConstraintBundle,
)
from constraints.legacy_adapter import merge_legacy_constraints
from report.models import ParsedReport, ReportMetadata
from services import GlobalConstraintService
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


def test_global_constraint_service_isolates_llm_call(tmp_path):
    source = tmp_path / "sample.c"
    source.write_text(
        "int flag = 0;\n"
        "void f(void) {\n"
        "  if (flag) {}\n"
        "}\n",
        encoding="utf-8",
    )
    parsed = ParsedReport(
        metadata=ReportMetadata(
            bug_type="garbage value",
            bug_file=str(source),
            bug_line=3,
            function_name="f",
            qualifier={"CSA": "flag may be garbage"},
            path_evidence="trace",
        ),
        source_snippets={},
        raw_html_path=str(tmp_path / "report.html"),
        path_events=[{
            "path_number": 1,
            "event_kind": "event",
            "description": "Assuming field 'flag' is true",
            "line_number": 3,
            "file_path": str(source),
        }],
    )
    calls: list[str] = []

    def llm_call(system_prompt, prompt, max_tokens=None):
        calls.append(prompt)
        return json.dumps({
            "status": "unknown",
            "derived_facts": [],
            "contradictions": [],
            "missing_information": ["test"],
            "reason": "",
        })

    service = GlobalConstraintService(
        source_root=str(tmp_path),
        sdg_provider=lambda: None,
        llm_call=llm_call,
        json_parser=lambda raw, context: json.loads(raw),
    )
    result = service.analyze(parsed)

    assert result.bundle.facts
    assert result.solution["status"] == "unknown"
    assert calls
