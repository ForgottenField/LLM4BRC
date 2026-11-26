"""Tests for LLM candidate semantic facts and fact lowering."""

from __future__ import annotations

import json
from types import SimpleNamespace

from pipeline.semantic_constraints import SemanticConstraintRecovery
from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
    SemanticDependencyVariable,
)
from pipeline.semantic_fact_llm import recover_llm_semantic_facts
from pipeline.semantic_facts import SemanticFactSet


class _Analyzer:
    _provider = object()

    def _call_llm(self, system_prompt, prompt, max_tokens=None):
        del system_prompt, prompt, max_tokens
        return json.dumps({
            "facts": [{
                "kind": "call_contract",
                "subject": "free",
                "predicate": "free(p) releases p",
                "condition": "",
                "payload": {
                    "callee": "free",
                    "post_state": "released",
                },
                "evidence_refs": ["C1"],
                "reasoning": "The unresolved free call releases p.",
            }],
        })

    @staticmethod
    def _parse_json_response(raw, context):
        del context
        return json.loads(raw)


def test_llm_candidate_becomes_constraint_with_provenance() -> None:
    parsed = SimpleNamespace(
        metadata=SimpleNamespace(
            function_name="main_fn",
            bug_type="Dereference of null pointer",
            bug_file="src/main.cc",
            bug_line=40,
        ),
    )
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(),
        constraints=(),
        prompt_text="",
        dependency_set=BugRelevantSemanticDependencySet(
            variables=(
                SemanticDependencyVariable(
                    variable="p",
                    functions=("main_fn",),
                ),
            ),
            unresolved_calls=({
                "caller": "main_fn",
                "callee": "free",
                "file": "free(p)",
                "line": 30,
                "reason": "callee is not in the SDG",
            },),
        ),
    )

    candidates = recover_llm_semantic_facts(
        _Analyzer(),
        parsed,
        recovery,
    )
    enriched = recovery.with_additional_facts(candidates)

    assert len(candidates) == 1
    assert candidates[0].provenance == "llm_candidate"
    normalized_candidates = enriched.fact_set.candidate_facts()
    assert len(normalized_candidates) == 1
    assert normalized_candidates[0].kind == "call_contract"
    assert normalized_candidates[0].subject == "free"
    assert normalized_candidates[0].fact_id.startswith("NF")
    candidate_constraints = [
        constraint for constraint in enriched.constraints
        if constraint.provenance == "llm_candidate"
    ]
    assert len(candidate_constraints) == 1
    assert candidate_constraints[0].kind == "call_contract"
    assert candidate_constraints[0].fact_ids == (
        normalized_candidates[0].fact_id,
    )
