"""Tests for Stage 5 path/global semantic-constraint indexing."""

from __future__ import annotations

from pipeline.semantic_constraint_index import (
    SCOPE_CANDIDATE,
    SCOPE_GLOBAL,
    SCOPE_PATH_DEPENDENCY,
    SCOPE_REPORT_PATH,
    build_semantic_constraint_index,
)
from pipeline.semantic_dependencies import BugRelevantSemanticDependencySet
from pipeline.semantic_facts import SemanticConstraint, SemanticFact
from pipeline.trace_path import ExecutedCodeRegion, TraceExecution


def _constraint(
    constraint_id: str,
    kind: str,
    subject: str,
    *,
    function: str,
    line: int,
    fact_ids: tuple[str, ...],
    provenance: str = "source",
) -> SemanticConstraint:
    return SemanticConstraint(
        constraint_id=constraint_id,
        kind=kind,
        subject=subject,
        expression=f"{subject} constraint",
        summary={},
        function_name=function,
        file="src/main.cc",
        line=line,
        function_role="dependency",
        fact_ids=fact_ids,
        provenance=provenance,
    )


def _fact(
    fact_id: str,
    kind: str,
    subject: str,
    *,
    function: str,
    line: int,
    condition: str = "",
    payload=None,
    provenance: str = "source",
) -> SemanticFact:
    return SemanticFact(
        fact_id=fact_id,
        kind=kind,
        subject=subject,
        predicate=f"{kind}({subject})",
        condition=condition,
        payload=dict(payload or {}),
        function_name=function,
        file="src/main.cc",
        line=line,
        dependency_node_ids=(f"{function}:{line}",),
        source_text="source",
        provenance=provenance,
        confidence=(
            "candidate" if provenance == "llm_candidate" else "syntactic"
        ),
    )


def test_index_separates_path_dependency_global_and_candidate() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(),
        regions=(
            ExecutedCodeRegion(
                file="src/main.cc",
                function_name="f",
                function_id="fn-f",
                start_line=1,
                end_line=5,
                reachable_lines=(2, 3),
                pruned_lines=(),
                code={},
            ),
        ),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )
    facts = (
        _fact(
            "F1", "value_domain", "mode", function="f", line=2,
            payload={"domain": ["1", "2"]},
        ),
        _fact(
            "F2", "nullability", "ptr", function="f", line=5,
        ),
        _fact(
            "F3", "call_contract", "helper", function="g", line=9,
            payload={"callee": "helper", "inputs": ["x"], "outputs": ["y"]},
        ),
        _fact(
            "F4", "comparison", "candidate", function="h", line=4,
            payload={"evidence_refs": ["C1"]},
            provenance="llm_candidate",
        ),
    )
    constraints = (
        _constraint(
            "C1", "finite_domain", "mode", function="f", line=2,
            fact_ids=("F1",),
        ),
        _constraint(
            "C2", "nullability", "ptr", function="f", line=5,
            fact_ids=("F2",),
        ),
        _constraint(
            "C3", "call_contract", "helper", function="g", line=9,
            fact_ids=("F3",),
        ),
        _constraint(
            "C4", "comparison", "candidate", function="h", line=4,
            fact_ids=("F4",), provenance="llm_candidate",
        ),
    )
    dependency_set = BugRelevantSemanticDependencySet(
        functions=("f", "g", "h"),
    )

    index = build_semantic_constraint_index(
        constraints,
        facts,
        trace,
        dependency_set,
    )

    assert SCOPE_REPORT_PATH in index.by_scope
    assert index.by_scope[SCOPE_REPORT_PATH] == ("C1",)
    assert index.by_scope[SCOPE_PATH_DEPENDENCY] == ("C2",)
    assert index.by_scope[SCOPE_GLOBAL] == ("C1", "C3")
    assert index.by_scope[SCOPE_CANDIDATE] == ("C4",)
    selected = index.constraints_for_path({"f": {2}})
    assert {item.constraint_id for item in selected} == {"C1", "C2", "C3"}
    with_candidate = index.constraints_for_path(
        {"f": {2}},
        include_candidates=True,
    )
    assert "C4" in {item.constraint_id for item in with_candidate}
