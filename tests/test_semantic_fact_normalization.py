"""Tests for semantic-fact normalization and validation."""

from __future__ import annotations

from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
    SemanticDependencyNode,
)
from pipeline.semantic_fact_normalization import normalize_semantic_facts
from pipeline.semantic_facts import SemanticFact


def _fact(
    fact_id: str,
    kind: str,
    subject: str,
    predicate: str,
    **kwargs,
) -> SemanticFact:
    return SemanticFact(
        fact_id=fact_id,
        kind=kind,
        subject=subject,
        predicate=predicate,
        source_text="source",
        provenance="source",
        **kwargs,
    )


def test_normalization_rejects_unsupported_and_invalid_facts() -> None:
    dependency_set = BugRelevantSemanticDependencySet(
        nodes=(
            SemanticDependencyNode(
                node_id="n1",
                kind="definition",
                function_name="f",
                line=1,
            ),
        ),
    )
    facts = [
        _fact("F1", "alias", "p", "alias(p,p)", payload={"target": "p"}),
        _fact("F2", "unknown_kind", "x", "unknown(x)"),
        SemanticFact(
            fact_id="F3",
            kind="call_contract",
            subject="external",
            predicate="candidate",
            provenance="llm_candidate",
            confidence="candidate",
        ),
        _fact(
            "F4",
            "temporal",
            "x",
            "before",
            payload={"before": "missing", "after": "n1"},
        ),
        _fact("F5", "nullability", "x", "x != nullptr", line=1),
    ]

    normalized = normalize_semantic_facts(facts, dependency_set)

    assert [fact.fact_id for fact in normalized.facts] == ["NF1"]
    assert normalized.facts[0].subject == "x"
    assert len(normalized.rejected_facts) == 4
    assert normalized.normalization_stats["input"] == 5
    assert normalized.normalization_stats["rejected"] == 4


def test_temporal_edges_are_collapsed_to_one_ordered_fact() -> None:
    nodes = tuple(
        SemanticDependencyNode(
            node_id=f"n{index}",
            kind="definition",
            function_name="f",
            line=index,
        )
        for index in (1, 2, 3)
    )
    dependency_set = BugRelevantSemanticDependencySet(nodes=nodes)
    facts = [
        _fact(
            "F1",
            "temporal",
            "x",
            "precedes(n1,n2)",
            payload={"before": "n1", "after": "n2"},
            dependency_node_ids=("n1", "n2"),
        ),
        _fact(
            "F2",
            "temporal",
            "x",
            "precedes(n2,n3)",
            payload={"before": "n2", "after": "n3"},
            dependency_node_ids=("n2", "n3"),
        ),
    ]

    normalized = normalize_semantic_facts(facts, dependency_set)

    assert len(normalized.facts) == 1
    temporal = normalized.facts[0]
    assert temporal.kind == "temporal"
    assert temporal.payload["sequence"] == ["n1", "n2", "n3"]
    assert normalized.normalization_stats["temporal_compressed"] == 1


def test_vague_value_domain_is_rejected() -> None:
    dependency_set = BugRelevantSemanticDependencySet()
    fact = _fact(
        "F1",
        "value_domain",
        "size",
        "size is non-negative",
        payload={"domain": ["0", "positive integer"]},
    )

    normalized = normalize_semantic_facts([fact], dependency_set)

    assert normalized.facts == ()
    assert normalized.rejected_facts[0]["reason"] == (
        "value-domain fact contains a non-finite value"
    )


def test_temporal_payload_accepts_llm_node_id_lists() -> None:
    nodes = tuple(
        SemanticDependencyNode(
            node_id=f"n{index}",
            kind="definition",
            function_name="f",
            line=index,
        )
        for index in (1, 2)
    )
    dependency_set = BugRelevantSemanticDependencySet(nodes=nodes)
    fact = _fact(
        "F1",
        "temporal",
        "x",
        "precedes(n1,n2)",
        payload={"before": ["n1"], "after": ["n2"]},
        dependency_node_ids=("n1", "n2"),
    )

    normalized = normalize_semantic_facts([fact], dependency_set)

    assert len(normalized.facts) == 1
    assert normalized.facts[0].payload["sequence"] == ["n1", "n2"]
