"""Tests for LLM candidate semantic facts and fact lowering."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

from pipeline.semantic_constraints import SemanticConstraintRecovery
from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
    SemanticDependencyNode,
    SemanticDependencyVariable,
)
from pipeline.semantic_fact_llm import (
    _complex_cases,
    recover_llm_semantic_facts,
)
from pipeline.semantic_facts import SemanticFact, SemanticFactSet
from pipeline.trace_path import ExecutedCodeRegion, TraceExecution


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


def test_simple_getter_uses_deterministic_contract_without_llm() -> None:
    class _NoCallAnalyzer:
        _provider = object()

        def _call_llm(self, *args, **kwargs):
            raise AssertionError("simple getter must not call the LLM")

    parsed = SimpleNamespace(
        metadata=SimpleNamespace(
            function_name="parse",
            bug_type="Null dereference",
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
            unresolved_calls=({
                "caller": "parse",
                "callee": "input.size",
                "expression": "input.size()",
                "line": 12,
            },),
        ),
    )

    candidates = recover_llm_semantic_facts(
        _NoCallAnalyzer(),
        parsed,
        recovery,
    )

    assert len(candidates) == 1
    assert candidates[0].subject == "input.size"
    assert candidates[0].provenance == "syntax_rule"
    assert candidates[0].payload["effect"] == "read_only"


def test_semantic_fact_request_uses_standard_completion_budget() -> None:
    class _FixedBudgetAnalyzer:
        _provider = object()
        budgets: list[int] = []
        _last_llm_response_metadata: dict = {}

        def _call_llm(self, system_prompt, prompt, max_tokens=None):
            del system_prompt, prompt
            self.budgets.append(max_tokens)
            self._last_llm_response_metadata = {
                "finish_reason": "stop",
            }
            return json.dumps({"facts": []})

        @staticmethod
        def _parse_json_response(raw, context):
            del context
            return json.loads(raw)

    parsed = SimpleNamespace(
        metadata=SimpleNamespace(
            function_name="parse",
            bug_type="Null dereference",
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
            unresolved_calls=({
                "caller": "parse",
                "callee": "external_transform",
                "expression": "transform(value)",
                "line": 12,
            },),
        ),
    )
    analyzer = _FixedBudgetAnalyzer()

    candidates = recover_llm_semantic_facts(
        analyzer,
        parsed,
        recovery,
    )

    assert candidates == ()
    assert analyzer.budgets == [16384]


def test_callsites_are_deduplicated_and_callees_are_grouped() -> None:
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(),
        constraints=(),
        prompt_text="",
        dependency_set=BugRelevantSemanticDependencySet(
            unresolved_calls=tuple(
                {
                    "caller": "parse",
                    "callee": callee,
                    "expression": "logger->log(...) && fmt(...)",
                    "line": 12,
                }
                for callee in (
                    "logger->log",
                    "fmt",
                    "logger->levelEnabled",
                )
            ),
        ),
    )

    cases = _complex_cases(recovery)

    assert len(cases) == 1
    assert cases[0]["case_id"] == "C1"
    assert cases[0]["callees"] == [
        "logger->log",
        "fmt",
        "logger->levelEnabled",
    ]


def test_trace_scope_keeps_only_unknown_boundary_calls() -> None:
    trace = TraceExecution(
        has_path=True,
        anchors=(),
        branch_anchors=(),
        regions=(
            ExecutedCodeRegion(
                file="src/main.cc",
                function_name="parse",
                function_id="parse",
                start_line=1,
                end_line=20,
                reachable_lines=(10, 11, 12),
                pruned_lines=(),
                code={},
            ),
        ),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
        graph_expansion={
            "call_sites": [
                {
                    "caller": "parse",
                    "callee": "local_transform",
                    "file": "src/main.cc",
                    "line": 11,
                    "status": "existing",
                    "resolved_function": "local_transform",
                },
                {
                    "caller": "parse",
                    "callee": "external_transform",
                    "file": "src/main.cc",
                    "line": 12,
                    "status": "unresolved",
                    "resolved_function": None,
                    "reason": "body unavailable",
                },
            ],
        },
    )
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(),
        constraints=(),
        prompt_text="",
        dependency_set=BugRelevantSemanticDependencySet(
            nodes=(
                SemanticDependencyNode(
                    node_id="local",
                    kind="call",
                    function_name="parse",
                    file="src/main.cc",
                    line=11,
                    expression="local_transform(value)",
                ),
                SemanticDependencyNode(
                    node_id="external",
                    kind="call",
                    function_name="parse",
                    file="src/main.cc",
                    line=12,
                    expression="external_transform(value)",
                ),
                SemanticDependencyNode(
                    node_id="outside",
                    kind="call",
                    function_name="parse",
                    file="src/main.cc",
                    line=30,
                    expression="outside_scope(value)",
                ),
            ),
        ),
    )

    cases = _complex_cases(
        recovery,
        trace_execution=trace,
    )

    assert len(cases) == 1
    assert cases[0]["line"] == 12
    assert cases[0]["callees"] == ["external_transform"]
    assert cases[0]["boundary_status"] == "unresolved"
    assert cases[0]["trace_scoped"] is True


def test_call_contracts_are_merged_across_callsites() -> None:
    class _ContractAnalyzer:
        _provider = object()

        def _call_llm(self, system_prompt, prompt, max_tokens=None):
            del system_prompt, prompt, max_tokens
            return json.dumps({
                "facts": [
                    {
                        "kind": "call_contract",
                        "subject": "external_transform",
                        "predicate": "inputs=[value];outputs=[result]",
                        "payload": {
                            "callee": "external_transform",
                            "inputs": ["value"],
                            "outputs": ["result"],
                        },
                        "evidence_refs": [case_id],
                    }
                    for case_id in ("C1", "C2")
                ],
            })

        @staticmethod
        def _parse_json_response(raw, context):
            del context
            return json.loads(raw)

    parsed = SimpleNamespace(
        metadata=SimpleNamespace(
            function_name="parse",
            bug_type="Null dereference",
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
            unresolved_calls=(
                {
                    "caller": "parse",
                    "callee": "external_transform",
                    "expression": "external_transform(first)",
                    "line": 12,
                },
                {
                    "caller": "parse",
                    "callee": "external_transform",
                    "expression": "external_transform(second)",
                    "line": 18,
                },
            ),
        ),
    )

    candidates = recover_llm_semantic_facts(
        _ContractAnalyzer(),
        parsed,
        recovery,
    )

    assert len(candidates) == 1
    assert candidates[0].payload["callsite_count"] == 2
    assert [
        callsite["line"]
        for callsite in candidates[0].payload["callsites"]
    ] == [12, 18]


def test_existing_contract_and_pure_expression_skip_llm_cases() -> None:
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(facts=(
            SemanticFact(
                fact_id="SC1",
                kind="call_contract",
                subject="LogFactory::getInstance",
                predicate="inputs=[];outputs=[]",
                function_name="parse",
                line=10,
            ),
        )),
        constraints=(),
        prompt_text="",
        dependency_set=BugRelevantSemanticDependencySet(
            unresolved_calls=(
                {
                    "caller": "parse",
                    "callee": "LogFactory::getInstance",
                    "expression": "LogFactory::getInstance()",
                    "line": 10,
                },
                {
                    "caller": "parse",
                    "callee": "sizeof",
                    "expression": "sizeof(value)",
                    "line": 11,
                },
            ),
        ),
    )

    assert _complex_cases(recovery) == []


def test_three_semantic_categories_run_concurrently() -> None:
    class _CategoryAnalyzer:
        _provider = object()

        def __init__(self) -> None:
            self.local = threading.local()
            self.categories: list[str] = []
            self.budgets: list[int] = []
            self.lock = threading.Lock()
            self.barrier = threading.Barrier(3, timeout=3)

        def _call_llm(self, system_prompt, prompt, max_tokens=None):
            del system_prompt
            category = prompt.splitlines()[1].strip()
            with self.lock:
                self.categories.append(category)
                self.budgets.append(max_tokens)
            self.barrier.wait()
            self.local.metadata = {"finish_reason": "stop"}
            return json.dumps({"facts": []})

        def __getattr__(self, name):
            if name == "_last_llm_response_metadata":
                return getattr(self.local, "metadata", {})
            raise AttributeError(name)

        @staticmethod
        def _parse_json_response(raw, context):
            del context
            return json.loads(raw)

    parsed = SimpleNamespace(
        metadata=SimpleNamespace(
            function_name="parse",
            bug_type="Null dereference",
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
            unresolved_calls=(
                {
                    "caller": "parse",
                    "callee": "external_transform",
                    "expression": "transform(value)",
                    "line": 12,
                },
                {
                    "caller": "parse",
                    "callee": "free",
                    "expression": "free(p)",
                    "line": 13,
                },
                {
                    "caller": "parse",
                    "callee": "guard",
                    "expression": "guard != nullptr",
                    "line": 14,
                },
            ),
        ),
    )
    analyzer = _CategoryAnalyzer()

    candidates = recover_llm_semantic_facts(
        analyzer,
        parsed,
        recovery,
        llm_categories=(
            "call_memory",
            "state_value",
            "lifecycle_temporal",
        ),
    )

    assert candidates == ()
    assert set(analyzer.categories) == {
        "call_memory",
        "state_value",
        "lifecycle_temporal",
    }
    assert analyzer.budgets == [16384, 16384, 16384]


def test_default_semantic_analysis_only_requests_call_memory() -> None:
    class _DefaultCategoryAnalyzer:
        _provider = object()

        def __init__(self) -> None:
            self.categories: list[str] = []
            self._last_llm_response_metadata = {
                "finish_reason": "stop",
            }

        def _call_llm(self, system_prompt, prompt, max_tokens=None):
            del max_tokens
            self.categories.append(prompt.splitlines()[1].strip())
            self._last_llm_response_metadata = {
                "finish_reason": "stop",
            }
            return json.dumps({"facts": []})

        @staticmethod
        def _parse_json_response(raw, context):
            del context
            return json.loads(raw)

    parsed = SimpleNamespace(
        metadata=SimpleNamespace(
            function_name="parse",
            bug_type="Null dereference",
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
            unresolved_calls=(
                {
                    "caller": "parse",
                    "callee": "external_transform",
                    "expression": "transform(value)",
                    "line": 12,
                },
                {
                    "caller": "parse",
                    "callee": "free",
                    "expression": "free(p)",
                    "line": 13,
                },
                {
                    "caller": "parse",
                    "callee": "guard",
                    "expression": "guard != nullptr",
                    "line": 14,
                },
            ),
        ),
    )
    analyzer = _DefaultCategoryAnalyzer()

    candidates = recover_llm_semantic_facts(
        analyzer,
        parsed,
        recovery,
    )

    assert candidates == ()
    assert analyzer.categories == ["call_memory"]


def test_semantic_cases_are_split_by_batch_size() -> None:
    class _BatchAnalyzer:
        _provider = object()

        def __init__(self) -> None:
            self.prompts: list[str] = []
            self._last_llm_response_metadata = {
                "finish_reason": "stop",
            }

        def _call_llm(self, system_prompt, prompt, max_tokens=None):
            del system_prompt, max_tokens
            self.prompts.append(prompt)
            self._last_llm_response_metadata = {
                "finish_reason": "stop",
            }
            return json.dumps({"facts": []})

        @staticmethod
        def _parse_json_response(raw, context):
            del context
            return json.loads(raw)

    parsed = SimpleNamespace(
        metadata=SimpleNamespace(
            function_name="parse",
            bug_type="Null dereference",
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
            unresolved_calls=tuple(
                {
                    "caller": "parse",
                    "callee": f"external_{index}",
                    "expression": f"external_{index}(value)",
                    "line": index,
                }
                for index in range(1, 19)
            ),
        ),
    )
    analyzer = _BatchAnalyzer()

    recover_llm_semantic_facts(
        analyzer,
        parsed,
        recovery,
        max_cases_per_batch=8,
        parallelism=1,
    )

    assert len(analyzer.prompts) == 3
    assert [
        prompt.count('"case_id"')
        for prompt in analyzer.prompts
    ] == [8, 8, 2]


def test_memory_effect_candidate_requires_explicit_access_details() -> None:
    class _MemoryAnalyzer:
        _provider = object()

        def _call_llm(self, system_prompt, prompt, max_tokens=None):
            del system_prompt, prompt, max_tokens
            return json.dumps({
                "facts": [{
                    "kind": "memory_effect",
                    "subject": "destination",
                    "predicate": "copy reads source and writes destination",
                    "condition": "",
                    "payload": {
                        "callee": "copy_bytes",
                        "effect": "write",
                        "memory_access": "read_write",
                        "memory_reads": ["source", "count"],
                        "memory_writes": ["destination"],
                        "memory_state": "partially_defined",
                        "memory_accesses": [
                            {
                                "operation": "write",
                                "target": "destination",
                                "source": "source",
                                "length": "count",
                                "certainty": "definite",
                            },
                            {
                                "operation": "write",
                                "target": "destination",
                                "source": "source",
                                "length": "count",
                                "certainty": "definite",
                            },
                            {
                                "operation": "read",
                                "target": "source",
                                "source": "",
                                "length": "count",
                                "certainty": "definite",
                            },
                        ],
                    },
                    "evidence_refs": ["C1"],
                    "reasoning": (
                        "The call contract copies count bytes from source "
                        "to destination."
                    ),
                }],
            })

        @staticmethod
        def _parse_json_response(raw, context):
            del context
            return json.loads(raw)

    parsed = SimpleNamespace(
        metadata=SimpleNamespace(
            function_name="parse",
            bug_type="Undefined memory read",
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
            unresolved_calls=({
                "caller": "parse",
                "callee": "copy_bytes",
                "expression": "copy_bytes(destination, source, count)",
                "line": 12,
            },),
        ),
    )

    candidates = recover_llm_semantic_facts(
        _MemoryAnalyzer(),
        parsed,
        recovery,
    )

    assert len(candidates) == 1
    assert candidates[0].kind == "memory_effect"
    assert candidates[0].payload["memory_access"] == "read_write"
    assert candidates[0].payload["memory_reads"] == ["source", "count"]
    assert candidates[0].payload["memory_writes"] == ["destination"]
    assert len(candidates[0].payload["memory_accesses"]) == 2
    assert candidates[0].payload["callsite_count"] == 1
