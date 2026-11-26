"""LLM-assisted candidate semantic facts for unresolved or complex behavior."""

from __future__ import annotations

import json
import re
from typing import Any

from pipeline.semantic_facts import SemanticFact

_ALLOWED_FACT_KINDS = frozenset({
    "memory_effect",
    "call_contract",
    "implication",
    "temporal",
    "lifecycle",
    "value_domain",
    "nullability",
})
_MAX_CASES = 24
_PURE_CALLEES = frozenset({
    "__builtin_offsetof",
    "__builtin_expect",
    "offsetof",
    "sizeof",
})

_SYSTEM_PROMPT = """You recover candidate semantic facts for static-analysis
path reasoning. Use only the supplied unresolved calls, API behavior, source
excerpts, and dependency evidence. Do not invent code. Return JSON only.

Allowed fact kinds:
- memory_effect: a call may write, initialize, clear, or free a referenced value
- call_contract: preconditions or postconditions of a called function
- implication: a condition implies another state
- temporal: ordering between relevant operations
- lifecycle: allocation, release, reset, or nullification
- value_domain: a finite set or relational value domain
- nullability: null/non-null state implied by a condition

Candidate facts are advisory and must cite one or more supplied case IDs."""
 

_PROMPT = """## Bug Context
- Type: {bug_type}
- Function: {bug_function}
- File: {bug_file}:{bug_line}

## Bug-Relevant Variables
{variables}

## Complex Semantic Cases
{cases}

Return:
{{
  "facts": [
    {{
      "kind": "memory_effect | call_contract | implication | temporal | lifecycle | value_domain | nullability",
      "subject": "...",
      "predicate": "...",
      "condition": "... or empty",
      "payload": {{}},
      "evidence_refs": ["CASE_ID"],
      "reasoning": "..."
    }}
  ]
}}

Kind-specific requirements:
- memory_effect: subject is a variable/value from the case; payload may include callee, freed, mutated, or effect
- call_contract: subject is the resolved callee and payload includes inputs/outputs when known
- implication: condition is non-empty and payload includes target and state
- temporal: payload includes before and after dependency-node IDs
- lifecycle: payload includes an action such as allocate/free/reset/nullify
- value_domain: payload includes a non-empty domain list
- nullability: payload includes true_state/false_state or a null predicate
"""


def recover_llm_semantic_facts(
    analyzer,
    parsed_report,
    recovery,
    *,
    max_cases: int = _MAX_CASES,
) -> tuple[SemanticFact, ...]:
    """Ask the configured LLM for candidate facts on complex boundary cases."""
    provider = getattr(analyzer, "_provider", None)
    if provider is None:
        return ()
    cases = _complex_cases(recovery, max_cases=max_cases)
    if not cases:
        return ()
    metadata = parsed_report.metadata
    variables = [
        variable.variable for variable in recovery.dependency_set.variables
    ]
    prompt = _PROMPT.format(
        bug_type=getattr(metadata, "bug_type", "") or "",
        bug_function=getattr(metadata, "function_name", "") or "",
        bug_file=getattr(metadata, "bug_file", "") or "",
        bug_line=getattr(metadata, "bug_line", 0) or 0,
        variables="\n".join(f"- {name}" for name in variables),
        cases="\n".join(
            json.dumps(case, ensure_ascii=False) for case in cases
        ),
    )
    try:
        raw = analyzer._call_llm(
            _SYSTEM_PROMPT,
            prompt,
            max_tokens=4096,
        )
        payload = analyzer._parse_json_response(
            raw,
            "semantic_fact_candidates",
        )
    except Exception:  # noqa: BLE001 - LLM candidates are optional evidence
        return ()

    cases_by_id = {case["case_id"]: case for case in cases}
    facts: list[SemanticFact] = []
    for index, item in enumerate(payload.get("facts") or (), 1):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "")
        subject = str(item.get("subject") or "").strip()
        refs = tuple(
            str(ref) for ref in item.get("evidence_refs") or ()
            if str(ref) in cases_by_id
        )
        if kind not in _ALLOWED_FACT_KINDS or not subject or not refs:
            continue
        evidence_cases = [cases_by_id[ref] for ref in refs]
        source_case = evidence_cases[0]
        text = " ".join(
            str(case.get("expression", "")) for case in evidence_cases
        )
        if subject not in text and not any(
            subject in json.dumps(case, ensure_ascii=False)
            for case in evidence_cases
        ):
            continue
        predicate = str(item.get("predicate") or "").strip()
        if not predicate:
            continue
        condition = str(item.get("condition") or "").strip()
        payload = {
            "candidate": True,
            "evidence_refs": list(refs),
            "reasoning": str(item.get("reasoning") or ""),
            **(item.get("payload") if isinstance(
                item.get("payload"), dict,
            ) else {}),
        }
        problem = _candidate_payload_problem(
            kind,
            subject,
            predicate,
            condition,
            payload,
            evidence_cases,
        )
        if problem:
            continue
        facts.append(SemanticFact(
            fact_id=f"LF{index}",
            kind=kind,
            subject=subject,
            predicate=predicate,
            expression=text,
            condition=condition,
            modality="may",
            payload=payload,
            function_name=str(source_case.get("function_name") or ""),
            file=str(source_case.get("file") or ""),
            line=int(source_case.get("line", 0) or 0),
            dependency_node_ids=tuple(
                str(node_id)
                for case in evidence_cases
                for node_id in case.get("dependency_node_ids") or ()
            ),
            source_text=text,
            provenance="llm_candidate",
            confidence="candidate",
        ))
    return tuple(facts)


def _candidate_payload_problem(
    kind: str,
    subject: str,
    predicate: str,
    condition: str,
    payload: dict[str, Any],
    cases: list[dict[str, Any]],
) -> str:
    case_text = " ".join(
        str(case.get("expression", "")) for case in cases
    )
    variables = {
        str(variable)
        for case in cases
        for variable in case.get("variables") or ()
    }
    if kind == "memory_effect":
        if subject not in variables and subject not in case_text:
            return "memory-effect subject is not a case variable or expression"
        callee = str(payload.get("callee") or "").strip()
        if callee in _PURE_CALLEES:
            return "pure expression cannot be a memory side effect"
    elif kind == "call_contract":
        callees = {
            str(case.get("callee") or "") for case in cases
        }
        if subject not in callees and subject not in case_text:
            return "call-contract subject is not a supplied callee"
    elif kind == "temporal":
        if not (
            payload.get("before")
            and payload.get("after")
        ) and not any(case.get("dependency_node_ids") for case in cases):
            return "temporal candidate lacks ordered evidence nodes"
    elif kind == "lifecycle":
        if not payload.get("action"):
            return "lifecycle candidate lacks action"
    elif kind == "value_domain":
        domain = payload.get("domain")
        if not isinstance(domain, list) or len(domain) < 2:
            return "value-domain candidate lacks domain"
        if not all(_finite_domain_value(value) for value in domain):
            return "value-domain candidate contains a non-finite value"
    elif kind == "implication":
        if not condition or not (
            payload.get("target")
            and payload.get("state")
        ):
            return "implication candidate lacks condition or target state"
    elif kind == "nullability":
        if not (
            payload.get("true_state")
            or payload.get("false_state")
            or "null" in predicate.lower()
        ):
            return "nullability candidate lacks null-state semantics"
    return ""


def _finite_domain_value(value: Any) -> bool:
    text = str(value).strip()
    if not text or " " in text and not (
        re.search(r"\b(?:0[xX][0-9a-fA-F]+|\d+)\b", text)
        or "fourcc(" in text
    ):
        return False
    return bool(
        re.search(r"\b(?:0[xX][0-9a-fA-F]+|\d+)\b", text)
        or "fourcc(" in text
        or re.fullmatch(r"[A-Za-z_]\w*(?:::\w+)*", text)
        or re.fullmatch(r'"(?:[^"\\]|\\.)*"', text)
    )


def _complex_cases(recovery, *, max_cases: int) -> list[dict[str, Any]]:
    dependency_set = recovery.dependency_set
    existing_contract_lines = {
        (fact.function_name, fact.line)
        for fact in recovery.fact_set.facts
        if fact.kind == "call_contract"
    }
    cases: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for unresolved in dependency_set.unresolved_calls:
        caller = str(unresolved.get("caller") or "")
        callee = str(unresolved.get("callee") or "")
        line = int(unresolved.get("line", 0) or 0)
        key = (caller, callee, line)
        if not callee or key in seen:
            continue
        seen.add(key)
        cases.append({
            "case_id": f"C{len(cases) + 1}",
            "kind": "unresolved_call",
            "caller": caller,
            "callee": callee,
            "file": unresolved.get("file", ""),
            "line": line,
            "function_name": caller,
            "expression": unresolved.get("file", ""),
            "variables": [],
            "dependency_node_ids": [],
        })
        if len(cases) >= max_cases:
            return cases
    for node in dependency_set.nodes:
        if node.kind != "call":
            continue
        key = (node.function_name, node.node_id, node.line)
        if (
            (node.function_name, node.line) in existing_contract_lines
            or key in seen
        ):
            continue
        seen.add(key)
        cases.append({
            "case_id": f"C{len(cases) + 1}",
            "kind": "complex_side_effect",
            "caller": node.function_name,
            "callee": node.expression,
            "file": node.file,
            "line": node.line,
            "function_name": node.function_name,
            "expression": node.expression,
            "variables": list(node.variables),
            "dependency_node_ids": [node.node_id],
        })
        if len(cases) >= max_cases:
            break
    return cases


__all__ = ["recover_llm_semantic_facts"]
