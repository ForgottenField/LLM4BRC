"""LLM-assisted candidate semantic facts for unresolved or complex behavior."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from pipeline.semantic_facts import SemanticFact

_CATEGORY_KINDS = {
    "call_memory": frozenset({
        "memory_effect",
        "call_contract",
    }),
    "state_value": frozenset({
        "implication",
        "value_domain",
        "nullability",
    }),
    "lifecycle_temporal": frozenset({
        "lifecycle",
        "temporal",
    }),
}
_CATEGORY_INSTRUCTIONS = {
    "call_memory": (
        "Analyze only call contracts and direct memory effects. Classify "
        "reads, writes, initialization, and release precisely. Do not infer "
        "state implications or object lifetimes."
    ),
    "state_value": (
        "Analyze only condition-driven state, finite values, and nullability. "
        "Do not infer call memory effects or lifecycle ordering."
    ),
    "lifecycle_temporal": (
        "Analyze only allocation/release/reset/nullification and ordering "
        "between supplied dependency nodes. Do not infer general memory "
        "access or value domains."
    ),
}
_KIND_REQUIREMENTS = {
    "memory_effect": (
        "- memory_effect: subject must be a case variable or expression; "
        "payload includes memory_access, memory_reads, memory_writes, "
        "memory_state, and optional memory_accesses. Each detailed access "
        "needs operation, target, source, length, and certainty."
    ),
    "call_contract": (
        "- call_contract: subject must be one of the case callees; payload "
        "includes inputs and outputs when known. Also include "
        "return_on_success, return_on_failure, writes_on_success, "
        "writes_on_failure, initializes_on_success, initializes_on_failure, "
        "noreturn, and ownership_transfer when the supplied evidence supports "
        "them. Use argument indexes such as argument[0] for out-parameter "
        "write guarantees; an empty list means the contract establishes no "
        "write."
    ),
    "implication": (
        "- implication: condition is non-empty and payload includes target "
        "and state."
    ),
    "value_domain": (
        "- value_domain: payload includes a non-empty finite domain list."
    ),
    "nullability": (
        "- nullability: payload includes true_state/false_state or a null "
        "predicate."
    ),
    "lifecycle": (
        "- lifecycle: payload includes allocate, free, reset, or nullify."
    ),
    "temporal": (
        "- temporal: payload includes before and after dependency-node IDs."
    ),
}
_MAX_CASES_PER_BATCH = 6
_DEFAULT_PARALLELISM = 3
_DEFAULT_LLM_CATEGORIES = ("call_memory",)
_TOKEN_BUDGET = 16384
_UNKNOWN_BOUNDARY_STATUSES = frozenset({
    "missing_body",
    "target_unknown",
    "unknown",
    "unresolved",
})
_PURE_CALLEES = frozenset({
    "__builtin_offsetof",
    "__builtin_expect",
    "offsetof",
    "sizeof",
})
_READ_ONLY_QUERY_METHODS = frozenset({
    "c_str",
    "data",
    "empty",
    "length",
    "size",
})
_CALL_KEYWORDS = frozenset({
    "if",
    "for",
    "while",
    "switch",
    "return",
    "sizeof",
    "alignof",
    "decltype",
    "static_cast",
    "reinterpret_cast",
    "const_cast",
    "dynamic_cast",
})
_STATE_HINT_RE = re.compile(
    r"(?:==|!=|<=|>=|&&|\|\||!|null|nullptr|\btrue\b|\bfalse\b)"
)
_LIFECYCLE_HINT_RE = re.compile(
    r"(?:\bnew\b|\bdelete\b|\bfree\b|\bmalloc\b|\bcalloc\b|\brealloc\b|"
    r"\balloc\w*|\brelease\b|\bdestroy\b|\bclose\b|\bopen\w*|"
    r"\breset\b|\bswap\b|\bmake_shared\b|\bshared_ptr\b)",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = """You recover a small batch of candidate semantic facts
for static-analysis path reasoning. Use only the supplied cases. Do not invent
source code. Return compact JSON only. Candidate facts must cite supplied case
IDs and include at most one short evidence sentence."""

_PROMPT = """## Analysis Category
{category}

{category_instruction}

Allowed fact kinds:
{allowed_kinds}

## Bug Context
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
      "kind": "{allowed_kind_values}",
      "subject": "...",
      "predicate": "...",
      "condition": "... or empty",
      "payload": {{}},
      "evidence_refs": ["CASE_ID"],
      "reasoning": "one short evidence sentence"
    }}
  ]
}}

Kind-specific requirements:
{kind_requirements}
"""


def recover_llm_semantic_facts(
    analyzer,
    parsed_report,
    recovery,
    *,
    trace_execution=None,
    max_cases: int | None = None,
    max_cases_per_batch: int = _MAX_CASES_PER_BATCH,
    parallelism: int = _DEFAULT_PARALLELISM,
    llm_categories: tuple[str, ...] = _DEFAULT_LLM_CATEGORIES,
) -> tuple[SemanticFact, ...]:
    """Recover candidate facts only for executable unknown callees."""
    provider = getattr(analyzer, "_provider", None)
    if provider is None:
        return ()
    cases = _complex_cases(
        recovery,
        trace_execution=trace_execution,
    )
    if max_cases is not None and max_cases > 0:
        cases = cases[:max_cases]
    if not cases:
        return ()
    deterministic_facts, llm_cases = _deterministic_getter_facts(cases)
    if not llm_cases:
        return _deduplicate_semantic_facts(deterministic_facts)

    batches = _fact_batches(
        llm_cases,
        max_cases_per_batch=max(1, max_cases_per_batch),
        categories=_validated_categories(llm_categories),
    )
    if not batches:
        return _deduplicate_semantic_facts(deterministic_facts)
    metadata = parsed_report.metadata
    variables = [
        variable.variable for variable in recovery.dependency_set.variables
    ]

    def request_batch(
        batch: tuple[str, tuple[dict[str, Any], ...]],
    ) -> tuple[str, tuple[dict[str, Any], ...], dict[str, Any] | None]:
        category, batch_cases = batch
        prompt = _batch_prompt(
            category,
            batch_cases,
            metadata=metadata,
            variables=variables,
        )
        return (
            category,
            batch_cases,
            _call_semantic_fact_llm(analyzer, prompt),
        )

    worker_count = min(
        max(1, parallelism),
        len(batches),
    )
    if worker_count == 1:
        responses = tuple(request_batch(batch) for batch in batches)
    else:
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="stage4-semantic",
        ) as executor:
            responses = tuple(executor.map(request_batch, batches))

    facts: list[SemanticFact] = []
    for category, batch_cases, payload in responses:
        if payload is None:
            continue
        cases_by_id = {
            str(case["case_id"]): case
            for case in batch_cases
        }
        allowed_kinds = _CATEGORY_KINDS[category]
        for item in payload.get("facts") or ():
            fact = _candidate_fact(
                item,
                cases_by_id,
                len(facts) + len(deterministic_facts) + 1,
                allowed_kinds=allowed_kinds,
            )
            if fact is None:
                continue
            facts.append(fact)
    return _deduplicate_semantic_facts((
        *deterministic_facts,
        *facts,
    ))


def _batch_prompt(
    category: str,
    cases: tuple[dict[str, Any], ...],
    *,
    metadata,
    variables: list[str],
) -> str:
    allowed_kinds = sorted(_CATEGORY_KINDS[category])
    return _PROMPT.format(
        category=category,
        category_instruction=_CATEGORY_INSTRUCTIONS[category],
        allowed_kinds="\n".join(
            f"- {kind}" for kind in allowed_kinds
        ),
        allowed_kind_values=" | ".join(allowed_kinds),
        bug_type=getattr(metadata, "bug_type", "") or "",
        bug_function=getattr(metadata, "function_name", "") or "",
        bug_file=getattr(metadata, "bug_file", "") or "",
        bug_line=getattr(metadata, "bug_line", 0) or 0,
        variables="\n".join(f"- {name}" for name in variables),
        cases="\n".join(
            json.dumps(case, ensure_ascii=False) for case in cases
        ),
        kind_requirements="\n".join(
            _KIND_REQUIREMENTS[kind]
            for kind in allowed_kinds
        ),
    )


def _candidate_fact(
    item: Any,
    cases_by_id: dict[str, dict[str, Any]],
    index: int,
    *,
    allowed_kinds: frozenset[str],
) -> SemanticFact | None:
    if not isinstance(item, dict):
        return None
    kind = str(item.get("kind") or "")
    subject = str(item.get("subject") or "").strip()
    refs = tuple(
        str(ref) for ref in item.get("evidence_refs") or ()
        if str(ref) in cases_by_id
    )
    if kind not in allowed_kinds or not subject or not refs:
        return None
    evidence_cases = [cases_by_id[ref] for ref in refs]
    source_case = evidence_cases[0]
    text = " ".join(
        str(case.get("expression", "")) for case in evidence_cases
    )
    if subject not in text and not any(
        subject in json.dumps(case, ensure_ascii=False)
        for case in evidence_cases
    ):
        return None
    predicate = str(item.get("predicate") or "").strip()
    if not predicate:
        return None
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
        return None
    payload = _normalise_candidate_payload(kind, subject, payload)
    payload["callsites"] = _candidate_callsites(evidence_cases)
    payload["callsite_count"] = len(payload["callsites"])
    if kind == "call_contract":
        payload.setdefault("callee", subject)
    return SemanticFact(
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
    )


def _candidate_signature(fact: SemanticFact) -> tuple[Any, ...]:
    payload = fact.payload
    if fact.kind == "call_contract":
        return (
            fact.kind,
            _canonical_callee(
                str(payload.get("callee") or fact.subject)
            ),
            _tuple_text(payload.get("inputs")),
            _tuple_text(payload.get("outputs")),
            _normalize_expression(str(payload.get("effect") or "")),
            _normalize_expression(str(payload.get("post_state") or "")),
        )
    if fact.kind == "memory_effect":
        return (
            fact.kind,
            _function_tail(fact.function_name),
            _normalize_expression(fact.condition),
            _memory_access_signature(payload),
        )
    return (
        fact.kind,
        fact.subject,
        fact.predicate,
        fact.condition,
        fact.function_name,
        fact.line,
    )


def _tuple_text(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(sorted({
        _normalize_expression(str(item))
        for item in value
        if str(item).strip()
    }))


def _memory_access_signature(
    payload: dict[str, Any],
) -> tuple[tuple[str, ...], ...]:
    accesses = payload.get("memory_accesses")
    result: set[tuple[str, ...]] = set()
    if isinstance(accesses, list):
        for item in accesses:
            if not isinstance(item, dict):
                continue
            result.add((
                _normalize_expression(str(item.get("operation") or "")),
                _normalize_expression(str(item.get("target") or "")),
                _normalize_expression(str(item.get("source") or "")),
                _normalize_expression(str(item.get("length") or "")),
            ))
        if result:
            return tuple(sorted(result))
    for operation, key in (
        ("read", "memory_reads"),
        ("write", "memory_writes"),
    ):
        values = payload.get(key)
        if not isinstance(values, list):
            continue
        for value in values:
            text = _normalize_expression(str(value))
            if text:
                result.add((operation, text, "", ""))
    return tuple(sorted(result))


def _normalise_candidate_payload(
    kind: str,
    subject: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    result = dict(payload)
    if kind != "memory_effect":
        return result
    accesses: dict[tuple[str, str, str, str], dict[str, str]] = {}
    supplied = payload.get("memory_accesses")
    if isinstance(supplied, list):
        for item in supplied:
            if not isinstance(item, dict):
                continue
            operation = _normalize_expression(
                str(item.get("operation") or "")
            )
            target = _normalize_expression(str(item.get("target") or ""))
            if not operation or not target:
                continue
            row = {
                "operation": operation,
                "target": target,
                "source": _normalize_expression(
                    str(item.get("source") or "")
                ),
                "length": _normalize_expression(
                    str(item.get("length") or "")
                ),
                "certainty": _normalize_expression(
                    str(item.get("certainty") or "")
                ),
            }
            accesses[(
                row["operation"],
                row["target"],
                row["source"],
                row["length"],
            )] = row
    reads = list(dict.fromkeys(
        _normalize_expression(str(value))
        for value in (
            payload.get("memory_reads")
            if isinstance(payload.get("memory_reads"), list) else ()
        )
        if str(value).strip()
    ))
    writes = list(dict.fromkeys(
        _normalize_expression(str(value))
        for value in (
            payload.get("memory_writes")
            if isinstance(payload.get("memory_writes"), list) else ()
        )
        if str(value).strip()
    ))
    for row in accesses.values():
        if row["operation"] in {"read", "read_write"}:
            if row["target"] not in reads:
                reads.append(row["target"])
        if row["operation"] in {
            "write",
            "initialize",
            "release",
            "read_write",
        }:
            if row["target"] not in writes:
                writes.append(row["target"])
    if accesses:
        result["memory_accesses"] = list(accesses.values())
    result["memory_reads"] = reads
    result["memory_writes"] = writes
    if not str(result.get("memory_state") or "").strip():
        result["memory_state"] = _state_for_accesses(accesses.values())
    if not result.get("memory_access"):
        result["memory_access"] = _access_kind(reads, writes)
    result["canonical_subject"] = _normalize_expression(subject)
    return result


def _state_for_accesses(accesses) -> str:
    operations = {
        str(item.get("operation") or "")
        for item in accesses
    }
    if "release" in operations:
        return "released"
    if "initialize" in operations:
        return "defined"
    if "write" in operations:
        return "defined"
    if "read" in operations:
        return "read"
    return "unknown"


def _access_kind(reads: list[str], writes: list[str]) -> str:
    if reads and writes:
        return "read_write"
    if writes:
        return "write"
    if reads:
        return "read"
    return ""


def _candidate_callsites(
    cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    callsites: dict[tuple[Any, ...], dict[str, Any]] = {}
    for case in cases:
        key = (
            case.get("function_name"),
            case.get("file"),
            int(case.get("line", 0) or 0),
            _normalize_expression(str(case.get("expression") or "")),
        )
        callsites[key] = {
            "function_name": str(case.get("function_name") or ""),
            "file": str(case.get("file") or ""),
            "line": int(case.get("line", 0) or 0),
            "expression": _normalize_expression(
                str(case.get("expression") or "")
            ),
            "dependency_node_ids": [
                str(node_id)
                for node_id in case.get("dependency_node_ids") or ()
            ],
            "boundary_status": str(case.get("boundary_status") or ""),
        }
    return sorted(
        callsites.values(),
        key=lambda item: (
            item["file"],
            item["line"],
            item["function_name"],
        ),
    )


def _deduplicate_semantic_facts(
    facts: tuple[SemanticFact, ...],
) -> tuple[SemanticFact, ...]:
    merged: dict[tuple[Any, ...], SemanticFact] = {}
    for fact in facts:
        signature = _candidate_signature(fact)
        existing = merged.get(signature)
        merged[signature] = (
            _merge_semantic_facts(existing, fact)
            if existing is not None else fact
        )
    return tuple(merged.values())


def _merge_semantic_facts(
    left: SemanticFact,
    right: SemanticFact,
) -> SemanticFact:
    payload = dict(left.payload)
    callsites = {
        (
            str(item.get("function_name") or ""),
            str(item.get("file") or ""),
            int(item.get("line", 0) or 0),
            str(item.get("expression") or ""),
        ): dict(item)
        for item in (
            *(
                left.payload.get("callsites")
                if isinstance(left.payload.get("callsites"), list) else ()
            ),
            *(
                right.payload.get("callsites")
                if isinstance(right.payload.get("callsites"), list) else ()
            ),
        )
        if isinstance(item, dict)
    }
    payload["callsites"] = [
        callsites[key] for key in sorted(callsites)
    ]
    payload["callsite_count"] = len(callsites)
    payload["evidence_refs"] = sorted({
        *(
            left.payload.get("evidence_refs")
            if isinstance(left.payload.get("evidence_refs"), list) else ()
        ),
        *(
            right.payload.get("evidence_refs")
            if isinstance(right.payload.get("evidence_refs"), list) else ()
        ),
    })
    return replace(
        left,
        payload=payload,
        dependency_node_ids=tuple(dict.fromkeys((
            *left.dependency_node_ids,
            *right.dependency_node_ids,
        ))),
        source_text="\n".join(dict.fromkeys(
            text for text in (left.source_text, right.source_text) if text
        )),
    )


def _fact_batches(
    cases: list[dict[str, Any]],
    *,
    max_cases_per_batch: int,
    categories: tuple[str, ...],
) -> list[tuple[str, tuple[dict[str, Any], ...]]]:
    batches: list[tuple[str, tuple[dict[str, Any], ...]]] = []
    for category in categories:
        selected = tuple(
            case for case in cases
            if category in _case_categories(case)
        )
        for offset in range(0, len(selected), max_cases_per_batch):
            batches.append((
                category,
                selected[offset:offset + max_cases_per_batch],
            ))
    return batches


def _validated_categories(
    categories: tuple[str, ...],
) -> tuple[str, ...]:
    selected = tuple(dict.fromkeys(
        str(category).strip()
        for category in categories
        if str(category).strip()
    ))
    unknown = set(selected) - set(_CATEGORY_KINDS)
    if unknown:
        raise ValueError(
            "unknown semantic-fact LLM categories: "
            + ", ".join(sorted(unknown))
        )
    return selected or _DEFAULT_LLM_CATEGORIES


def _case_categories(case: dict[str, Any]) -> frozenset[str]:
    text = " ".join((
        str(case.get("expression") or ""),
        *(
            str(callee)
            for callee in case.get("callees") or ()
        ),
    ))
    categories = {"call_memory"}
    if (
        case.get("variables")
        or _STATE_HINT_RE.search(text)
    ):
        categories.add("state_value")
    if (
        _LIFECYCLE_HINT_RE.search(text)
        or len(case.get("dependency_node_ids") or ()) > 1
    ):
        categories.add("lifecycle_temporal")
    return frozenset(categories)


def _call_semantic_fact_llm(analyzer, prompt: str) -> dict[str, Any] | None:
    try:
        raw = analyzer._call_llm(
            _SYSTEM_PROMPT,
            prompt,
            max_tokens=_TOKEN_BUDGET,
        )
        metadata = getattr(analyzer, "_last_llm_response_metadata", {}) or {}
        if (
            raw.strip()
            and metadata.get("finish_reason") not in {"length", "max_tokens"}
        ):
            parsed = analyzer._parse_json_response(
                raw,
                "semantic_fact_candidates",
            )
            return parsed if isinstance(parsed, dict) else None
    except Exception:  # noqa: BLE001 - one advisory batch must not abort the rest
        pass
    return None


def _deterministic_getter_facts(
    cases: list[dict[str, Any]],
) -> tuple[tuple[SemanticFact, ...], list[dict[str, Any]]]:
    facts: list[SemanticFact] = []
    remaining: list[dict[str, Any]] = []
    for case in cases:
        expression = str(case.get("expression") or "")
        remaining_callees: list[str] = []
        for callee in _case_callees(case):
            if not _simple_getter_name(callee):
                remaining_callees.append(callee)
                continue
            facts.append(SemanticFact(
                fact_id=f"RG{len(facts) + 1}",
                kind="call_contract",
                subject=callee,
                predicate=f"{callee} is a read-only query",
                expression=expression,
                payload={
                    "callee": callee,
                    "effect": "read_only",
                    "receiver": (
                        callee.rsplit(".", 1)[0]
                        if "." in callee else ""
                    ),
                    "deterministic": True,
                    "callsites": _candidate_callsites([case]),
                    "callsite_count": 1,
                },
                function_name=str(case.get("function_name") or ""),
                file=str(case.get("file") or ""),
                line=int(case.get("line", 0) or 0),
                dependency_node_ids=tuple(
                    str(node_id)
                    for node_id in case.get("dependency_node_ids") or ()
                ),
                source_text=expression,
                provenance="syntax_rule",
                confidence="syntactic",
            ))
        if remaining_callees or _case_has_non_call_evidence(case):
            remaining.append({**case, "callees": remaining_callees})
    return tuple(facts), remaining


def _simple_getter_name(callee: str) -> str:
    short = re.split(r"::|->|\.", callee.replace("()", " "))[-1].strip()
    short = short.split("<", 1)[0]
    return short if short in _READ_ONLY_QUERY_METHODS else ""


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
        access = str(payload.get("memory_access") or "").strip()
        if access not in {
            "read",
            "write",
            "read_write",
            "initialize",
            "release",
        }:
            return "memory effect lacks an explicit memory access classification"
        reads = payload.get("memory_reads")
        writes = payload.get("memory_writes")
        detailed = payload.get("memory_accesses")
        has_reads = isinstance(reads, list) and bool(reads)
        has_writes = isinstance(writes, list) and bool(writes)
        has_detailed = isinstance(detailed, list) and any(
            isinstance(item, dict)
            and item.get("operation")
            and item.get("target")
            for item in detailed
        )
        if not (has_reads or has_writes or has_detailed):
            return "memory effect lacks concrete read/write variables"
        access_targets = [
            str(target)
            for target in (
                *(reads if isinstance(reads, list) else ()),
                *(writes if isinstance(writes, list) else ()),
            )
            if str(target).strip()
        ]
        if isinstance(detailed, list):
            access_targets.extend(
                str(item.get("target") or "")
                for item in detailed
                if isinstance(item, dict)
            )
        if any(
            target not in case_text
            and target not in variables
            for target in access_targets
        ):
            return "memory access target is not grounded in supplied evidence"
        if access == "read" and has_writes:
            return "read-only memory access cannot declare writes"
        if access == "write" and not (
            has_writes
            or any(
                isinstance(item, dict)
                and item.get("operation") in {"write", "initialize"}
                for item in (detailed if isinstance(detailed, list) else ())
            )
        ):
            return "write memory access lacks a write target"
    elif kind == "call_contract":
        callees = {
            callee
            for case in cases
            for callee in _case_callees(case)
        }
        if subject not in callees and subject not in case_text:
            return "call-contract subject is not a supplied callee"
        for field in (
            "writes_on_success",
            "writes_on_failure",
            "initializes_on_success",
            "initializes_on_failure",
        ):
            value = payload.get(field)
            if value is not None and not isinstance(value, list):
                return f"call-contract {field} must be a list"
        if payload.get("noreturn") is not None and not isinstance(
            payload.get("noreturn"),
            bool,
        ):
            return "call-contract noreturn must be boolean"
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


def _complex_cases(
    recovery,
    *,
    trace_execution=None,
) -> list[dict[str, Any]]:
    dependency_set = recovery.dependency_set
    execution_scope = _execution_scope(trace_execution)
    boundary_sites = _boundary_sites(trace_execution)
    existing_contracts = {
        (
            fact.function_name,
            fact.line,
            _canonical_callee(fact.subject),
        )
        for fact in recovery.fact_set.facts
        if fact.kind == "call_contract"
    }
    grouped: dict[tuple[str, int, str], dict[str, Any]] = {}

    def add_case(
        *,
        caller: str,
        callee: str,
        file: str,
        line: int,
        expression: str,
        variables: list[str],
        dependency_node_ids: list[str],
    ) -> None:
        normalized_expression = _normalize_expression(expression)
        key = (caller, line, normalized_expression)
        case = grouped.get(key)
        if case is None:
            case = {
                "case_id": "",
                "kind": "callsite",
                "caller": caller,
                "file": file,
                "line": line,
                "function_name": caller,
                "expression": normalized_expression,
                "callees": [],
                "variables": [],
                "dependency_node_ids": [],
                "trace_scoped": trace_execution is not None,
            }
            grouped[key] = case
        if file and not case.get("file"):
            case["file"] = file
        canonical = _canonical_callee(callee)
        if (
            canonical
            and canonical not in _PURE_CALLEES
            and (caller, line, canonical) not in existing_contracts
            and callee not in case["callees"]
        ):
            case["callees"].append(callee)
        for variable in variables:
            text = str(variable)
            if text and text not in case["variables"]:
                case["variables"].append(text)
        for node_id in dependency_node_ids:
            text = str(node_id)
            if text and text not in case["dependency_node_ids"]:
                case["dependency_node_ids"].append(text)
        site = _matching_boundary_site(
            boundary_sites,
            caller,
            line,
            callee,
        )
        if site is not None:
            case["boundary_status"] = str(site.get("status") or "")
            case["boundary_reason"] = str(site.get("reason") or "")
            case["actual_params"] = list(site.get("actual_params") or ())

    for unresolved in dependency_set.unresolved_calls:
        caller = str(unresolved.get("caller") or "")
        callee = str(unresolved.get("callee") or "")
        line = int(unresolved.get("line", 0) or 0)
        if not callee:
            continue
        file = (
            unresolved.get("source_file")
            or unresolved.get("file", "")
        )
        if not _line_in_execution_scope(
            execution_scope,
            caller,
            file,
            line,
        ):
            continue
        site = _matching_boundary_site(
            boundary_sites,
            caller,
            line,
            callee,
        )
        if (
            trace_execution is not None
            and site is not None
            and not _site_requires_llm(site)
        ):
            continue
        add_case(
            caller=caller,
            callee=callee,
            file=file,
            line=line,
            expression=(
                unresolved.get("expression")
                or unresolved.get("file", "")
            ),
            variables=[],
            dependency_node_ids=[],
        )
    for node in dependency_set.nodes:
        if node.kind != "call":
            continue
        if not _line_in_execution_scope(
            execution_scope,
            str(node.function_name or ""),
            str(node.file or ""),
            int(node.line or 0),
        ):
            continue
        expression = str(node.expression or "")
        callees = _callees_from_expression(expression)
        if not callees:
            if trace_execution is not None:
                continue
            add_case(
                caller=str(node.function_name or ""),
                callee="",
                file=str(node.file or ""),
                line=int(node.line or 0),
                expression=expression,
                variables=list(node.variables),
                dependency_node_ids=[node.node_id],
            )
            continue
        for callee in callees:
            if (
                trace_execution is not None
                and not _site_requires_llm(
                    _matching_boundary_site(
                        boundary_sites,
                        str(node.function_name or ""),
                        int(node.line or 0),
                        callee,
                    )
                )
            ):
                continue
            add_case(
                caller=str(node.function_name or ""),
                callee=callee,
                file=str(node.file or ""),
                line=int(node.line or 0),
                expression=expression,
                variables=list(node.variables),
                dependency_node_ids=[node.node_id],
            )

    cases: list[dict[str, Any]] = []
    for case in grouped.values():
        if not case["callees"] and not _case_has_non_call_evidence(case):
            continue
        case["case_id"] = f"C{len(cases) + 1}"
        cases.append(case)
    return cases


def _execution_scope(trace_execution) -> dict[str, Any]:
    if trace_execution is None:
        return {}
    by_function: dict[str, set[int]] = {}
    by_function_file: dict[tuple[str, str], set[int]] = {}
    for region in getattr(trace_execution, "regions", ()) or ():
        function = _function_tail(str(region.function_name or ""))
        if not function:
            continue
        lines = {
            int(line)
            for line in region.reachable_lines or ()
            if int(line) > 0
        }
        by_function.setdefault(function, set()).update(lines)
        file_key = _file_key(str(region.file or ""))
        if file_key:
            by_function_file.setdefault(
                (function, file_key),
                set(),
            ).update(lines)
    return {
        "by_function": by_function,
        "by_function_file": by_function_file,
    }


def _line_in_execution_scope(
    scope: dict[str, Any],
    function: str,
    file: str,
    line: int,
) -> bool:
    if not scope:
        return True
    if line <= 0:
        return False
    function_key = _function_tail(function)
    if not function_key:
        return False
    by_file = scope.get("by_function_file", {})
    file_key = _file_key(file)
    lines = by_file.get((function_key, file_key))
    if lines is None:
        lines = scope.get("by_function", {}).get(function_key)
    return lines is not None and line in lines


def _boundary_sites(
    trace_execution,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    result: dict[tuple[str, int, str], dict[str, Any]] = {}
    expansion = (
        getattr(trace_execution, "graph_expansion", None)
        if trace_execution is not None else None
    )
    for site in (expansion or {}).get("call_sites") or ():
        if not isinstance(site, dict):
            continue
        caller = _function_tail(str(site.get("caller") or ""))
        callee = _canonical_callee(str(site.get("callee") or ""))
        line = int(site.get("line", 0) or 0)
        if caller and callee and line > 0:
            result[(caller, line, callee)] = dict(site)
    return result


def _matching_boundary_site(
    sites: dict[tuple[str, int, str], dict[str, Any]],
    caller: str,
    line: int,
    callee: str,
) -> dict[str, Any] | None:
    return sites.get((
        _function_tail(caller),
        int(line),
        _canonical_callee(callee),
    ))


def _site_requires_llm(site: dict[str, Any] | None) -> bool:
    if site is None:
        return False
    status = str(site.get("status") or "").lower()
    if status in _UNKNOWN_BOUNDARY_STATUSES:
        return True
    return (
        str(site.get("kind") or "").lower() == "unknown"
        and not site.get("resolved_function")
    )


def _function_tail(function: str) -> str:
    return re.split(r"::|->|\.", function or "")[-1].strip()


def _file_key(file: str) -> str:
    return (file or "").replace("\\", "/").rsplit("/", 1)[-1]


def _case_callees(case: dict[str, Any]) -> list[str]:
    callees = case.get("callees")
    if isinstance(callees, list):
        return [str(callee) for callee in callees if str(callee)]
    callee = str(case.get("callee") or "")
    return [callee] if callee else []


def _case_has_non_call_evidence(case: dict[str, Any]) -> bool:
    text = str(case.get("expression") or "")
    return bool(
        case.get("variables")
        or _STATE_HINT_RE.search(text)
        or _LIFECYCLE_HINT_RE.search(text)
    )


def _callees_from_expression(expression: str) -> list[str]:
    callees: list[str] = []
    for match in re.finditer(
        r"(?<![\w:])(?P<callee>[A-Za-z_]\w*(?:::\w+)*"
        r"(?:(?:->|\.)[A-Za-z_]\w*)?)"
        r"(?:\s*<[^(){};]+>)?\s*\(",
        expression,
    ):
        callee = match.group("callee")
        if callee in _CALL_KEYWORDS or callee in callees:
            continue
        callees.append(callee)
    return callees


def _canonical_callee(callee: str) -> str:
    return re.split(r"::|->|\.", callee)[-1].split("<", 1)[0]


def _normalize_expression(expression: str) -> str:
    return re.sub(r"\s+", " ", expression).strip()


__all__ = ["recover_llm_semantic_facts"]
