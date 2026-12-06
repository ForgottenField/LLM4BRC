"""LLM-assisted contracts for callee boundaries without bodies."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

from pipeline.callee_information import CalleeInformationAudit
from pipeline.external_contract_cache import (
    ExternalCalleeContractCache,
    canonical_callee,
    normalize_contract,
)
from pipeline.semantic_facts import SemanticFact

_MAX_CASES = 12
_TOKEN_BUDGET = 16384

_SYSTEM_PROMPT = """You infer conservative external-callee contracts for
static-analysis path reasoning. You do not have the callee body. Treat every
claim as an LLM candidate and use only the supplied call, arguments, source
excerpt, platform, compile flags, and declaration evidence. Do not invent a
function implementation. Return JSON only."""

_PROMPT = """Infer semantic contracts for these unresolved callee boundaries.

Return:
{{
  "contracts": [
    {{
      "case_id": "UC1",
      "callee": "...",
      "contract_kind": "pure_function | read_only | side_effecting | unknown",
      "return_expression": "... or empty",
      "return_domain": "... or empty",
      "return_on_success": "... or empty",
      "return_on_failure": "... or empty",
      "preconditions": ["..."],
      "memory_reads": ["..."],
      "memory_writes": ["..."],
      "writes_on_success": ["argument[0] or a named output"],
      "writes_on_failure": [],
      "initializes_on_success": ["argument[0] or a named output"],
      "initializes_on_failure": [],
      "noreturn": false,
      "ownership_transfer": "none | caller | callee | borrowed",
      "side_effects": ["..."],
      "purity": "pure | read_only | impure | unknown",
      "platform_assumptions": ["..."],
      "certainty": "definite | possible | unknown",
      "evidence_refs": ["UC1"],
      "reason": "..."
    }}
  ]
}}

Cases:
{cases}
"""


def recover_unknown_callee_contracts(
    analyzer,
    parsed_report,
    audit: CalleeInformationAudit,
    *,
    trace=None,
    compile_commands: str | Path | None = None,
    max_cases: int = _MAX_CASES,
    contract_cache: ExternalCalleeContractCache | None = None,
) -> tuple[SemanticFact, ...]:
    """Resolve cache hits first and ask one LLM call for remaining contracts."""
    cases = _unknown_cases(
        audit,
        trace=trace,
        compile_commands=compile_commands,
        max_cases=max_cases,
    )
    if not cases:
        return ()
    cached: list[tuple[dict[str, Any], dict[str, Any]]] = []
    misses_by_key: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        if contract_cache is None:
            misses_by_key.setdefault(
                str(case["case_id"]),
                [],
            ).append(case)
            continue
        hit = contract_cache.get(case)
        if hit is not None:
            cached.append((case, hit[1]))
        else:
            key = contract_cache.key(case)
            misses_by_key.setdefault(key, []).append(case)

    facts: list[SemanticFact] = []
    for case, contract in cached:
        fact = _contract_fact(
            _with_evidence(contract, str(case["case_id"])),
            {str(case["case_id"]): case},
            len(facts) + 1,
        )
        if fact is not None:
            facts.append(fact)
    misses = [
        grouped_cases[0]
        for grouped_cases in misses_by_key.values()
    ]
    if not misses:
        return tuple(facts)
    if getattr(analyzer, "_provider", None) is None:
        return tuple(facts)

    metadata = getattr(parsed_report, "metadata", None)
    prompt = _PROMPT.format(cases="\n".join(
        json.dumps(case, ensure_ascii=False, sort_keys=True)
        for case in misses
    ))
    del metadata
    try:
        if contract_cache is not None:
            contract_cache.stats.llm_calls += 1
            contract_cache.stats.llm_cases += len(misses)
        raw = analyzer._call_llm(
            _SYSTEM_PROMPT,
            prompt,
            max_tokens=_TOKEN_BUDGET,
        )
        response_metadata = (
            getattr(analyzer, "_last_llm_response_metadata", {}) or {}
        )
        if (
            not raw.strip()
            or response_metadata.get("finish_reason")
            in {"length", "max_tokens"}
        ):
            return tuple(facts)
        payload = analyzer._parse_json_response(
            raw,
            "unknown_callee_contracts",
        )
    except (json.JSONDecodeError, RuntimeError, ValueError):
        return tuple(facts)

    cases_by_id = {
        str(case["case_id"]): case
        for grouped_cases in misses_by_key.values()
        for case in grouped_cases
    }
    prompt_cases_by_id = {
        str(case["case_id"]): case
        for case in misses
    }
    prompt_key_by_id = {
        ref: (
            contract_cache.key(case)
            if contract_cache is not None
            else ref
        )
        for ref, case in prompt_cases_by_id.items()
    }
    written_keys: set[str] = set()
    for item in payload.get("contracts") or ():
        refs = tuple(
            str(ref)
            for ref in item.get("evidence_refs") or ()
            if str(ref) in prompt_cases_by_id
        ) if isinstance(item, dict) else ()
        if not refs:
            refs = tuple(
                str(item.get("case_id") or "")
                for _ in (0,)
                if str(item.get("case_id") or "") in prompt_cases_by_id
            ) if isinstance(item, dict) else ()
        for ref in refs:
            prompt_case = prompt_cases_by_id[ref]
            key = prompt_key_by_id[ref]
            target_cases = misses_by_key[key]
            contract = normalize_contract(
                item,
                expected_callee=str(prompt_case["callee"]),
            )
            if contract is None:
                continue
            for case in target_cases:
                fact = _contract_fact(
                    _with_evidence(contract, str(case["case_id"])),
                    cases_by_id,
                    len(facts) + 1,
                )
                if fact is not None:
                    facts.append(fact)
            if (
                contract_cache is not None
                and key not in written_keys
            ):
                contract_cache.put(prompt_case, contract)
                written_keys.add(key)
    return tuple(facts)


def _unknown_cases(
    audit: CalleeInformationAudit,
    *,
    trace,
    compile_commands: str | Path | None,
    max_cases: int,
) -> list[dict[str, Any]]:
    call_sites = {
        (
            str(item.get("caller") or ""),
            int(item.get("line", 0) or 0),
            str(item.get("callee") or ""),
        ): item
        for item in (
            (getattr(trace, "graph_expansion", None) or {}).get(
                "call_sites", ()
            )
            if trace is not None else ()
        )
    }
    result: list[dict[str, Any]] = []
    for record in audit.callees:
        if record.mode not in {"unknown_boundary", "missing_body"}:
            continue
        call = call_sites.get((
            record.caller,
            record.line,
            record.callee,
        ), {})
        result.append({
            "case_id": f"UC{len(result) + 1}",
            "caller": record.caller,
            "callee": record.resolved_callee or record.callee,
            "call_expression": _call_expression(record, call),
            "actual_params": list(record.actual_params),
            "file": record.file,
            "line": record.line,
            "resolution_status": record.resolution_status,
            "missing_reason": record.reason,
            "execution_certainty": record.execution_certainty,
            "condition_embedded": record.condition_embedded,
            "condition": record.condition,
            "guards": [dict(guard) for guard in record.guards],
            "source_excerpt": _source_excerpt(record.file, record.line),
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "byte_order": sys.byteorder,
            },
            "compile_command": _compile_command(
                compile_commands,
                record.file,
            ),
        })
        if len(result) >= max_cases:
            break
    return result


def _contract_fact(
    item: Any,
    cases_by_id: dict[str, dict[str, Any]],
    index: int,
) -> SemanticFact | None:
    if not isinstance(item, dict):
        return None
    refs = tuple(
        str(ref)
        for ref in item.get("evidence_refs") or ()
        if str(ref) in cases_by_id
    )
    if not refs:
        return None
    case = cases_by_id[refs[0]]
    callee = str(item.get("callee") or "")
    if not _same_callee(callee, str(case["callee"])):
        return None
    contract = normalize_contract(
        item,
        expected_callee=str(case["callee"]),
    )
    if contract is None:
        return None
    contract_kind = str(contract["contract_kind"])
    certainty = str(contract["certainty"])
    return_expression = str(contract["return_expression"])
    memory_reads = tuple(contract["memory_reads"])
    memory_writes = tuple(contract["memory_writes"])
    side_effects = tuple(contract["side_effects"])
    purity = str(contract["purity"])
    predicate = (
        f"{callee} external contract returns {return_expression}"
        if return_expression
        else f"{callee} external contract"
    )
    return SemanticFact(
        fact_id=f"UC{index}",
        kind="call_contract",
        subject=callee,
        predicate=predicate,
        expression=str(case["call_expression"]),
        condition=str(case.get("condition") or ""),
        modality="must" if certainty == "definite" else "may",
        payload={
            "callee": callee,
            "external_contract": True,
            "llm_inferred": True,
            "contract_kind": contract_kind,
            "return_expression": return_expression,
            "return_domain": str(contract["return_domain"]),
            "preconditions": list(contract["preconditions"]),
            "memory_reads": list(memory_reads),
            "memory_writes": list(memory_writes),
            "side_effects": list(side_effects),
            "purity": purity,
            "platform_assumptions": list(
                contract["platform_assumptions"]
            ),
            "certainty": certainty,
            "condition_embedded": bool(
                case.get("condition_embedded")
            ),
            "path_guard_contract": bool(
                case.get("condition_embedded")
            ),
            "evidence_refs": list(refs),
            "reasoning": str(contract["reason"]),
        },
        function_name=str(case.get("caller") or ""),
        file=str(case.get("file") or ""),
        line=int(case.get("line", 0) or 0),
        source_text=str(case.get("source_excerpt") or ""),
        provenance="llm_candidate",
        confidence="candidate",
    )


def _call_expression(
    record,
    call: dict[str, Any],
) -> str:
    if call.get("callee"):
        params = ", ".join(
            str(value) for value in record.actual_params
        )
        return f"{call['callee']}({params})"
    return record.callee


def _source_excerpt(file: str, line: int) -> str:
    if not file or line <= 0:
        return ""
    path = Path(file)
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
    except OSError:
        return ""
    lo = max(1, line - 2)
    hi = min(len(lines), line + 2)
    return "\n".join(
        f"{number}: {lines[number - 1]}"
        for number in range(lo, hi + 1)
    )


def _compile_command(
    compile_commands: str | Path | None,
    source_file: str,
) -> str:
    if not compile_commands:
        return ""
    path = Path(compile_commands)
    if not path.is_file():
        return ""
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(entries, list):
        return ""
    wanted = Path(source_file).resolve()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_file = str(entry.get("file") or "")
        directory = str(entry.get("directory") or "")
        candidate = Path(raw_file)
        if not candidate.is_absolute():
            candidate = Path(directory) / candidate
        if candidate.resolve() != wanted:
            continue
        command = entry.get("command")
        if isinstance(command, str):
            return " ".join(command.split())[:2000]
        arguments = entry.get("arguments")
        if isinstance(arguments, list):
            return " ".join(str(item) for item in arguments)[:2000]
    return ""


def _same_callee(left: str, right: str) -> bool:
    return bool(
        left
        and right
        and canonical_callee(left) == canonical_callee(right)
    )


def _with_evidence(
    contract: dict[str, Any],
    case_id: str,
) -> dict[str, Any]:
    return {**contract, "evidence_refs": [case_id]}


__all__ = ["recover_unknown_callee_contracts"]
