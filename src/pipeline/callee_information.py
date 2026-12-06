"""Unified callee-information modes and path-exploration coverage audit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from semantic.api_contract_registry import default_registry


CALLEE_INFORMATION_MODES = frozenset({
    "expanded_source",
    "folded_contract",
    "external_contract",
    "unknown_boundary",
    "missing_body",
})


@dataclass(frozen=True)
class CalleeInformation:
    """One resolved or unresolved callee boundary on the execution path."""

    callee_id: str
    caller: str
    callee: str
    resolved_callee: str
    file: str
    line: int
    mode: str
    required_for_path: bool
    body_available: bool
    contract_available: bool
    explored: bool
    execution_certainty: str = "unknown"
    actual_params: tuple[str, ...] = ()
    condition_embedded: bool = False
    condition: str = ""
    guards: tuple[dict[str, Any], ...] = ()
    contract_id: str = ""
    resolution_status: str = ""
    reason: str = ""
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "callee_id": self.callee_id,
            "caller": self.caller or None,
            "callee": self.callee,
            "resolved_callee": self.resolved_callee or None,
            "file": self.file,
            "line": self.line,
            "mode": self.mode,
            "required_for_path": self.required_for_path,
            "body_available": self.body_available,
            "contract_available": self.contract_available,
            "explored": self.explored,
            "execution_certainty": self.execution_certainty,
            "actual_params": list(self.actual_params),
            "condition_embedded": self.condition_embedded,
            "condition": self.condition or None,
            "guards": [dict(item) for item in self.guards],
            "contract_id": self.contract_id or None,
            "resolution_status": self.resolution_status,
            "reason": self.reason,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class CalleeInformationAudit:
    """Coverage summary for all callee boundaries needed by the trace."""

    callees: tuple[CalleeInformation, ...] = ()
    coverage: dict[str, Any] = field(default_factory=dict)
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "coverage": dict(self.coverage),
            "callees": [item.to_dict() for item in self.callees],
            "diagnostics": list(self.diagnostics),
        }


def build_callee_information_audit(
    trace,
    semantic_context=None,
    *,
    call_candidates: Iterable[dict[str, Any]] = (),
    semantic_facts: Iterable[Any] = (),
) -> CalleeInformationAudit:
    """Classify every call site needed by the Stage 2 execution path."""
    expansion = getattr(trace, "graph_expansion", None) or {}
    call_sites = tuple(expansion.get("call_sites") or ())
    candidates = {
        (
            str(item.get("caller") or ""),
            int(item.get("line", 0) or 0),
            str(item.get("callee") or ""),
        ): item
        for item in call_candidates
        if isinstance(item, dict)
    }
    contracts = _semantic_contracts(semantic_context)
    semantic_facts = tuple(semantic_facts)
    api_registry = default_registry()
    region_functions = {
        _tail(str(getattr(region, "function_name", "") or ""))
        for region in (getattr(trace, "regions", ()) or ())
    }
    records: list[CalleeInformation] = []
    diagnostics: list[str] = []
    for index, call in enumerate(call_sites, 1):
        caller = str(call.get("caller") or "")
        callee = str(call.get("callee") or "")
        resolved = str(call.get("resolved_function") or "")
        status = str(call.get("status") or "")
        candidate = candidates.get((
            caller,
            int(call.get("line", 0) or 0),
            callee,
        ), {})
        certainty = str(
            candidate.get("execution_certainty")
            or "unknown"
        )
        contract_key = _tail(resolved or callee)
        semantic_contract = contracts.get(contract_key)
        api_contract = api_registry.get(resolved or callee)
        semantic_fact = _semantic_fact_for_call(
            semantic_facts,
            caller,
            int(call.get("line", 0) or 0),
            resolved or callee,
        )
        body_available = bool(
            status in {"expanded", "existing"}
            and _tail(resolved) in region_functions
        )
        contract_available = bool(
            status == "folded_contract"
            or semantic_contract is not None
            or api_contract is not None
            or semantic_fact is not None
        )
        contract_id = str(
            _field(semantic_contract, "contract_id", "")
            or (
                f"API:{getattr(api_contract, 'callee', '')}"
                if api_contract is not None else ""
            )
            or (
                str(getattr(semantic_fact, "id", "") or "")
                if semantic_fact is not None else ""
            )
        )
        mode = _callee_mode(
            status=status,
            resolved=resolved,
            body_available=body_available,
            contract_available=contract_available,
        )
        explored = mode in {
            "expanded_source",
            "folded_contract",
            "external_contract",
        }
        reason = _mode_reason(mode, status)
        if not explored:
            diagnostics.append(
                f"{caller}:{call.get('line', 0)} -> {callee}: {reason}"
            )
        records.append(CalleeInformation(
            callee_id=f"CI{index}",
            caller=caller,
            callee=callee,
            resolved_callee=resolved,
            file=str(call.get("file") or ""),
            line=int(call.get("line", 0) or 0),
            mode=mode,
            required_for_path=True,
            body_available=body_available,
            contract_available=contract_available,
            explored=explored,
            execution_certainty=certainty,
            actual_params=tuple(
                str(value)
                for value in call.get("actual_params") or ()
            ),
            condition_embedded=bool(
                candidate.get("condition_embedded")
            ),
            condition=str(candidate.get("condition") or ""),
            guards=tuple(
                dict(item)
                for item in candidate.get("guards") or ()
                if isinstance(item, dict)
            ),
            contract_id=contract_id,
            resolution_status=status,
            reason=reason,
            evidence=tuple(dict.fromkeys((
                *(
                    str(value)
                    for value in candidate.get("report_events") or ()
                ),
                *(
                    str(value)
                    for value in (
                        getattr(semantic_fact, "source_fact_ids", ())
                        if semantic_fact is not None else ()
                    )
                ),
            ))),
        ))

    mode_counts = _mode_counts(records)
    required = len(records)
    explored_count = sum(item.explored for item in records)
    return CalleeInformationAudit(
        callees=tuple(records),
        coverage={
            "required_callee_count": required,
            "explored_callee_count": explored_count,
            "unexplored_callee_count": required - explored_count,
            "coverage_rate": (
                explored_count / required if required else 1.0
            ),
            "all_required_explored": explored_count == required,
            "mode_counts": mode_counts,
            "unexplored_by_mode": {
                mode: sum(
                    item.mode == mode and not item.explored
                    for item in records
                )
                for mode in CALLEE_INFORMATION_MODES
                if any(
                    item.mode == mode and not item.explored
                    for item in records
                )
            },
        },
        diagnostics=tuple(diagnostics),
    )


def _callee_mode(
    *,
    status: str,
    resolved: str,
    body_available: bool,
    contract_available: bool,
) -> str:
    if status == "folded_contract":
        return "folded_contract"
    if body_available:
        return "expanded_source"
    if status in {"external_skipped", "vendored_skipped"}:
        return (
            "external_contract"
            if contract_available else
            "unknown_boundary"
        )
    if status in {"graph_unavailable", "depth_limited"} or (
        resolved and not body_available
    ):
        return "external_contract" if contract_available else "missing_body"
    return "external_contract" if contract_available else "unknown_boundary"


def _mode_reason(mode: str, status: str) -> str:
    if mode == "expanded_source":
        return "repository-local callee source is present in the execution trace"
    if mode == "folded_contract":
        return "condition-embedded simple callee folded to a return contract"
    if mode == "external_contract":
        return "callee body is unavailable but an explicit contract is supplied"
    if mode == "missing_body":
        return (
            "callee was resolved as internal but its body is unavailable "
            f"(resolution status: {status or 'unknown'})"
        )
    return "callee body and contract are both unavailable"


def _semantic_contracts(semantic_context) -> dict[str, Any]:
    raw = (
        semantic_context.get("contracts", ())
        if isinstance(semantic_context, dict)
        else getattr(semantic_context, "contracts", ())
    ) or ()
    result: dict[str, Any] = {}
    for contract in raw:
        name = str(_field(contract, "function", "") or "")
        if name:
            result[_tail(name)] = contract
    return result


def _semantic_fact_for_call(
    facts: Iterable[Any],
    caller: str,
    line: int,
    callee: str,
):
    wanted = _tail(callee)
    for fact in facts:
        if (
            str(getattr(fact, "function_name", "") or "") != caller
            or int(getattr(fact, "line", 0) or 0) != line
            or str(getattr(fact, "effect_type", "") or "") not in {
                "function_call",
                "function_call_contract",
                "function_return",
                "memory_effect",
            }
        ):
            continue
        text = " ".join((
            str(getattr(fact, "target", "") or ""),
            str(getattr(fact, "expression", "") or ""),
            str(getattr(fact, "metadata", {}).get("callee") or "")
            if isinstance(getattr(fact, "metadata", None), dict) else "",
        ))
        if wanted and wanted in text:
            return fact
    return None


def _field(value, name: str, default):
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _mode_counts(
    records: Iterable[CalleeInformation],
) -> dict[str, int]:
    counts = {mode: 0 for mode in sorted(CALLEE_INFORMATION_MODES)}
    for record in records:
        counts[record.mode] = counts.get(record.mode, 0) + 1
    return counts


def _tail(value: str) -> str:
    return (value or "").replace("->", "::").split("::")[-1]


__all__ = [
    "CALLEE_INFORMATION_MODES",
    "CalleeInformation",
    "CalleeInformationAudit",
    "build_callee_information_audit",
]
