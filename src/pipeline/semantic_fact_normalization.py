"""Normalization, deduplication, and validation for semantic facts."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable

from graph.pdg.models import SDG
from pipeline.semantic_dependencies import BugRelevantSemanticDependencySet
from pipeline.semantic_facts import SemanticFact, SemanticFactSet

_SUPPORTED_KINDS = frozenset({
    "value_domain",
    "numeric_relation",
    "nullability",
    "implication",
    "alias",
    "memory_effect",
    "lifecycle",
    "call_contract",
    "guard_effect",
    "call_effect",
    "state_effect",
    "return_contract",
    "object_invariant",
    "temporal",
    "unresolved_call",
})


def normalize_semantic_facts(
    facts: Iterable[SemanticFact],
    dependency_set: BugRelevantSemanticDependencySet,
    *,
    sdg: SDG | None = None,
) -> SemanticFactSet:
    """Canonicalize, validate, merge, and compact semantic facts."""
    accepted: list[SemanticFact] = []
    rejected: list[dict] = []
    stats: dict[str, int] = defaultdict(int)
    node_map = {node.node_id: node for node in dependency_set.nodes}

    for fact in facts:
        stats["input"] += 1
        problem = _validation_problem(
            fact,
            dependency_set,
            node_map,
            sdg,
        )
        if problem:
            stats["rejected"] += 1
            rejected.append({
                "fact_id": fact.fact_id,
                "kind": fact.kind,
                "subject": fact.subject,
                "reason": problem,
            })
            continue
        accepted.append(_canonicalize(fact))

    merged: list[SemanticFact] = []
    simple: dict[tuple, SemanticFact] = {}
    temporal_groups: dict[tuple[str, str], list[SemanticFact]] = defaultdict(list)
    contract_groups: dict[tuple[str, str, int], list[SemanticFact]] = defaultdict(list)
    for fact in accepted:
        if fact.kind == "temporal":
            temporal_groups[(fact.function_name, fact.subject)].append(fact)
            continue
        if fact.kind == "call_contract":
            contract_groups[(fact.function_name, fact.subject, fact.line)].append(fact)
            continue
        key = _dedupe_key(fact)
        if key in simple:
            stats["merged"] += 1
            simple[key] = _merge_facts(simple[key], fact)
            continue
        simple[key] = fact
    merged.extend(simple.values())

    for (function_name, subject), group in temporal_groups.items():
        sequence = _temporal_sequence(group, node_map)
        if len(group) > 1:
            stats["temporal_compressed"] += len(group) - 1
        candidate = any(
            fact.provenance == "llm_candidate" for fact in group
        )
        evidence_refs = sorted({
            str(ref)
            for fact in group
            for ref in fact.payload.get("evidence_refs", ())
        })
        merged.append(SemanticFact(
            fact_id=group[0].fact_id,
            kind="temporal",
            subject=subject,
            predicate=(
                "order(" + " < ".join(sequence) + ")"
                if sequence else group[0].predicate
            ),
            expression=group[0].expression,
            condition=group[0].condition,
            modality=group[0].modality,
            payload={
                "sequence": sequence,
                **({"candidate": True} if candidate else {}),
                **(
                    {"evidence_refs": evidence_refs}
                    if evidence_refs else {}
                ),
            },
            function_name=function_name,
            file=group[0].file,
            line=max(fact.line for fact in group),
            dependency_node_ids=tuple(dict.fromkeys(
                node_id
                for fact in group
                for node_id in fact.dependency_node_ids
            )),
            source_text=group[0].source_text,
            provenance=(
                "llm_candidate" if candidate else group[0].provenance
            ),
            confidence=(
                "candidate" if candidate else group[0].confidence
            ),
        ))

    for (function_name, callee, line), group in contract_groups.items():
        inputs: list[str] = []
        outputs: list[str] = []
        merged_lists: dict[str, list[str]] = {
            key: []
            for key in (
                "preconditions",
                "memory_reads",
                "memory_writes",
                "side_effects",
                "platform_assumptions",
            )
        }
        extra_payload: dict[str, Any] = {}
        for fact in group:
            for name in fact.payload.get("inputs", ()):
                if name not in inputs:
                    inputs.append(name)
            for name in fact.payload.get("outputs", ()):
                if name not in outputs:
                    outputs.append(name)
            for key, values in merged_lists.items():
                for value in fact.payload.get(key) or ():
                    text = str(value)
                    if text and text not in values:
                        values.append(text)
            for key in (
                "external_contract",
                "llm_inferred",
                "contract_kind",
                "return_expression",
                "return_domain",
                "purity",
                "certainty",
                "condition_embedded",
                "path_guard_contract",
                "reasoning",
            ):
                value = fact.payload.get(key)
                if value not in (None, "", (), []) and key not in extra_payload:
                    extra_payload[key] = value
        if len(group) > 1:
            stats["contracts_merged"] += len(group) - 1
        candidate = any(
            fact.provenance == "llm_candidate" for fact in group
        )
        evidence_refs = sorted({
            str(ref)
            for fact in group
            for ref in fact.payload.get("evidence_refs", ())
        })
        merged.append(SemanticFact(
            fact_id=group[0].fact_id,
            kind="call_contract",
            subject=callee,
            predicate=f"inputs={inputs};outputs={outputs}",
            expression=group[0].expression,
            condition=next(
                (fact.condition for fact in group if fact.condition),
                "",
            ),
            modality=(
                "must"
                if any(fact.modality == "must" for fact in group)
                else "may"
            ),
            payload={
                "callee": callee,
                "inputs": inputs,
                "outputs": outputs,
                **{
                    key: values
                    for key, values in merged_lists.items()
                    if values
                },
                **extra_payload,
                **({"candidate": True} if candidate else {}),
                **(
                    {"evidence_refs": evidence_refs}
                    if evidence_refs else {}
                ),
            },
            function_name=function_name,
            file=group[0].file,
            line=line,
            dependency_node_ids=tuple(dict.fromkeys(
                node_id
                for fact in group
                for node_id in fact.dependency_node_ids
            )),
            source_text=group[0].source_text,
            provenance=(
                "llm_candidate" if candidate else group[0].provenance
            ),
            confidence=(
                "candidate" if candidate else group[0].confidence
            ),
        ))

    lifecycle_keys = {
        (fact.function_name, fact.subject, fact.payload.get("action"))
        for fact in merged
        if fact.kind == "lifecycle"
    }
    compacted: list[SemanticFact] = []
    for fact in merged:
        if fact.kind == "memory_effect":
            callee = str(fact.payload.get("callee") or "")
            if callee in {"__builtin_offsetof", "__builtin_expect"}:
                stats["redundant_effects"] += 1
                continue
            if (
                (fact.function_name, fact.subject, "free") in lifecycle_keys
                or (fact.function_name, fact.subject, "delete") in lifecycle_keys
            ) and (
                fact.payload.get("freed")
                or fact.payload.get("effect") in {"release", "free"}
            ):
                stats["redundant_effects"] += 1
                continue
        compacted.append(fact)

    normalized: list[SemanticFact] = []
    for index, fact in enumerate(
        sorted(
            compacted,
            key=lambda item: (
                item.file,
                item.function_name,
                item.line,
                item.kind,
                item.subject,
            ),
        ),
        1,
    ):
        normalized.append(SemanticFact(
            **{
                **fact.__dict__,
                "fact_id": f"NF{index}",
            }
        ))
    return SemanticFactSet(
        facts=tuple(normalized),
        diagnostics=dependency_set.diagnostics,
        rejected_facts=tuple(rejected),
        normalization_stats=dict(stats),
    )


def _validation_problem(
    fact: SemanticFact,
    dependency_set: BugRelevantSemanticDependencySet,
    node_map: dict,
    sdg: SDG | None,
) -> str:
    if fact.kind not in _SUPPORTED_KINDS:
        return "unsupported fact kind"
    if not fact.subject.strip():
        return "empty subject"
    if not fact.predicate.strip():
        return "empty predicate"
    if fact.kind == "alias" and fact.subject == str(
        fact.payload.get("target", "")
    ):
        return "self alias"
    if fact.kind == "temporal":
        before = fact.payload.get("before")
        after = fact.payload.get("after")
        before_refs = _node_refs(before)
        after_refs = _node_refs(after)
        if not (before_refs and after_refs) and not fact.dependency_node_ids:
            return "temporal fact lacks ordered evidence"
        if (
            before_refs
            and after_refs
            and any(
                ref not in node_map
                for ref in (*before_refs, *after_refs)
            )
        ):
            return "temporal endpoint is missing from the dependency graph"
        if before_refs and after_refs and before_refs == after_refs:
            return "temporal self edge"
    if (
        fact.kind == "call_contract"
        and sdg is not None
        and not fact.payload.get("external_contract")
    ):
        callee = fact.payload.get("callee") or fact.subject
        if callee and not (
            sdg.get_pdg(callee) is not None
            or (
                getattr(sdg, "callgraph", None) is not None
                and callee in sdg.callgraph.functions
            )
        ):
            return "call contract target is unresolved"
    if fact.kind == "value_domain":
        domain = fact.payload.get("domain")
        if not isinstance(domain, list) or len(domain) < 2:
            return "value-domain fact lacks a finite domain"
        if not all(_finite_domain_value(value) for value in domain):
            return "value-domain fact contains a non-finite value"
    if fact.kind == "lifecycle" and not fact.payload.get("action"):
        return "lifecycle fact lacks action"
    if fact.kind == "implication" and not (
        fact.condition
        and fact.payload.get("target")
        and fact.payload.get("state")
    ):
        return "implication fact lacks condition or target state"
    if fact.kind == "guard_effect" and not (
        fact.expression
        and fact.payload.get("activation_block") is not None
        and isinstance(fact.payload.get("continuation_truth"), bool)
    ):
        return "guard effect lacks activation or continuation truth"
    if fact.kind == "call_effect" and not (
        fact.expression
        and fact.payload.get("callee")
        and fact.payload.get("field")
    ):
        return "call effect lacks assignment or callee evidence"
    if fact.kind == "state_effect" and not (
        fact.payload.get("container")
        and fact.payload.get("operation") in {"set", "clear", "reset"}
    ):
        return "state effect lacks container or operation"
    if fact.kind == "return_contract" and not (
        fact.payload.get("callee")
        and fact.payload.get("returns") in {"0", "1", "true", "false"}
    ):
        return "return contract lacks constant result"
    if fact.kind == "object_invariant" and not (
        fact.payload.get("object")
        and fact.payload.get("size_field")
        and fact.payload.get("pointer_field")
    ):
        return "object invariant lacks field mapping"
    if fact.provenance == "llm_candidate":
        if not fact.payload.get("evidence_refs"):
            # The LLM producer validates refs before this layer; an empty list
            # means the candidate did not cite a supplied case.
            return "LLM candidate lacks evidence"
        if fact.confidence != "candidate":
            return "invalid LLM candidate confidence"
    elif fact.kind not in {"unresolved_call"}:
        if not fact.dependency_node_ids and not fact.source_text:
            return "source fact lacks dependency or source evidence"
    return ""


def _canonicalize(fact: SemanticFact) -> SemanticFact:
    subject = re.sub(r"\s+", "", fact.subject or "")
    payload = dict(fact.payload)
    if fact.kind == "alias":
        target = re.sub(r"\s+", "", str(payload.get("target", "")))
        left, right = sorted((subject, target))
        subject = left
        payload["target"] = right
    predicate = " ".join((fact.predicate or "").split())
    expression = " ".join((fact.expression or "").split())
    return SemanticFact(
        **{
            **fact.__dict__,
            "subject": subject,
            "predicate": predicate,
            "expression": expression,
            "payload": payload,
        }
    )


def _finite_domain_value(value: object) -> bool:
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


def _dedupe_key(fact: SemanticFact) -> tuple:
    if fact.kind == "alias":
        pair = tuple(sorted((
            fact.subject,
            str(fact.payload.get("target", "")),
        )))
        return (fact.kind, fact.function_name, pair)
    if fact.kind == "memory_effect":
        return (
            fact.kind,
            fact.function_name,
            fact.subject,
            fact.payload.get("callee"),
            str(fact.payload.get("memory_access") or ""),
            tuple(sorted(str(item) for item in (
                fact.payload.get("memory_reads") or ()
            ))),
            tuple(sorted(str(item) for item in (
                fact.payload.get("memory_writes") or ()
            ))),
        )
    return (
        fact.kind,
        fact.function_name,
        fact.subject,
        fact.condition,
        fact.line,
    )


def _merge_facts(left: SemanticFact, right: SemanticFact) -> SemanticFact:
    payload = dict(left.payload)
    payload.update({
        key: value for key, value in right.payload.items()
        if key not in payload
    })
    if left.kind == "memory_effect":
        for key in ("memory_reads", "memory_writes"):
            values = list(dict.fromkeys((
                *(
                    left.payload.get(key)
                    if isinstance(left.payload.get(key), list)
                    else ()
                ),
                *(
                    right.payload.get(key)
                    if isinstance(right.payload.get(key), list)
                    else ()
                ),
            )))
            if values:
                payload[key] = values
        detailed: list[dict] = []
        for fact in (left, right):
            for item in fact.payload.get("memory_accesses") or ():
                if isinstance(item, dict) and item not in detailed:
                    detailed.append(dict(item))
        if detailed:
            payload["memory_accesses"] = detailed
    return SemanticFact(
        **{
            **left.__dict__,
            "payload": payload,
            "dependency_node_ids": tuple(dict.fromkeys((
                *left.dependency_node_ids,
                *right.dependency_node_ids,
            ))),
            "line": min(
                value for value in (left.line, right.line) if value > 0
            ) if left.line or right.line else 0,
            "modality": (
                "must"
                if left.modality == right.modality == "must"
                else "may"
            ),
        }
    )


def _temporal_sequence(group: list[SemanticFact], node_map: dict) -> list[str]:
    node_ids: list[str] = []
    for fact in group:
        before = fact.payload.get("before")
        after = fact.payload.get("after")
        for node_id in (*_node_refs(before), *_node_refs(after)):
            if node_id and node_id not in node_ids:
                node_ids.append(node_id)
    return sorted(
        node_ids,
        key=lambda node_id: (
            node_map[node_id].line if node_id in node_map else 0,
            node_id,
        ),
    )


def _node_refs(value) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(dict.fromkeys(
            str(item) for item in value if str(item)
        ))
    return ()


__all__ = ["normalize_semantic_facts"]
