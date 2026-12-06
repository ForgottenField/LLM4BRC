"""Unified constraint IR shared by report-path and semantic analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from pipeline.execution_constraints import ConstraintRepresentation
from pipeline.path_constraint_ir import PathConstraintIRSet
from pipeline.semantic_fact_ir import SemanticFactIRSet
from pipeline.semantic_constraints import SemanticConstraintRecovery


@dataclass(frozen=True)
class ConstraintAtom:
    """One canonical path, state, or semantic constraint record."""

    atom_id: str
    kind: str
    scope: str
    modality: str
    subject: str
    formula: str
    function_name: str = ""
    file: str = ""
    line: int = 0
    node_id: str = ""
    invocation_id: str = ""
    temporal_index: int | None = None
    source_atom_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    provenance: str = ""
    confidence: str = ""
    status: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "atom_id": self.atom_id,
            "kind": self.kind,
            "scope": self.scope,
            "modality": self.modality,
            "subject": self.subject,
            "formula": self.formula,
            "function_name": self.function_name or None,
            "file": self.file,
            "line": self.line,
            "node_id": self.node_id or None,
            "invocation_id": self.invocation_id or None,
            "temporal_index": self.temporal_index,
            "source_atom_ids": list(self.source_atom_ids),
            "evidence_ids": list(self.evidence_ids),
            "provenance": self.provenance,
            "confidence": self.confidence,
            "status": self.status,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class UnifiedConstraintIR:
    """One IR projected into report-path, semantic, and global views."""

    atoms: tuple[ConstraintAtom, ...]
    report_path_atom_ids: tuple[str, ...] = ()
    semantic_atom_ids: tuple[str, ...] = ()
    global_atom_ids: tuple[str, ...] = ()
    candidate_atom_ids: tuple[str, ...] = ()
    canonical_aliases: dict[str, str] = field(default_factory=dict)
    diagnostics: tuple[str, ...] = ()

    def atom(self, atom_id: str) -> ConstraintAtom | None:
        return next(
            (atom for atom in self.atoms if atom.atom_id == atom_id),
            None,
        )

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for atom in self.atoms:
            counts[atom.kind] = counts.get(atom.kind, 0) + 1
        return dict(sorted(counts.items()))

    def canonical_atom_id(self, atom_id: str) -> str:
        return self.canonical_aliases.get(atom_id, atom_id)

    @property
    def canonical_duplicate_count(self) -> int:
        return sum(
            atom_id != canonical
            for atom_id, canonical in self.canonical_aliases.items()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "atom_count": len(self.atoms),
            "atom_counts": self.counts(),
            "report_path_atom_ids": list(self.report_path_atom_ids),
            "semantic_atom_ids": list(self.semantic_atom_ids),
            "global_atom_ids": list(self.global_atom_ids),
            "candidate_atom_ids": list(self.candidate_atom_ids),
            "canonical_duplicate_count": self.canonical_duplicate_count,
            "canonical_aliases": dict(self.canonical_aliases),
            "atoms": [atom.to_dict() for atom in self.atoms],
            "diagnostics": list(self.diagnostics),
        }


def build_unified_constraint_ir(
    representation: ConstraintRepresentation,
    recovery: SemanticConstraintRecovery | None,
) -> UnifiedConstraintIR:
    """Project existing Stage 4/5 records into one stable IR."""
    atoms: list[ConstraintAtom] = []
    report_ids: list[str] = []
    semantic_ids: list[str] = []
    global_ids: list[str] = []
    candidate_ids: list[str] = []

    for constraint in representation.path_constraints:
        atom = ConstraintAtom(
            atom_id=constraint.constraint_id,
            kind="path_decision",
            scope="report_path",
            modality="must" if constraint.enforceable else "may",
            subject=constraint.condition,
            formula=constraint.render(),
            function_name=constraint.function_name,
            file=constraint.file,
            line=constraint.line,
            node_id=constraint.node_id,
            invocation_id=constraint.invocation_id,
            temporal_index=constraint.block_position,
            provenance=constraint.source,
            confidence=(
                "high" if constraint.enforceable else "low"
            ),
            status=constraint.status,
            metadata={
                "operator": constraint.operator,
                "value": constraint.value,
                "event_numbers": list(constraint.event_numbers),
                "selected_blocks": list(constraint.selected_blocks),
                "excluded_blocks": list(constraint.excluded_blocks),
                "symbol_versions": dict(
                    constraint.symbol_versions
                ),
                "versioned_condition": (
                    constraint.versioned_condition or None
                ),
                "null_symbols": dict(constraint.null_symbols),
            },
        )
        atoms.append(atom)
        report_ids.append(atom.atom_id)

    for transition in representation.state_transitions:
        atom = ConstraintAtom(
            atom_id=transition.transition_id,
            kind=(
                "call_effect"
                if transition.kind == "call"
                else "return_contract"
                if transition.kind == "return"
                else "state_effect"
            ),
            scope="report_path",
            modality="must",
            subject=transition.subject,
            formula=transition.render(),
            function_name=transition.function_name,
            file=transition.file,
            line=transition.line,
            node_id=transition.node_id,
            temporal_index=transition.block_position,
            source_atom_ids=transition.guard_constraint_ids,
            provenance="pdg",
            confidence=transition.confidence,
            status="resolved",
            metadata={
                "value": transition.value,
                "expression": transition.expression,
                "branch_induced": transition.branch_induced,
                "call_depth": transition.call_depth,
                "invocation_id": transition.invocation_id,
                "subject_version": transition.subject_version,
                "pre_state": transition.pre_state,
                "post_state": transition.post_state,
                "null_dereference": transition.null_dereference,
                "null_pointer": transition.null_pointer or None,
                "null_pointer_version": (
                    transition.null_pointer_version or None
                ),
            },
        )
        atoms.append(atom)
        report_ids.append(atom.atom_id)

    if recovery is not None:
        for fact in recovery.fact_set.facts:
            atom = ConstraintAtom(
                atom_id=fact.fact_id,
                kind="semantic_fact",
                scope=(
                    "global"
                    if not fact.function_name else "interprocedural"
                ),
                modality=fact.modality,
                subject=fact.subject,
                formula=fact.expression or fact.predicate,
                function_name=fact.function_name,
                file=fact.file,
                line=fact.line,
                temporal_index=fact.temporal_index,
                evidence_ids=fact.dependency_node_ids,
                provenance=fact.provenance,
                confidence=fact.confidence,
                status="candidate"
                if fact.provenance == "llm_candidate" else "resolved",
                metadata=dict(fact.payload),
            )
            atoms.append(atom)
            if atom.scope == "global":
                global_ids.append(atom.atom_id)
            else:
                semantic_ids.append(atom.atom_id)
            if atom.status == "candidate":
                candidate_ids.append(atom.atom_id)

        for constraint in recovery.constraints:
            scope = (
                "global"
                if constraint.function_role == "global"
                else "candidate"
                if constraint.provenance == "llm_candidate"
                else "interprocedural"
            )
            atom = ConstraintAtom(
                atom_id=constraint.constraint_id,
                kind=constraint.kind,
                scope=scope,
                modality=(
                    "may"
                    if constraint.confidence in {"candidate", "unknown"}
                    else "must"
                ),
                subject=constraint.subject,
                formula=constraint.render(),
                function_name=constraint.function_name,
                file=constraint.file,
                line=constraint.line,
                source_atom_ids=constraint.fact_ids,
                provenance=constraint.provenance,
                confidence=constraint.confidence,
                status="resolved",
                metadata=dict(constraint.summary),
            )
            atoms.append(atom)
            if scope == "global":
                global_ids.append(atom.atom_id)
            elif scope == "candidate":
                candidate_ids.append(atom.atom_id)
            else:
                semantic_ids.append(atom.atom_id)

    diagnostics = list(representation.diagnostics)
    if recovery is not None:
        diagnostics.extend(recovery.diagnostics)
    atoms = _deduplicate_atoms(atoms)
    canonical_aliases = _canonical_aliases(atoms)
    return UnifiedConstraintIR(
        atoms=tuple(atoms),
        report_path_atom_ids=tuple(dict.fromkeys(report_ids)),
        semantic_atom_ids=tuple(dict.fromkeys(semantic_ids)),
        global_atom_ids=tuple(dict.fromkeys(global_ids)),
        candidate_atom_ids=tuple(dict.fromkeys(candidate_ids)),
        canonical_aliases=canonical_aliases,
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


def build_unified_constraint_ir_from_ir(
    path_constraint_ir: PathConstraintIRSet,
    semantic_fact_ir: SemanticFactIRSet,
) -> UnifiedConstraintIR:
    """Project path decisions and normalized semantic facts into one IR."""
    atoms: list[ConstraintAtom] = []
    report_ids: list[str] = []
    semantic_ids: list[str] = []
    for constraint in path_constraint_ir.path_constraints:
        atom = ConstraintAtom(
            atom_id=constraint.constraint_id,
            kind="path_decision",
            scope="report_path",
            modality="must" if constraint.enforceable else "may",
            subject=constraint.condition,
            formula=constraint.render(),
            function_name=constraint.function_name,
            file=constraint.file,
            line=constraint.line,
            node_id=constraint.node_id,
            invocation_id=constraint.invocation_id,
            temporal_index=constraint.block_position,
            provenance=constraint.source,
            confidence="high" if constraint.enforceable else "low",
            status=constraint.status,
            metadata={
                "operator": constraint.operator,
                "value": constraint.value,
                "event_numbers": list(constraint.event_numbers),
                "selected_blocks": list(constraint.selected_blocks),
                "excluded_blocks": list(constraint.excluded_blocks),
            },
        )
        atoms.append(atom)
        report_ids.append(atom.atom_id)

    for fact in semantic_fact_ir.facts:
        atom = ConstraintAtom(
            atom_id=fact.id,
            kind=fact.effect_type,
            scope=fact.scope,
            modality=(
                "must" if fact.certainty == "definite" else "may"
            ),
            subject=fact.target,
            formula=(
                f"{fact.target} = {fact.expression}"
                if fact.effect_type == "value_assignment"
                else fact.expression
            ),
            function_name=fact.function_name,
            file=fact.source_location.rsplit(":", 1)[0],
            line=fact.line,
            invocation_id=str(
                fact.metadata.get("invocation_id") or ""
            ),
            temporal_index=(
                int(fact.metadata["report_event_number"])
                if fact.metadata.get("report_event_number")
                else None
            ),
            source_atom_ids=fact.source_fact_ids,
            evidence_ids=fact.source_fact_ids,
            provenance=fact.evidence_type,
            confidence=fact.certainty,
            status=fact.validation_status,
            metadata={
                "pre_state": fact.pre_state,
                "post_state": fact.post_state,
                "guard": fact.guard,
                "related_variables": list(fact.related_variables),
                "memory_access": fact.memory_access,
                "memory_reads": list(fact.memory_reads),
                "memory_writes": list(fact.memory_writes),
                "memory_state": fact.memory_state,
                "memory_accesses": [
                    access.to_dict() for access in fact.memory_accesses
                ],
                **dict(fact.metadata),
            },
        )
        atoms.append(atom)
        semantic_ids.append(atom.atom_id)

    deduplicated = _deduplicate_atoms(atoms)
    aliases = _canonical_aliases(deduplicated)
    return UnifiedConstraintIR(
        atoms=tuple(deduplicated),
        report_path_atom_ids=tuple(report_ids),
        semantic_atom_ids=tuple(semantic_ids),
        canonical_aliases=aliases,
        diagnostics=tuple(path_constraint_ir.diagnostics),
    )


def _deduplicate_atoms(
    atoms: Iterable[ConstraintAtom],
) -> list[ConstraintAtom]:
    result: dict[str, ConstraintAtom] = {}
    for atom in atoms:
        existing = result.get(atom.atom_id)
        if existing is None:
            result[atom.atom_id] = atom
            continue
        result[atom.atom_id] = ConstraintAtom(
            **{
                **existing.__dict__,
                "source_atom_ids": tuple(dict.fromkeys(
                    (*existing.source_atom_ids, *atom.source_atom_ids)
                )),
                "evidence_ids": tuple(dict.fromkeys(
                    (*existing.evidence_ids, *atom.evidence_ids)
                )),
            }
        )
    return list(result.values())


def _canonical_aliases(
    atoms: Iterable[ConstraintAtom],
) -> dict[str, str]:
    """Group semantically identical atoms while preserving source identities."""
    groups: dict[tuple, list[str]] = {}
    for atom in atoms:
        key = (
            atom.kind,
            atom.scope,
            atom.modality,
            atom.function_name,
            atom.line,
            atom.node_id,
            atom.subject,
            atom.formula,
        )
        groups.setdefault(key, []).append(atom.atom_id)
    aliases: dict[str, str] = {}
    for atom_ids in groups.values():
        canonical = atom_ids[0]
        for atom_id in atom_ids[1:]:
            aliases[atom_id] = canonical
    return aliases


__all__ = [
    "ConstraintAtom",
    "UnifiedConstraintIR",
    "build_unified_constraint_ir",
    "build_unified_constraint_ir_from_ir",
]
