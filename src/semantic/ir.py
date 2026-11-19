"""Typed semantic-closure IR shared by the analysis components.

The models in this module are deliberately independent of the LLM provider
stack.  They provide one JSON-serialisable representation for report facts,
source effects, function contracts, ownership effects, repository invariants,
and proof obligations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class Expr:
    """A small, typed predicate/expression AST."""

    op: str
    args: tuple[Any, ...] = ()

    @classmethod
    def symbol(cls, name: str) -> "Expr":
        return cls("symbol", (name,))

    @classmethod
    def const(cls, value: Any) -> "Expr":
        return cls("const", (value,))

    @classmethod
    def unary(cls, op: str, value: Any) -> "Expr":
        return cls(op, (value,))

    @classmethod
    def binary(cls, op: str, lhs: Any, rhs: Any) -> "Expr":
        return cls(op, (lhs, rhs))

    @classmethod
    def logical(cls, op: str, *values: Any) -> "Expr":
        return cls(op, tuple(values))

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "args": [_jsonable(arg) for arg in self.args]}

    def render(self) -> str:
        if self.op == "symbol":
            return str(self.args[0])
        if self.op == "const":
            value = self.args[0]
            if value is None:
                return "NULL"
            if isinstance(value, str):
                return f'"{value}"'
            return str(value).lower() if isinstance(value, bool) else str(value)
        if self.op == "not":
            return f"!({_render_expr(self.args[0])})"
        if self.op in {"and", "or"}:
            joiner = " && " if self.op == "and" else " || "
            return "(" + joiner.join(_render_expr(arg) for arg in self.args) + ")"
        if self.op in {"initialized", "nonnull", "null", "freed", "allocated"}:
            return f"{self.op}({_render_expr(self.args[0])})"
        if self.op == "owned_by":
            return (
                f"owned_by({_render_expr(self.args[0])}, "
                f"{_render_expr(self.args[1])})"
            )
        if self.op == "arg":
            return "arg(" + ", ".join(_render_expr(arg) for arg in self.args) + ")"
        if self.op == "format_domain":
            return (
                f"format_domain({_render_expr(self.args[0])}) == "
                f"{_render_expr(self.args[1])}"
            )
        if len(self.args) == 2:
            symbol = {
                "eq": "==",
                "neq": "!=",
                "lt": "<",
                "le": "<=",
                "gt": ">",
                "ge": ">=",
                "implies": "->",
                "in": "in",
                "not_in": "not in",
            }.get(self.op, self.op)
            return f"{_render_expr(self.args[0])} {symbol} {_render_expr(self.args[1])}"
        return f"{self.op}(" + ", ".join(_render_expr(arg) for arg in self.args) + ")"


def _render_expr(value: Any) -> str:
    if isinstance(value, Expr):
        return value.render()
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


@dataclass(frozen=True)
class SourceRef:
    file: str = ""
    line: int = 0
    column: int = 0
    function: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "column": self.column,
            "function": self.function,
        }


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    kind: str
    source: SourceRef
    text: str = ""
    provenance: str = "source"

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind,
            "source": self.source.to_dict(),
            "text": self.text,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class StateFact:
    fact_id: str
    subject: str
    predicate: Expr
    condition: Expr | None = None
    modality: str = "may"
    exit_kind: str = ""
    provenance: str = "source"
    confidence: str = "partial"
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "subject": self.subject,
            "predicate": self.predicate.to_dict(),
            "condition": self.condition.to_dict() if self.condition else None,
            "modality": self.modality,
            "exit_kind": self.exit_kind,
            "provenance": self.provenance,
            "confidence": self.confidence,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class SemanticEffect:
    effect_id: str
    kind: str
    target: str
    condition: Expr | None = None
    modality: str = "may"
    write_mode: str = "unknown"
    value: str = ""
    provenance: str = "source"
    confidence: str = "partial"
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "kind": self.kind,
            "target": self.target,
            "condition": self.condition.to_dict() if self.condition else None,
            "modality": self.modality,
            "write_mode": self.write_mode,
            "value": self.value,
            "provenance": self.provenance,
            "confidence": self.confidence,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class FunctionExit:
    exit_id: str
    exit_kind: str
    guard: Expr | None
    return_expr: str
    facts: tuple[StateFact, ...] = ()
    effects: tuple[SemanticEffect, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_id": self.exit_id,
            "exit_kind": self.exit_kind,
            "guard": self.guard.to_dict() if self.guard else None,
            "return_expr": self.return_expr,
            "facts": [item.to_dict() for item in self.facts],
            "effects": [item.to_dict() for item in self.effects],
        }


@dataclass(frozen=True)
class FunctionContract:
    contract_id: str
    function: str
    source: SourceRef
    parameters: tuple[str, ...] = ()
    preconditions: tuple[Expr, ...] = ()
    exits: tuple[FunctionExit, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    must_write: tuple[str, ...] = ()
    may_write: tuple[str, ...] = ()
    confidence: str = "partial"
    evidence_ids: tuple[str, ...] = ()
    evidence: tuple[Evidence, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "function": self.function,
            "source": self.source.to_dict(),
            "parameters": list(self.parameters),
            "preconditions": [item.to_dict() for item in self.preconditions],
            "exits": [item.to_dict() for item in self.exits],
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "must_write": list(self.must_write),
            "may_write": list(self.may_write),
            "confidence": self.confidence,
            "evidence_ids": list(self.evidence_ids),
            "evidence": [item.to_dict() for item in self.evidence],
        }


@dataclass(frozen=True)
class InvariantScope:
    kind: str
    name: str
    closed_world: bool = False
    function: str = ""
    object_type: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "closed_world": self.closed_world,
            "function": self.function,
            "object_type": self.object_type,
        }


@dataclass(frozen=True)
class InvariantCoverage:
    total_sites: int = 0
    analyzed_sites: int = 0
    unresolved_sites: int = 0
    status: str = "observed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_sites": self.total_sites,
            "analyzed_sites": self.analyzed_sites,
            "unresolved_sites": self.unresolved_sites,
            "status": self.status,
        }


@dataclass(frozen=True)
class GlobalInvariant:
    invariant_id: str
    kind: str
    scope: InvariantScope
    predicate: Expr
    assumptions: tuple[str, ...] = ()
    coverage: InvariantCoverage = field(default_factory=InvariantCoverage)
    confidence: str = "observed"
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariant_id": self.invariant_id,
            "kind": self.kind,
            "scope": self.scope.to_dict(),
            "predicate": self.predicate.to_dict(),
            "assumptions": list(self.assumptions),
            "coverage": self.coverage.to_dict(),
            "confidence": self.confidence,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class OwnershipEffect:
    effect_id: str
    caller: str
    callee: str
    argument: str
    source: SourceRef
    before: str = "owned_by_caller"
    after_success: str = "unchanged"
    after_failure: str = "unchanged"
    confidence: str = "partial"
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "caller": self.caller,
            "callee": self.callee,
            "argument": self.argument,
            "source": self.source.to_dict(),
            "before": self.before,
            "after_success": self.after_success,
            "after_failure": self.after_failure,
            "confidence": self.confidence,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class AliasFact:
    alias_id: str
    left: str
    right: str
    function: str
    mode: str = "may"
    confidence: str = "syntactic"
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "alias_id": self.alias_id,
            "left": self.left,
            "right": self.right,
            "function": self.function,
            "mode": self.mode,
            "confidence": self.confidence,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class PointsToFact:
    points_to_id: str
    pointer: str
    target: str
    function: str
    target_kind: str = "unknown"
    confidence: str = "syntactic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "points_to_id": self.points_to_id,
            "pointer": self.pointer,
            "target": self.target,
            "function": self.function,
            "target_kind": self.target_kind,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class ProofObligation:
    obligation_id: str
    kind: str
    subject: str
    required: Expr
    path_id: str = "reported"
    source: SourceRef = field(default_factory=SourceRef)

    def to_dict(self) -> dict[str, Any]:
        return {
            "obligation_id": self.obligation_id,
            "kind": self.kind,
            "subject": self.subject,
            "required": self.required.to_dict(),
            "path_id": self.path_id,
            "source": self.source.to_dict(),
        }


@dataclass(frozen=True)
class VerificationResult:
    status: str
    reason: str = ""
    basis_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "basis_ids": list(self.basis_ids),
        }


@dataclass
class SemanticContext:
    report_id: str
    scope: InvariantScope
    build_defines: tuple[str, ...] = ()
    evidence: list[Evidence] = field(default_factory=list)
    facts: list[StateFact] = field(default_factory=list)
    effects: list[SemanticEffect] = field(default_factory=list)
    contracts: list[FunctionContract] = field(default_factory=list)
    ownership_effects: list[OwnershipEffect] = field(default_factory=list)
    alias_facts: list[AliasFact] = field(default_factory=list)
    points_to_facts: list[PointsToFact] = field(default_factory=list)
    invariants: list[GlobalInvariant] = field(default_factory=list)
    obligations: list[ProofObligation] = field(default_factory=list)
    results: list[VerificationResult] = field(default_factory=list)
    context_functions: tuple[str, ...] = ()
    entry_closure: Any = None
    missing_information: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "scope": self.scope.to_dict(),
            "build_defines": list(self.build_defines),
            "evidence": [item.to_dict() for item in self.evidence],
            "facts": [item.to_dict() for item in self.facts],
            "effects": [item.to_dict() for item in self.effects],
            "contracts": [item.to_dict() for item in self.contracts],
            "ownership_effects": [
                item.to_dict() for item in self.ownership_effects
            ],
            "alias_facts": [item.to_dict() for item in self.alias_facts],
            "points_to_facts": [
                item.to_dict() for item in self.points_to_facts
            ],
            "invariants": [item.to_dict() for item in self.invariants],
            "obligations": [item.to_dict() for item in self.obligations],
            "results": [item.to_dict() for item in self.results],
            "context_functions": list(self.context_functions),
            "entry_closure": _jsonable(self.entry_closure),
            "missing_information": list(self.missing_information),
        }
