"""Typed semantic context, extraction, invariants, and adjudication."""

from semantic.closure import (
    build_semantic_context,
    infer_obligations,
    render_semantic_context,
)
from semantic.entry_closure import (
    EntryClosureContext,
    build_entry_closure,
    render_entry_closure,
)
from semantic.ir import (
    Evidence,
    Expr,
    FunctionContract,
    GlobalInvariant,
    SemanticContext,
    SemanticEffect,
    StateFact,
)
from semantic.solver import solve_semantic_context, verify_obligation

__all__ = [
    "Evidence",
    "EntryClosureContext",
    "Expr",
    "FunctionContract",
    "GlobalInvariant",
    "SemanticContext",
    "SemanticEffect",
    "StateFact",
    "build_semantic_context",
    "build_entry_closure",
    "infer_obligations",
    "render_semantic_context",
    "render_entry_closure",
    "solve_semantic_context",
    "verify_obligation",
]
