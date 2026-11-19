"""Service boundary for repository-entry closure construction."""

from __future__ import annotations

from pathlib import Path

from graph.callgraph.entrypoints import EntryPolicy
from semantic.entry_closure import (
    EntryClosureContext,
    build_entry_closure,
    render_entry_closure,
)


class EntryClosureService:
    """Resolve the repository entry bridge for one report."""

    @staticmethod
    def build(
        parsed,
        sdg,
        *,
        source_root: str | Path | None = None,
        callgraph_path: str | Path | None = None,
        policy: EntryPolicy | None = None,
    ) -> EntryClosureContext:
        return build_entry_closure(
            parsed,
            sdg,
            source_root=source_root,
            callgraph_path=callgraph_path,
            policy=policy,
        )

    @staticmethod
    def render(
        closure: EntryClosureContext | None,
        *,
        max_edges: int = 24,
    ) -> str:
        return render_entry_closure(closure, max_edges=max_edges)
