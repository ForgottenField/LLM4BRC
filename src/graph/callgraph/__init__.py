"""Repository call-graph construction, loading, and entry-point discovery."""

from graph.callgraph.builder import (
    CALLGRAPH_ARTIFACT_VERSION,
    build_callgraph_from_sdg,
    ensure_callgraph,
)

__all__ = [
    "CALLGRAPH_ARTIFACT_VERSION",
    "build_callgraph_from_sdg",
    "ensure_callgraph",
]
