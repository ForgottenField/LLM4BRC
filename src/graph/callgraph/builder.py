"""Build and load the project call graph used by entry closure."""

from __future__ import annotations

import logging
from pathlib import Path

from csa_analysis.callgraph_models import (
    CallGraph,
    CallGraphNode,
    UnresolvedCall,
)
from common.symbols import short_name
from common.graph_types import CallSite
from graph.pdg.models import SDG

logger = logging.getLogger(__name__)

CALLGRAPH_ARTIFACT_VERSION = "1.0"


def _is_main(name: str) -> bool:
    return short_name(name) in {"main", "wmain", "WinMain", "wWinMain"}


def _infer_linkage(name: str) -> str:
    return "internal" if "(anonymous namespace)" in name else "external"


def build_callgraph_from_sdg(
    sdg: SDG,
    *,
    source: str = "sdg-derived",
    closed_world: bool = False,
) -> CallGraph:
    """Construct a direct-call graph from the available SDG.

    This is the repository fallback when a native call-graph artifact is not
    present. It preserves every call site whose target is present in the SDG
    and separately records unresolved calls so entry discovery can distinguish
    "no caller exists" from "the caller set is incomplete".
    """

    graph = CallGraph()
    for pdg in sdg.pdgs.values():
        name = pdg.function_name
        graph.functions[name] = CallGraphNode(
            id=name,
            file=pdg.source_file,
            line=min(
                (
                    node.source_line
                    for node in pdg.nodes.values()
                    if node.source_line > 0
                ),
                default=0,
            ),
            linkage=_infer_linkage(name),
            is_main=_is_main(name),
            is_method="::" in name,
            class_name=(
                name.rsplit("::", 1)[0]
                if "::" in name
                else ""
            ),
        )
        graph.calls_by_caller.setdefault(name, [])
        graph.calls_by_callee.setdefault(name, [])

    for pdg in sdg.pdgs.values():
        for node in pdg.nodes.values():
            if not node.is_call:
                continue
            callee_pdg = sdg.get_pdg(node.callee) if node.callee else None
            site = CallSite(
                caller=pdg.function_name,
                callee=callee_pdg.function_name if callee_pdg else "",
                file=pdg.source_file,
                line=node.source_line,
                caller_node_id=node.id,
            )
            node.call_site = site
            node.call_site_id = site.call_site_id
            if callee_pdg is None:
                graph.unresolved_calls.append(UnresolvedCall(
                    caller=pdg.function_name,
                    file=pdg.source_file,
                    line=node.source_line,
                    reason=(
                        "callee is empty"
                        if not node.callee
                        else f"callee {node.callee!r} is not in the SDG"
                    ),
                ))
                continue
            graph.add_call_site(site)

    graph.metadata = {
        "version": CALLGRAPH_ARTIFACT_VERSION,
        "source": source,
        "closed_world": bool(closed_world),
        "function_count": len(graph.functions),
        "call_count": sum(
            len(edges) for edges in graph.calls_by_caller.values()
        ),
        "unresolved_call_count": len(graph.unresolved_calls),
        "complete": not graph.unresolved_calls and bool(closed_world),
    }
    return graph


def attach_call_sites(sdg: SDG, graph: CallGraph) -> None:
    """Attach canonical call-site objects to matching PDG call nodes.

    Artifact-backed call graphs are built outside the PDG loader, so this
    reconciliation is what makes a PDG call node and its call-graph edge the
    same object instead of two copies of the same site.
    """

    for pdg in sdg.pdgs.values():
        for node in pdg.nodes.values():
            if not node.is_call:
                continue
            candidates = [
                site
                for site in graph.calls_by_caller.get(pdg.function_name, [])
                if site.line == node.source_line
                and (
                    not site.file
                    or Path(site.file).name == Path(pdg.source_file).name
                )
                and (
                    not node.callee
                    or site.callee == node.callee
                    or site.callee.endswith("::" + short_name(node.callee))
                )
            ]
            if not candidates:
                continue
            site = candidates[0]
            node.call_site = site
            node.call_site_id = site.call_site_id


def load_callgraph(path: str | Path) -> CallGraph:
    """Load a native call-graph artifact and normalise its metadata."""

    artifact = Path(path)
    graph = CallGraph.from_json(artifact)
    metadata = dict(graph.metadata)
    metadata.setdefault("source", "artifact")
    metadata.setdefault("version", CALLGRAPH_ARTIFACT_VERSION)
    metadata.setdefault(
        "closed_world",
        bool(metadata.get("complete", False)),
    )
    metadata.setdefault("complete", bool(metadata.get("closed_world", False)))
    metadata["function_count"] = len(graph.functions)
    metadata["call_count"] = sum(
        len(edges) for edges in graph.calls_by_caller.values()
    )
    metadata["unresolved_call_count"] = len(graph.unresolved_calls)
    graph.metadata = metadata
    logger.info(
        "Loaded call graph: %d functions, %d calls, %d unresolved",
        len(graph.functions),
        metadata["call_count"],
        len(graph.unresolved_calls),
    )
    return graph


def ensure_callgraph(
    sdg: SDG,
    *,
    artifact_path: str | Path | None = None,
    source: str = "sdg-derived",
    closed_world: bool = False,
    cache_context=None,
) -> CallGraph:
    """Attach a call graph to *sdg*, preferring a native artifact if available."""

    existing = getattr(sdg, "callgraph", None)
    if isinstance(existing, CallGraph):
        attach_call_sites(sdg, existing)
        return existing
    if cache_context is not None:
        from tree_sitter_backend.graph_cache import get_graph_cache

        cached = get_graph_cache().get_callgraph(cache_context)
        if cached is not None:
            sdg.callgraph = cached
            attach_call_sites(sdg, cached)
            logger.info(
                "Loaded cached call graph: %d functions, %d calls, %d unresolved",
                len(cached.functions),
                cached.metadata.get("call_count", 0),
                len(cached.unresolved_calls),
            )
            return cached
    if artifact_path is not None and Path(artifact_path).is_file():
        try:
            graph = load_callgraph(artifact_path)
            sdg.callgraph = graph
            attach_call_sites(sdg, graph)
            return graph
        except (OSError, ValueError, TypeError) as exc:
            logger.warning(
                "Could not load call graph %s: %s; deriving from SDG",
                artifact_path,
                exc,
            )
    graph = build_callgraph_from_sdg(
        sdg,
        source=source,
        closed_world=closed_world,
    )
    sdg.callgraph = graph
    attach_call_sites(sdg, graph)
    if cache_context is not None:
        from tree_sitter_backend.graph_cache import get_graph_cache

        get_graph_cache().put_callgraph(cache_context, graph)
    logger.info(
        "Derived call graph from SDG: %d functions, %d calls, %d unresolved",
        len(graph.functions),
        graph.metadata["call_count"],
        len(graph.unresolved_calls),
    )
    return graph
