"""Entry-point discovery over a project call graph."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

from csa_analysis.callgraph_models import (
    CallGraph,
    CallGraphNode,
)


@dataclass(frozen=True)
class EntryPolicy:
    """Which repository symbols may legitimately start an execution path."""

    include_main: bool = True
    include_public_api: bool = True
    include_test_entries: bool = False
    include_callbacks: bool = True
    max_depth: int = 32
    max_paths: int = 8


@dataclass(frozen=True)
class EntryCandidate:
    node: CallGraphNode
    kind: str
    distance: int
    confidence: str


@dataclass(frozen=True)
class EntryPath:
    """One root-to-report-entry call chain, in execution order."""

    entry: EntryCandidate
    functions: tuple[str, ...]
    edges: tuple[object, ...]

    @property
    def distance(self) -> int:
        return len(self.edges)


def resolve_target_node(
    graph: CallGraph,
    function_name: str,
    *,
    file_path: str = "",
    line: int = 0,
) -> CallGraphNode | None:
    """Resolve a report function without silently choosing an overload."""

    if not function_name:
        return None
    exact = graph.functions.get(function_name)
    if exact is not None:
        return exact
    matches = graph.find_nodes_matching(
        function_name,
        file_path=file_path,
        line=line,
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        matches = [
            node
            for node in graph.functions.values()
            if node.id.endswith("::" + function_name)
        ]
    if len(matches) == 1:
        return matches[0]
    return None


def _is_test_path(file_path: str) -> bool:
    parts = {part.lower() for part in Path(file_path).parts}
    return (
        "test" in parts
        or "tests" in parts
        or "unittest" in parts
        or "testing" in parts
        or Path(file_path).stem.lower().endswith(("_test", "test"))
    )


def _is_callback_name(name: str) -> bool:
    short = name.rsplit("::", 1)[-1].lower()
    return (
        short.startswith(("on_", "handle_", "callback_"))
        or short.endswith(("_callback", "_handler"))
    )


def classify_entry(
    node: CallGraphNode,
    policy: EntryPolicy,
) -> tuple[str, str] | None:
    """Return ``(kind, confidence)`` when *node* is a usable entry."""

    short = node.id.rsplit("::", 1)[-1]
    if node.is_main or short in {"main", "wmain", "WinMain", "wWinMain"}:
        return ("executable", "high") if policy.include_main else None
    if _is_test_path(node.file):
        return ("test", "medium") if policy.include_test_entries else None
    if _is_callback_name(node.id):
        return (
            ("callback", "medium")
            if policy.include_callbacks
            else None
        )
    if policy.include_public_api and node.linkage == "external":
        confidence = "medium" if node.file.endswith(
            (".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp")
        ) else "low"
        return "public_api", confidence
    return None


def discover_entry_paths(
    graph: CallGraph,
    target: CallGraphNode,
    policy: EntryPolicy,
) -> list[EntryPath]:
    """Find bounded reverse paths from repository entry candidates to *target*.

    Paths contain every caller edge found along the selected route. They are
    not truncated to a fixed caller depth; ``max_depth`` is a safety bound and
    is recorded by the caller's coverage metadata.
    """

    callers = graph.calls_by_callee
    paths: list[EntryPath] = []
    queue: deque[tuple[str, tuple[str, ...], tuple[object, ...]]] = deque([
        (target.id, (target.id,), ()),
    ])
    visited_depth: dict[str, int] = {target.id: 0}

    while queue and len(paths) < policy.max_paths:
        current, functions, edges = queue.popleft()
        current_node = graph.functions.get(current)
        incoming = callers.get(current, [])

        if not incoming:
            candidate = (
                classify_entry(current_node, policy)
                if current_node is not None
                else None
            )
            if candidate is not None:
                kind, confidence = candidate
                paths.append(EntryPath(
                    entry=EntryCandidate(
                        node=current_node,
                        kind=kind,
                        distance=len(edges),
                        confidence=confidence,
                    ),
                    functions=functions,
                    edges=edges,
                ))
            continue

        if len(edges) >= policy.max_depth:
            continue
        for edge in incoming:
            caller = edge.caller
            if caller in functions:
                continue
            new_functions = (caller, *functions)
            new_edges = (edge, *edges)
            caller_node = graph.functions.get(caller)
            if caller_node is not None and not callers.get(caller):
                candidate = classify_entry(caller_node, policy)
                if candidate is not None:
                    kind, confidence = candidate
                    paths.append(EntryPath(
                        entry=EntryCandidate(
                            node=caller_node,
                            kind=kind,
                            distance=len(new_edges),
                            confidence=confidence,
                        ),
                        functions=new_functions,
                        edges=new_edges,
                    ))
                    if len(paths) >= policy.max_paths:
                        break
            previous_depth = visited_depth.get(caller)
            if previous_depth is None or len(new_edges) < previous_depth:
                visited_depth[caller] = len(new_edges)
                queue.append((caller, new_functions, new_edges))

    paths.sort(key=lambda path: (
        {"executable": 0, "public_api": 1, "callback": 2, "test": 3}.get(
            path.entry.kind,
            4,
        ),
        {"high": 0, "medium": 1, "low": 2}.get(
            path.entry.confidence,
            3,
        ),
        path.distance,
    ))
    return paths
