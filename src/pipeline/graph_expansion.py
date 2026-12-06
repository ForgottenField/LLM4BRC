"""On-demand call-graph and dependency-graph expansion for Stage 2 traces."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from graph.callgraph.builder import build_callgraph_from_sdg
from graph.pdg.models import PDGNode, SDG
from pipeline.call_resolution import (
    CallResolver,
    TypeInfo,
    is_obviously_external_call,
)
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.lite_graph import _build_lite_sdg
from pipeline.stage2_graph_cache import Stage2GraphCache
from pipeline.trace_path import ExecutedCodeRegion
from tree_sitter_backend import (
    CodeIndex,
    FunctionGraph,
    FunctionInfo,
    build_index_isolated,
    default_compile_commands,
    discover_project_source_files,
    get_graph_cache,
)

_VENDORED_PARTS = frozenset({
    "deps", "third_party", "third-party", "thirdparty", "vendor",
    "vendored", "external",
})
_SOURCE_FILE_CACHE: dict[tuple[Path, int], tuple[Path, ...]] = {}
_SOURCE_SYMBOL_CACHE: dict[
    tuple[Path, int], dict[str, set[Path]],
] = {}
_SOURCE_SNAPSHOT_CACHE: dict[tuple[Path, int, int], str] = {}


@dataclass(frozen=True)
class _ResolvedTarget:
    kind: str
    function: FunctionInfo | None
    file: str
    reason: str


@dataclass(frozen=True)
class _ResolvedCall:
    targets: tuple[_ResolvedTarget, ...]
    strategy: str
    confidence: str
    candidates: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class CallSiteFact:
    """Classification of one call represented by a visited PDG node."""

    caller: str
    callee: str
    file: str
    line: int
    kind: str
    status: str
    depth: int
    actual_params: tuple[str, ...] = ()
    resolved_function: str = ""
    resolved_file: str = ""
    resolved_candidates: tuple[str, ...] = ()
    resolution_strategy: str = ""
    resolution_confidence: str = "low"
    reason: str = ""
    key_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "caller": self.caller,
            "callee": self.callee,
            "file": self.file,
            "line": self.line,
            "kind": self.kind,
            "status": self.status,
            "depth": self.depth,
            "actual_params": list(self.actual_params),
            "resolved_function": self.resolved_function or None,
            "resolved_file": self.resolved_file or None,
            "resolved_candidates": list(self.resolved_candidates),
            "resolution_strategy": self.resolution_strategy or None,
            "resolution_confidence": self.resolution_confidence or None,
            "reason": self.reason or None,
            "key_file": self.key_file or None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CallSiteFact:
        return cls(
            caller=str(data.get("caller", "")),
            callee=str(data.get("callee", "")),
            file=str(data.get("file", "")),
            line=int(data.get("line", 0) or 0),
            kind=str(data.get("kind", "unknown")),
            status=str(data.get("status", "unresolved")),
            depth=int(data.get("depth", 0) or 0),
            actual_params=tuple(data.get("actual_params") or ()),
            resolved_function=str(data.get("resolved_function") or ""),
            resolved_file=str(data.get("resolved_file") or ""),
            resolved_candidates=tuple(
                data.get("resolved_candidates") or ()
            ),
            resolution_strategy=str(
                data.get("resolution_strategy") or ""
            ),
            resolution_confidence=str(
                data.get("resolution_confidence") or "low"
            ),
            reason=str(data.get("reason") or ""),
            key_file=str(data.get("key_file") or ""),
        )


@dataclass(frozen=True)
class ExpandedFunctionFact:
    """One function whose CFG/PDG was added during Stage 2."""

    function_name: str
    file: str
    caller: str
    call_line: int
    depth: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name,
            "file": self.file,
            "caller": self.caller,
            "call_line": self.call_line,
            "depth": self.depth,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExpandedFunctionFact:
        return cls(
            function_name=str(data.get("function_name", "")),
            file=str(data.get("file", "")),
            caller=str(data.get("caller", "")),
            call_line=int(data.get("call_line", 0) or 0),
            depth=int(data.get("depth", 0) or 0),
            reason=str(data.get("reason", "")),
        )


@dataclass(frozen=True)
class GraphExpansionSummary:
    """Public Stage 2 graph-expansion report."""

    max_call_depth: int
    call_sites: tuple[CallSiteFact, ...] = ()
    expanded_functions: tuple[ExpandedFunctionFact, ...] = ()
    diagnostics: tuple[str, ...] = ()
    truncated: bool = False
    cache_status: str = "disabled"
    cache_key: str = ""
    cached_function_count: int = 0
    cache_stats: dict[str, int] | None = None
    project_syntax_index: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for call in self.call_sites:
            counts[call.kind] = counts.get(call.kind, 0) + 1
        return {
            "max_call_depth": self.max_call_depth,
            "call_kind_counts": dict(sorted(counts.items())),
            "call_sites": [call.to_dict() for call in self.call_sites],
            "expanded_function_count": len(self.expanded_functions),
            "expanded_functions": [
                function.to_dict() for function in self.expanded_functions
            ],
            "truncated": self.truncated,
            "diagnostics": list(self.diagnostics),
            "cache": {
                "status": self.cache_status,
                "key": self.cache_key or None,
                "cached_function_count": self.cached_function_count,
                "stats": dict(self.cache_stats or {}),
            },
            "project_syntax_index": (
                dict(self.project_syntax_index)
                if self.project_syntax_index is not None else None
            ),
        }


class _DiskCodeModel:
    @staticmethod
    def lines(path: Path) -> list[str]:
        try:
            return path.read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines()
        except OSError:
            return []


class OnDemandGraphExpander:
    """Resolve and expand local callees encountered by a Stage 2 trace."""

    def __init__(
        self,
        *,
        sdg: SDG,
        catalog: FunctionCatalog,
        code_index: CodeIndex | None,
        source_root: str | Path,
        compile_commands: str | Path | None = None,
        max_call_depth: int = 3,
        max_source_search_files: int | None = None,
        timeout: float = 30.0,
        executed: dict[str, set[str]] | None = None,
        project_index: CodeIndex | None = None,
        project_syntax_index: dict[str, Any] | None = None,
    ) -> None:
        self.sdg = sdg
        self.catalog = catalog
        self.code_index = code_index
        self.source_root = Path(source_root).resolve()
        configured = (
            Path(compile_commands).expanduser().resolve()
            if compile_commands is not None
            else default_compile_commands(self.source_root)
        )
        self.compile_commands = (
            configured if configured.is_file() else None
        )
        self.max_call_depth = max(0, max_call_depth)
        self.max_source_search_files = (
            None
            if max_source_search_files is None
            else max(0, max_source_search_files)
        )
        self.timeout = timeout
        self.executed = executed if executed is not None else {}
        self.call_resolver = (
            CallResolver(
                code_index,
                sdg,
                self.source_root,
                project_index=project_index,
            )
            if code_index is not None else None
        )
        self.project_index = project_index
        self.project_syntax_index = project_syntax_index
        self.regions: list[ExecutedCodeRegion] = []
        self._depth_by_function: dict[str, int] = {}
        self._expanded_functions: dict[str, ExpandedFunctionFact] = {}
        self._call_facts: dict[tuple[str, ...], CallSiteFact] = {}
        self._diagnostics: list[str] = []
        self._truncated = False
        self._source_files: list[Path] | None = None
        self._source_candidate_cache: dict[str, tuple[Path, ...]] = {}
        self._symbol_file_index: dict[str, set[Path]] | None = None
        self._resolution_cache: dict[
            tuple[str, str, int, tuple[str, ...]], _ResolvedCall,
        ] = {}
        self.cache = Stage2GraphCache(
            self.source_root,
            self.compile_commands,
        )
        self._cache_status = "enabled" if self.cache.enabled else "disabled"
        self._cache_key = ""
        self._cache_diagnostics: list[str] = []
        self._expanded_this_run = False
        self._source_snapshot = ""
        self._symbol_index_persisted = False
        self._dirty_functions: set[str] = set()
        self._loaded_function_names: set[str] = set()
        self._loaded_function_cache_keys: set[tuple[str, Path]] = set()
        self._dirty_callsites: set[tuple[str, str, int, tuple[str, ...]]] = set()
        self._prefetched_call_facts: dict[
            tuple[str, str, int, tuple[str, ...]], CallSiteFact,
        ] = {}
        self._candidate_pool_cache: dict[
            bool, tuple[FunctionInfo, ...],
        ] = {}
        self._call_ref_index: dict[str, tuple] | None = None
        self._callsite_records: dict[
            tuple[str, str, int, tuple[str, ...]], CallSiteFact,
        ] = {}
        self._parsed_files: set[Path] = {
            Path(path).expanduser().resolve()
            for path in (code_index.files if code_index is not None else ())
        }
        self.code_model = _DiskCodeModel()

    def seed_functions(self, function_names: Iterable[str]) -> None:
        for name in function_names:
            if name:
                self._depth_by_function.setdefault(name, 0)

    @property
    def depth_by_function(self) -> dict[str, int]:
        return dict(self._depth_by_function)

    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def diagnostics(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(
            (*self._cache_diagnostics, *self._diagnostics)
        ))

    @property
    def cache_status(self) -> str:
        return self._cache_status

    @property
    def cache_key(self) -> str:
        return self._cache_key

    @property
    def cached_function_count(self) -> int:
        return self.cache.stats.function_hits

    def load_sharded_cache(self) -> bool:
        """Load immutable project indexes; function shards stay lazy."""
        if self.code_index is None:
            self._cache_status = "disabled"
            return False
        if not self.cache.enabled:
            self._cache_status = "disabled"
            return False
        source_files = self._project_source_files()
        self._source_snapshot = _source_snapshot(
            self.source_root,
            source_files,
        )
        self._cache_key = self._source_snapshot
        loaded = self.cache.load_symbol_index(self._source_snapshot)
        if loaded is None:
            function_shards = (
                list(self.cache.functions_root.rglob("*.meta.json"))
                if self.cache.functions_root.is_dir() else []
            )
            valid_function_shard = False
            for meta_path in function_shards:
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    source_file = Path(str(meta.get("file", "")))
                except (OSError, json.JSONDecodeError):
                    continue
                if (
                    source_file.is_file()
                    and meta.get("source_key")
                    == self.cache.source_key(source_file)
                ):
                    valid_function_shard = True
                    break
            if self.project_index is not None and valid_function_shard:
                self._source_files = sorted(
                    (Path(path) for path in self.project_index.files),
                    key=str,
                )
                self._cache_status = "sharded-hit"
                self._symbol_index_persisted = True
                return True
            self._cache_status = "sharded-miss"
            return False
        source_files, symbols = loaded
        if source_files:
            self._source_files = source_files
            _SOURCE_FILE_CACHE[
                (self.source_root, self.max_source_search_files)
            ] = tuple(source_files)
        self._symbol_file_index = symbols
        _SOURCE_SYMBOL_CACHE[
            (self.source_root, self.max_source_search_files)
        ] = symbols
        self._cache_status = "sharded-hit"
        self._symbol_index_persisted = True
        return True

    def summary(self) -> GraphExpansionSummary:
        return GraphExpansionSummary(
            max_call_depth=self.max_call_depth,
            call_sites=tuple(sorted(
                self._call_facts.values(),
                key=lambda call: (
                    call.file,
                    call.line,
                    call.caller,
                    call.callee,
                ),
            )),
            expanded_functions=tuple(sorted(
                self._expanded_functions.values(),
                key=lambda function: (
                    function.depth,
                    function.file,
                    function.function_name,
                ),
            )),
            diagnostics=self.diagnostics,
            truncated=self._truncated,
            cache_status=self._cache_status,
            cache_key=self._cache_key,
            cached_function_count=self.cache.stats.function_hits,
            cache_stats=self.cache.stats.to_dict(),
            project_syntax_index=self.project_syntax_index,
        )

    def expand_execution_trace(
        self,
        regions: Iterable[ExecutedCodeRegion],
        *,
        candidate_analysis=None,
    ) -> None:
        """Classify every call in the trace and expand all local callees first."""
        if candidate_analysis is not None:
            pdg_updates: dict[
                tuple[str, str], tuple[list[str], list[list[str]]],
            ] = {}
            for candidate in candidate_analysis.expandable_calls:
                names, resolved = self._resolve_and_expand_call(
                    candidate.caller,
                    candidate.callee,
                    file=candidate.file,
                    line=candidate.line,
                    actual_params=candidate.actual_params,
                    condition_embedded=candidate.condition_embedded,
                )
                if not candidate.pdg_node_id:
                    continue
                key = (candidate.caller, candidate.pdg_node_id)
                update = pdg_updates.setdefault(key, ([], []))
                resolved_names = names or [candidate.callee]
                update[0].extend(resolved_names)
                update[1].extend(
                    list(resolved) for _ in resolved_names
                )
            for (caller, node_id), (names, actuals) in pdg_updates.items():
                pdg = self.sdg.get_pdg(caller)
                node = pdg.nodes.get(node_id) if pdg else None
                if node is None or not names:
                    continue
                node.callees = list(dict.fromkeys(names))
                node.call_actual_params = actuals
                node.callee = node.callees[0]
                node.actual_params = list(actuals[0]) if actuals else []
            return
        queue = deque(regions)
        processed_depth: dict[str, int] = {}
        queued_expanded = 0
        while queue:
            region = queue.popleft()
            if region.trace_anchor_count == 0:
                # A function reached only through expansion has no independent
                # report evidence for calls inside it. Include its code as a
                # boundary, but do not recursively invent a deeper trace.
                continue
            target = self.catalog.target(region.function_id)
            if target is None or target.graph is None:
                continue
            pdg_name = self._function_pdg_name(target, target)
            pdg = self.sdg.get_pdg(pdg_name)
            if pdg is None:
                continue
            depth = self._depth_by_function.get(
                pdg_name,
                region.call_depth,
            )
            if processed_depth.get(pdg_name, -1) >= depth:
                continue
            processed_depth[pdg_name] = depth
            reached = set(region.reachable_blocks)
            allowed_call_lines = set(region.trace_call_lines)
            processed_calls: set[tuple[int, str]] = set()
            for graph_node in target.graph.nodes:
                if graph_node.block_id not in reached:
                    continue
                if (
                    region.trace_end_line > 0
                    and graph_node.line > region.trace_end_line
                ):
                    continue
                if (
                    allowed_call_lines
                    and graph_node.line not in allowed_call_lines
                ):
                    continue
                pdg_node = pdg.nodes.get(graph_node.node_id)
                if pdg_node is None or not pdg_node.is_call:
                    continue
                resolved_callees: list[str] = []
                resolved_actuals: list[list[str]] = []
                for callee, actuals in _node_call_targets(pdg_node):
                    names, resolved = self._resolve_and_expand_call(
                        pdg_name,
                        callee,
                        file=target.local_file,
                        line=pdg_node.source_line,
                        actual_params=actuals,
                    )
                    processed_calls.add((pdg_node.source_line, callee))
                    if names:
                        for name in names:
                            resolved_callees.append(name)
                            resolved_actuals.append(list(resolved))
                    else:
                        resolved_callees.append(callee)
                        resolved_actuals.append(list(resolved))
                pdg_node.callees = resolved_callees
                pdg_node.call_actual_params = resolved_actuals
                if resolved_callees:
                    pdg_node.callee = resolved_callees[0]
                    pdg_node.actual_params = list(resolved_actuals[0])
            for call in self._region_call_refs(
                pdg_name,
                target,
                region,
                allowed_call_lines,
            ):
                key = (call.line, call.callee)
                if key in processed_calls:
                    continue
                processed_calls.add(key)
                actuals = _source_call_arguments(
                    Path(target.local_file),
                    call.line,
                    call.callee,
                )
                self._resolve_and_expand_call(
                    pdg_name,
                    call.callee,
                    file=target.local_file,
                    line=call.line,
                    actual_params=actuals,
                )
            while queued_expanded < len(self.regions):
                queue.append(self.regions[queued_expanded])
                queued_expanded += 1

    def _region_call_refs(
        self,
        pdg_name: str,
        target: FunctionTarget,
        region: ExecutedCodeRegion,
        allowed_call_lines: set[int],
    ):
        reached_lines = set(region.reachable_lines)
        source_file = _path_key(target.local_file)
        if self._call_ref_index is None:
            call_index: dict[str, list] = {}
            for call in (
                *(self.code_index.calls if self.code_index is not None else ()),
                *(
                    self.project_index.calls
                    if self.project_index is not None else ()
                ),
            ):
                call_index.setdefault(call.caller, []).append(call)
            self._call_ref_index = {
                key: tuple(value) for key, value in call_index.items()
            }
        calls = (
            *self._call_ref_index.get(pdg_name, ()),
            *self._call_ref_index.get(target.qualified_name, ()),
        )
        seen: set[tuple[int, str]] = set()
        for call in calls:
            call_file = _path_key(call.file)
            if call_file != source_file:
                continue
            if call.line not in reached_lines:
                continue
            if region.trace_end_line > 0 and call.line > region.trace_end_line:
                continue
            if allowed_call_lines and call.line not in allowed_call_lines:
                continue
            key = (call.line, call.callee)
            if key in seen:
                continue
            seen.add(key)
            yield call

    def _resolve_and_expand_call(
        self,
        caller: str,
        callee: str,
        *,
        file: str,
        line: int,
        actual_params: Iterable[str],
        condition_embedded: bool = False,
    ) -> tuple[list[str], tuple[str, ...]]:
        actuals = list(actual_params)
        if not actuals or _actuals_need_source_recovery(actuals):
            recovered = _source_call_arguments(
                Path(file),
                line,
                callee,
            )
            if recovered:
                actuals = recovered
        targets = self.ensure_callee(
            caller,
            callee,
            file=file,
            line=line,
            actual_params=actuals,
            condition_embedded=condition_embedded,
        )
        names = [
            candidate.pdg_function_name
            for candidate in targets
            if (
                candidate.pdg_function_name
                and self.sdg.get_pdg(candidate.pdg_function_name)
            )
        ]
        return names, tuple(actuals)

    def finalize(self) -> None:
        """Persist only newly created function and call-edge shards."""
        if self._expanded_this_run or getattr(self.sdg, "callgraph", None) is None:
            self.sdg.callgraph = build_callgraph_from_sdg(
                self.sdg,
                source="stage2-on-demand",
                closed_world=False,
            )
        if not self.cache.enabled:
            return
        self._persist_function_shards()
        self._persist_callsite_shards()
        if (
            self._symbol_file_index is not None
            and self._source_snapshot
            and not self._symbol_index_persisted
        ):
            self.cache.store_symbol_index(
                self._source_snapshot,
                self._project_source_files(),
                self._symbol_file_index,
            )
            self._symbol_index_persisted = True

    def _persist_function_shards(self) -> None:
        if self.code_index is None:
            return
        for function_name in sorted(self._dirty_functions):
            target = next(
                (
                    candidate for candidate in self.catalog.targets.values()
                    if candidate.pdg_function_name == function_name
                ),
                None,
            )
            if target is None:
                continue
            function = (
                self.code_index.functions.get(target.function_id)
                or self.code_index.raw_functions.get(target.function_id)
            )
            graph = self.code_index.graphs.get(target.function_id)
            if function is None or graph is None:
                continue
            raw_function = (
                self.code_index.raw_functions.get(target.raw_function_id)
                if target.raw_function_id else None
            )
            raw_graph = (
                self.code_index.graphs.get(target.raw_function_id)
                if target.raw_function_id else None
            )
            calls = [
                call for call in self.code_index.calls
                if (
                    call.caller in {function.qualified_name, target.qualified_name}
                    and Path(call.file).resolve() == Path(function.file).resolve()
                )
            ]
            self.cache.store_function(
                function=function,
                raw_function=raw_function,
                graph=graph,
                raw_graph=raw_graph,
                calls=calls,
            )

    def _persist_callsite_shards(self) -> None:
        for key in sorted(self._dirty_callsites):
            resolution = self._resolution_cache.get(key)
            fact = self._callsite_records.get(key)
            if resolution is None or fact is None:
                continue
            self.cache.store_callsite(
                caller=key[0],
                callee=key[1],
                line=key[2],
                file=fact.file,
                actual_params=key[3],
                fact=fact.to_dict(),
                resolution=_serialize_resolution(resolution),
            )

    def ensure_callee(
        self,
        caller: str,
        callee: str,
        *,
        file: str,
        line: int,
        actual_params: Iterable[str] = (),
        condition_embedded: bool = False,
    ) -> tuple[FunctionTarget, ...]:
        """Resolve one call and expand every repository-local target."""
        actuals = tuple(actual_params)
        caller_depth = self._depth_by_function.get(caller, 0)
        child_depth = caller_depth + 1
        resolution = self._resolve_call(
            caller,
            callee,
            actuals,
            line,
            file,
        )
        self._diagnostics.extend(resolution.diagnostics)
        resolved_names = tuple(
            target.function.qualified_name
            for target in resolution.targets
            if target.function is not None
        )
        if not resolution.targets:
            candidate_names = resolution.candidates
            self._record_call(
                (caller, callee, line, file, ""),
                caller=caller,
                callee=callee,
                file=file,
                line=line,
                kind="unknown",
                status="unresolved",
                depth=caller_depth,
                actual_params=actuals,
                resolution_strategy=resolution.strategy,
                resolution_confidence=resolution.confidence,
                resolved_candidates=candidate_names,
                reason="unresolved symbol",
            )
            return ()

        resolved_targets: list[FunctionTarget] = []
        for resolved in resolution.targets:
            if resolved.function is None:
                self._record_call(
                    (caller, callee, line, resolved.file or file, ""),
                    caller=caller,
                    callee=callee,
                    file=file,
                    line=line,
                    kind=resolved.kind,
                    status=(
                        "external_skipped"
                        if resolved.kind == "external" else "unresolved"
                    ),
                    depth=caller_depth,
                    actual_params=actuals,
                    resolved_candidates=resolved_names,
                    resolution_strategy=resolution.strategy,
                    resolution_confidence=resolution.confidence,
                    reason=resolved.reason,
                )
                continue

            target = self.catalog.target(resolved.function.function_id)
            pdg_name = self._function_pdg_name(
                resolved.function,
                target,
            )
            key = (
                caller,
                callee,
                line,
                resolved.file or file,
                pdg_name,
            )
            common = {
                "caller": caller,
                "callee": callee,
                "file": file,
                "line": line,
                "kind": resolved.kind,
                "depth": caller_depth,
                "actual_params": actuals,
                "resolved_function": pdg_name,
                "resolved_file": resolved.file,
                "resolved_candidates": resolved_names,
                "resolution_strategy": resolution.strategy,
                "resolution_confidence": resolution.confidence,
                "reason": resolved.reason,
            }
            if resolved.kind == "external":
                self._record_call(
                    key,
                    status="external_skipped",
                    **common,
                )
                if target is not None:
                    resolved_targets.append(target)
                continue

            if child_depth > self.max_call_depth:
                self._truncated = True
                self._diagnostics.append(
                    f"call depth limit {self.max_call_depth} reached at "
                    f"{caller} -> {resolved.function.qualified_name}"
                )
                self._record_call(
                    key,
                    status="depth_limited",
                    **common,
                )
                if target is not None:
                    resolved_targets.append(target)
                continue

            already_executed = pdg_name in self.executed
            target = self._ensure_graph(resolved.function, target)
            if target is None or target.graph is None:
                self._record_call(
                    key,
                    status="graph_unavailable",
                    **common,
                )
                continue

            self._depth_by_function[pdg_name] = min(
                self._depth_by_function.get(pdg_name, child_depth),
                child_depth,
            )
            folded = (
                condition_embedded
                and not already_executed
                and _is_simple_condition_callee(target)
            )
            if not already_executed and not folded:
                region = self._build_region(
                    target,
                    caller=caller,
                    call_line=line,
                    depth=child_depth,
                )
                self.regions.append(region)
                self.executed.setdefault(pdg_name, set()).update(
                    region_node_ids(target.graph, region.reachable_blocks)
                )
                newly_expanded = pdg_name not in self._expanded_functions
                self._expanded_functions[pdg_name] = ExpandedFunctionFact(
                    function_name=pdg_name,
                    file=target.local_file,
                    caller=caller,
                    call_line=line,
                    depth=child_depth,
                    reason=resolved.reason,
                )
                if newly_expanded:
                    self._expanded_this_run = True
                    if pdg_name not in self._loaded_function_names:
                        self._dirty_functions.add(pdg_name)

            self._record_call(
                key,
                status=(
                    "existing" if already_executed else
                    "folded_contract" if folded else
                    "expanded"
                ),
                **common,
            )
            resolved_targets.append(target)
        return tuple(resolved_targets)

    def _record_call(
        self,
        key: tuple[str, ...],
        *,
        caller: str,
        callee: str,
        file: str,
        line: int,
        kind: str,
        status: str,
        depth: int,
        actual_params: Iterable[str],
        resolved_function: str = "",
        resolved_file: str = "",
        resolved_candidates: Iterable[str] = (),
        resolution_strategy: str = "",
        resolution_confidence: str = "low",
        reason: str = "",
    ) -> None:
        fact = CallSiteFact(
            caller=caller,
            callee=callee,
            file=file,
            line=line,
            kind=kind,
            status=status,
            depth=depth,
            actual_params=tuple(actual_params),
            resolved_function=resolved_function,
            resolved_file=resolved_file,
            resolved_candidates=tuple(resolved_candidates),
            resolution_strategy=resolution_strategy,
            resolution_confidence=resolution_confidence,
            reason=reason,
            key_file=str(key[3]),
        )
        self._call_facts[key] = fact
        callsite_key = (
            caller,
            callee,
            line,
            tuple(actual_params),
        )
        self._callsite_records[callsite_key] = fact
        prefetched = self._prefetched_call_facts.get(callsite_key)
        if prefetched is None or prefetched != fact:
            self._dirty_callsites.add(callsite_key)

    def _resolve_call(
        self,
        caller: str,
        callee: str,
        actual_params: tuple[str, ...],
        line: int,
        file: str,
    ) -> _ResolvedCall:
        cache_key = (caller, callee, line, actual_params)
        cached = self._resolution_cache.get(cache_key)
        if cached is not None:
            return cached
        shard = self.cache.load_callsite(
            caller=caller,
            callee=callee,
            line=line,
            file=file,
            actual_params=actual_params,
        )
        if shard is not None:
            resolved = _deserialize_resolution(
                shard.get("resolution") or {},
            )
            self._resolution_cache[cache_key] = resolved
            fact_payload = shard.get("fact")
            if isinstance(fact_payload, dict):
                self._prefetched_call_facts[cache_key] = (
                    CallSiteFact.from_dict(fact_payload)
                )
            return resolved
        receiver_type = TypeInfo()
        if self.call_resolver is not None:
            resolution = self.call_resolver.resolve(
                caller=caller,
                callee=callee,
                actual_params=actual_params,
                call_file=file,
                call_line=line,
            )
            receiver_type = resolution.receiver_type
            if resolution.candidates:
                if (
                    resolution.ambiguous
                    and resolution.confidence == "low"
                ):
                    resolved = _ResolvedCall(
                        targets=(),
                        strategy=resolution.strategy,
                        confidence=resolution.confidence,
                        candidates=tuple(
                            candidate.function.qualified_name
                            for candidate in resolution.candidates
                        ),
                        diagnostics=(
                            *resolution.diagnostics,
                            (
                                "ambiguous low-confidence candidates: "
                                + ", ".join(
                                    candidate.function.qualified_name
                                    for candidate in resolution.candidates
                                )
                            ),
                        ),
                    )
                    self._resolution_cache[cache_key] = resolved
                    return resolved
                resolved = self._materialize_resolution(
                    resolution,
                    callee,
                )
                self._resolution_cache[cache_key] = resolved
                return resolved
            if resolution.strategy == "standard_library":
                resolved = _ResolvedCall(
                    targets=(
                        _ResolvedTarget(
                            "external",
                            None,
                            "",
                            "standard library member call",
                        ),
                    ),
                    strategy=resolution.strategy,
                    confidence=resolution.confidence,
                    diagnostics=resolution.diagnostics,
                )
                self._resolution_cache[cache_key] = resolved
                return resolved
            if (
                resolution.strategy == "name_and_signature"
                and not resolution.receiver_type.known
            ):
                resolved = _ResolvedCall(
                    targets=(),
                    strategy=resolution.strategy,
                    confidence=resolution.confidence,
                    diagnostics=resolution.diagnostics,
                )
                self._resolution_cache[cache_key] = resolved
                return resolved
        kind, function, resolved_file, reason = self._resolve_call_uncached(
            callee,
            receiver_type=receiver_type,
        )
        if (
            function is not None
            and function.is_declaration
            and self.call_resolver is not None
        ):
            retry = self.call_resolver.resolve(
                caller=caller,
                callee=callee,
                actual_params=actual_params,
                call_file=file,
                call_line=line,
            )
            if retry.candidates:
                resolved = self._materialize_resolution(retry, callee)
                self._resolution_cache[cache_key] = resolved
                return resolved
        resolved = _ResolvedCall(
            targets=(
                _ResolvedTarget(kind, function, resolved_file, reason),
            ),
            strategy="legacy_symbol_lookup",
            confidence=(
                "medium" if function is not None else "low"
            ),
        )
        self._resolution_cache[cache_key] = resolved
        return resolved

    def _materialize_resolution(
        self,
        resolution,
        callee: str,
    ) -> _ResolvedCall:
        targets: list[_ResolvedTarget] = []
        for candidate in resolution.candidates:
            function = candidate.function
            reason = (
                resolution.strategy
                + ":"
                + ",".join(candidate.reasons)
            )
            if function.is_declaration:
                _kind, definition, _definition_file, definition_reason = (
                    self._resolve_call_uncached(
                        callee,
                        receiver_type=resolution.receiver_type,
                    )
                )
                if definition is not None and not definition.is_declaration:
                    function = definition
                    reason += f":{definition_reason}"
            targets.append(_ResolvedTarget(
                kind=self._classify_path(function.file),
                function=function,
                file=function.file,
                reason=reason,
            ))
        return _ResolvedCall(
            targets=tuple(targets),
            strategy=resolution.strategy,
            confidence=resolution.confidence,
            diagnostics=resolution.diagnostics,
        )

    def _resolve_call_uncached(
        self,
        callee: str,
        *,
        receiver_type: TypeInfo | None = None,
    ) -> tuple[str, FunctionInfo | None, str, str]:
        receiver_type = receiver_type or TypeInfo()
        member_call = _is_member_expression(callee)
        if not callee:
            return "external", None, "", "empty callee"
        pdg = self.sdg.get_pdg(callee)
        if pdg is not None:
            function = self._find_function_info(
                pdg.function_name,
                definitions_only=True,
                member_call=member_call,
                receiver_type=receiver_type,
            )
            return (
                self._classify_path(pdg.source_file),
                function,
                pdg.source_file,
                "existing PDG",
            )
        function = self._find_function_info(
            callee,
            member_call=member_call,
            include_project=False,
            receiver_type=receiver_type,
        )
        if function is not None and not function.is_declaration:
            return (
                self._classify_path(function.file),
                function,
                function.file,
                "existing source index",
            )
        callgraph_function = self._find_callgraph_function(
            callee,
            member_call=member_call,
        )
        if callgraph_function is not None:
            if callgraph_function.file:
                if not self._load_cached_functions(
                    callgraph_function.id,
                    Path(callgraph_function.file),
                ):
                    self._ensure_file_indexed(Path(callgraph_function.file))
            function = self._find_function_info(
                callgraph_function.id,
                definitions_only=True,
                member_call=member_call,
                receiver_type=receiver_type,
            )
            if function is not None:
                return (
                    self._classify_path(function.file),
                    function,
                    function.file,
                    "callgraph artifact",
                )
        if self._is_obviously_external(callee):
            return "external", None, "", "external symbol"
        function = self._find_function_info(
            callee,
            definitions_only=True,
            member_call=member_call,
            include_project=True,
            receiver_type=receiver_type,
        )
        if function is not None:
            return (
                self._classify_path(function.file),
                function,
                function.file,
                "project syntax index",
            )
        if self.project_index is not None:
            return (
                "unknown",
                None,
                "",
                "not found in complete project syntax index",
            )
        for path in self._source_candidates(callee):
            if self._load_cached_functions(callee, path):
                function = self._find_function_info_in_path(
                    callee,
                    path,
                    definitions_only=True,
                    member_call=member_call,
                    receiver_type=receiver_type,
                )
                if function is not None:
                    return (
                        self._classify_path(function.file),
                        function,
                        function.file,
                        "function shard",
                    )
            parsed = self._ensure_file_indexed(path)
            if not parsed:
                continue
            function = self._find_function_info_in_path(
                callee,
                path,
                definitions_only=True,
                member_call=member_call,
                receiver_type=receiver_type,
            )
            if function is not None:
                return (
                    self._classify_path(function.file),
                    function,
                    function.file,
                    "bounded source search",
                )
        function = self._find_function_info(
            callee,
            definitions_only=True,
            member_call=member_call,
            receiver_type=receiver_type,
        )
        if (
            function is not None
            and self.call_resolver is not None
            and not self.call_resolver.compatible_receiver(
                function,
                receiver_type,
            )
        ):
            function = None
        if function is not None:
            return (
                self._classify_path(function.file),
                function,
                function.file,
                "source index",
            )
        function = self._find_function_info(
            callee,
            member_call=member_call,
            receiver_type=receiver_type,
        )
        if (
            function is not None
            and self.call_resolver is not None
            and not self.call_resolver.compatible_receiver(
                function,
                receiver_type,
            )
        ):
            function = None
        if function is not None:
            return (
                self._classify_path(function.file),
                function,
                function.file,
                "declaration from source index",
            )
        return "unknown", None, "", "unresolved symbol"

    def _find_function_info(
        self,
        name: str,
        *,
        function_id: str = "",
        definitions_only: bool = False,
        file: str = "",
        include_project: bool = True,
        member_call: bool = False,
        receiver_type: TypeInfo | None = None,
    ) -> FunctionInfo | None:
        if self.code_index is None:
            return None
        candidates = [
            function
            for function in self._candidate_functions(
                include_project=include_project,
            )
            if (
                _names_match(function.qualified_name, name)
                and not (
                    definitions_only and function.is_declaration
                )
                and (
                    not file
                    or _path_key(function.file)
                    == _path_key(file)
                )
                and (
                    not member_call
                    or bool(_owner_class(function.qualified_name))
                )
                and (
                    receiver_type is None
                    or self.call_resolver is None
                    or self.call_resolver.compatible_receiver(
                        function,
                        receiver_type,
                    )
                )
            )
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda function: self._function_candidate_rank(
                function,
                name,
                function_id,
            ),
        )

    def _candidate_functions(
        self,
        *,
        include_project: bool = True,
    ) -> tuple[FunctionInfo, ...]:
        cached = self._candidate_pool_cache.get(include_project)
        if cached is not None:
            return cached
        if self.code_index is None:
            return ()
        local = (
            *self.code_index.functions.values(),
            *self.code_index.raw_functions.values(),
        )
        if not include_project or self.project_index is None:
            result = tuple(local)
            self._candidate_pool_cache[include_project] = result
            return result
        project = (
            *self.project_index.functions.values(),
            *self.project_index.raw_functions.values(),
        )
        seen: set[tuple[str, str, int, int, tuple[str, ...]]] = set()
        result: list[FunctionInfo] = []
        for function in (*local, *project):
            key = (
                function.qualified_name,
                _path_key(function.file),
                function.start_line,
                function.end_line,
                function.parameters,
            )
            if key in seen:
                continue
            seen.add(key)
            result.append(function)
        value = tuple(result)
        self._candidate_pool_cache[include_project] = value
        return value

    @staticmethod
    def _function_candidate_rank(
        function: FunctionInfo,
        name: str,
        function_id: str = "",
    ) -> tuple[int, int, int, str, str]:
        if function_id and function.function_id == function_id:
            name_rank = 0
        elif function.qualified_name == name:
            name_rank = 1
        elif function.name == name:
            name_rank = 2
        else:
            name_rank = 3
        view_rank = 0 if function.view == "configured" else 1
        definition_rank = 1 if function.is_declaration else 0
        return (
            name_rank,
            view_rank,
            definition_rank,
            function.qualified_name,
            function.function_id,
        )

    def _find_function_info_in_path(
        self,
        name: str,
        path: Path,
        *,
        function_id: str = "",
        definitions_only: bool,
        include_project: bool = True,
        member_call: bool,
        receiver_type: TypeInfo,
    ) -> FunctionInfo | None:
        if self.code_index is None:
            return None
        resolved = _path_key(path)
        candidates = [
            function
            for function in self._candidate_functions(
                include_project=include_project,
            )
            if (
                _names_match(function.qualified_name, name)
                and _path_key(function.file) == resolved
                and not (
                    definitions_only and function.is_declaration
                )
                and (
                    not member_call
                    or bool(_owner_class(function.qualified_name))
                )
                and (
                    self.call_resolver is None
                    or self.call_resolver.compatible_receiver(
                        function,
                        receiver_type,
                    )
                )
            )
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda function: self._function_candidate_rank(
                function,
                name,
                function_id,
            ),
        )

    def _find_callgraph_function(
        self,
        callee: str,
        *,
        member_call: bool = False,
    ):
        graph = getattr(self.sdg, "callgraph", None)
        if graph is None:
            return None
        for name, function in graph.functions.items():
            if (
                _names_match(name, callee)
                and (
                    not member_call
                    or bool(_owner_class(name))
                )
            ):
                return function
        return None

    def _ensure_graph(
        self,
        function: FunctionInfo,
        target: FunctionTarget | None,
    ) -> FunctionTarget | None:
        if target is not None and target.graph is not None:
            return target
        indexed = self._function_by_id(function.function_id)
        if (
            indexed is not None
            and self.code_index.graphs.get(indexed.function_id) is not None
        ):
            return self.catalog.register_function(
                indexed,
                self.code_index,
                self.sdg,
                code_model=self.code_model,
            )
        if self._load_cached_functions(
            function.qualified_name,
            Path(function.file),
        ):
            refreshed = self._find_function_info(
                function.qualified_name,
                definitions_only=not function.is_declaration,
                file=function.file,
                include_project=False,
            )
            if refreshed is not None:
                return self.catalog.register_function(
                    refreshed,
                    self.code_index,
                    self.sdg,
                    code_model=self.code_model,
                )
        parsed = self._ensure_file_indexed(Path(function.file))
        if not parsed:
            return target
        refreshed = self._find_function_info(
            function.qualified_name,
            definitions_only=not function.is_declaration,
            file=function.file,
            include_project=False,
        )
        if refreshed is None:
            return target
        return self.catalog.register_function(
            refreshed,
            self.code_index,
            self.sdg,
            code_model=self.code_model,
        )

    def _function_by_id(
        self,
        function_id: str,
    ) -> FunctionInfo | None:
        if self.code_index is None or not function_id:
            return None
        return (
            self.code_index.functions.get(function_id)
            or self.code_index.raw_functions.get(function_id)
            or (
                self.project_index.functions.get(function_id)
                or self.project_index.raw_functions.get(function_id)
                if self.project_index is not None else None
            )
        )

    def _load_cached_functions(self, name: str, path: Path) -> bool:
        if self.code_index is None:
            return False
        resolved = path.expanduser().resolve()
        memory_key = (name, resolved)
        if memory_key in self._loaded_function_cache_keys:
            return True
        partial = self.cache.load_functions(name, path)
        if partial is None:
            return False
        self.code_index.merge(partial)
        self._candidate_pool_cache.clear()
        self._call_ref_index = None
        partial_sdg = _build_lite_sdg(partial)
        for pdg_name, pdg in partial_sdg.pdgs.items():
            self._loaded_function_names.add(pdg_name)
            existing = self.sdg.pdgs.get(pdg_name)
            if existing is not None:
                if (
                    Path(existing.source_file).resolve()
                    != Path(pdg.source_file).resolve()
                ):
                    self._cache_diagnostics.append(
                        "cached function duplicate kept existing PDG: "
                        f"{pdg_name}"
                    )
                continue
            self.sdg.pdgs[pdg_name] = pdg
        functions = {
            **partial.raw_functions,
            **partial.functions,
        }
        for function in functions.values():
            if function.function_id not in partial.graphs:
                continue
            self.catalog.register_function(
                function,
                self.code_index,
                self.sdg,
                code_model=self.code_model,
            )
            self._loaded_function_names.add(function.qualified_name)
        self._loaded_function_cache_keys.add(memory_key)
        return True

    def _ensure_file_indexed(self, path: Path) -> bool:
        if self.code_index is None:
            return False
        resolved = path.expanduser().resolve()
        if resolved in self._parsed_files:
            return True
        if not resolved.is_file():
            return False
        cache = get_graph_cache()
        context = (
            cache.prepare_index(
                self.source_root,
                [resolved],
                self.compile_commands,
            )
            if self.compile_commands is not None else None
        )
        partial = cache.get_index(context)
        if partial is None:
            partial, error = build_index_isolated(
                [resolved],
                self.source_root,
                compile_commands=self.compile_commands,
                timeout=self.timeout,
            )
            if partial is None:
                self._diagnostics.append(
                    f"on-demand parse failed for {resolved}: {error}"
                )
                return False
            if not partial.files:
                raw_partial, raw_error = build_index_isolated(
                    [resolved],
                    self.source_root,
                    compile_commands=None,
                    timeout=self.timeout,
                )
                if raw_partial is not None and raw_partial.files:
                    partial = raw_partial
                else:
                    self._diagnostics.append(
                        "on-demand raw declaration parse failed for "
                        f"{resolved}: {raw_error or error}"
                    )
            cache.put_index(context, partial)
        elif not partial.files:
            raw_partial, raw_error = build_index_isolated(
                [resolved],
                self.source_root,
                compile_commands=None,
                timeout=self.timeout,
            )
            if raw_partial is not None and raw_partial.files:
                partial = raw_partial
                cache.put_index(context, partial)
            else:
                self._diagnostics.append(
                    "cached on-demand declaration index was empty and raw "
                    f"parse failed for {resolved}: {raw_error}"
                )
        self.code_index.merge(partial)
        self._candidate_pool_cache.clear()
        self._call_ref_index = None
        partial_sdg = _build_lite_sdg(partial)
        for name, pdg in partial_sdg.pdgs.items():
            existing = self.sdg.pdgs.get(name)
            if existing is not None:
                if (
                    Path(existing.source_file).resolve()
                    != Path(pdg.source_file).resolve()
                ):
                    self._diagnostics.append(
                        "on-demand duplicate PDG kept existing definition: "
                        f"{name} ({existing.source_file} over {pdg.source_file})"
                    )
                continue
            self.sdg.pdgs[name] = pdg
        self._parsed_files.add(resolved)
        return True

    def _source_candidates(self, callee: str) -> Iterable[Path]:
        cached = self._source_candidate_cache.get(callee)
        if cached is not None:
            return cached
        if self.max_source_search_files == 0:
            return ()
        short = _short_callee_name(callee)
        if not short:
            return ()
        symbol_index = self._source_symbol_index()
        candidates = tuple(sorted(
            symbol_index.get(short.lower(), set()),
            key=str,
        ))
        if self.max_source_search_files is not None:
            candidates = candidates[:self.max_source_search_files]
        self._source_candidate_cache[callee] = candidates
        return candidates

    def _source_symbol_index(self) -> dict[str, set[Path]]:
        if self._symbol_file_index is not None:
            return self._symbol_file_index
        cache_key = (self.source_root, self.max_source_search_files)
        cached_index = _SOURCE_SYMBOL_CACHE.get(cache_key)
        if cached_index is not None:
            self._symbol_file_index = cached_index
            return cached_index
        index: dict[str, set[Path]] = {}
        identifier = re.compile(rb"\b([A-Za-z_]\w*)\s*\(")
        source_files = self._project_source_files()
        if self.max_source_search_files is not None:
            source_files = source_files[:self.max_source_search_files]
        for path in source_files:
            try:
                data = path.read_bytes()
            except OSError:
                continue
            for match in identifier.finditer(data):
                name = match.group(1).decode("ascii", errors="ignore").lower()
                if name:
                    index.setdefault(name, set()).add(path)
        self._symbol_file_index = index
        _SOURCE_SYMBOL_CACHE[cache_key] = index
        if self._source_snapshot and self.cache.enabled:
            self.cache.store_symbol_index(
                self._source_snapshot,
                self._project_source_files(),
                index,
            )
            self._symbol_index_persisted = True
        return index

    def _project_source_files(self) -> list[Path]:
        if self._source_files is not None:
            return self._source_files
        cache_key = (self.source_root, self.max_source_search_files)
        cached = _SOURCE_FILE_CACHE.get(cache_key)
        if cached is not None:
            self._source_files = list(cached)
            return self._source_files
        files = list(discover_project_source_files(self.source_root))
        _SOURCE_FILE_CACHE[cache_key] = tuple(files)
        self._source_files = files
        return files

    def _classify_path(self, file: str) -> str:
        if not file:
            return "external"
        path = Path(file).expanduser()
        try:
            relative = path.resolve().relative_to(self.source_root)
        except (OSError, ValueError):
            return "external"
        lowered = {part.lower() for part in relative.parts}
        return "vendored" if lowered & _VENDORED_PARTS else "internal"

    @staticmethod
    def _is_obviously_external(callee: str) -> bool:
        return is_obviously_external_call(callee)

    def _function_pdg_name(
        self,
        function: FunctionInfo,
        target: FunctionTarget | None,
    ) -> str:
        if target is not None and target.pdg_function_name:
            return target.pdg_function_name
        pdg = self.sdg.get_pdg(function.qualified_name)
        return pdg.function_name if pdg is not None else function.qualified_name

    def _build_region(
        self,
        target: FunctionTarget,
        *,
        caller: str,
        call_line: int,
        depth: int,
    ) -> ExecutedCodeRegion:
        graph = target.graph
        if graph is None:
            raise ValueError("cannot build a region without a CFG")
        reachable = _reachable_blocks(graph)
        nodes_by_block: dict[int, list] = {}
        for node in graph.nodes:
            nodes_by_block.setdefault(node.block_id, []).append(node)
        lines = sorted({
            node.line
            for node in graph.nodes
            if node.block_id in reachable and node.line > 0
        })
        source_lines = self.code_model.lines(Path(target.local_file))
        code = {
            line: source_lines[line - 1]
            for line in lines
            if 0 < line <= len(source_lines)
        }
        return ExecutedCodeRegion(
            file=target.local_file,
            function_name=graph.function,
            function_id=target.function_id,
            start_line=graph.start_line,
            end_line=graph.end_line,
            reachable_lines=tuple(lines),
            pruned_lines=(),
            code=code,
            reachable_blocks=tuple(sorted(reachable)),
            block_order=tuple(sorted(reachable)),
            code_fragments=tuple(
                node.text
                for node in graph.nodes
                if node.block_id in reachable and node.text
            ),
            cfg_matched=True,
            unknown_branches=sum(
                node.kind in {"control", "case"}
                for node in graph.nodes
                if node.block_id in reachable
            ),
            unknown_branch_lines=tuple(sorted({
                node.line
                for node in graph.nodes
                if node.block_id in reachable
                and node.kind in {"control", "case"}
            })),
            discovered_by_call=True,
            caller_function=caller,
            call_line=call_line,
            call_depth=depth,
            branch_interpretation="expanded_all_successors",
            trace_anchor_count=0,
            trace_end_line=graph.end_line,
        )


def _reachable_blocks(graph: FunctionGraph) -> set[int]:
    blocks = {block.block_id for block in graph.basic_blocks}
    successors: dict[int, set[int]] = {}
    for edge in graph.cfg_edges:
        if edge.source_block in blocks and edge.target_block in blocks:
            successors.setdefault(edge.source_block, set()).add(
                edge.target_block,
            )
    seen: set[int] = set()
    queue = deque([graph.entry_block])
    while queue:
        block_id = queue.popleft()
        if block_id in seen or block_id not in blocks:
            continue
        seen.add(block_id)
        queue.extend(successors.get(block_id, ()))
    return seen or blocks


def _source_snapshot(
    source_root: Path,
    source_files: Iterable[Path],
) -> str:
    """Fingerprint source file identities without reading full file contents."""
    root = source_root.resolve()
    files = tuple(source_files)
    cache_key = (root, len(files), hash(files))
    cached = _SOURCE_SNAPSHOT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    for path in files:
        resolved = path.resolve()
        try:
            stat = resolved.stat()
            relative = resolved.relative_to(root)
        except (OSError, ValueError):
            continue
        digest.update(
            f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode()
        )
    value = digest.hexdigest()
    _SOURCE_SNAPSHOT_CACHE[cache_key] = value
    return value


def _serialize_resolution(resolution: _ResolvedCall) -> dict[str, Any]:
    return {
        "targets": [
            {
                "kind": target.kind,
                "function": (
                    target.function.to_dict()
                    if target.function is not None else None
                ),
                "file": target.file,
                "reason": target.reason,
            }
            for target in resolution.targets
        ],
        "strategy": resolution.strategy,
        "confidence": resolution.confidence,
        "candidates": list(resolution.candidates),
        "diagnostics": list(resolution.diagnostics),
    }


def _deserialize_resolution(payload: dict[str, Any]) -> _ResolvedCall:
    targets: list[_ResolvedTarget] = []
    for item in payload.get("targets") or ():
        function_payload = item.get("function")
        function = (
            FunctionInfo.from_dict(function_payload)
            if isinstance(function_payload, dict) else None
        )
        targets.append(_ResolvedTarget(
            kind=str(item.get("kind") or "unknown"),
            function=function,
            file=str(item.get("file") or ""),
            reason=str(item.get("reason") or ""),
        ))
    return _ResolvedCall(
        targets=tuple(targets),
        strategy=str(payload.get("strategy") or "sharded-cache"),
        confidence=str(payload.get("confidence") or "medium"),
        candidates=tuple(payload.get("candidates") or ()),
        diagnostics=tuple(payload.get("diagnostics") or ()),
    )


def region_node_ids(graph: FunctionGraph, block_ids: Iterable[int]) -> set[str]:
    reached = set(block_ids)
    return {
        node.node_id
        for node in graph.nodes
        if node.block_id in reached
    }


def _short_callee_name(callee: str) -> str:
    value = callee.split("<", 1)[0].strip()
    return re.split(r"::|->|\.", value)[-1]


def _path_key(value: str) -> str:
    return os.path.normcase(os.path.normpath(str(value or "")))


def _is_member_expression(callee: str) -> bool:
    return re.search(
        r"(?:->|\.)\s*[A-Za-z_]\w*(?:\s*\(|$)",
        callee or "",
    ) is not None


def _owner_class(value: str) -> str:
    parts = (value or "").split("::")
    return parts[-2] if len(parts) >= 2 else ""


def _node_call_targets(node: PDGNode) -> list[tuple[str, list[str]]]:
    if node.callees:
        return list(zip(node.callees, node.call_actual_params))
    if node.callee:
        return [(node.callee, list(node.actual_params))]
    return []


def _source_call_arguments(
    path: Path,
    line: int,
    callee: str,
) -> list[str]:
    if line <= 0 or not callee:
        return []
    try:
        lines = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
    except OSError:
        return []
    text = " ".join(lines[max(0, line - 1):])
    short = _short_callee_name(callee)
    match = re.search(rf"{re.escape(short)}\s*\(", text)
    if match is None:
        return []
    start = match.end() - 1
    depth = 0
    quote = ""
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return _split_call_arguments(text[start + 1:index])
    return []


def _is_simple_condition_callee(target: FunctionTarget) -> bool:
    """Return whether a condition-embedded callee can fold to its contract."""
    graph = target.graph
    if graph is None:
        return False
    if any(
        node.kind in {
            "control",
            "case",
            "call",
            "call_expr",
            "assign",
        }
        for node in graph.nodes
    ):
        return False
    if any(
        re.search(r"\b[A-Za-z_]\w*\s*\(", node.text or "")
        for node in graph.nodes
    ):
        return False
    return not any(
        edge.kind in {
            "true",
            "false",
            "switch_case",
            "switch_default",
            "switch_body",
            "loop_back",
            "loop_update",
        }
        for edge in graph.cfg_edges
    )


def _actuals_need_source_recovery(actuals: Iterable[str]) -> bool:
    return any(
        value.lstrip().startswith((")", "]", "}"))
        or ")." in value
        for value in actuals
    )


def _split_call_arguments(text: str) -> list[str]:
    result: list[str] = []
    current: list[str] = []
    depth = 0
    quote = ""
    escaped = False
    for char in text:
        if quote:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
        elif char in "<([{":
            depth += 1
            current.append(char)
        elif char in ">)]}":
            depth = max(0, depth - 1)
            current.append(char)
        elif char == "," and depth == 0:
            result.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        result.append(tail)
    return result


def _names_match(candidate: str, wanted: str) -> bool:
    if candidate == wanted:
        return True
    candidate_short = _short_callee_name(candidate)
    wanted_short = _short_callee_name(wanted)
    return bool(candidate_short and candidate_short == wanted_short)


__all__ = [
    "CallSiteFact",
    "ExpandedFunctionFact",
    "GraphExpansionSummary",
    "OnDemandGraphExpander",
]
