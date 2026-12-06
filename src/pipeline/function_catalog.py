"""Stage 1 report-to-function, source, PDG, and CFG binding catalog."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from graph.pdg.models import FunctionPDG, SDG
from tree_sitter_backend.models import CodeIndex, FunctionGraph, FunctionInfo

_NEAR_LINE_WINDOW = 5
_CONTROL_NODE_KINDS = frozenset({"control", "case"})
_PREDICATE_NODE_KINDS = frozenset({"binary_op", "unary_op", "call_expr"})


@dataclass(frozen=True)
class ControlSite:
    """One source-level control node and its CFG block successors."""

    node_id: str
    line: int
    end_line: int
    statement_start_line: int
    statement_end_line: int
    block_id: int
    true_blocks: tuple[int, ...] = ()
    false_blocks: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "line": self.line,
            "end_line": self.end_line,
            "statement_start_line": self.statement_start_line,
            "statement_end_line": self.statement_end_line,
            "block_id": self.block_id,
            "true_blocks": list(self.true_blocks),
            "false_blocks": list(self.false_blocks),
        }


@dataclass(frozen=True)
class SourceCFGBinding:
    """One original source line linked to processed AST and CFG structures."""

    source_file: str
    source_line: int
    configured_function_id: str
    raw_function_id: str = ""
    raw_function_name: str = ""
    preprocessed_lines: tuple[int, ...] = ()
    graph_node_ids: tuple[str, ...] = ()
    cfg_block_ids: tuple[int, ...] = ()
    control_site_ids: tuple[str, ...] = ()
    macro_names: tuple[str, ...] = ()
    configured_texts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "source_line": self.source_line,
            "configured_function_id": self.configured_function_id,
            "raw_function_id": self.raw_function_id or None,
            "raw_function_name": self.raw_function_name or None,
            "preprocessed_lines": list(self.preprocessed_lines),
            "graph_node_ids": list(self.graph_node_ids),
            "cfg_block_ids": list(self.cfg_block_ids),
            "control_site_ids": list(self.control_site_ids),
            "macro_names": list(self.macro_names),
            "configured_texts": list(self.configured_texts),
        }


@dataclass(frozen=True)
class FunctionTarget:
    """The code-side function selected for report anchors."""

    function_id: str
    qualified_name: str
    local_file: str
    start_line: int
    end_line: int
    view: str
    raw_function_id: str = ""
    raw_function_name: str = ""
    raw_start_line: int = 0
    raw_end_line: int = 0
    graph: FunctionGraph | None = field(
        default=None, repr=False, compare=False,
    )
    pdg_function_name: str = ""
    source_lines: tuple[str, ...] = ()
    pdg_node_ids_by_line: dict[int, tuple[str, ...]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    expressions_by_line: dict[int, tuple[str, ...]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    control_sites_by_line: dict[int, tuple[ControlSite, ...]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    source_bindings_by_line: dict[int, tuple[SourceCFGBinding, ...]] = field(
        default_factory=dict, repr=False, compare=False,
    )

    def source_at(self, line: int) -> str:
        offset = line - self.start_line
        if 0 <= offset < len(self.source_lines):
            return self.source_lines[offset]
        return ""

    def control_sites(self, line: int) -> tuple[ControlSite, ...]:
        return self.control_sites_by_line.get(line, ())

    def nearest_control_sites(
        self,
        line: int,
        *,
        window: int = _NEAR_LINE_WINDOW,
    ) -> tuple[ControlSite, ...]:
        """Resolve report lines inside a control statement to its control site."""
        exact = self.control_sites(line)
        if exact:
            return exact
        containing = tuple(
            site for sites in self.control_sites_by_line.values()
            for site in sites
            if (
                site.statement_start_line
                <= line
                <= max(site.statement_end_line, site.line)
            )
        )
        if containing:
            return containing
        for distance in range(1, max(1, window) + 1):
            previous = self.control_sites(line - distance)
            if previous:
                return previous
            following = self.control_sites(line + distance)
            if following:
                return following
        return ()

    def source_bindings(self, line: int) -> tuple[SourceCFGBinding, ...]:
        return self.source_bindings_by_line.get(line, ())

    def nearest_pdg_nodes(
        self, line: int,
    ) -> tuple[int | None, tuple[str, ...]]:
        exact = self.pdg_node_ids_by_line.get(line, ())
        if exact:
            return line, exact
        for distance in range(1, _NEAR_LINE_WINDOW + 1):
            before = self.pdg_node_ids_by_line.get(line - distance, ())
            after = self.pdg_node_ids_by_line.get(line + distance, ())
            if before or after:
                return (
                    line - distance if before else line + distance,
                    (*before, *after),
                )
        return None, ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_id": self.function_id,
            "qualified_name": self.qualified_name,
            "local_file": self.local_file,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "view": self.view,
            "raw_function_id": self.raw_function_id or None,
            "raw_function_name": self.raw_function_name or None,
            "raw_range": [
                self.raw_start_line,
                self.raw_end_line,
            ] if self.raw_function_id else None,
            "pdg_function_name": self.pdg_function_name or None,
            "has_graph": self.graph is not None,
            "control_lines": sorted(self.control_sites_by_line),
            "source_cfg_lines": sorted(self.source_bindings_by_line),
            "source_lines": len(self.source_lines),
        }


@dataclass(frozen=True)
class FunctionBinding:
    """The Stage 1 binding for one ordered report-path event."""

    event_index: int
    event_number: int
    reported_file: str
    report_line: int
    report_function: str
    target: FunctionTarget | None
    status: str
    evidence: tuple[str, ...] = ()
    matched_line: int | None = None
    node_ids: tuple[str, ...] = ()
    condition: str = ""
    control_sites: tuple[ControlSite, ...] = ()
    source_bindings: tuple[SourceCFGBinding, ...] = ()

    @property
    def function_id(self) -> str:
        return self.target.function_id if self.target is not None else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_index": self.event_index,
            "event_number": self.event_number,
            "reported_file": self.reported_file,
            "report_line": self.report_line,
            "report_function": self.report_function,
            "status": self.status,
            "evidence": list(self.evidence),
            "matched_line": self.matched_line,
            "node_ids": list(self.node_ids),
            "condition": self.condition,
            "control_sites": [
                site.to_dict() for site in self.control_sites
            ],
            "source_bindings": [
                binding.to_dict() for binding in self.source_bindings
            ],
            "target": self.target.to_dict() if self.target is not None else None,
        }


@dataclass
class FunctionCatalog:
    """Read-only indexes built once by Stage 1 for Stage 2 lookups."""

    bindings_by_event: dict[int, FunctionBinding] = field(default_factory=dict)
    bindings_by_location: dict[
        tuple[str, int], tuple[FunctionBinding, ...],
    ] = field(default_factory=dict)
    bindings_by_anchor: dict[
        tuple[str, int, str], FunctionBinding,
    ] = field(default_factory=dict)
    targets: dict[str, FunctionTarget] = field(default_factory=dict)
    source_bindings_by_location: dict[
        tuple[str, int], tuple[SourceCFGBinding, ...],
    ] = field(default_factory=dict)
    diagnostics: tuple[str, ...] = ()

    def binding_for_event(self, event_index: int) -> FunctionBinding | None:
        return self.bindings_by_event.get(event_index)

    def bindings_for_location(
        self, reported_file: str, line: int,
    ) -> tuple[FunctionBinding, ...]:
        return self.bindings_by_location.get((
            _normalise_path(reported_file), line,
        ), ())

    def binding_for_anchor(
        self,
        reported_file: str,
        line: int,
        report_function: str = "",
    ) -> FunctionBinding | None:
        exact = self.bindings_by_anchor.get((
            _normalise_path(reported_file),
            line,
            _normalise_function(report_function),
        ))
        if exact is not None:
            return exact
        candidates = self.bindings_for_location(reported_file, line)
        return candidates[0] if len(candidates) == 1 else None

    def target(self, function_id: str) -> FunctionTarget | None:
        return self.targets.get(function_id)

    def register_target(self, target: FunctionTarget) -> FunctionTarget:
        """Add a graph-expansion target to the shared catalog."""
        existing = self.targets.get(target.function_id)
        if existing is not None:
            return existing
        self.targets[target.function_id] = target
        for source_line, bindings in target.source_bindings_by_line.items():
            key = (_normalise_path(target.local_file), source_line)
            merged = (*self.source_bindings_by_location.get(key, ()), *bindings)
            self.source_bindings_by_location[key] = tuple(
                dict.fromkeys(merged)
            )
        return target

    def register_function(
        self,
        function: FunctionInfo,
        code_index: CodeIndex,
        sdg: SDG,
        *,
        code_model=None,
    ) -> FunctionTarget:
        """Build and register a function target discovered during Stage 2."""
        existing = self.targets.get(function.function_id)
        if existing is not None:
            return existing
        return self.register_target(
            _function_target(
                function,
                code_index,
                sdg,
                code_model,
            )
        )

    def source_bindings(
        self, local_file: str, line: int,
    ) -> tuple[SourceCFGBinding, ...]:
        return self.source_bindings_by_location.get((
            _normalise_path(local_file), line,
        ), ())

    def summary(self) -> dict[str, int]:
        bindings = tuple(self.bindings_by_event.values())
        return {
            "events": len(bindings),
            "bound": sum(binding.target is not None for binding in bindings),
            "exact": sum(binding.status == "exact" for binding in bindings),
            "near_line": sum(
                binding.status == "near_line" for binding in bindings
            ),
            "function_only": sum(
                binding.status == "function_only" for binding in bindings
            ),
            "ambiguous": sum(
                binding.status == "ambiguous" for binding in bindings
            ),
            "unresolved": sum(
                binding.status == "unresolved" for binding in bindings
            ),
            "targets": len(self.targets),
            "graphs": sum(
                target.graph is not None for target in self.targets.values()
            ),
            "control_sites": sum(
                len(sites)
                for target in self.targets.values()
                for sites in target.control_sites_by_line.values()
            ),
            "mapped_source_lines": len(self.source_bindings_by_location),
            "source_cfg_lines": sum(
                bool(binding.cfg_block_ids)
                for bindings in self.source_bindings_by_location.values()
                for binding in bindings
            ),
            "preprocessed_links": sum(
                bool(binding.preprocessed_lines)
                for bindings in self.source_bindings_by_location.values()
                for binding in bindings
            ),
            "macro_links": sum(
                bool(binding.macro_names)
                for bindings in self.source_bindings_by_location.values()
                for binding in bindings
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "diagnostics": list(self.diagnostics),
            "bindings": [
                self.bindings_by_event[index].to_dict()
                for index in sorted(self.bindings_by_event)
            ],
            "targets": [
                self.targets[function_id].to_dict()
                for function_id in sorted(self.targets)
            ],
        }


def build_function_catalog(
    parsed_report,
    bug_path,
    code_index: CodeIndex | None,
    sdg: SDG | None,
    source_root: str | Path,
    *,
    loaded=None,
    code_model=None,
) -> FunctionCatalog:
    """Bind every report event to one Stage 1 function and graph."""
    if code_index is None or bug_path is None:
        return FunctionCatalog(
            diagnostics=("no Tree-sitter code index",),
        )

    root = Path(source_root).resolve()
    if code_model is None:
        code_model = getattr(loaded, "code", None)
    if code_model is None:
        code_model = getattr(parsed_report, "code_model", None)
    finding = getattr(loaded, "finding", None)
    steps = list(getattr(finding, "steps", ()) or ())
    bindings: dict[int, FunctionBinding] = {}
    bindings_by_location: dict[
        tuple[str, int], list[FunctionBinding],
    ] = {}
    bindings_by_anchor: dict[
        tuple[str, int, str], FunctionBinding,
    ] = {}
    targets: dict[str, FunctionTarget] = {}
    source_bindings_by_location: dict[
        tuple[str, int], list[SourceCFGBinding],
    ] = {}
    diagnostics: list[str] = []

    for event_index, event in enumerate(getattr(bug_path, "events", ())):
        reported_file = str(getattr(event, "file_path", "") or "")
        line = int(getattr(event, "line_number", 0) or 0)
        event_number = int(
            getattr(event, "event_number", 0) or event_index + 1
        )
        report_function = _report_function_for_event(
            event_index, event, steps, finding,
        )
        local = _resolve_local(
            reported_file,
            finding,
            code_model,
            root,
        )
        if local is None:
            binding = FunctionBinding(
                event_index=event_index,
                event_number=event_number,
                reported_file=reported_file,
                report_line=line,
                report_function=report_function,
                target=None,
                status="unresolved",
                evidence=("local_file_unresolved",),
            )
        else:
            resolution = code_index.resolve_function(
                str(local), line, report_function,
            )
            function = resolution.function
            if function is None:
                binding = FunctionBinding(
                    event_index=event_index,
                    event_number=event_number,
                    reported_file=reported_file,
                    report_line=line,
                    report_function=report_function,
                    target=None,
                    status=(
                        "ambiguous"
                        if resolution.status == "ambiguous"
                        else "unresolved"
                    ),
                    evidence=resolution.evidence,
                )
            else:
                function = _graph_owning_function(function, code_index, sdg)
                target = targets.get(function.function_id)
                if target is None:
                    target = _function_target(
                        function,
                        code_index,
                        sdg,
                        code_model,
                    )
                    for source_line, source_bindings in (
                        target.source_bindings_by_line.items()
                    ):
                        source_bindings_by_location.setdefault((
                            _normalise_path(target.local_file),
                            source_line,
                        ), []).extend(source_bindings)
                targets[target.function_id] = target
                matched_line, node_ids = target.nearest_pdg_nodes(line)
                if matched_line == line and node_ids:
                    status = "exact"
                elif matched_line is not None:
                    status = "near_line"
                else:
                    status = "function_only"
                control_sites = (
                    target.nearest_control_sites(line)
                    if isinstance(
                        getattr(event, "branch_condition", None),
                        bool,
                    )
                    else target.control_sites(line)
                )
                source_bindings = target.source_bindings(line)
                if matched_line not in {None, line}:
                    source_bindings = _merge_source_bindings(
                        source_bindings,
                        target.source_bindings(matched_line),
                    )
                condition = _condition_for_nodes(
                    target,
                    node_ids=node_ids,
                    line=matched_line or line,
                )
                if not condition:
                    condition = str(
                        getattr(event, "assumption", "") or ""
                    )
                binding = FunctionBinding(
                    event_index=event_index,
                    event_number=event_number,
                    reported_file=reported_file,
                    report_line=line,
                    report_function=report_function,
                    target=target,
                    status=status,
                    evidence=(
                        *resolution.evidence,
                        f"function_resolution:{resolution.status}",
                    ),
                    matched_line=matched_line,
                    node_ids=node_ids,
                    condition=condition,
                    control_sites=control_sites,
                    source_bindings=source_bindings,
                )
        bindings[event_index] = binding
        if reported_file and line > 0:
            bindings_by_location.setdefault(
                (_normalise_path(reported_file), line), [],
            ).append(binding)
            bindings_by_anchor.setdefault((
                _normalise_path(reported_file),
                line,
                _normalise_function(report_function),
            ), binding)
        if binding.status in {"unresolved", "ambiguous"}:
            diagnostics.append(
                f"event {event_number}: {binding.status} at "
                f"{reported_file or '<unknown>'}:{line}"
            )

    return FunctionCatalog(
        bindings_by_event=bindings,
        bindings_by_location={
            key: tuple(values)
            for key, values in bindings_by_location.items()
        },
        bindings_by_anchor=bindings_by_anchor,
        targets=targets,
        source_bindings_by_location={
            key: tuple(dict.fromkeys(values))
            for key, values in source_bindings_by_location.items()
        },
        diagnostics=tuple(diagnostics),
    )


def _report_function_for_event(
    event_index: int,
    event,
    steps: list,
    finding,
) -> str:
    if event_index < len(steps):
        function = str(getattr(steps[event_index], "function", "") or "")
        if function:
            return function
    finding_function = str(getattr(finding, "function", "") or "")
    location = getattr(finding, "location", None)
    if (
        finding_function
        and location is not None
        and str(getattr(location, "file", "") or "")
        == str(getattr(event, "file_path", "") or "")
        and int(getattr(location, "line", 0) or 0)
        == int(getattr(event, "line_number", 0) or 0)
    ):
        return finding_function
    return ""


def _resolve_local(
    reported_file: str,
    finding,
    code_model,
    root: Path,
) -> Path | None:
    if not reported_file or code_model is None:
        return None
    resolver = getattr(code_model, "resolve_from_report_context", None)
    if callable(resolver) and finding is not None:
        resolved = resolver(reported_file, finding)
        if resolved.is_usable:
            return Path(resolved.local)
    resolver = getattr(code_model, "resolve_strong", None)
    if callable(resolver):
        local = resolver(reported_file)
        if local is not None:
            return Path(local)
    candidate = Path(reported_file)
    if candidate.is_absolute() and candidate.is_file():
        try:
            if candidate.resolve().is_relative_to(root):
                return candidate.resolve()
        except (OSError, ValueError):
            return None
    return None


def _function_target(
    function: FunctionInfo,
    code_index: CodeIndex,
    sdg: SDG | None,
    code_model,
) -> FunctionTarget:
    local_file = str(Path(function.file).resolve())
    graph = code_index.graphs.get(function.function_id)
    raw_function = _find_raw_function(function, code_index)
    all_lines = (
        code_model.lines(Path(local_file))
        if code_model is not None else []
    )
    source_lines = tuple(
        all_lines[function.start_line - 1:function.end_line]
    )
    pdg = _find_pdg(sdg, function, local_file)
    nodes_by_line: dict[int, list[str]] = {}
    expressions_by_line: dict[int, list[str]] = {}
    if pdg is not None:
        for node_id, node in pdg.nodes.items():
            if node.source_line <= 0:
                continue
            nodes_by_line.setdefault(node.source_line, []).append(node_id)
            if node.kind in _PREDICATE_NODE_KINDS and node.expression:
                expressions_by_line.setdefault(
                    node.source_line, [],
                ).append(node.expression)
    control_sites_by_line = _control_sites(graph)
    return FunctionTarget(
        function_id=function.function_id,
        qualified_name=function.qualified_name,
        local_file=local_file,
        start_line=function.start_line,
        end_line=function.end_line,
        view=function.view,
        raw_function_id=(
            raw_function.function_id if raw_function is not None else ""
        ),
        raw_function_name=(
            raw_function.qualified_name if raw_function is not None else ""
        ),
        raw_start_line=(
            raw_function.start_line if raw_function is not None else 0
        ),
        raw_end_line=(
            raw_function.end_line if raw_function is not None else 0
        ),
        graph=graph,
        pdg_function_name=pdg.function_name if pdg is not None else "",
        source_lines=source_lines,
        pdg_node_ids_by_line={
            line: tuple(values) for line, values in nodes_by_line.items()
        },
        expressions_by_line={
            line: tuple(dict.fromkeys(values))
            for line, values in expressions_by_line.items()
        },
        control_sites_by_line=control_sites_by_line,
        source_bindings_by_line=_source_cfg_bindings(
            local_file,
            function.function_id,
            function.origin_lines,
            raw_function,
            graph,
            control_sites_by_line,
            code_index.macro_invocations,
        ),
    )


def _graph_owning_function(
    function: FunctionInfo,
    code_index: CodeIndex,
    sdg: SDG | None,
) -> FunctionInfo:
    """Use the enclosing function graph for lambdas without their own graph."""
    if (
        code_index.graphs.get(function.function_id) is not None
        or _find_pdg(sdg, function, function.file) is not None
    ):
        return function
    candidates = [
        candidate
        for candidate in (
            *code_index.functions.values(),
            *code_index.raw_functions.values(),
        )
        if (
            not candidate.is_lambda
            and candidate.file == function.file
            and candidate.start_line <= function.start_line
            and candidate.end_line >= function.end_line
            and (
                code_index.graphs.get(candidate.function_id) is not None
                or _find_pdg(sdg, candidate, candidate.file) is not None
            )
        )
    ]
    if not candidates:
        return function
    return min(
        candidates,
        key=lambda item: (
            item.end_line - item.start_line,
            item.start_line,
            item.qualified_name,
        ),
    )


def _find_raw_function(
    function: FunctionInfo,
    code_index: CodeIndex,
) -> FunctionInfo | None:
    if function.view == "raw":
        return function
    candidates = [
        raw for raw in code_index.raw_functions.values()
        if _paths_equal(raw.file, function.file)
        and _function_names_related(
            raw.qualified_name, function.qualified_name,
        )
    ]
    if not candidates:
        return None
    exact = [
        raw for raw in candidates
        if raw.qualified_name == function.qualified_name
        and raw.parameters == function.parameters
    ]
    return min(
        exact or candidates,
        key=lambda raw: abs(raw.start_line - function.start_line),
    )


def _merge_source_bindings(
    source_bindings: tuple[SourceCFGBinding, ...],
    matched_bindings: tuple[SourceCFGBinding, ...],
) -> tuple[SourceCFGBinding, ...]:
    """Keep report-line provenance and add CFG evidence from a nearby line."""
    if not matched_bindings:
        return source_bindings
    if any(binding.cfg_block_ids for binding in source_bindings):
        return source_bindings
    return tuple(dict.fromkeys((*source_bindings, *matched_bindings)))


def _source_cfg_bindings(
    local_file: str,
    configured_function_id: str,
    configured_origin_lines: tuple[int, ...],
    raw_function: FunctionInfo | None,
    graph: FunctionGraph | None,
    control_sites_by_line: dict[int, tuple[ControlSite, ...]],
    macro_invocations: list,
) -> dict[int, tuple[SourceCFGBinding, ...]]:
    nodes_by_line: dict[int, list] = {}
    for node in (graph.nodes if graph is not None else ()):
        if node.kind != "entry" and node.line > 0:
            nodes_by_line.setdefault(node.line, []).append(node)
    macros_by_line: dict[int, list[str]] = {}
    for invocation in macro_invocations:
        if not _paths_equal(invocation.file, local_file):
            continue
        if (
            raw_function is not None
            and not (
                raw_function.start_line
                <= invocation.line
                <= raw_function.end_line
            )
        ):
            continue
        macros_by_line.setdefault(invocation.line, []).append(
            invocation.macro,
        )
    raw_lines = (
        set(raw_function.origin_lines)
        if raw_function is not None else set()
    )
    source_lines = {*raw_lines, *configured_origin_lines}
    grouped: dict[int, SourceCFGBinding] = {}
    for line in sorted({*nodes_by_line, *macros_by_line, *source_lines}):
        nodes = nodes_by_line.get(line, ())
        sites = control_sites_by_line.get(line, ())
        grouped[line] = SourceCFGBinding(
            source_file=local_file,
            source_line=line,
            configured_function_id=configured_function_id,
            raw_function_id=(
                raw_function.function_id
                if raw_function is not None else ""
            ),
            raw_function_name=(
                raw_function.qualified_name
                if raw_function is not None else ""
            ),
            preprocessed_lines=tuple(sorted({
                node.preprocessed_line
                for node in nodes
                if node.preprocessed_line > 0
            })),
            graph_node_ids=tuple(dict.fromkeys(
                node.node_id for node in nodes
            )),
            cfg_block_ids=tuple(sorted({
                node.block_id for node in nodes
            })),
            control_site_ids=tuple(dict.fromkeys(
                site.node_id for site in sites
            )),
            macro_names=tuple(dict.fromkeys(macros_by_line.get(line, ()))),
            configured_texts=tuple(dict.fromkeys(
                node.text for node in nodes if node.text
            )),
        )
    return {
        line: (binding,) for line, binding in grouped.items()
    }


def _find_pdg(
    sdg: SDG | None,
    function: FunctionInfo,
    local_file: str,
) -> FunctionPDG | None:
    if sdg is None:
        return None
    candidates = [
        pdg for pdg in sdg.pdgs.values()
        if _paths_equal(pdg.source_file, local_file)
        and _function_names_related(
            pdg.function_name, function.qualified_name,
        )
    ]
    if not candidates:
        return None
    keyed = [
        pdg for pdg in candidates
        if _keyed_start_line(pdg.function_name) == function.start_line
    ]
    if len(keyed) == 1:
        return keyed[0]
    exact = [
        pdg for pdg in candidates
        if pdg.function_name == function.qualified_name
    ]
    if len(exact) == 1:
        return exact[0]
    return min(
        candidates,
        key=lambda pdg: _pdg_span_distance(
            pdg, function.start_line, function.end_line,
        ),
    )


def _pdg_span_distance(
    pdg: FunctionPDG,
    start_line: int,
    end_line: int,
) -> int:
    lines = [
        node.source_line for node in pdg.nodes.values()
        if node.source_line > 0
    ]
    if not lines:
        return 10**9
    return abs(min(lines) - start_line) + abs(max(lines) - end_line)


def _control_sites(
    graph: FunctionGraph | None,
) -> dict[int, tuple[ControlSite, ...]]:
    if graph is None:
        return {}
    grouped: dict[int, list[ControlSite]] = {}
    for node in graph.nodes:
        if node.kind not in _CONTROL_NODE_KINDS or node.line <= 0:
            continue
        site = ControlSite(
            node_id=node.node_id,
            line=node.line,
            end_line=max(node.line, node.end_line),
            statement_start_line=node.statement_start_line or node.line,
            statement_end_line=node.statement_end_line or node.end_line,
            block_id=node.block_id,
            true_blocks=tuple(
                edge.target_block for edge in graph.cfg_edges
                if edge.source_block == node.block_id and edge.kind == "true"
            ),
            false_blocks=tuple(
                edge.target_block for edge in graph.cfg_edges
                if edge.source_block == node.block_id and edge.kind == "false"
            ),
        )
        site_lines = {
            *range(site.line, site.end_line + 1),
            site.statement_start_line,
        }
        for line in sorted(site_lines):
            grouped.setdefault(line, []).append(site)
    return {
        line: tuple(sites) for line, sites in grouped.items()
    }


def _condition_for_nodes(
    target: FunctionTarget,
    *,
    node_ids: tuple[str, ...],
    line: int,
) -> str:
    del node_ids
    expressions = target.expressions_by_line.get(line, ())
    return expressions[0] if expressions else ""


def _function_names_related(left: str, right: str) -> bool:
    left_name, _ = _split_keyed_function(left)
    return (
        left_name == right
        or left_name.endswith("::" + right)
        or right.endswith("::" + left_name)
    )


def _split_keyed_function(value: str) -> tuple[str, int | None]:
    marker = value.rfind("#L")
    if marker < 0:
        return value, None
    suffix = value[marker + 2:]
    if not suffix.isdigit():
        return value, None
    return value[:marker], int(suffix)


def _keyed_start_line(value: str) -> int | None:
    return _split_keyed_function(value)[1]


def _normalise_function(value: str) -> str:
    return " ".join(value.split())


def _normalise_path(value: str) -> str:
    if not value:
        return ""
    return str(Path(value).expanduser().resolve())


def _paths_equal(left: str, right: str) -> bool:
    if not left or not right:
        return False
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:
        return left == right


__all__ = [
    "ControlSite",
    "FunctionBinding",
    "FunctionCatalog",
    "FunctionTarget",
    "SourceCFGBinding",
    "build_function_catalog",
]
