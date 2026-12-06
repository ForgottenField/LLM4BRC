"""Critical-branch and path-space analysis over the Stage 2 execution trace.

Stage 3 separates the branches that merely occur on the reported path from the
branches whose predicates or controlled statements participate in the backward
dependency closure of the reported fault state.  The closure is deliberately
narrower than a Weiser slice: it follows data and control dependencies, call
arguments, return values, and member-state flows without expanding unrelated
statements in every function on the path. Stage 2 connectivity candidates are
the branch universe, and the dependency closure supplies the Rican definition
blocks used to materialize the T/F/N path space.
"""

from __future__ import annotations

import re
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from graph.pdg.models import PDGNode, SDG, SliceNode, SliceResult
from graph.pdg.slice_mask import SliceMask
from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.graph_expansion import GraphExpansionSummary
from pipeline.stage_profiler import StageProfiler
from pipeline.trace_expansion import TraceExpansion, expand_trace_execution
from pipeline.trace_path import (
    ExecutedCodeRegion,
    TraceAnchor,
    TraceExecution,
    anchor_pdg_name as _anchor_pdg_name,
    target_pdg_name as _target_pdg_name,
    trace_executed_nodes as _executed_nodes,
)
from tree_sitter_backend.models import FunctionGraph

_QUOTED_RE = re.compile(r"['\"`]([^'\"`]+)['\"`]")
_CALL_ARG_ORDINAL_RE = re.compile(
    r"\b(?:(\d+)(?:st|nd|rd|th)|first|second|third|fourth|fifth|"
    r"sixth|seventh|eighth|ninth|tenth)\s+(?:function\s+)?"
    r"(?:call\s+)?(?:argument|parameter)\b",
    re.IGNORECASE,
)
_IDENTIFIER_RE = re.compile(
    r"(?:this\s*->\s*)?[A-Za-z_]\w*"
    r"(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*"
)
_RECEIVER_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*(?:\[|->|\.|\*)",
)
_IGNORED_NAMES = frozenset({
    "condition", "pointer", "value", "variable", "field", "null",
    "nullptr", "nonnull", "true", "false", "return", "this", "void",
    "const",
    "operator", "sizeof", "decltype", "static_cast", "reinterpret_cast",
    "const_cast", "dynamic_cast", "new", "delete", "char", "int", "long",
    "short", "float", "double", "bool", "size_t", "unsigned", "signed",
    "if", "else", "for", "while", "switch", "case", "default", "do",
    "break", "continue", "goto", "throw", "try", "catch", "class",
    "struct", "typename", "template", "auto", "static", "inline",
})
_ORDINAL_WORDS = {
    "first": 0,
    "second": 1,
    "third": 2,
    "fourth": 3,
    "fifth": 4,
    "sixth": 5,
    "seventh": 6,
    "eighth": 7,
    "ninth": 8,
    "tenth": 9,
}


class _NoopMeasurement:
    @staticmethod
    def set_output(**_values) -> None:
        return


@contextmanager
def _profile_scope(
    profiler: StageProfiler | None,
    *,
    stage: str,
    module: str,
    report: str,
    project: str,
    inputs: dict[str, Any],
):
    if profiler is None:
        yield _NoopMeasurement()
        return
    with profiler.measure(
        stage=stage,
        module=module,
        report=report,
        project=project,
        inputs=inputs,
    ) as measurement:
        yield measurement
_CALL_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([A-Za-z_]\w*(?:::\w+)*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)"
    r"\s*\(",
)
_CALL_KEYWORDS = frozenset({
    "if", "for", "while", "switch", "catch", "sizeof", "decltype",
    "alignof", "noexcept", "static_cast", "dynamic_cast",
    "reinterpret_cast", "const_cast", "typeid",
})


@dataclass(frozen=True)
class FaultVariable:
    """A variable or expression whose state defines the reported failure."""

    name: str
    category: str
    confidence: str
    evidence: str
    function_name: str = ""
    line: int = 0
    kind: str = "variable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "function_name": self.function_name or None,
            "line": self.line,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class BranchFact:
    """One control node reached by the Stage 2 execution trace."""

    function_id: str
    function_name: str
    file: str
    line: int
    end_line: int
    node_id: str
    block_id: int
    condition: str
    direction: bool | None = None
    switch_target: str = ""
    switch_target_line: int = 0
    switch_target_expression: str = ""
    switch_is_default: bool = False
    status: str = "path"
    macro_names: tuple[str, ...] = ()
    event_numbers: tuple[int, ...] = ()
    reason: str = ""
    execution_scope: str = "report_path"
    execution_certainty: str = "reported"
    caller_function: str = ""
    call_line: int = 0
    call_depth: int = 0
    source: str = "trace_region"

    @property
    def key(self) -> tuple[str, str]:
        return self.function_name, self.node_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_id": self.function_id,
            "function_name": self.function_name,
            "file": self.file,
            "line": self.line,
            "end_line": self.end_line,
            "node_id": self.node_id,
            "block_id": self.block_id,
            "condition": self.condition,
            "direction": self.direction,
            "switch_target": self.switch_target or None,
            "switch_target_line": self.switch_target_line or None,
            "switch_target_expression": (
                self.switch_target_expression or None
            ),
            "switch_is_default": self.switch_is_default,
            "status": self.status,
            "macro_names": list(self.macro_names),
            "event_numbers": list(self.event_numbers),
            "reason": self.reason or None,
            "execution_scope": self.execution_scope,
            "execution_certainty": self.execution_certainty,
            "caller_function": self.caller_function or None,
            "call_line": self.call_line,
            "call_depth": self.call_depth,
            "source": self.source,
        }


@dataclass(frozen=True)
class CallCandidateFact:
    """One Stage 2 call candidate consumed by Stage 3."""

    candidate_id: str
    caller: str
    callee: str
    file: str
    line: int
    status: str
    execution_certainty: str
    source: str = ""
    reason: str = ""
    report_events: tuple[int, ...] = ()
    guard_branch_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "caller": self.caller,
            "callee": self.callee,
            "file": self.file,
            "line": self.line,
            "status": self.status,
            "execution_certainty": self.execution_certainty,
            "source": self.source,
            "reason": self.reason or None,
            "report_events": list(self.report_events),
            "guard_branch_ids": list(self.guard_branch_ids),
        }


@dataclass(frozen=True)
class PrunedBranch:
    """One branch candidate rejected before path-space construction."""

    branch_id: str
    function_name: str
    file: str
    line: int
    condition: str
    reason: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "function_name": self.function_name,
            "file": self.file,
            "line": self.line,
            "condition": self.condition,
            "reason": self.reason,
            "detail": self.detail or None,
        }


@dataclass(frozen=True)
class DependencyNode:
    """One node retained by the fault-variable dependency closure."""

    function_name: str
    source_file: str
    node_id: str
    line: int
    kind: str
    variable: str
    reason: str

    @property
    def key(self) -> tuple[str, str]:
        return self.function_name, self.node_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "function_name": self.function_name,
            "source_file": self.source_file,
            "node_id": self.node_id,
            "line": self.line,
            "kind": self.kind,
            "variable": self.variable,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CriticalBranchAnalysis:
    """Fault roots, critical branches, and the realized T/F/N path space."""

    bug_type: str
    fault_variables: tuple[FaultVariable, ...]
    path_branches: tuple[BranchFact, ...]
    critical_branches: tuple[BranchFact, ...]
    dependency_only_branches: tuple[BranchFact, ...]
    dependency_nodes: tuple[DependencyNode, ...]
    dependency_functions: tuple[str, ...]
    input_variables: tuple[str, ...]
    graph_expansion: GraphExpansionSummary | None = None
    execution_regions: tuple[ExecutedCodeRegion, ...] = ()
    definition_blocks: dict[str, set[int]] | None = None
    call_candidates: tuple[CallCandidateFact, ...] = ()
    pruned_branches: tuple[PrunedBranch, ...] = ()
    path_space: Any = None
    candidate_sources: dict[str, int] | None = None
    truncated: bool = False
    diagnostics: tuple[str, ...] = ()

    @property
    def path_branch_count(self) -> int:
        return len(self.path_branches)

    @property
    def critical_branch_count(self) -> int:
        return len(self.critical_branches)

    @property
    def dependency_only_branch_count(self) -> int:
        return len(self.dependency_only_branches)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bug_type": self.bug_type,
            "fault_variables": [
                variable.to_dict() for variable in self.fault_variables
            ],
            "path_branch_count": self.path_branch_count,
            "critical_branch_count": self.critical_branch_count,
            "dependency_only_branch_count": (
                self.dependency_only_branch_count
            ),
            "path_branches": [
                branch.to_dict() for branch in self.path_branches
            ],
            "critical_branches": [
                branch.to_dict() for branch in self.critical_branches
            ],
            "dependency_only_branches": [
                branch.to_dict() for branch in self.dependency_only_branches
            ],
            "dependency_function_count": len(self.dependency_functions),
            "dependency_functions": list(self.dependency_functions),
            "dependency_node_count": len(self.dependency_nodes),
            "input_variables": list(self.input_variables),
            "graph_expansion": (
                self.graph_expansion.to_dict()
                if self.graph_expansion is not None else None
            ),
            "execution_region_count": len(self.execution_regions),
            "execution_functions": sorted({
                region.function_name for region in self.execution_regions
            }),
            "definition_block_counts": {
                function: len(blocks)
                for function, blocks in sorted(
                    (self.definition_blocks or {}).items()
                )
            },
            "connectivity_call_candidate_count": len(self.call_candidates),
            "call_candidates": [
                candidate.to_dict() for candidate in self.call_candidates
            ],
            "pruned_branch_count": len(self.pruned_branches),
            "pruned_branches": [
                branch.to_dict() for branch in self.pruned_branches
            ],
            "candidate_sources": dict(self.candidate_sources or {}),
            "path_space": (
                self.path_space.to_dict(include_patterns=False)
                if self.path_space is not None else None
            ),
            "truncated": self.truncated,
            "diagnostics": list(self.diagnostics),
        }

    def to_slice_mask(self, sdg: SDG) -> SliceMask:
        """Project the closure onto the pipeline's compatibility mask."""
        retained_nodes: dict[str, set[str]] = {}
        retained_branches: dict[str, set[str]] = {}
        retained_blocks: dict[str, set[int]] = {}
        critical_keys = {branch.key for branch in self.critical_branches}
        for dependency in self.dependency_nodes:
            retained_nodes.setdefault(
                dependency.function_name, set(),
            ).add(dependency.node_id)
            if dependency.key in critical_keys:
                retained_branches.setdefault(
                    dependency.function_name, set(),
                ).add(dependency.node_id)
        for function_name, node_ids in retained_nodes.items():
            pdg = sdg.get_pdg(function_name)
            if pdg is None:
                continue
            retained_blocks[function_name] = {
                pdg.nodes[node_id].block_id
                for node_id in node_ids
                if node_id in pdg.nodes
            }
        return SliceMask(
            pdg_retained_nodes=retained_nodes,
            pdg_retained_branches=retained_branches,
            cfg_retained_blocks=retained_blocks,
        )

    def to_slice_result(self, sdg: SDG) -> SliceResult:
        """Translate closure nodes to the legacy ``SliceResult`` contract."""
        nodes = []
        for dependency in self.dependency_nodes:
            pdg = sdg.get_pdg(dependency.function_name)
            node = pdg.nodes.get(dependency.node_id) if pdg is not None else None
            if node is None:
                continue
            nodes.append(SliceNode(
                function_name=dependency.function_name,
                source_file=dependency.source_file,
                node=node,
                reason=dependency.reason,
            ))
        trigger = next(
            (
                dependency for dependency in self.dependency_nodes
                if dependency.reason.startswith(("fault", "report"))
            ),
            self.dependency_nodes[0] if self.dependency_nodes else None,
        )
        return SliceResult(
            trigger_function=trigger.function_name if trigger else "",
            trigger_node_id=trigger.node_id if trigger else "",
            nodes=nodes,
            input_variables=set(self.input_variables),
            involved_functions=set(self.dependency_functions),
            involves_globals=any(
                "." in variable or variable.endswith("_")
                for variable in self.input_variables
            ),
            truncated=self.truncated,
        )


def extract_fault_variables(
    parsed_report,
    trace: TraceExecution,
    sdg: SDG | None = None,
    function_catalog: FunctionCatalog | None = None,
) -> tuple[FaultVariable, ...]:
    """Extract category-specific variables from the report's fault evidence."""
    metadata = parsed_report.metadata
    bug_type = str(getattr(metadata, "bug_type", "") or "")
    description = str(getattr(metadata, "bug_description", "") or "")
    category = _bug_category(bug_type)
    anchors = _report_anchors(trace)
    variables: dict[str, FaultVariable] = {}

    def add(
        raw_name: str,
        confidence: str,
        evidence: str,
        anchor: TraceAnchor | None = None,
        *,
        kind: str = "variable",
    ) -> None:
        name = (
            _normalise_variable(raw_name)
            if kind == "variable" else raw_name.strip()
        )
        if kind == "variable" and not _usable_variable(name):
            return
        if not name:
            return
        current = variables.get(name)
        if current is not None and _confidence_rank(current.confidence) <= (
            _confidence_rank(confidence)
        ):
            return
        variables[name] = FaultVariable(
            name=name,
            category=category,
            confidence=confidence,
            evidence=evidence,
            function_name=anchor.function_name if anchor else "",
            line=anchor.line if anchor else 0,
            kind=kind,
        )

    for evidence in _state_evidence_anchors(trace):
        _add_state_event_variables(
            evidence,
            category,
            add,
            sdg=sdg,
            function_catalog=function_catalog,
        )

    for anchor in anchors:
        texts = (anchor.description, anchor.code, anchor.condition)
        if category == "null_dereference":
            for text in texts:
                _add_null_dereference_variables(text, anchor, add)
            for expression in _null_call_results(anchor.code):
                add(
                    expression,
                    "high",
                    f"null call result:{expression}",
                    anchor,
                    kind="call_result",
                )
            if not variables:
                expression = anchor.condition or anchor.code
                for name in _null_expression_variables(expression):
                    add(name, "medium", f"dereference expression:{expression}", anchor)
        elif category == "null_argument":
            index = _argument_index(anchor.description)
            actual = (
                _argument_expression_for_anchor(
                    anchor,
                    index,
                    function_catalog,
                    sdg,
                )
                if index is not None else ""
            )
            if actual:
                for name in _variables_in_expression(actual):
                    add(
                        name,
                        "high",
                        f"reported nonnull argument {index + 1}:{actual}",
                        anchor,
                    )
        elif category in {"uninitialized", "garbage"}:
            operands = _operation_operand_variables(
                anchor,
                sdg,
                function_catalog,
            )
            if operands:
                for name in operands:
                    add(
                        name,
                        "high",
                        f"garbage operand:{anchor.description}",
                        anchor,
                    )
            else:
                _add_uninitialized_variables(
                    anchor,
                    add,
                    function_catalog=function_catalog,
                    sdg=sdg,
                )
        elif category == "dead_store":
            target = _assignment_target(anchor.code)
            if target:
                add(target, "high", f"dead-store target:{anchor.code}", anchor)
        elif category == "leak":
            previous_call = ""
            for candidate in trace.anchors:
                lower = candidate.description.lower()
                token = _call_token(candidate.description)
                if token:
                    previous_call = token
                if "memory is allocated" in lower:
                    target = _assignment_target(candidate.code)
                    if target:
                        add(
                            target,
                            "high",
                            f"allocation target:{candidate.code}",
                            candidate,
                        )
                if "returned allocated memory via" in lower:
                    index = _argument_index(candidate.description)
                    actuals = _arguments_for_call(
                        candidate.code,
                        previous_call,
                    ) or _argument_actuals(candidate)
                    if not actuals and function_catalog is not None:
                        target = function_catalog.target(candidate.function_id)
                        if target is not None:
                            source_text = _source_text_at(
                                target,
                                candidate.line,
                            )
                            actuals = _arguments_for_call(
                                source_text,
                                previous_call,
                            )
                    if index is not None and index < len(actuals):
                        for name in _variables_in_expression(actuals[index]):
                            add(
                                name,
                                "high",
                                f"returned allocation:{actuals[index]}",
                                candidate,
                            )
            target = _assignment_target(anchor.code)
            if target:
                add(target, "high", f"allocation target:{anchor.code}", anchor)
            if not variables:
                target = _assignment_target(anchor.code)
                if target:
                    add(
                        target,
                        "medium",
                        f"report assignment:{anchor.code}",
                        anchor,
                    )
        elif category == "double_free":
            actuals = _argument_actuals(anchor)
            for actual in actuals:
                for name in _variables_in_expression(actual):
                    add(name, "high", f"double-free argument:{actual}", anchor)
        elif category == "out_of_bounds":
            for name in _receiver_identifiers(anchor.code):
                add(name, "medium", f"fault expression:{anchor.code}", anchor)

    if (
        not variables
        and function_catalog is not None
        and category in {"uninitialized", "null_argument"}
    ):
        index = _argument_index(
            str(getattr(metadata, "bug_description", "") or "")
        )
        for anchor in anchors:
            if index is None:
                break
            actual = _argument_expression_for_anchor(
                anchor,
                index,
                function_catalog,
                sdg,
            )
            if not actual:
                continue
            for name in _variables_in_expression(actual):
                add(
                    name,
                    "high",
                    f"source argument {index + 1}:{actual}",
                    anchor,
                )
            if variables:
                break

    if not variables:
        for quoted in _QUOTED_RE.findall(description):
            for name in _variables_in_expression(quoted):
                add(name, "low", f"report description:{description}")

    return _enrich_fault_variables(
        tuple(variables.values()),
        anchors,
        bug_type,
        sdg,
        function_catalog,
    )


def analyze_critical_branches(
    parsed_report,
    trace: TraceExecution,
    sdg: SDG,
    function_catalog: FunctionCatalog,
    *,
    caller_map: dict[str, str] | None = None,
    max_nodes: int = 5000,
    code_index=None,
    source_root: str | Path | None = None,
    compile_commands: str | Path | None = None,
    max_call_depth: int = 3,
    max_patterns: int = 200_000,
    max_graph_states: int = 200_000,
    max_loop_iterations: int = 2,
    max_loop_paths_per_scc: int = 128,
    profiler: StageProfiler | None = None,
    report_key: str = "",
    project_name: str = "",
    trace_expansion: TraceExpansion | None = None,
) -> CriticalBranchAnalysis:
    """Extract path branches and the fault-variable dependency closure.

    The normal Stage 1-5 flow passes the Stage 2 ``trace_expansion`` result.
    The legacy keyword arguments remain for direct callers and expand the trace
    through the same Stage 2 implementation when it has not already happened.
    """
    del caller_map  # Trace transitions are more precise than the legacy map.
    report_name = report_key or str(parsed_report.metadata.bug_file)
    project = project_name or (
        Path(parsed_report.metadata.bug_file).parts[-2]
        if parsed_report.metadata.bug_file
        and len(Path(parsed_report.metadata.bug_file).parts) >= 2
        else ""
    )
    with _profile_scope(
        profiler,
        stage="3",
        module="fault_variable_extraction",
        report=report_name,
        project=project,
        inputs={
            "bug_type": parsed_report.metadata.bug_type,
            "anchors": len(trace.anchors),
            "report_anchors": len(_report_anchors(trace)),
        },
    ) as span:
        fault_variables = extract_fault_variables(
            parsed_report,
            trace,
            sdg,
            function_catalog,
        )
        span.set_output(
            fault_variables=[
                variable.name for variable in fault_variables
            ],
            categories=[
                variable.category for variable in fault_variables
            ],
        )
    if (
        trace_expansion is None
        and trace.graph_expansion is None
        and code_index is not None
        and source_root is not None
    ):
        with _profile_scope(
            profiler,
            stage="2",
            module="execution_trace_graph_expansion",
            report=report_name,
            project=project,
            inputs={
                "regions": len(trace.regions),
                "trace_anchors": len(trace.anchors),
                "max_call_depth": max_call_depth,
                "catalog_targets": len(function_catalog.targets),
            },
        ) as span:
            trace_expansion = expand_trace_execution(
                trace,
                sdg=sdg,
                function_catalog=function_catalog,
                code_index=code_index,
                source_root=source_root,
                compile_commands=compile_commands,
                max_call_depth=max_call_depth,
            )
            expansion = trace_expansion.graph_expansion
            span.set_output(
                expanded_functions=len(trace_expansion.expanded_regions),
                call_sites=len(expansion.call_sites) if expansion else 0,
                truncated=bool(expansion and expansion.truncated),
                cache_status=(
                    expansion.cache_status if expansion else "disabled"
                ),
            )
    if trace_expansion is not None:
        trace = trace_expansion.trace
    executed = _executed_nodes(trace, function_catalog, sdg)
    with _profile_scope(
        profiler,
        stage="3",
        module="dependency_closure",
        report=report_name,
        project=project,
        inputs={
            "fault_variables": len(fault_variables),
            "executed_functions": len(executed),
            "expanded_regions": (
                len(trace_expansion.expanded_regions)
                if trace_expansion is not None else 0
            ),
            "max_nodes": max_nodes,
        },
    ) as span:
        closure = _dependency_closure(
            sdg,
            trace,
            function_catalog,
            fault_variables,
            max_nodes=max_nodes,
            executed=executed,
        )
        span.set_output(
            dependency_nodes=len(closure.nodes),
            dependency_functions=len({
                node.function_name for node in closure.nodes
            }),
            truncated=closure.truncated,
        )
    with _profile_scope(
        profiler,
        stage="3",
        module="path_branch_extraction",
        report=report_name,
        project=project,
        inputs={
            "trace_regions": len(trace.regions),
            "expanded_regions": (
                len(trace_expansion.expanded_regions)
                if trace_expansion is not None else 0
            ),
        },
    ) as span:
        connectivity_branches = _extract_connectivity_branches(
            trace,
            function_catalog,
        )
        report_branch_facts = _extract_path_branches(
            trace,
            function_catalog,
        )
        path_branches = _merge_branch_candidates(
            report_branch_facts,
            connectivity_branches,
        )
        span.set_output(path_branches=len(path_branches))
    pruned_branches = _prune_post_sink_branches(
        path_branches,
        trace,
        function_catalog,
    )
    pruned_keys = {
        (branch.function_name, branch.branch_id.rsplit("::", 1)[-1])
        for branch in pruned_branches
    }
    eligible_path_branches = tuple(
        branch for branch in path_branches
        if branch.key not in pruned_keys
    )
    call_candidates = _extract_call_candidate_facts(
        trace,
        function_catalog,
    )
    candidate_sources = {
        "report_trace_branches": len(report_branch_facts),
        "connectivity_unknown_branches": sum(
            "connectivity.unknown_branches" in branch.source
            for branch in connectivity_branches
        ),
        "connectivity_call_guard_branches": sum(
            "connectivity.call_candidates.guards" in branch.source
            for branch in connectivity_branches
        ),
        "connectivity_call_candidates": len(call_candidates),
        "merged_path_branches": len(path_branches),
        "pruned_branches": len(pruned_branches),
    }
    definition_blocks = _dependency_definition_blocks(
        closure.nodes,
        function_catalog,
    )
    from pipeline.path_coverage import build_branch_obligations
    preliminary_obligations = build_branch_obligations(
        eligible_path_branches,
        definition_blocks,
        function_catalog,
    )
    coverage_branch_keys = {
        branch.key
        for branch, obligation in zip(
            eligible_path_branches,
            preliminary_obligations,
        )
        if (
            obligation.coverage_status == "resolved"
            and obligation.cover_groups
        )
    }
    with _profile_scope(
        profiler,
        stage="3",
        module="critical_branch_selection",
        report=report_name,
        project=project,
        inputs={
            "path_branches": len(path_branches),
            "closure_nodes": len(closure.nodes),
        },
    ) as span:
        by_key = {
            branch.key: branch
            for branch in eligible_path_branches
        }
        report_function = str(
            getattr(parsed_report.metadata, "function_name", "") or ""
        )
        critical_list = [
            _with_reason(
                by_key[key],
                closure.reasons.get(
                    key,
                    "path_space_definition_effect",
                ),
            )
            for key in by_key
            if (
                key in closure.reasons
                or (
                    key in coverage_branch_keys
                    and _critical_branch_is_fault_relevant(
                        by_key[key],
                        fault_variables,
                        report_function,
                    )
                )
            )
        ]
        critical_list.sort(key=lambda branch: (
            branch.file, branch.line, branch.node_id,
        ))
        critical = tuple(critical_list)
        span.set_output(critical_branches=len(critical))
    critical_keys = {branch.key for branch in critical}
    dependency_only = tuple(
        _with_reason(branch, "predicate_mentions_fault_variable")
        for branch in eligible_path_branches
        if branch.key not in critical_keys
        and _branch_depends_on_fault(branch, fault_variables)
    )
    functions = tuple(sorted({
        node.function_name for node in closure.nodes
    }))
    input_variables: set[str] = set()
    for function_name in functions:
        pdg = sdg.get_pdg(function_name)
        if pdg is not None:
            input_variables.update(pdg.summary.input_variables)
    diagnostics = list(closure.diagnostics)
    expansion_summary = (
        trace_expansion.graph_expansion
        if trace_expansion is not None else None
    )
    execution_regions = trace.regions
    if expansion_summary is not None:
        diagnostics.extend(expansion_summary.diagnostics)
    if not fault_variables:
        diagnostics.append(
            "no report-type-specific fault variable was extracted"
        )
    if fault_variables and not critical:
        diagnostics.append(
            "fault-variable closure reached no branch on the reported path"
        )
    if pruned_branches:
        diagnostics.append(
            f"{len(pruned_branches)} branch candidate(s) were pruned "
            "before path-space construction"
        )
    analysis = CriticalBranchAnalysis(
        bug_type=str(getattr(parsed_report.metadata, "bug_type", "") or ""),
        fault_variables=fault_variables,
        path_branches=path_branches,
        critical_branches=critical,
        dependency_only_branches=dependency_only,
        dependency_nodes=closure.nodes,
        dependency_functions=functions,
        input_variables=tuple(sorted(input_variables)),
        graph_expansion=expansion_summary,
        execution_regions=execution_regions,
        definition_blocks=definition_blocks,
        call_candidates=call_candidates,
        pruned_branches=pruned_branches,
        candidate_sources=candidate_sources,
        truncated=(
            closure.truncated
            or bool(expansion_summary and expansion_summary.truncated)
        ),
        diagnostics=tuple(diagnostics),
    )
    from pipeline.path_coverage import analyze_critical_path_space
    loop_dependency_variables = _stage3_dependency_variables(
        fault_variables,
        closure.nodes,
    )
    path_space = analyze_critical_path_space(
        parsed_report,
        trace,
        analysis,
        definition_blocks=definition_blocks,
        dependency_variables=loop_dependency_variables,
        sdg=sdg,
        function_catalog=function_catalog,
        max_patterns=max_patterns,
        max_graph_states=max_graph_states,
        max_loop_iterations=max_loop_iterations,
        max_loop_paths_per_scc=max_loop_paths_per_scc,
        semantic_pruning=False,
    )
    diagnostics.extend(
        diagnostic
        for diagnostic in path_space.diagnostics
        if diagnostic not in diagnostics
    )
    return replace(
        analysis,
        path_space=path_space,
        truncated=analysis.truncated or path_space.truncated,
        diagnostics=tuple(diagnostics),
    )


def _stage3_dependency_variables(
    fault_variables: tuple[FaultVariable, ...],
    dependency_nodes: tuple[DependencyNode, ...],
) -> dict[str, set[str]]:
    """Project the Stage 3 closure onto per-function loop variables."""
    result: dict[str, set[str]] = {}
    for variable in fault_variables:
        name = _normalise_variable(variable.name)
        if variable.function_name and name:
            result.setdefault(variable.function_name, set()).add(name)
    for node in dependency_nodes:
        name = _normalise_variable(node.variable)
        if node.function_name and name:
            result.setdefault(node.function_name, set()).add(name)
    return result


def _report_anchors(trace: TraceExecution) -> list[TraceAnchor]:
    anchors = [
        anchor for anchor in trace.anchors
        if anchor.event_kind == "report"
    ]
    return anchors or list(trace.anchors[-1:])


_STATE_EVENT_PHRASES = (
    "declared without an initial value",
    "null pointer value stored to",
    "value assigned to",
    "passing null pointer value via",
    "memory is allocated",
    "returned allocated memory",
    "assuming pointer value is null",
    "assuming field",
    "assuming variable",
)


def _state_evidence_anchors(trace: TraceExecution) -> list[TraceAnchor]:
    """Return anchors that describe how the reported state originated."""
    anchors = list(trace.anchors)
    report_indexes = [
        index for index, anchor in enumerate(anchors)
        if anchor.event_kind == "report"
    ]
    if not report_indexes:
        report_indexes = [len(anchors) - 1]
    selected: set[int] = set()
    for report_index in report_indexes:
        error_start_indexes = [
            index for index in range(report_index)
            if anchors[index].event_kind == "error_start"
        ]
        start = max(error_start_indexes) if error_start_indexes else 0
        window_start = max(0, start - 1)
        for index in range(window_start, report_index + 1):
            anchor = anchors[index]
            if (
                anchor.event_kind == "error_start"
                or any(
                    phrase in anchor.description.lower()
                    for phrase in _STATE_EVENT_PHRASES
                )
            ):
                selected.add(index)
    selected.update(
        index for index, anchor in enumerate(anchors)
        if (
            "memory is allocated" in anchor.description.lower()
            or "returned allocated memory" in anchor.description.lower()
        )
    )
    return [anchors[index] for index in sorted(selected)]


def _add_state_event_variables(
    anchor: TraceAnchor,
    category: str,
    add,
    *,
    sdg: SDG | None,
    function_catalog: FunctionCatalog | None,
) -> None:
    """Extract variables from Error Start and explicit state-change events."""
    description = anchor.description.lower()
    event_number = anchor.event_number

    def event_evidence(text: str) -> str:
        return f"trace event {event_number}:{text}"

    if "declared without an initial value" in description:
        for name in _quoted_payloads(anchor.description):
            add(name, "high", event_evidence(anchor.description), anchor)
        target = _declaration_target(anchor.code)
        if target:
            add(target, "high", event_evidence(anchor.code), anchor)

    if "null pointer value stored to" in description:
        for name in _quoted_payloads(anchor.description):
            add(name, "high", event_evidence(anchor.description), anchor)
        target = _assignment_target(anchor.code)
        if target:
            add(target, "high", event_evidence(anchor.code), anchor)

    if (
        "value assigned to" in description
        and "participates in a condition later" not in description
    ):
        for name in _quoted_payloads(anchor.description):
            add(name, "high", event_evidence(anchor.description), anchor)
        target = _assignment_target(anchor.code)
        if target:
            add(target, "high", event_evidence(anchor.code), anchor)

    if "passing null pointer value via" in description:
        for name in _quoted_payloads(anchor.description):
            add(name, "high", event_evidence(anchor.description), anchor)
        index = _argument_index(anchor.description)
        if index is not None:
            actual = _argument_expression_for_anchor(
                anchor,
                index,
                function_catalog,
                sdg,
            )
            for name in _variables_in_expression(actual):
                add(name, "high", event_evidence(actual), anchor)

    if "memory is allocated" in description:
        target = _assignment_target(anchor.code)
        if target:
            add(target, "high", event_evidence(anchor.code), anchor)
        else:
            expression = _allocation_expression(anchor.code)
            if expression:
                add(
                    expression,
                    "high",
                    event_evidence(anchor.code),
                    anchor,
                    kind="allocation",
                )

    if "returned allocated memory via" in description:
        index = _argument_index(anchor.description)
        if index is not None:
            actual = _argument_expression_for_anchor(
                anchor,
                index,
                function_catalog,
                sdg,
            )
            for name in _variables_in_expression(actual):
                add(name, "high", event_evidence(actual), anchor)
    if category in {"null_dereference", "null_argument"}:
        if " is null" in description or "null pointer" in description:
            for name in _quoted_payloads(anchor.description):
                add(name, "high", event_evidence(anchor.description), anchor)
            if "pointer value is null" in description:
                for name in _null_expression_variables(anchor.code):
                    add(name, "medium", event_evidence(anchor.code), anchor)

    if anchor.event_kind == "error_start":
        target = _state_target_from_code(anchor.code)
        if target:
            add(target, "high", event_evidence(anchor.code), anchor)

def _add_null_dereference_variables(
    text: str,
    anchor: TraceAnchor,
    add,
) -> None:
    field_names: set[str] = set()
    for pattern in (
        r"via field '([^']+)'",
        r"field '([^']+)' results in",
    ):
        field_names.update(re.findall(pattern, text, re.IGNORECASE))
    for name in field_names:
        add(name, "high", f"report dereference field:{text}", anchor)
    for pattern in (
        r"from variable '([^']+)'",
        r"loaded from variable '([^']+)'",
        r"member access on '([^']+)'",
    ):
        for name in re.findall(pattern, text, re.IGNORECASE):
            add(name, "high", f"report null source:{text}", anchor)
    if "called c++ object pointer" in text.lower():
        for name in re.findall(r"([A-Za-z_]\w*)\s*->", anchor.code):
            add(name, "high", f"called object:{text}", anchor)


def _add_uninitialized_variables(
    anchor: TraceAnchor,
    add,
    *,
    function_catalog: FunctionCatalog | None = None,
    sdg: SDG | None = None,
) -> None:
    description = anchor.description.lower()
    if "assigned value" in description:
        target = _assignment_target(anchor.code)
        if target:
            add(target, "high", f"assignment:{anchor.code}", anchor)
        return
    if "argument" in description:
        index = _argument_index(anchor.description)
        actual = (
            _argument_expression_for_anchor(
                anchor,
                index,
                function_catalog,
                sdg,
            )
            if index is not None else ""
        )
        if actual:
            for name in _variables_in_expression(actual):
                add(
                    name,
                    "high",
                    f"uninitialized argument {index + 1}:{actual}",
                    anchor,
                )
        return
    expression = anchor.condition or anchor.code
    for name in _variables_in_expression(expression):
        add(name, "medium", f"garbage-condition:{expression}", anchor)


def _enrich_fault_variables(
    variables: tuple[FaultVariable, ...],
    anchors: list[TraceAnchor],
    bug_type: str,
    sdg: SDG | None,
    catalog: FunctionCatalog | None,
) -> tuple[FaultVariable, ...]:
    """Fill report forms that omit the variable with code-side evidence."""
    enriched = {variable.name: variable for variable in variables}

    if not enriched and sdg is not None and catalog is not None:
        category = _bug_category(bug_type)
        for anchor in anchors:
            if category == "null_argument":
                formal = _formal_for_reported_argument(anchor, sdg, catalog)
                if formal:
                    enriched[formal] = FaultVariable(
                        name=formal,
                        category=category,
                        confidence="medium",
                        evidence=(
                            "resolved formal parameter for reported nonnull "
                            f"argument:{anchor.description}"
                        ),
                        function_name=anchor.function_name,
                        line=anchor.line,
                    )
                    continue
            names = _trigger_node_variables(
                anchor,
                category,
                catalog,
                sdg,
            )
            for name in names:
                enriched[name] = FaultVariable(
                    name=name,
                    category=category,
                    confidence="low",
                    evidence=f"trigger node fallback:{anchor.code}",
                    function_name=anchor.function_name,
                    line=anchor.line,
                )
    return tuple(sorted(
        enriched.values(),
        key=lambda item: (
            _confidence_rank(item.confidence),
            item.name,
        ),
    ))


def _trigger_node_variables(
    anchor: TraceAnchor,
    category: str,
    catalog: FunctionCatalog,
    sdg: SDG,
) -> tuple[str, ...]:
    target = catalog.target(anchor.function_id)
    if target is None:
        return ()
    pdg_name = _target_pdg_name(target, sdg)
    pdg = sdg.get_pdg(pdg_name) if pdg_name else None
    if pdg is None:
        return ()
    if category == "leak":
        return ()
    preferred = (
        {"assign", "decl", "call_expr", "return"}
        if category in {"uninitialized", "garbage", "leak", "generic"}
        else {"call_expr", "return", "decl", "assign"}
    )
    names: list[str] = []
    for node_id in anchor.pdg_node_ids:
        node = pdg.nodes.get(node_id)
        if node is None or node.kind not in preferred:
            continue
        if category == "null_dereference":
            candidates = _null_expression_variables(node.expression)
        else:
            candidates = tuple(node.uses)
            if node.variable:
                candidates = (*candidates, node.variable)
        names.extend(
            name
            for raw in candidates
            if (name := _normalise_variable(raw)) and _usable_variable(name)
        )
        if names:
            break
    return tuple(dict.fromkeys(names))


def _formal_for_reported_argument(
    anchor: TraceAnchor,
    sdg: SDG,
    catalog: FunctionCatalog,
) -> str:
    index = _argument_index(anchor.description)
    target = catalog.target(anchor.function_id)
    if index is None or target is None:
        return ""
    pdg_name = _target_pdg_name(target, sdg)
    pdg = sdg.get_pdg(pdg_name) if pdg_name else None
    if pdg is None:
        return ""
    token = _call_token(anchor.description)
    for node_id in anchor.pdg_node_ids:
        node = pdg.nodes.get(node_id)
        if node is None:
            continue
        for callee, _actuals in _node_calls(node):
            if token and not _callee_matches(callee, token):
                continue
            callee_pdg = sdg.get_pdg(callee)
            if (
                callee_pdg is None
                or index >= len(callee_pdg.summary.input_variables)
            ):
                continue
            formal = _normalise_variable(
                callee_pdg.summary.input_variables[index],
            )
            if _usable_variable(formal):
                return formal
    return ""


_NON_DEFINITION_NODE_KINDS = frozenset({
    "control",
    "case",
    "if_cond",
    "while_cond",
    "for_cond",
    "if_branch",
    "loop_body",
    "loop_exit",
    "event",
})


def _extract_connectivity_branches(
    trace: TraceExecution,
    catalog: FunctionCatalog,
) -> tuple[BranchFact, ...]:
    """Read Stage 2's validated unknown branches and accepted call guards."""
    connectivity = getattr(trace, "connectivity", None)
    if not isinstance(connectivity, dict):
        return ()
    facts: dict[tuple[str, str], BranchFact] = {}
    switch_targets = {
        (anchor.function_id, anchor.switch_target.target_line)
        for anchor in trace.branch_anchors
        if (
            anchor.switch_target is not None
            and anchor.switch_target.target_line is not None
        )
    }
    for payload in connectivity.get("unknown_branches", ()):
        if not isinstance(payload, dict):
            continue
        if (
            str(payload.get("function_id", "") or ""),
            int(payload.get("line", 0) or 0),
        ) in switch_targets:
            # The switch control anchor already fixes this successor. A case
            # node is not an independent boolean branch.
            continue
        fact = _branch_from_connectivity_payload(
            payload,
            catalog,
            source="connectivity.unknown_branches",
        )
        if fact is not None:
            facts[fact.key] = fact

    for candidate in connectivity.get("call_candidates", ()):
        payload = _as_mapping(candidate)
        if not payload or payload.get("status") != "accepted":
            continue
        candidate_id = str(payload.get("candidate_id", "") or "")
        certainty = str(payload.get("execution_certainty", "may") or "may")
        for guard in payload.get("guards", ()):
            guard_payload = _as_mapping(guard)
            if not guard_payload:
                continue
            guard_payload = {
                **guard_payload,
                "execution_scope": "call_guard",
                "inherited_execution_certainty": certainty,
                "caller_function": payload.get("caller", ""),
                "call_line": payload.get("line", 0),
                "reason": (
                    f"guard of call candidate {candidate_id}: "
                    f"{payload.get('callee', '')}"
                ),
            }
            fact = _branch_from_connectivity_payload(
                guard_payload,
                catalog,
                source="connectivity.call_candidates.guards",
            )
            if fact is not None:
                facts[fact.key] = _merge_branch_fact(
                    facts.get(fact.key),
                    fact,
                )
    return tuple(sorted(
        facts.values(),
        key=lambda item: (
            item.file,
            item.line,
            item.function_name,
            item.node_id,
        ),
    ))


def _branch_from_connectivity_payload(
    payload: dict[str, Any],
    catalog: FunctionCatalog,
    *,
    source: str,
) -> BranchFact | None:
    function_name = str(payload.get("function_name", "") or "")
    function_id = str(payload.get("function_id", "") or "")
    line = int(payload.get("line", 0) or 0)
    if not line:
        return None
    target = _resolve_catalog_target(catalog, function_id, function_name)
    condition = str(payload.get("condition", "") or "")
    site = None
    if target is not None:
        function_id = target.function_id
        function_name = target.pdg_function_name or target.qualified_name
        sites = target.control_sites(line)
        if not sites:
            sites = target.nearest_control_sites(line)
        site = sites[0] if len(sites) == 1 else None
        if site is not None and not condition:
            condition = next(
                (
                    node.text for node in target.graph.nodes
                    if node.node_id == site.node_id
                ),
                "",
            ) if target.graph is not None else ""
        file = target.local_file
        node_id = site.node_id if site is not None else f"line:{line}"
        block_id = site.block_id if site is not None else 0
        end_line = site.end_line if site is not None else line
    else:
        file = str(payload.get("file", "") or "")
        node_id = f"line:{line}"
        block_id = 0
        end_line = line
    observed = str(payload.get("observed_outcome", "") or "")
    known_direction = payload.get("known_direction")
    direction = (
        known_direction if isinstance(known_direction, bool)
        else True if observed == "T"
        else False if observed == "F"
        else None
    )
    return BranchFact(
        function_id=function_id,
        function_name=function_name,
        file=file,
        line=line,
        end_line=end_line,
        node_id=node_id,
        block_id=block_id,
        condition=condition,
        direction=direction,
        switch_target=str(payload.get("switch_target", "") or ""),
        switch_target_line=int(
            payload.get("switch_target_line", 0) or 0
        ),
        switch_target_expression=str(
            payload.get("switch_target_expression", "") or ""
        ),
        switch_is_default=bool(payload.get("switch_is_default", False)),
        status=str(payload.get("cfg_status", "unknown") or "unknown"),
        macro_names=(
            _macro_names(target, line) if target is not None else ()
        ),
        event_numbers=tuple(sorted({
            int(event)
            for event in payload.get("event_numbers", ())
            if int(event) > 0
        })),
        reason=str(payload.get("reason", "") or ""),
        execution_scope=str(
            payload.get("execution_scope", "report_path")
            or "report_path"
        ),
        execution_certainty=str(
            payload.get(
                "inherited_execution_certainty",
                payload.get("execution_certainty", "reported"),
            )
            or "reported"
        ),
        caller_function=str(payload.get("caller_function", "") or ""),
        call_line=int(payload.get("call_line", 0) or 0),
        call_depth=int(payload.get("call_depth", 0) or 0),
        source=source,
    )


def _extract_call_candidate_facts(
    trace: TraceExecution,
    catalog: FunctionCatalog,
) -> tuple[CallCandidateFact, ...]:
    """Preserve Stage 2 call candidates and link accepted guards to branches."""
    connectivity = getattr(trace, "connectivity", None)
    if not isinstance(connectivity, dict):
        return ()
    result: list[CallCandidateFact] = []
    for candidate in connectivity.get("call_candidates", ()):
        payload = _as_mapping(candidate)
        if not payload:
            continue
        caller = str(payload.get("caller", "") or "")
        target = _resolve_catalog_target(catalog, "", caller)
        if target is not None:
            caller = target.pdg_function_name or target.qualified_name
        guard_ids: list[str] = []
        if payload.get("status") == "accepted":
            for guard in payload.get("guards", ()):
                guard_payload = _as_mapping(guard)
                if not guard_payload:
                    continue
                guard_payload = {
                    **guard_payload,
                    "execution_scope": "call_guard",
                    "inherited_execution_certainty": payload.get(
                        "execution_certainty",
                        "may",
                    ),
                    "caller_function": payload.get("caller", ""),
                    "call_line": payload.get("line", 0),
                }
                fact = _branch_from_connectivity_payload(
                    guard_payload,
                    catalog,
                    source="connectivity.call_candidates.guards",
                )
                if fact is not None:
                    guard_ids.append(
                        f"{fact.function_name}::{fact.node_id}"
                    )
        result.append(CallCandidateFact(
            candidate_id=str(payload.get("candidate_id", "") or ""),
            caller=caller,
            callee=str(payload.get("callee", "") or ""),
            file=str(payload.get("file", "") or ""),
            line=int(payload.get("line", 0) or 0),
            status=str(payload.get("status", "") or ""),
            execution_certainty=str(
                payload.get("execution_certainty", "may") or "may"
            ),
            source=str(payload.get("source", "") or ""),
            reason=str(payload.get("reason", "") or ""),
            report_events=tuple(sorted({
                int(event)
                for event in payload.get("report_events", ())
                if int(event) > 0
            })),
            guard_branch_ids=tuple(sorted(set(guard_ids))),
        ))
    return tuple(sorted(
        result,
        key=lambda item: (
            item.file,
            item.line,
            item.caller,
            item.candidate_id,
        ),
    ))


def _prune_post_sink_branches(
    branches: Iterable[BranchFact],
    trace: TraceExecution,
    catalog: FunctionCatalog,
) -> tuple[PrunedBranch, ...]:
    """Prune call-result branches whose evaluation follows every report sink.

    A macro may place a control node on the source line of a call. In
    ``DO(check())`` the call is part of the condition, but its true/false
    successor is selected only after ``check`` returns. If every report anchor
    occurs inside that callee and no caller-side report follows the return,
    the branch is temporally after the reported failure and cannot affect its
    reachability.
    """
    del catalog
    connectivity = getattr(trace, "connectivity", None)
    if not isinstance(connectivity, dict):
        return ()
    links = {
        int(link.get("source_event", 0) or 0): link
        for link in connectivity.get("anchor_links", ())
        if (
            isinstance(link, dict)
            and link.get("kind") == "call_transition"
        )
    }
    if not links:
        return ()
    anchors = sorted(trace.anchors, key=lambda anchor: anchor.event_number)
    reports = [
        anchor for anchor in anchors
        if anchor.event_kind == "report"
    ]
    result: list[PrunedBranch] = []
    for branch in branches:
        call_name = _condition_call_name(branch.condition)
        if not call_name:
            continue
        calls = [
            anchor for anchor in anchors
            if (
                anchor.event_number in links
                and _anchors_call(anchor)
                and _same_function(
                    anchor.function_name,
                    branch.function_name,
                )
                and (anchor.matched_line or anchor.line) == branch.line
            )
        ]
        for call in calls:
            link = links[call.event_number]
            target_function = str(
                link.get("target_function", "") or ""
            )
            if not _callee_short_matches(call_name, target_function):
                continue
            target_event = int(link.get("target_event", 0) or 0)
            segment_end = _return_event_after(
                anchors,
                target_event,
                branch.function_name,
            )
            callee_reports = [
                anchor for anchor in reports
                if target_event <= anchor.event_number < segment_end
            ]
            if not callee_reports:
                continue
            later_caller_reports = [
                anchor for anchor in reports
                if (
                    anchor.event_number >= segment_end
                    and _same_function(
                        anchor.function_name,
                        branch.function_name,
                    )
                )
            ]
            if later_caller_reports:
                continue
            result.append(PrunedBranch(
                branch_id=f"{branch.function_name}::{branch.node_id}",
                function_name=branch.function_name,
                file=branch.file,
                line=branch.line,
                condition=branch.condition,
                reason="branch_evaluated_after_report_sink",
                detail=(
                    f"branch at {branch.file}:{branch.line} is selected "
                    f"after callee {target_function} returns; report events "
                    + ", ".join(
                        str(anchor.event_number)
                        for anchor in callee_reports
                    )
                    + " occur before that evaluation"
                ),
            ))
            break
    return tuple(result)


def _condition_call_name(condition: str) -> str:
    calls = _all_call_arguments(condition)
    return calls[0][0] if calls else ""


def _anchors_call(anchor: TraceAnchor) -> bool:
    return bool(
        anchor.event_kind == "call"
        or anchor.callee
        or "calling " in anchor.description.lower()
    )


def _callee_short_matches(left: str, right: str) -> bool:
    left_short = _short_function_name(left)
    right_short = _short_function_name(right)
    return bool(
        left_short
        and right_short
        and left_short == right_short
    )


def _same_function(left: str, right: str) -> bool:
    return _short_function_name(left) == _short_function_name(right)


def _return_event_after(
    anchors: list[TraceAnchor],
    target_event: int,
    caller_function: str,
) -> int:
    for anchor in anchors:
        if anchor.event_number < target_event:
            continue
        if _same_function(anchor.function_name, caller_function):
            return anchor.event_number
    return max(
        (anchor.event_number for anchor in anchors),
        default=target_event,
    ) + 1


def _merge_branch_candidates(
    *groups: Iterable[BranchFact],
) -> tuple[BranchFact, ...]:
    facts: dict[tuple[str, str], BranchFact] = {}
    for group in groups:
        for branch in group:
            facts[branch.key] = _merge_branch_fact(
                facts.get(branch.key),
                branch,
            )
    return tuple(sorted(
        facts.values(),
        key=lambda item: (
            item.file,
            item.line,
            item.function_name,
            item.node_id,
        ),
    ))


def _merge_branch_fact(
    current: BranchFact | None,
    incoming: BranchFact,
) -> BranchFact:
    if current is None:
        return incoming
    preferred = (
        incoming
        if (
            incoming.direction is not None
            and current.direction is None
        )
        else current
    )
    other = current if preferred is incoming else incoming
    sources = tuple(dict.fromkeys((current.source, incoming.source)))
    return replace(
        preferred,
        event_numbers=tuple(sorted(set(
            (*current.event_numbers, *incoming.event_numbers)
        ))),
        reason=preferred.reason or other.reason,
        source="+".join(sources),
        execution_scope=(
            "report_path"
            if "report_path" in {
                current.execution_scope,
                incoming.execution_scope,
            }
            else preferred.execution_scope
        ),
    )


def _dependency_definition_blocks(
    dependencies: Iterable[DependencyNode],
    catalog: FunctionCatalog,
) -> dict[str, set[int]]:
    """Project dependency-closure definitions onto CFG blocks."""
    result: dict[str, set[int]] = {}
    for dependency in dependencies:
        if dependency.kind in _NON_DEFINITION_NODE_KINDS:
            continue
        if (
            not dependency.variable
            and dependency.kind not in {"call_expr", "return"}
        ):
            continue
        target = _resolve_catalog_target(
            catalog,
            "",
            dependency.function_name,
        )
        if target is None or dependency.line <= 0:
            continue
        blocks = result.setdefault(dependency.function_name, set())
        for binding in target.source_bindings(dependency.line):
            blocks.update(binding.cfg_block_ids)
        graph = target.graph
        if graph is None:
            continue
        blocks.update(
            node.block_id for node in graph.nodes
            if node.line <= dependency.line <= node.end_line
        )
        blocks.update(
            block.block_id for block in graph.basic_blocks
            if block.start_line <= dependency.line <= block.end_line
        )
    return result


def _resolve_catalog_target(
    catalog: FunctionCatalog,
    function_id: str,
    function_name: str,
) -> FunctionTarget | None:
    if function_id:
        target = catalog.target(function_id)
        if target is not None:
            return target
    wanted = _short_function_name(function_name)
    if not wanted:
        return None
    matches = [
        target for target in catalog.targets.values()
        if wanted in {
            _short_function_name(target.qualified_name),
            _short_function_name(target.pdg_function_name),
            _short_function_name(target.raw_function_name),
        }
    ]
    return matches[0] if len(matches) == 1 else None


def _short_function_name(value: str) -> str:
    normalized = (value or "").replace("->", "::").replace(".", "::")
    return normalized.rsplit("::", 1)[-1].split("<", 1)[0]


def _as_mapping(value) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "to_dict"):
        return dict(value.to_dict())
    return {}


def _extract_path_branches(
    trace: TraceExecution,
    catalog: FunctionCatalog,
    *,
    expanded_regions: Iterable = (),
) -> tuple[BranchFact, ...]:
    facts: dict[tuple[str, str], BranchFact] = {}
    for region in (*trace.regions, *tuple(expanded_regions)):
        target = catalog.target(region.function_id)
        if target is None or target.graph is None:
            continue
        reached = set(region.reachable_blocks)
        for node in target.graph.nodes:
            if node.kind not in {"control", "case"}:
                continue
            if node.kind == "case":
                # Case nodes mark switch successors rather than boolean
                # predicates. The report-fixed switch edge is enforced by
                # the switch control node.
                continue
            if node.block_id not in reached:
                continue
            if (
                region.trace_end_line > 0
                and node.line > region.trace_end_line
            ):
                continue
            if (
                region.trace_anchor_count == 0
            ):
                continue
            anchors = _branch_anchors_for_site(
                trace.branch_anchors,
                target,
                node.line,
                node.block_id,
            )
            if not anchors and not any(
                node.line <= line <= max(node.end_line, node.line)
                for line in region.trace_branch_lines
            ):
                continue
            direction = _unique_direction(anchors)
            status = (
                "selected"
                if any(anchor.cfg_matched for anchor in anchors)
                else (
                    anchors[0].cfg_status if anchors else (
                        "expanded" if region.discovered_by_call else "path"
                    )
                )
            )
            key = (target.function_id, node.node_id)
            facts[key] = BranchFact(
                function_id=target.function_id,
                function_name=target.pdg_function_name or target.qualified_name,
                file=target.local_file,
                line=node.line,
                end_line=node.end_line,
                node_id=node.node_id,
                block_id=node.block_id,
                condition=node.text,
                direction=direction,
                switch_target=_switch_label(anchors),
                switch_target_line=_switch_target_line(anchors),
                switch_target_expression=_switch_target_expression(anchors),
                switch_is_default=_switch_is_default(anchors),
                status=status,
                macro_names=_macro_names(target, node.line),
                event_numbers=tuple(sorted({
                    anchor.event_number for anchor in anchors
                })),
                execution_scope=(
                    "report_path"
                    if region.trace_anchor_count > 0 else "callee"
                ),
                execution_certainty=(
                    "reported"
                    if region.trace_anchor_count > 0 else "may"
                ),
                caller_function=region.caller_function,
                call_line=region.call_line,
                call_depth=region.call_depth,
                source="trace_region",
            )
    return tuple(sorted(
        facts.values(),
        key=lambda fact: (fact.file, fact.line, fact.node_id),
    ))


@dataclass(frozen=True)
class _CallEdge:
    caller: str
    callee: str
    caller_line: int
    event_number: int


@dataclass(frozen=True)
class _ClosureResult:
    nodes: tuple[DependencyNode, ...]
    reasons: dict[tuple[str, str], str]
    truncated: bool
    diagnostics: tuple[str, ...]


def _dependency_closure(
    sdg: SDG,
    trace: TraceExecution,
    catalog: FunctionCatalog,
    variables: tuple[FaultVariable, ...],
    *,
    max_nodes: int,
    executed: dict[str, set[str]],
) -> _ClosureResult:
    graphs = _catalog_graphs(catalog, sdg)
    call_edges, call_diagnostics = _trace_call_edges(trace, catalog, sdg)
    callers_by_callee: dict[str, list[_CallEdge]] = {}
    for edge in call_edges:
        callers_by_callee.setdefault(edge.callee, []).append(edge)

    node_queue: deque[tuple[str, str, str]] = deque()
    variable_queue: deque[tuple[str, str, str]] = deque()
    tainted: dict[str, set[str]] = {}
    expanded_variables: set[tuple[str, str]] = set()
    reasons: dict[tuple[str, str], str] = {}
    truncated = False
    diagnostics = list(call_diagnostics)

    def taint(function_name: str, variable: str, reason: str) -> None:
        name = _normalise_variable(variable)
        if not _usable_variable(name):
            return
        bucket = tainted.setdefault(function_name, set())
        if name in bucket:
            return
        bucket.add(name)
        variable_queue.append((function_name, name, reason))

    closure_anchors = [
        anchor for anchor in trace.anchors
        if (
            anchor.event_kind == "report"
            or "memory is allocated" in anchor.description.lower()
            or "allocated memory" in anchor.description.lower()
        )
    ] or _report_anchors(trace)
    for anchor in closure_anchors:
        pdg_name = _anchor_pdg_name(anchor, catalog, sdg)
        if not pdg_name:
            continue
        for node_id in anchor.pdg_node_ids:
            node_queue.append((pdg_name, node_id, f"report:{anchor.event_number}"))

    seed_functions = {
        _anchor_pdg_name(anchor, catalog, sdg)
        for anchor in _report_anchors(trace)
    }
    for variable in variables:
        if variable.function_name:
            pdg_name = _evidence_pdg_name(variable, sdg)
            if pdg_name:
                seed_functions.add(pdg_name)
    seed_functions.discard("")
    for variable in variables:
        for function_name in seed_functions:
            taint(function_name, variable.name, f"fault_variable:{variable.name}")
            pdg = sdg.get_pdg(function_name)
            if pdg is None:
                continue
            for node_id in executed.get(pdg.function_name, ()):
                node = pdg.nodes.get(node_id)
                if node is not None and _node_mentions_variable(
                    node,
                    variable.name,
                ):
                    node_queue.append((
                        pdg.function_name,
                        node_id,
                        f"fault_variable_use:{variable.name}",
                    ))

    while node_queue or variable_queue:
        while node_queue:
            function_name, node_id, reason = node_queue.popleft()
            key = (function_name, node_id)
            if key in reasons:
                continue
            if len(reasons) >= max_nodes:
                truncated = True
                diagnostics.append(
                    f"dependency closure capped at {max_nodes} nodes"
                )
                node_queue.clear()
                variable_queue.clear()
                break
            pdg = sdg.get_pdg(function_name)
            node = pdg.nodes.get(node_id) if pdg is not None else None
            if node is None:
                continue
            reasons[key] = reason
            for predecessor in pdg.data_preds_by_node.get(node_id, []):
                node_queue.append((
                    pdg.function_name,
                    predecessor,
                    f"data_dep:{node_id}",
                ))
            for predecessor in pdg.ctrl_preds_by_node.get(node_id, []):
                node_queue.append((
                    pdg.function_name,
                    predecessor,
                    f"control_dep:{node_id}",
                ))

            defined_variable = _normalise_variable(node.variable)
            if (
                _usable_variable(defined_variable)
                and _matches_any(
                    defined_variable,
                    tainted.get(pdg.function_name, set()),
                )
            ):
                for variable in node.uses:
                    taint(
                        pdg.function_name,
                        variable,
                        f"value_input:{node_id}",
                    )
            if node.is_call:
                _propagate_call_down(
                    sdg,
                    pdg.function_name,
                    node,
                    tainted.get(pdg.function_name, set()),
                    taint,
                    node_queue,
                )

        if truncated:
            break
        while variable_queue:
            function_name, variable, reason = variable_queue.popleft()
            key = (function_name, variable)
            if key in expanded_variables:
                continue
            expanded_variables.add(key)
            pdg = sdg.get_pdg(function_name)
            if pdg is None:
                continue

            definitions = pdg.defs_by_variable.get(variable, [])
            if not definitions:
                definitions = _definitions_by_suffix(
                    pdg.function_name,
                    variable,
                    executed,
                    sdg,
                )
            for definition in definitions:
                if definition in executed.get(pdg.function_name, set()):
                    node_queue.append((
                        pdg.function_name,
                        definition,
                        f"definition:{variable}",
                    ))

            for edge in callers_by_callee.get(pdg.function_name, ()):
                _propagate_to_caller(
                    sdg,
                    graphs,
                    edge,
                    variable,
                    executed,
                    taint,
                    node_queue,
                )

            if _is_state_variable(variable):
                for other_function, node_ids in executed.items():
                    other_pdg = sdg.get_pdg(other_function)
                    if other_pdg is None:
                        continue
                    for node_id in node_ids:
                        node = other_pdg.nodes.get(node_id)
                        if node is not None and _node_mentions_variable(
                            node,
                            variable,
                        ):
                            node_queue.append((
                                other_function,
                                node_id,
                                f"state_flow:{variable}@{reason}",
                            ))

    nodes: list[DependencyNode] = []
    for (function_name, node_id), reason in reasons.items():
        pdg = sdg.get_pdg(function_name)
        if pdg is None or node_id not in pdg.nodes:
            continue
        node = pdg.nodes[node_id]
        nodes.append(DependencyNode(
            function_name=pdg.function_name,
            source_file=pdg.source_file,
            node_id=node_id,
            line=node.source_line,
            kind=node.kind,
            variable=node.variable,
            reason=reason,
        ))
    nodes.sort(key=lambda item: (
        item.source_file,
        item.line,
        item.node_id,
    ))
    return _ClosureResult(
        nodes=tuple(nodes),
        reasons=reasons,
        truncated=truncated,
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


def _propagate_call_down(
    sdg: SDG,
    caller_name: str,
    call_node: PDGNode,
    tainted: Iterable[str],
    taint,
    node_queue: deque,
) -> None:
    tainted_set = set(tainted)
    result_is_tainted = bool(
        tainted_set
        and call_node.variable
        and _matches_any(call_node.variable, tainted_set)
    )
    for callee, actuals in _node_calls(call_node):
        callee_pdg = sdg.get_pdg(callee)
        if callee_pdg is None or callee_pdg.function_name == caller_name:
            continue
        formals = callee_pdg.summary.input_variables
        for index, actual in enumerate(actuals):
            actual_vars = _variables_in_expression(actual)
            if not any(_matches_any(name, list(tainted_set)) for name in actual_vars):
                continue
            if index < len(formals):
                taint(
                    callee_pdg.function_name,
                    formals[index],
                    f"call_param:{caller_name}:{call_node.source_line}",
                )
        if result_is_tainted:
            for index, formal in enumerate(formals):
                taint(
                    callee_pdg.function_name,
                    formal,
                    f"call_result:{caller_name}:{call_node.source_line}",
                )
            for node_id, node in callee_pdg.nodes.items():
                if node.kind == "return":
                    node_queue.append((
                        callee_pdg.function_name,
                        node_id,
                        f"call_return:{caller_name}:{call_node.source_line}",
                    ))


def _propagate_to_caller(
    sdg: SDG,
    graphs: dict[str, FunctionGraph],
    edge: _CallEdge,
    variable: str,
    executed: dict[str, set[str]],
    taint,
    node_queue: deque,
) -> None:
    caller_pdg = sdg.get_pdg(edge.caller)
    callee_pdg = sdg.get_pdg(edge.callee)
    if caller_pdg is None or callee_pdg is None:
        return
    formal_index = next(
        (
            index
            for index, formal in enumerate(callee_pdg.summary.input_variables)
            if _matches_any(variable, [formal])
        ),
        None,
    )
    call_nodes = [
        node_id
        for node_id in executed.get(caller_pdg.function_name, set())
        if (
            (node := caller_pdg.nodes.get(node_id)) is not None
            and node.source_line == edge.caller_line
            and (node.is_call or node.uses)
        )
    ]
    if not call_nodes:
        call_nodes = [
            node_id
            for node_id, node in caller_pdg.nodes.items()
            if node.source_line == edge.caller_line and (node.is_call or node.uses)
        ]
    for node_id in call_nodes:
        call_node = caller_pdg.nodes[node_id]
        node_queue.append((
            caller_pdg.function_name,
            node_id,
            f"caller_of:{callee_pdg.function_name}:{variable}",
        ))
        actuals = _actuals_for_callee(call_node, edge.callee)
        if formal_index is not None and formal_index < len(actuals):
            for name in _variables_in_expression(actuals[formal_index]):
                taint(
                    caller_pdg.function_name,
                    name,
                    f"call_actual:{variable}",
                )
            continue
        receiver_names = _receiver_identifiers(call_node.expression)
        names = receiver_names or list(call_node.uses)
        formal_names = set(callee_pdg.summary.input_variables)
        for name in names:
            if name in formal_names:
                continue
            taint(
                caller_pdg.function_name,
                name,
                f"member_receiver:{variable}",
            )
    del graphs


def _trace_call_edges(
    trace: TraceExecution,
    catalog: FunctionCatalog,
    sdg: SDG,
) -> tuple[tuple[_CallEdge, ...], tuple[str, ...]]:
    edges: list[_CallEdge] = []
    diagnostics: list[str] = []
    stack: list[str] = []
    trace_functions: set[str] = set()
    previous_line = 0
    previous_event = 0
    for anchor in trace.anchors:
        name = _anchor_pdg_name(anchor, catalog, sdg)
        if not name:
            continue
        trace_functions.add(name)
        if not stack:
            stack.append(name)
        elif name != stack[-1]:
            if name in stack:
                stack = stack[:stack.index(name) + 1]
            else:
                caller = stack[-1]
                edges.append(_CallEdge(
                    caller=caller,
                    callee=name,
                    caller_line=previous_line,
                    event_number=previous_event,
                ))
                stack.append(name)
        previous_line = anchor.line
        previous_event = anchor.event_number
    if not edges and len(trace_functions) > 1:
        diagnostics.append("trace exposed no cross-function call transition")
    return tuple(edges), tuple(diagnostics)


def _catalog_graphs(
    catalog: FunctionCatalog,
    sdg: SDG,
) -> dict[str, FunctionGraph]:
    graphs: dict[str, FunctionGraph] = {}
    for target in catalog.targets.values():
        if target.graph is None:
            continue
        name = _target_pdg_name(target, sdg)
        if name:
            graphs[name] = target.graph
    return graphs


def _definitions_by_suffix(
    function_name: str,
    variable: str,
    executed: dict[str, set[str]],
    sdg: SDG,
) -> list[str]:
    pdg = sdg.get_pdg(function_name)
    if pdg is None:
        return []
    short = variable.split("->")[-1].split(".")[-1]
    return [
        node_id
        for node_id in executed.get(pdg.function_name, set())
        if node_id in pdg.nodes
        and (
            pdg.nodes[node_id].variable == short
            or pdg.nodes[node_id].variable.endswith("." + short)
        )
    ]


def _node_calls(node: PDGNode) -> list[tuple[str, list[str]]]:
    if node.callees:
        return list(zip(node.callees, node.call_actual_params))
    if node.callee:
        return [(node.callee, list(node.actual_params))]
    return []


def _actuals_for_callee(node: PDGNode, callee: str) -> list[str]:
    matches = [
        actuals
        for candidate, actuals in _node_calls(node)
        if _callee_matches(candidate, callee)
    ]
    if matches:
        return matches[0]
    return list(node.actual_params)


def _callee_matches(candidate: str, target: str) -> bool:
    candidate_short = re.sub(r"<.*", "", candidate).split("::")[-1]
    target_short = re.sub(r"<.*", "", target).split("::")[-1]
    return (
        candidate == target
        or candidate.endswith("::" + target)
        or target.endswith("::" + candidate)
        or candidate_short == target_short
    )


def _variables_in_expression(expression: str) -> tuple[str, ...]:
    if not expression:
        return ()
    cleaned = re.sub(r"(['\"]).*?\1", " ", expression)
    cleaned = re.sub(r"\b[A-Za-z_]\w*\s*::", " ", cleaned)
    cleaned = re.sub(r"\b[A-Za-z_]\w*\s*(?=\()", " ", cleaned)
    names = []
    for match in _IDENTIFIER_RE.findall(cleaned):
        name = _normalise_variable(match)
        short = name.split(".")[-1]
        if (
            _usable_variable(name)
            and not re.fullmatch(r"[A-Z_][A-Z0-9_]*", short)
        ):
            names.append(name)
    return tuple(dict.fromkeys(names))


def _receiver_identifiers(expression: str) -> tuple[str, ...]:
    values = []
    for raw in _RECEIVER_RE.findall(expression or ""):
        name = _normalise_variable(raw)
        if _usable_variable(name):
            values.append(name)
    return tuple(dict.fromkeys(values))


def _null_expression_variables(expression: str) -> tuple[str, ...]:
    values = list(_receiver_identifiers(expression))
    for match in re.finditer(
        r"\*\s*([A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*)",
        expression or "",
    ):
        name = _normalise_variable(match.group(1))
        if _usable_variable(name):
            values.append(name)
    if not values:
        values.extend(_variables_in_expression(expression))
    return tuple(dict.fromkeys(values))


def _null_call_results(expression: str) -> tuple[str, ...]:
    values = []
    for match in re.finditer(
        r"([A-Za-z_]\w*(?:(?:::|->|\.)[A-Za-z_]\w+)*)"
        r"\s*\([^()]*\)\s*->",
        expression or "",
    ):
        values.append(f"{match.group(1)}()")
    return tuple(dict.fromkeys(values))


def _allocation_expression(code: str) -> str:
    match = re.search(r"\bnew\s+([^;()]+)", code or "")
    if match is None:
        return ""
    allocated_type = " ".join(match.group(1).split())
    return f"new {allocated_type}" if allocated_type else ""


def _operation_operand_variables(
    anchor: TraceAnchor,
    sdg: SDG | None,
    catalog: FunctionCatalog | None,
) -> tuple[str, ...]:
    match = re.search(
        r"\b(left|right)\s+operand\s+of\s+'([^']+)'",
        anchor.description,
        re.IGNORECASE,
    )
    if match is None:
        return ()
    side = match.group(1).lower()
    operator = match.group(2)
    expressions: list[str] = []
    if sdg is not None and catalog is not None:
        target = catalog.target(anchor.function_id)
        pdg_name = _target_pdg_name(target, sdg) if target is not None else ""
        pdg = sdg.get_pdg(pdg_name) if pdg_name else None
        if pdg is not None:
            expressions.extend(
                pdg.nodes[node_id].expression
                for node_id in anchor.pdg_node_ids
                if node_id in pdg.nodes and pdg.nodes[node_id].expression
            )
    expressions.extend((anchor.condition, anchor.code))
    for expression in expressions:
        if not expression:
            continue
        assignment = re.search(r"(?<![=!<>])=(?!=)", expression)
        body = (
            expression[assignment.end():]
            if assignment is not None else expression
        )
        position = (
            body.find(operator)
            if side == "left" else body.rfind(operator)
        )
        if position < 0:
            continue
        operand = (
            body[:position]
            if side == "left"
            else body[position + len(operator):]
        )
        variables = _variables_in_expression(operand)
        if variables:
            return variables
    return ()


def _argument_expression_for_anchor(
    anchor: TraceAnchor,
    index: int,
    catalog: FunctionCatalog | None,
    sdg: SDG | None,
) -> str:
    """Resolve a positional argument from call metadata before source text."""
    if index < 0:
        return ""
    token = _call_token(anchor.description)
    call_candidates: list[tuple[str, list[str]]] = []
    if sdg is not None and catalog is not None:
        target = catalog.target(anchor.function_id)
        pdg_name = _target_pdg_name(target, sdg) if target is not None else ""
        pdg = sdg.get_pdg(pdg_name) if pdg_name else None
        if pdg is not None:
            for node_id in anchor.pdg_node_ids:
                node = pdg.nodes.get(node_id)
                if node is None:
                    continue
                call_candidates.extend(_node_calls(node))
    if token:
        call_candidates.sort(
            key=lambda item: not _callee_matches(item[0], token),
        )
    for _callee, actuals in call_candidates:
        if index < len(actuals):
            return actuals[index]

    texts = [anchor.condition, anchor.code]
    if catalog is not None:
        target = catalog.target(anchor.function_id)
        if target is not None:
            texts.append(_source_text_at(target, anchor.line))
    for text in texts:
        if not text:
            continue
        if token:
            actuals = _arguments_for_call(text, token)
            if index < len(actuals):
                return actuals[index]
        for _callee, actuals in _all_call_arguments(text):
            if index < len(actuals):
                return actuals[index]
    return ""


def _all_call_arguments(text: str) -> list[tuple[str, list[str]]]:
    if not text:
        return []
    masked = re.sub(r"(['\"]).*?\1", lambda match: " " * len(match.group(0)), text)
    results: list[tuple[str, list[str]]] = []
    for match in _CALL_NAME_RE.finditer(masked):
        name = re.sub(r"\s+", "", match.group(1))
        short = name.split("::")[-1].split("->")[-1].split(".")[-1]
        if short in _CALL_KEYWORDS:
            continue
        start = match.end() - 1
        end = _balanced_parenthesis_end(masked, start)
        if end < 0:
            continue
        results.append((name, _split_arguments(masked[start + 1:end])))
    return results


def _balanced_parenthesis_end(text: str, start: int) -> int:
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
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _quoted_payloads(description: str) -> tuple[str, ...]:
    names: list[str] = []
    for quoted in _QUOTED_RE.findall(description):
        names.extend(_variables_in_expression(quoted))
    return tuple(dict.fromkeys(names))


def _declaration_target(code: str) -> str:
    text = (code or "").strip()
    if not text or text.startswith(("return ", "delete ", "throw ")):
        return ""
    call_prefix = text.split("(", 1)[0]
    if "->" in call_prefix or "." in call_prefix:
        return ""
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\([^()]*(?:\([^()]*\)[^()]*)*\)", " ", text)
    text = text.split("=", 1)[0]
    names = [
        _normalise_variable(name)
        for name in _IDENTIFIER_RE.findall(text)
    ]
    names = [
        name for name in names
        if _usable_variable(name)
        and name not in {"public", "private", "protected", "using"}
    ]
    return names[-1] if names else ""


def _state_target_from_code(code: str) -> str:
    target = _assignment_target(code)
    if target:
        return target
    stripped = (code or "").strip()
    if not stripped or stripped.startswith(("return ", "delete ", "throw ")):
        return ""
    if ";" in stripped or "(" in stripped:
        return _declaration_target(stripped)
    return ""


def _argument_index(description: str) -> int | None:
    match = _CALL_ARG_ORDINAL_RE.search(description)
    if match is None:
        return None
    if match.group(1):
        return max(0, int(match.group(1)) - 1)
    text = match.group(0).lower()
    for word, index in _ORDINAL_WORDS.items():
        if word in text:
            return index
    return None


def _argument_actuals(anchor: TraceAnchor) -> list[str]:
    code = anchor.code or anchor.condition
    start = code.find("(")
    if start < 0:
        return []
    depth = 0
    quote = ""
    escaped = False
    for index in range(start, len(code)):
        char = code[index]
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
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return _split_arguments(code[start + 1:index])
    return []


def _arguments_for_call(text: str, callee: str) -> list[str]:
    """Return the argument list for the named call inside a source line."""
    if not text or not callee:
        return []
    short = re.sub(r"<.*", "", callee).split("::")[-1]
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
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return _split_arguments(text[start + 1:index])
    return []


def _assignment_target(code: str) -> str:
    """Return the variable or member chain written by a statement."""
    if not code:
        return ""
    operators = list(re.finditer(
        r"(?:\+=|-=|\*=|/=|%=|(?<![=!<>])=(?!=))",
        code,
    ))
    if not operators:
        return ""
    lhs = code[:operators[0].start()]
    names = _IDENTIFIER_RE.findall(lhs)
    return _normalise_variable(names[-1]) if names else ""


def _source_text_at(target: FunctionTarget, line: int) -> str:
    offset = max(0, line - target.start_line)
    return " ".join(target.source_lines[offset:])


def _split_arguments(arguments: str) -> list[str]:
    if not arguments.strip():
        return []
    result: list[str] = []
    current: list[str] = []
    depth = 0
    quote = ""
    escaped = False
    for char in arguments:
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
            continue
        if char in "([{<":
            depth += 1
        elif char in ")]}>":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            result.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    tail = "".join(current).strip()
    if tail:
        result.append(tail)
    return result


def _call_token(description: str) -> str:
    match = re.search(
        r"(?:calling|call to)\s+'([^']+)'",
        description,
        re.IGNORECASE,
    )
    return match.group(1) if match else ""


def _normalise_variable(value: str) -> str:
    name = re.sub(r"\s+", "", value or "")
    name = name.strip("()[]{}*&,;")
    name = name.replace("this->", "").replace("->", ".")
    return re.sub(r"\[[^\]]*\]", "", name).strip()


def _usable_variable(name: str) -> bool:
    if not name or name.lower() in _IGNORED_NAMES:
        return False
    if name.isdigit() or len(name) > 120:
        return False
    short = name.split(".")[-1]
    if re.fullmatch(r"[A-Z_][A-Z0-9_]*", short):
        return False
    if re.fullmatch(
        r"(?:u?int(?:8|16|32|64)_t|size_t|ptrdiff_t|ssize_t)",
        short,
    ):
        return False
    return bool(re.fullmatch(
        r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*",
        name,
    ))


def _confidence_rank(value: str) -> int:
    return {"high": 0, "medium": 1, "low": 2}.get(value, 3)


def _is_state_variable(name: str) -> bool:
    return name.endswith("_") or "." in name


def _node_mentions_variable(node: PDGNode, variable: str) -> bool:
    if _matches_any(node.variable, [variable]):
        return True
    if any(_matches_any(name, [variable]) for name in node.uses):
        return True
    return bool(re.search(
        rf"(?<![A-Za-z0-9_]){re.escape(variable.split('.')[-1])}"
        rf"(?![A-Za-z0-9_])",
        node.expression or "",
    ))


def _matches_any(value: str, variables: Iterable[str]) -> bool:
    if not value:
        return False
    short = value.split("->")[-1].split(".")[-1]
    for variable in variables:
        variable_short = variable.split("->")[-1].split(".")[-1]
        if value == variable or short == variable_short:
            return True
    return False


def _branch_anchors_for_site(
    anchors,
    target: FunctionTarget,
    line: int,
    control_block: int | None = None,
):
    return tuple(
        anchor for anchor in anchors
        if anchor.function_id == target.function_id
        and (
            anchor.line == line
            or (
                control_block is not None
                and anchor.control_block == control_block
            )
        )
    )


def _unique_direction(anchors) -> bool | None:
    directions = {
        anchor.direction for anchor in anchors
        if anchor.direction is not None
    }
    return next(iter(directions)) if len(directions) == 1 else None


def _switch_label(anchors) -> str:
    labels = {
        anchor.switch_target.label for anchor in anchors
        if anchor.switch_target is not None
    }
    return next(iter(labels)) if len(labels) == 1 else ""


def _switch_target_line(anchors) -> int:
    lines = {
        anchor.switch_target.target_line
        for anchor in anchors
        if (
            anchor.switch_target is not None
            and anchor.switch_target.target_line is not None
        )
    }
    return next(iter(lines)) if len(lines) == 1 else 0


def _switch_target_expression(anchors) -> str:
    expressions = {
        anchor.switch_target.expression
        for anchor in anchors
        if (
            anchor.switch_target is not None
            and anchor.switch_target.expression
        )
    }
    return next(iter(expressions)) if len(expressions) == 1 else ""


def _switch_is_default(anchors) -> bool:
    values = {
        anchor.switch_target.is_default
        for anchor in anchors
        if anchor.switch_target is not None
    }
    return len(values) == 1 and next(iter(values))


def _branch_depends_on_fault(
    branch: BranchFact,
    variables: tuple[FaultVariable, ...],
) -> bool:
    return any(
        _matches_any(branch.condition, [variable.name])
        for variable in variables
    )


def _critical_branch_is_fault_relevant(
    branch: BranchFact,
    fault_variables: tuple[FaultVariable, ...],
    report_function: str,
) -> bool:
    """Keep coverage branches that can affect the reported fault state."""
    if (
        report_function
        and _same_function(branch.function_name, report_function)
    ):
        return True
    return _branch_depends_on_fault(branch, fault_variables)


def _with_reason(branch: BranchFact, reason: str) -> BranchFact:
    return BranchFact(
        function_id=branch.function_id,
        function_name=branch.function_name,
        file=branch.file,
        line=branch.line,
        end_line=branch.end_line,
        node_id=branch.node_id,
        block_id=branch.block_id,
        condition=branch.condition,
        direction=branch.direction,
        switch_target=branch.switch_target,
        switch_target_line=branch.switch_target_line,
        switch_target_expression=branch.switch_target_expression,
        switch_is_default=branch.switch_is_default,
        status=branch.status,
        macro_names=branch.macro_names,
        event_numbers=branch.event_numbers,
        reason=reason,
        execution_scope=branch.execution_scope,
        execution_certainty=branch.execution_certainty,
        caller_function=branch.caller_function,
        call_line=branch.call_line,
        call_depth=branch.call_depth,
        source=branch.source,
    )


def _macro_names(target: FunctionTarget, line: int) -> tuple[str, ...]:
    return tuple(sorted({
        macro
        for source in target.source_bindings(line)
        for macro in source.macro_names
    }))


def _evidence_pdg_name(
    variable: FaultVariable,
    sdg: SDG,
) -> str:
    if not variable.function_name:
        return ""
    candidates = [
        pdg for name, pdg in sdg.pdgs.items()
        if (
            name == variable.function_name
            or name.startswith(variable.function_name + "#")
        )
    ]
    for pdg in candidates:
        lines = [
            node.source_line for node in pdg.nodes.values()
            if node.source_line > 0
        ]
        if (
            variable.line > 0
            and lines
            and min(lines) <= variable.line <= max(lines)
        ):
            return pdg.function_name
    pdg = sdg.get_pdg(variable.function_name)
    return pdg.function_name if pdg is not None else ""


def _bug_category(bug_type: str) -> str:
    value = bug_type.lower().replace("-", " ")
    if "nonnull" in value or "expecting nonnull" in value:
        return "null_argument"
    if "null" in value or "dereference" in value:
        return "null_dereference"
    if "uninitialized" in value or "garbage" in value or "undefined" in value:
        if "branch condition" in value:
            return "garbage"
        return "uninitialized"
    if "leak" in value:
        return "leak"
    if "dead store" in value:
        return "dead_store"
    if "double free" in value:
        return "double_free"
    if "out of bound" in value or "buffer" in value:
        return "out_of_bounds"
    return "generic"


__all__ = [
    "BranchFact",
    "CallCandidateFact",
    "CriticalBranchAnalysis",
    "DependencyNode",
    "FaultVariable",
    "PrunedBranch",
    "analyze_critical_branches",
    "extract_fault_variables",
]
