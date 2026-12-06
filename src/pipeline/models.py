"""The dataclass contracts the stage functions hand each other.

The old report runner used to be one 1123-line function body in which every stage
read and wrote the enclosing scope's locals.  The split into ``_stageN_*``
functions needs those values to travel explicitly, and *how* they travel is the
part that decides whether the split is safe:

``@dataclass(frozen=True)``
    For a stage's **outputs** — one immutable record per stage, named after the
    stage.  A frozen record cannot be quietly mutated by a later stage, which is
    what makes stage inputs and outputs checkable by
    reading a signature instead of tracing a local.

Nothing here computes: the records are plain value objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ─── stage outputs (immutable) ───────────────────────────────────────────────────


@dataclass(frozen=True)
class Stage1Parse:
    """Stage 1's parse half: the canonical report rendered into the legacy dicts.

    ``loaded`` is the frontend's :class:`LoadedReport` — kept because the banner
    prints the adapter and analyzer it detected, and ``bug_path`` is the
    ``BugPath`` the slicer and the gates consume.
    """

    parsed_report: object
    bug_path: object
    loaded: object
    entry_fn: str
    lite_graph: object = None


@dataclass(frozen=True)
class AssembledProject:
    """Stage 1's assembly half: the CFG cache view and the SDG.

    ``cfg_cache`` is ``cache_set.as_dict()`` — the *live merged* mapping, not a
    copy. Stage 2 adds path files to the same :class:`CFGCacheSet`, and later
    consumers must see them, so any ``dict(cfg_cache)`` here would silently drop the
    on-demand caches the whole multi-TU design exists for.

    ``function_catalog`` is the immutable-by-convention Stage 1 report lookup:
    ordered event bindings point to function source, PDG nodes, graphs, and CFG
    control sites. Stage 2 reads it without rescanning the SDG or graph set.
    """

    cache_set: object
    cfg_cache: dict
    sdg: object
    graph_backend: str = "exact"
    function_catalog: object = None


@dataclass(frozen=True)
class Stage2Trace:
    """Interprocedural trace plus Stage 2 call-resolution evidence."""

    trace: object
    legacy_segments: list
    elapsed_sec: float
    expansion: object = None


@dataclass(frozen=True)
class Stage3Slice:
    """Critical branches, dependency closure, path space, and compatibility slice."""

    file_index: dict
    slice_mask: object
    slice_result: object
    critical_analysis: object = None
    path_space: object = None
    path_constraint_ir: object = None
    rule_findings: object = None


@dataclass(frozen=True)
class Stage4UnifiedConstraints:
    """Unified report-path and semantic constraints consumed by final solving."""

    constraint_ir: object
    semantic_fact_ir: object
    path_constraint_ir: object
    semantic_recovery: object
    global_bundle: object = None
    project_constraints: str = ""
    rule_findings: object = None
    callee_information: object = None
    external_contract_cache: dict = field(default_factory=dict)
    elapsed_sec: float = 0.0
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True)
class Stage5FinalAnalysis:
    """Final-stage report-path feasibility and exact-path selection result."""

    verdict: str
    reason: str
    report_path_solution: object = None
    path_selection: object = None
    coverage: object = None
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        path_selection = (
            self.path_selection.to_dict()
            if hasattr(self.path_selection, "to_dict")
            else self.path_selection
        )
        return {
            "verdict": self.verdict,
            "reason": self.reason,
            "path_constraint_precheck": (
                self.report_path_solution.to_dict()
                if hasattr(self.report_path_solution, "to_dict")
                else self.report_path_solution
            ),
            "path_selection": (
                {
                    key: value
                    for key, value in path_selection.items()
                    if key != "path_results"
                }
                if isinstance(path_selection, dict)
                else path_selection
            ),
            "path_results": (
                path_selection.get("path_results", [])
                if isinstance(path_selection, dict) else []
            ),
            "coverage": (
                self.coverage.to_dict(include_patterns=False)
                if hasattr(self.coverage, "to_dict")
                else self.coverage
            ),
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True)
class ReportPathAnalysis:
    """Global result of solving the trace-derived constraint sequence."""

    hard_constraints: list
    cumulative_state: dict
    elapsed_sec: float
    num_hard_constraints: int
    num_state_bindings: int
    constraint_solution: object = None
    path_constraint_ir: object = None
    status: str = "unknown"
    contradictions: list = field(default_factory=list)
    derived_facts: list = field(default_factory=list)
    missing_information: list = field(default_factory=list)
    report_contradictions: list = field(default_factory=list)
    entry_finding: object = None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "hard_constraints": list(self.hard_constraints),
            "cumulative_state": dict(self.cumulative_state),
            "elapsed_sec": self.elapsed_sec,
            "num_hard_constraints": self.num_hard_constraints,
            "num_state_bindings": self.num_state_bindings,
            "constraint_solution": (
                dict(self.constraint_solution)
                if isinstance(self.constraint_solution, dict)
                else self.constraint_solution
            ),
            "path_constraint_ir": (
                self.path_constraint_ir.to_dict()
                if hasattr(self.path_constraint_ir, "to_dict")
                else self.path_constraint_ir
            ),
            "contradictions": list(self.contradictions),
            "derived_facts": list(self.derived_facts),
            "missing_information": list(self.missing_information),
            "report_contradictions": [
                item.to_dict() if hasattr(item, "to_dict") else item
                for item in self.report_contradictions
            ],
            "entry_finding": (
                self.entry_finding.to_dict()
                if hasattr(self.entry_finding, "to_dict")
                else self.entry_finding
            ),
        }


@dataclass(frozen=True)
class Stage5SemanticRecovery:
    """Semantic constraints recovered from the Stage 4 execution scope."""

    recovery: object
    prompt_text: str
    elapsed_sec: float
