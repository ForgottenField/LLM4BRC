"""The pipeline runner: one report through the active stage sequence.

The analysis packages hold the engine — extractors, checkers, identifiers, models
— one flat module per capability.  This subpackage holds the *application* that
drives them: it knows the CLI's arguments, the console's output, the result
JSON's shape and where the repository keeps ``pdg_<project>.json``,
``cfg_cache/<project>/`` and ``output/``.  That is a different altitude, and
mixing the two made "which of these 37 modules is the entry point?" a question
you had to answer by reading them.

The layers, and why the boundary is where it is:

``layout``
    The repository-root arithmetic and the shared logger — both singletons
    (see that module's docstring for why the logger is deliberately not
    ``__name__``).
``models``
    The dataclasses the stage functions hand each other.
``artifacts``
    Result identity, output path, the ``code_model`` block, the one writer.
``project_paths``
    Turning a CLI invocation into a resolved project (stage 1's assembly half).
``stages``
    The canonical stage numbering and the deterministic drivers, stages 1-4.
``selection``
    Stage 9's selection mechanism and stage 10's verification, plus the
    verdict prose.
``exploration``
    The attempt loop and the post-loop aggregation — the only code that can
    decide a report-level FP without a per-attempt conclusion.
``runner``
    ``process_report`` — one work item, one verdict — and its ``_stageN_*``
    adapters. Stage 4 may return a deterministic FP result directly. Stage 5
    recovers semantic constraints for all later stages.
``batch``
    Work-item collection and the batch driver.

**One-way dependency: the package never imports the entry script.**  It could
not do so usefully anyway — ``run_pipeline.py`` lives at the repository
root, outside ``src/``, so it is not importable under ``PYTHONPATH=src``.  The
script imports *this*, and keeps a compatibility block of re-exports so the
harness tools and the CLI tests that import from ``run_path_selection`` keep
working (see the script's own comment, and
``tests/test_analysis/test_pipeline_shim.py``, which holds that block to the
consumers' own source).

The pipeline used to live entirely in that script, ``process_report`` alone
being 1123 lines; this package is that code, moved and split into the active
stages described by ``docs/pipeline-stages.md``.
Two properties of the move are load-bearing and are stated where the code is:
the stage bodies are verbatim (see ``runner``'s module docstring on ``t0``), and
the attempt loop aliases its inputs to the state carriers and writes them back
once rather than reading attributes (see ``exploration``'s).
"""

from __future__ import annotations

from pipeline.artifacts import (
    code_model_report,
    report_fields,
    report_key,
    report_out_path,
)
from pipeline.batch import collect_reports, is_report_file, run_batch
from pipeline.call_resolution import (
    CallResolution,
    CallResolver,
    ResolutionCandidate,
    TypeInfo,
)
from pipeline.compile_commands import (
    CompileCommandsError,
    CompileCommandsResult,
    compile_commands_for_root,
    ensure_compile_commands,
    generate_compile_commands,
)
from pipeline.layout import DEFAULT_PROJECTS_DIR
from pipeline.function_catalog import (
    FunctionBinding,
    FunctionCatalog,
    FunctionTarget,
    SourceCFGBinding,
    build_function_catalog,
)
from pipeline.graph_expansion import (
    CallSiteFact,
    ExpandedFunctionFact,
    GraphExpansionSummary,
    OnDemandGraphExpander,
)
from pipeline.execution_constraints import (
    ConstraintConflict,
    ConstraintRelation,
    ConstraintRepresentation,
    PathConstraint,
    StateTransition,
    build_constraint_representation,
)
from pipeline.stage4_solver import Stage4ConstraintSolver, Stage4SolveResult
from pipeline.semantic_constraints import (
    FunctionScopeEntry,
    FunctionSemanticSummary,
    SemanticConstraint,
    SemanticConstraintRecovery,
    recover_semantic_constraints,
)
from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
    SemanticDependencyEdge,
    SemanticDependencyNode,
    SemanticDependencyVariable,
    build_bug_relevant_semantic_dependency_set,
)
from pipeline.semantic_facts import (
    SemanticFact,
    SemanticFactSet,
    facts_from_dependency_set,
    lower_semantic_facts,
)
from pipeline.semantic_constraint_index import (
    ClassifiedSemanticConstraint,
    SemanticConstraintIndex,
    build_semantic_constraint_index,
)
from pipeline.outcomes import Verdict, VerificationConclusion
from pipeline.path_coverage import (
    CriticalBranchObligation,
    PathCoverageAnalysis,
    PathPattern,
    analyze_path_coverage,
)
from pipeline.stage7_path_selection import (
    Stage7Analysis,
    Stage7Path,
    Stage7PathResult,
    Stage7SelectionPlan,
    analyze_stage7,
    build_stage7_selection_plan,
)
from pipeline.stage1_7 import process_report_stage1_7
from pipeline.monitoring import ExecutionMonitor
from pipeline.runner import process_report
from pipeline.stages import stage_label, stage_step
from pipeline.project_paths import (
    check_pdg_artifact_version,
    infer_source_root,
    resolve_paths,
    load_cfg_cache,
    load_sdg,
)
from pipeline.stages import (
    infer_entry_function,
    build_slice_mask,
    parse_report,
    segment_path,
)
from pipeline.selection import (
    _NO_PATH_STEP_KEYWORD,
    _no_path_verdict,
)
from pipeline.trace_path import (
    TraceExecution,
    build_trace_execution,
)
from pipeline.trace_render import render_trace_execution

__all__ = [
    "collect_reports",
    "CallResolution",
    "CallResolver",
    "ResolutionCandidate",
    "TypeInfo",
    "code_model_report",
    "process_report",
    "report_fields",
    "report_key",
    "report_out_path",
    "run_batch",
    "stage_label",
    "stage_step",
    "is_report_file",
    "DEFAULT_PROJECTS_DIR",
    "FunctionBinding",
    "FunctionCatalog",
    "FunctionTarget",
    "SourceCFGBinding",
    "build_function_catalog",
    "CallSiteFact",
    "ExpandedFunctionFact",
    "GraphExpansionSummary",
    "OnDemandGraphExpander",
    "ConstraintConflict",
    "ConstraintRelation",
    "ConstraintRepresentation",
    "PathConstraint",
    "StateTransition",
    "build_constraint_representation",
    "Stage4ConstraintSolver",
    "Stage4SolveResult",
    "FunctionScopeEntry",
    "FunctionSemanticSummary",
    "SemanticConstraint",
    "SemanticConstraintRecovery",
    "recover_semantic_constraints",
    "BugRelevantSemanticDependencySet",
    "SemanticDependencyEdge",
    "SemanticDependencyNode",
    "SemanticDependencyVariable",
    "build_bug_relevant_semantic_dependency_set",
    "SemanticFact",
    "SemanticFactSet",
    "facts_from_dependency_set",
    "lower_semantic_facts",
    "ClassifiedSemanticConstraint",
    "SemanticConstraintIndex",
    "build_semantic_constraint_index",
    "Verdict",
    "VerificationConclusion",
    "CriticalBranchObligation",
    "PathCoverageAnalysis",
    "PathPattern",
    "analyze_path_coverage",
    "Stage7Analysis",
    "Stage7Path",
    "Stage7PathResult",
    "Stage7SelectionPlan",
    "analyze_stage7",
    "build_stage7_selection_plan",
    "process_report_stage1_7",
    "ExecutionMonitor",
    "CompileCommandsError",
    "CompileCommandsResult",
    "compile_commands_for_root",
    "ensure_compile_commands",
    "generate_compile_commands",
    "check_pdg_artifact_version",
    "infer_source_root",
    "resolve_paths",
    "load_cfg_cache",
    "load_sdg",
    "infer_entry_function",
    "build_slice_mask",
    "parse_report",
    "segment_path",
    "TraceExecution",
    "build_trace_execution",
    "render_trace_execution",
    "_NO_PATH_STEP_KEYWORD",
    "_no_path_verdict",
]
