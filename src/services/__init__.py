"""Application services used by the analysis facade and pipeline."""

from services.assumption_feasibility_service import (
    AssumptionFeasibilityService,
)
from services.constraint_service import (
    ConstraintAnalysisResult,
    GlobalConstraintService,
)
from services.semantic_service import SemanticAnalysisService
from services.report_context_service import ReportContextService
from services.constraint_completion_service import ConstraintCompletionService
from services.entry_closure_service import EntryClosureService
from services.path_selection_service import PathSelectionService

__all__ = [
    "AssumptionFeasibilityService",
    "ConstraintAnalysisResult",
    "GlobalConstraintService",
    "SemanticAnalysisService",
    "ReportContextService",
    "ConstraintCompletionService",
    "EntryClosureService",
    "PathSelectionService",
]


def __getattr__(name: str):
    if name == "FPAnalyzer":
        from services.path_analyzer import FPAnalyzer

        return FPAnalyzer
    raise AttributeError(name)
