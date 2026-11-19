"""Report-side models, bridge adapters, provenance, and source context."""

from report.bridge import to_bug_path, to_legacy, to_parsed_report
from report.models import (
    AnalysisResult,
    CompletedPath,
    CompletedStep,
    ParsedReport,
    ReportMetadata,
    code_model_of,
)

__all__ = [
    "AnalysisResult",
    "CompletedPath",
    "CompletedStep",
    "ParsedReport",
    "ReportMetadata",
    "code_model_of",
    "to_bug_path",
    "to_legacy",
    "to_parsed_report",
]
