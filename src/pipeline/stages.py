"""The canonical stage numbering and the deterministic stage drivers.

The classification method uses stable stage numbers. Stage 6 builds exact
critical-path coverage and Stage 7 selects and solves the resulting path space.
The authoritative
description of each (inputs, outputs, verdict exits, code locations) is
``docs/pipeline-stages.md``.  Every console banner and every ``verdict_step``
string is generated from ``STAGES`` below, so the labels cannot drift apart.
Retired stages remain gaps in the historical numbering rather than being
renumbered onto unrelated responsibilities.

The stage drivers here are stages 1-4 (parsing, anchoring, critical-branch
extraction, and constraint analysis). Stage 4 is supplied by the caller's
analyzer and global solver. Stages 5-7 live in their dedicated pipeline
modules; the transitional Stages 8-10 remain in ``selection``, ``exploration``,
and ``runner``.
"""

from __future__ import annotations

from pathlib import Path

from graph.cfg.feasibility import segment_path as _segment_path
from path.seeds import (
    build_caller_map,
    build_path_annotations,
    extract_seeds_from_bug_path,
)
from report.bridge import to_legacy
from graph.pdg.slice_mask import SliceMask
from graph.pdg.slicer import SlicerConfig, compute_slice_from_seeds
from report_frontend import ReportFrontend

from pipeline.layout import get_logger
logger = get_logger()


# ═══════════════════════════════════════════════════════════════════════════════════
# Canonical stage numbering — the single source of truth
# ═══════════════════════════════════════════════════════════════════════════════════
#
# Historical stage numbers remain stable across refactors; the authoritative
# description of each (inputs, outputs, verdict exits, code locations) is
# ``docs/pipeline-stages.md``. Every console banner and every ``verdict_step``
# string is generated from this table.
#
# Stage numbers and names are stable; the *keyword phrases* used by
# ``stage_step`` callers are too — ``tools/summarize_faiss_eval.py`` matches on
# them (e.g. ``"遍历超限"`` marks a traversal-limit UNKNOWN).
STAGES: tuple[tuple[int, str], ...] = (
    (1, "报告解析与工程装配"),
    (2, "报告锚定与执行代码提取"),
    (3, "Critical Branch Extraction"),
    (4, "Constraint sequence solve"),
    (5, "Semantic Constraint Recovery"),
    (6, "Critical Path Coverage"),
    (7, "Path Selection and Constraint Feasibility"),
    (8, "路径空间收集与压缩"),
    (9, "路径选择"),
    (10, "POC 验证与结论"),
)
_STAGE_NAMES: dict[int, str] = dict(STAGES)

# Later stages keep their historical numbers until their own refactors.


def stage_label(n: int) -> str:
    """The console/JSON label for a stage, e.g. ``Step 4 Constraint sequence solve``."""
    return f"Step {n} {_STAGE_NAMES[n]}"


def stage_step(n: int, suffix: str) -> str:
    """A ``verdict_step`` row: canonical stage prefix + a decisive suffix.

    ``suffix`` names *why* the verdict was reached and is what the eval tooling
    greps for (``tools/summarize_faiss_eval.py`` matches ``遍历超限``); keep the
    Chinese keyword phrases in it stable.
    """
    sep = "" if suffix.startswith("（") else " "
    return f"{stage_label(n)}{sep}{suffix}"


def parse_report(ref, source_root: Path, report_format: str | None = None):
    """Stage 1: parse any supported report format into the pipeline's views.

    The parsing is the frontend's (CSA HTML, SARIF — see
    ``docs/report-frontend.md``); ``report_bridge`` renders the canonical
    finding back into the ``ParsedReport``/``BugPath`` every stage below reads.
    For CSA input the rendering is byte-identical to the old parser's output, so
    this is a substitution and not a behaviour change.

    Returns ``(parsed, bug_path, loaded)``; the ``LoadedReport`` is the
    canonical model — the finding, the document it came from and the code it
    resolved — which the caller reports to the result JSON.
    """
    frontend = ReportFrontend(source_root=str(source_root), report_format=report_format)
    loaded = frontend.load(ref)
    parsed, bug_path = to_legacy(loaded)
    for warning in loaded.warnings:
        logger.warning("report frontend: %s", warning)
    logger.info(
        "Parsed report: %s | %s | %d events (%s/%s)",
        parsed.metadata.function_name,
        parsed.metadata.bug_type,
        len(parsed.path_events),
        loaded.document.format.value,
        loaded.finding.analyzer.value,
    )
    return parsed, bug_path, loaded


def infer_entry_function(sdg, parsed_report) -> str:
    """The function a finding's ``(file, line)`` lands in, per the PDG.

    A CSA report states its entry function in a ``FUNCTIONNAME`` comment; a
    CodeQL or Infer SARIF does not name it at all, and an empty entry function
    costs the pipeline two things: the CFG-cache last-resort lookup
    (:func:`_resolve_cfg_cache`, which probes for a function *name*) and the
    slice's permissive-mask fallback both go blind.

    The PDG is authoritative here rather than a heuristic: every function it
    knows carries a source file and a node set, and the function a line lands in
    is the one whose node lines *tightly* contain it.  Only used when the report
    named nothing — a CSA report's own answer is never second-guessed — and it
    returns ``""`` rather than guessing when no PDG range contains the line.
    """
    if parsed_report.metadata.function_name:
        return parsed_report.metadata.function_name
    bug_file = parsed_report.metadata.bug_file or ""
    bug_line = int(parsed_report.metadata.bug_line or 0)
    if not bug_file or not bug_line:
        return ""
    bug_name = Path(bug_file).name

    best: tuple[int, str] = (0, "")
    for fn_name, pdg in sdg.pdgs.items():
        if Path(pdg.source_file or "").name != bug_name:
            continue
        lines = [n.source_line for n in pdg.nodes.values() if n.source_line]
        if not lines:
            continue
        lo, hi = min(lines), max(lines)
        if not (lo <= bug_line <= hi):
            continue
        # Tightest containing range wins: an out-of-line definition and its
        # in-class declaration both "contain" the line otherwise.
        span = hi - lo
        if not best[1] or span < best[0]:
            best = (span, fn_name)
    if best[1]:
        logger.info(
            "report names no entry function — using %s (PDG range for %s:%d)",
            best[1], bug_name, bug_line,
        )
    return best[1]


_infer_entry_function = infer_entry_function


def segment_path(parsed, sdg=None, source_root=None):
    segments = _segment_path(parsed, sdg=sdg, source_root=source_root)
    logger.info("Segmented into %d segment(s)", len(segments))
    for s in segments:
        logger.info("  Seg %d: L%d-L%d (%s) | postcond: %s",
                    s.segment_index, s.line_start, s.line_end,
                    s.function_name, s.format_postcondition())
    return segments


def build_slice_mask(sdg, parsed_report, bug_path, source_root: Path,
                     with_slice_result: bool = False, file_index=None):
    """Build SliceMask from PDG backward slicing.

    Returns the ``SliceMask``; when ``with_slice_result=True`` returns
    ``(mask, slice_result)`` so callers can read the slice's ``truncated`` flag.

    ``file_index`` is the optional ``SDG.build_file_index()`` map; passing it in
    avoids re-scanning all 24K functions per path event.
    """
    logger.info("Building SliceMask from PDG ...")

    seeds = extract_seeds_from_bug_path(
        bug_path, sdg,
        source_root=str(source_root),
        fallback_trigger_fn=parsed_report.metadata.function_name,
        fallback_trigger_line=parsed_report.metadata.bug_line,
    )

    if not seeds:
        logger.warning("No seeds extracted — using permissive mask")
        mask = _permissive_mask(sdg, parsed_report.metadata.function_name)
        return (mask, None) if with_slice_result else mask

    annotations = build_path_annotations(
        bug_path, sdg, source_root=str(source_root), file_index=file_index,
    )
    caller_map = build_caller_map(bug_path, sdg, entry_fn=parsed_report.metadata.function_name)
    slicer_cfg = SlicerConfig(max_depth=10)
    slice_result = compute_slice_from_seeds(
        sdg, seeds, slicer_cfg,
        annotations=annotations,
        caller_map=caller_map,
    )

    if not slice_result.nodes:
        logger.warning("Slice produced 0 nodes — using permissive mask")
        mask = _permissive_mask(sdg, parsed_report.metadata.function_name)
        return (mask, slice_result) if with_slice_result else mask

    mask = SliceMask.from_slice_result(slice_result, sdg)
    logger.info("SliceMask: %d functions, %d PDG nodes",
                len(mask.pdg_retained_nodes),
                sum(len(v) for v in mask.pdg_retained_nodes.values()))
    return (mask, slice_result) if with_slice_result else mask


def _permissive_mask(sdg, entry_fn_name: str = "") -> SliceMask:
    for name, pdg in sdg.pdgs.items():
        if entry_fn_name and entry_fn_name in name:
            return SliceMask(
                pdg_retained_nodes={entry_fn_name: set(pdg.nodes.keys())},
            )
    if sdg.pdgs:
        first = next(iter(sdg.pdgs.values()))
        return SliceMask(
            pdg_retained_nodes={first.function_name: set(first.nodes.keys())},
        )
    return SliceMask()
