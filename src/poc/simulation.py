"""TP verification via LLM simulated execution of a generated test case.

After the pipeline judges a report TP and the verification stage produces a
POC test case, this module asks the LLM to *simulate executing* the test case
with its concrete inputs and decide whether it actually triggers the flagged
bug.  When the simulated run reports "not triggered", a feedback loop refines
the POC (correcting inputs/preconditions based on the blocking reason) and
re-simulates, up to ``max_rounds``.

The LLM must ALSO verify **path conformance** step by step: the ordered CSA
report path events are fed in, and the LLM pairs each step's expected result
with what the POC's execution actually produces there.  A POC that reaches a
crash through a state the report's own path never assumes (a *hallucinated*
test case — wrong path, right crash) is non-conforming; it is rejected as a TP
and regenerated with the mismatched steps as feedback, never accepted and never
flipped to FP.

The result does not flip the TP verdict (by design — see the ``UNVERIFIED``
status) but records per-round simulation traces as evidence of how confident
the TP classification is.

Reuses the host :class:`FPAnalyzer` for LLM plumbing (``_call_llm``,
``_parse_json_response``, ``_extract_code``,
``_format_selected_branch_blueprint``) so behaviour stays consistent with the
rest of the pipeline.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from report.models import code_model_of
from common.protocols import SimulationAnalyzer
from validation.report_consistency import evaluate_control_direction_conflicts
from report.provenance import report_path_literal_trigger
from prompts.templates import (
    MEMORY_LEAK_SIMULATION_RULES,
    REPORT_CONTRADICTION_PROMPT,
    REPORT_CONTRADICTION_SYSTEM_PROMPT,
    SIMULATION_PROMPT,
    SIMULATION_REFINE_PROMPT,
    SIMULATION_REFINE_SYSTEM_PROMPT,
    SIMULATION_SYSTEM_PROMPT,
)

# Completion budget for the simulation / refinement calls.  The simulation prompt asks for a
# per-step path-conformance record for EVERY report path step plus a critical-node audit, so its
# JSON reply is the longest in the pipeline: on read_index-484 it was cut off mid-string at
# ~12.2k chars (the 4096-token default) in 5 of 8 rounds.  The strict parse then failed, the regex
# fallback dropped `path_conformance` entirely, and its default `path_conformance_ok=True` let a
# truncated `"triggered": true` be accepted as a TP.  Pinned explicitly (rather than inheriting
# the FPAnalyzer default) so a future change to that default cannot silently re-truncate the
# pipeline's longest reply.
_SIMULATION_MAX_TOKENS = 16384

# Bug types that describe a memory / resource leak.  Unlike CSA's exact ``"Memory leak"`` string
# (matched by path_analyzer._is_memory_leak), this set covers the leak aliases CSA emits, so those
# reports get leak-specific simulation semantics instead of the null-deref rules.
_LEAK_BUG_TYPES = {
    "memory leak",
    "potential memory leak",
    "potential leak of memory",
    "memory never released",
    "leak of memory",
    "leak",
    "resource leak",
    "cwe-401",
}


def _is_leak_type(bug_type) -> bool:
    """Whether *bug_type* denotes a memory/resource leak (fuzzy match)."""
    if not bug_type:
        return False
    t = str(bug_type).strip().lower()
    return t in _LEAK_BUG_TYPES or any(a in t for a in ("leak", "never released", "cwe-401"))


def _chain_bool(lc: dict, key: str, default: bool = False) -> bool:
    v = lc.get(key)
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return default


def _normalize_leak_chain(raw) -> dict | None:
    """Coerce an LLM-emitted ``leak_chain`` dict into a normalized form with sane bool defaults.

    Returns ``None`` for non-dicts (non-leak reports, or the LLM left it null).  Unknown/missing
    keys keep their semantic default (conservative: no fire, no free, no owner) rather than being
    treated as decisive evidence.
    """
    if not isinstance(raw, dict):
        return None
    store = raw.get("wellformed_continuation_stores_to")
    if isinstance(store, str):
        store = store.strip().lower()
        if store not in ("return", "owner"):
            store = None
    abandon = raw.get("abandon_path")
    if isinstance(abandon, str):
        abandon = abandon.strip().lower()
        if abandon not in (
            "exception_after_alloc",
            "manual_no_free_early_return",
            "downstream_allocation_failure",
        ):
            abandon = None
    trigger_kind = raw.get("trigger_kind")
    if isinstance(trigger_kind, str):
        trigger_kind = trigger_kind.strip().lower()
        if trigger_kind not in ("resource_exhaustion", "ordinary_control_flow"):
            trigger_kind = None
    return {
        "alloc_line": raw.get("alloc_line"),
        "alloc_expr": str(raw.get("alloc_expr") or ""),
        "wellformed_continuation_stores_to": store,
        "freed_on_any_path": _chain_bool(raw, "freed_on_any_path"),
        "abandon_path": abandon,
        "requires_broken_input": _chain_bool(raw, "requires_broken_input"),
        "leak_fires_on_wellformed": _chain_bool(raw, "leak_fires_on_wellformed"),
        "allocation_succeeded": _chain_bool(raw, "allocation_succeeded"),
        "downstream_failure": _chain_bool(raw, "downstream_failure"),
        "downstream_failure_operation": str(
            raw.get("downstream_failure_operation") or ""
        ),
        "allocated_object_unowned_at_exit": _chain_bool(
            raw, "allocated_object_unowned_at_exit"
        ),
        "trigger_kind": trigger_kind,
    }

def _expand_sparse_audit(data: dict, steps: list[dict]):
    """Expand the SPARSE step audit into the full per-step ``path_conformance``.

    The simulation prompt used to ask for one 5-key record per report path step
    (``{step, report_expectation, poc_result, satisfied, note}``).  On a 92-step
    report that reply was 12,482 chars, of which 61% was JSON scaffolding (five
    long key names + indentation, 92 times over) and another 17% echoed back the
    step text the prompt itself had just supplied — 78% of the step audit, and
    the step audit was 78% of the whole reply, carrying *no* information in a
    conforming round (92/92 satisfied).  The model now reports sparsely:

        "steps_checked": 92,      # how many numbered steps it walked
        "path_mismatches": [{"step": 47, "poc_result": …, "why": …}]  # only the rest

    and this rebuilds the full record list, so every downstream consumer
    (``_format_conformance_mismatches``, the console audit, the result JSON)
    keeps reading the same shape.  Everything the model does not list is taken
    as satisfied, which is what makes the conforming round nearly free.

    Two earlier aggregates were tried and dropped, both for the same reason —
    they turned a formatting slip into a lost round:

    * a per-step BIT STRING (``"1111…"``): deepseek emitted 90 bits for 92 steps
      while reporting ``steps_checked=92`` (rightly discarding a decisive round
      and flipping read_index-484-1 from TP to UNKNOWN);
    * a satisfied COUNT: on read_index-484-2 the model wrote
      ``steps_satisfied: 0`` next to only 11 mismatch rows for 110 steps —
      it meant "the path as a whole is not reproduced", not "11 of 110 steps
      hold", and the arithmetic check rejected the round.

    ``steps_checked`` is the one claim left (it must equal the step count, so a
    model that audited only part of the list is caught), and the mismatch LIST
    is the audit of record.  A ``steps_satisfied`` field is tolerated and
    ignored if the model volunteers one.

    Returns ``(records, ok, degraded)``:

    * ``records is None``  — the reply carried no sparse audit at all (a legacy
      reply uses the explicit ``path_conformance`` array instead).
    * ``ok``               — no mismatches, i.e. every step conforms.
    * ``degraded``         — a sparse audit was present but unusable
      (``steps_checked`` ≠ the step count, a mismatch index out of range or
      duplicated).  Such a round carries no evidence about the POC's path and
      must not certify a TP, exactly like a truncated reply: it regenerates
      instead.
    """
    if "path_mismatches" not in data:
        return None, None, False

    def _unusable(reason: str):
        # Logged loudly: an unusable audit costs a regeneration round exactly
        # like a truncated reply, so its cause must be visible in the run log.
        logger.warning(
            "Simulation: sparse step audit unusable (%s) — steps_checked=%r "
            "path_mismatches=%r for %d step(s)",
            reason, data.get("steps_checked"), data.get("path_mismatches"),
            len(steps),
        )
        return None, None, True

    def _as_int(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    # The one claim the reply must get right: it walked every rendered step.
    checked_n = _as_int(data.get("steps_checked"))
    if checked_n != len(steps):
        return _unusable("steps_checked ≠ the number of steps rendered")
    mismatches: dict[int, dict] = {}
    for m in data.get("path_mismatches") or []:
        if not isinstance(m, dict):
            continue
        idx = _as_int(m.get("step"))
        if idx is None or not (1 <= idx <= len(steps)):
            return _unusable(f"mismatch row with an out-of-range step {m.get('step')!r}")
        if idx in mismatches:
            return _unusable(f"duplicate mismatch row for step {idx}")
        mismatches[idx] = m
    if not mismatches and data.get("path_conformance_ok") is False:
        # "The POC contradicts the report" with nothing to point at: the round
        # has no actionable evidence to regenerate from, so treat it as an
        # unusable audit rather than an empty mismatch list.
        return _unusable("non-conforming verdict with no mismatch row")
    records = []
    for i in range(1, len(steps) + 1):
        rec: dict = {"step": i, "satisfied": i not in mismatches}
        text = steps[i - 1].get("text")
        if text:
            rec["report_expectation"] = text
        if i in mismatches:
            m = mismatches[i]
            rec["poc_result"] = str(m.get("poc_result") or "")
            why = m.get("why") or m.get("note")
            if why:
                rec["note"] = str(why)
        records.append(rec)
    return records, not mismatches, False


def _expand_selected_path_audit(data: dict, selected_steps: list[dict]):
    """Validate the sparse audit of the path selector's internal controls."""
    if not selected_steps:
        return [], True, False
    checked = data.get("selected_branches_checked")
    try:
        checked_n = int(checked)
    except (TypeError, ValueError):
        checked_n = None
    if "selected_path_mismatches" not in data:
        return [], False, True
    raw_mismatches = data.get("selected_path_mismatches") or []
    if checked_n != len(selected_steps) or not isinstance(raw_mismatches, list):
        return [], False, True
    mismatches: dict[int, dict] = {}
    for item in raw_mismatches:
        if not isinstance(item, dict):
            return [], False, True
        try:
            index = int(item.get("branch"))
        except (TypeError, ValueError):
            return [], False, True
        if not 1 <= index <= len(selected_steps) or index in mismatches:
            return [], False, True
        mismatches[index] = item
    if not mismatches and data.get("selected_path_conformance_ok") is False:
        return [], False, True
    records = []
    for index, step in enumerate(selected_steps, 1):
        record = {
            "branch": index,
            "segment": step.get("segment"),
            "function": step.get("function"),
            "line": step.get("line"),
            "condition": step.get("condition"),
            "expected_branch_taken": step.get("branch_taken"),
            "satisfied": index not in mismatches,
        }
        mismatch = mismatches.get(index)
        if mismatch is not None:
            record["poc_result"] = str(mismatch.get("poc_result") or "")
            why = mismatch.get("why") or mismatch.get("note")
            if why:
                record["note"] = str(why)
        records.append(record)
    return records, not mismatches, False


logger = logging.getLogger(__name__)
_MACRO_CACHE: dict[str, dict[str, str]] = {}


@dataclass
class SimulationResult:
    """Structured outcome of one LLM simulated execution of a test case.

    The audit of the CSA report path lives in two fields: ``path_conformance``
    (one record per ordered path step, the step audit of record) and
    ``csa_contradiction`` (the report's own claims being mutually impossible),
    with ``fp_likelihood``/``reason`` carrying the overall judgement — so an FP
    misclassified as TP can be explained precisely.
    """

    triggered: bool
    reason: str
    trace: list[str] = field(default_factory=list)
    blocking_reason: str | None = None
    suggested_input_change: str | None = None
    csa_contradiction: str | None = None
    contradiction_basis: str | None = None
    contradiction_events: list[int] = field(default_factory=list)
    fp_likelihood: str | None = None
    # Test-case correctness audit (the POC is NOT compiled by a real toolchain;
    # the LLM verifies it before/while simulating).
    test_case_correct: bool = True
    test_case_issues: list[str] = field(default_factory=list)
    # Step-by-step PATH-CONFORMANCE audit: one record per ordered CSA report
    # path step, pairing the report's expected result with what the POC's
    # simulated execution actually produced there.  ``path_conformance_ok`` is
    # false when ANY step does not match — i.e. the POC reaches its state via a
    # path the report does not describe (a hallucinated test case), so its
    # "trigger" cannot be trusted as reproducing the reported bug.
    #
    # On the wire this list is SPARSE: the prompt asks for a `steps_checked`
    # count plus a `path_mismatches` row per unsatisfied step (see
    # `_expand_sparse_audit`), which fills this list in `from_dict`.  Keep
    # the expanded shape — it is what the console audit, `_format_conformance_
    # mismatches` and the result JSON consume.
    path_conformance: list[dict] = field(default_factory=list)
    path_conformance_ok: bool = True
    # The CSA audit does not cover branches introduced by the selector inside
    # callees.  This second sparse audit checks the exact internal controls the
    # selected path claims were taken.
    selected_path_conformance: list[dict] = field(default_factory=list)
    selected_path_conformance_ok: bool = True
    selected_path_audit_degraded: bool = False
    # True when this round's reply could not be parsed as JSON and was salvaged
    # (truncation repair) or read by the regex fallback — or when its sparse
    # step audit was unusable (a `steps_checked` that disagrees with the
    # rendered step count, self-contradicting mismatch rows, or no step
    # evidence at all).  Either way the ``path_conformance`` audit is
    # missing/partial, so ``path_conformance_ok`` carries no evidence and the
    # round cannot certify a TP.
    parse_degraded: bool = False
    # Memory-leak evidence chain, filled ONLY for memory-leak reports (see
    # MEMORY_LEAK_SIMULATION_RULES).  Lets the verifier reach a decisive leak verdict instead of
    # getting stuck in a "reachable the allocation but never fires" refine limbo.
    leak_chain: dict | None = None
    # Provenance of the bug-triggering value on THIS test case:
    # "real_caller" | "report_path_argument" | "api_return" | "member_state"
    # | "poc_argument" | "unknown".
    # `poc_argument` means the value can only come from the test case's own
    # literal/local/declaration — there is no real caller that supplies it.  A
    # round that says `triggered=true` AND `poc_argument` is self-contradictory
    # ("the bug fires" + "nothing but my own test could produce the trigger"),
    # and the trigger is an artifact of the POC, so it is overridden to FP —
    # this is the deterministic half of the "POC manufactures the precondition"
    # guard (the other half is the entry-state gate in `entry_state.py`).
    bug_value_source: str | None = None
    bug_value_provenance: dict | None = None

    @classmethod
    def from_dict(
        cls,
        data: dict,
        steps: list[dict] | None = None,
        selected_steps: list[dict] | None = None,
    ) -> "SimulationResult":
        """*steps*: the numbered CSA path steps the prompt rendered (see
        ``SimulationVerifier._csa_step_rows``) — needed to expand the sparse
        audit and to fill each record's ``report_expectation``."""
        steps = steps or []
        conform = data.get("path_conformance") or []
        conform = [c for c in conform if isinstance(c, dict)]
        degraded = False
        sparse = None
        if not conform:
            # Sparse audit (the prompt's format).  A legacy reply that still
            # carries the explicit array above takes precedence — it is the
            # richer evidence and needs no expansion.
            sparse, sparse_ok, degraded = _expand_sparse_audit(data, steps)
            if sparse is not None:
                conform = sparse
        if sparse is None and not conform and not degraded:
            # Neither the sparse audit nor the array is present: the reply
            # carries no step evidence at all, so the conformance gate below
            # must not read the defaulted `path_conformance_ok=True` as proof.
            # (This is the hole a truncated-and-regex-parsed reply fell into.)
            degraded = True
            logger.warning(
                "Simulation: reply carries NO step audit for %d step(s) "
                "(steps_checked=%r steps_satisfied=%r path_mismatches=%r "
                "path_conformance=%r); treating the round as non-conforming.",
                len(steps), data.get("steps_checked"), data.get("steps_satisfied"),
                data.get("path_mismatches"), data.get("path_conformance"),
            )
        # Robustness: if the LLM listed per-step mismatches but forgot the
        # aggregate bool, infer it from the list (any unsatisfied step ⇒ not ok).
        ok_raw = data.get("path_conformance_ok", None)
        if ok_raw is None:
            conform_ok = all(bool(c.get("satisfied", True)) for c in conform) if conform else True
        else:
            conform_ok = bool(ok_raw)
        if any(not bool(c.get("satisfied", True)) for c in conform):
            conform_ok = False
        if sparse is not None and sparse_ok is False:
            # The mismatch LIST is the audit of record: a non-empty list means
            # non-conforming even if the model also wrote
            # `path_conformance_ok: true`.
            conform_ok = False
        if degraded:
            conform_ok = False
        selected_conformance, selected_ok, selected_degraded = (
            _expand_selected_path_audit(data, selected_steps or [])
        )
        contradiction_basis = data.get("contradiction_basis")
        if isinstance(contradiction_basis, str):
            contradiction_basis = contradiction_basis.strip().lower()
            if contradiction_basis not in ("report_only", "poc_path"):
                contradiction_basis = None
        else:
            contradiction_basis = None
        return cls(
            triggered=bool(data.get("triggered", False)),
            reason=str(data.get("reason", "")),
            trace=[str(t) for t in (data.get("trace") or [])],
            blocking_reason=data.get("blocking_reason"),
            suggested_input_change=data.get("suggested_input_change"),
            csa_contradiction=data.get("csa_contradiction"),
            contradiction_basis=contradiction_basis,
            contradiction_events=[
                int(value)
                for value in (data.get("contradiction_events") or [])
                if isinstance(value, (int, str))
                and str(value).strip().isdigit()
            ],
            fp_likelihood=data.get("fp_likelihood"),
            test_case_correct=bool(data.get("test_case_correct", True)),
            test_case_issues=[
                str(t) for t in (data.get("test_case_issues") or [])
            ],
            path_conformance=conform,
            path_conformance_ok=conform_ok,
            selected_path_conformance=selected_conformance,
            selected_path_conformance_ok=selected_ok,
            selected_path_audit_degraded=selected_degraded,
            parse_degraded=degraded,
            leak_chain=_normalize_leak_chain(data.get("leak_chain")),
            bug_value_source=(
                str(data["bug_value_source"]).strip().lower()
                if isinstance(data.get("bug_value_source"), str)
                and str(data["bug_value_source"]).strip()
                else None
            ),
        )


def _step_source_line(
    file_path, line, bug_file: str, snippets: dict, model,
) -> str | None:
    """The source text of one report step, keyed by **(file, line)**.

    The bug file's own embedded window is preferred for its own steps — it is
    the revision the analyzer ran on.  Any other step is read from *its* file
    through the code model, never from the bug file's window at that line
    number: two files routinely share a line, and the audit reads this text as
    the step's code.
    """
    if not line:
        return None
    try:
        n = int(line)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    in_bug_file = (not file_path) or str(file_path) == bug_file
    if not in_bug_file and file_path and bug_file and model is not None:
        a = model.resolve(str(file_path)).local
        b = model.resolve(bug_file).local
        in_bug_file = bool(a and b and a == b)
    if in_bug_file:
        code = snippets.get(n)
        if code:
            return code
    if model is not None and file_path:
        return model.snippet(str(file_path), n, radius=0).get(n) or None
    return None


class SimulationVerifier:
    """Generate-free TP validation: LLM simulates a POC, with a refine loop."""

    def __init__(self, analyzer: SimulationAnalyzer) -> None:
        """*analyzer*: the :class:`FPAnalyzer` instance running the pipeline."""
        self._analyzer = analyzer

    # ── prompt helpers ──────────────────────────────────────────────────────

    def _bug_info(self, analysis) -> dict:
        md = analysis.parsed_report.metadata
        return {
            "bug_type": md.bug_type,
            "bug_file": md.bug_file,
            "bug_line": md.bug_line,
            "bug_function": md.function_name,
            "project": self._analyzer.project_name or "target project",
        }

    def _source_context(self, analysis) -> str:
        try:
            return self._analyzer.extract_source_context(
                analysis.parsed_report, max_lines=60,
            )
        except Exception as e:  # noqa: BLE001 — best-effort source context
            logger.warning("Simulation: source-context extraction failed: %s", e)
            return "(source context unavailable)"

    def _csa_step_rows(self, analysis) -> list[dict]:
        """The ordered CSA report path steps as numbered rows.

        Single source of truth for step numbering: the rendered prompt block
        numbers these 1..N, and the reply's ``path_mismatches`` rows are indexed
        by *that* numbering (``row["step"] == n`` ⇔ ``rows[n-1]``), as is
        ``steps_checked``.  Rendering and audit expansion must never number the
        steps independently — an off-by-one here would silently attribute a
        mismatch to the wrong step.

        Source of truth: ``parsed_report.path_events`` (ordered by path_number,
        already populated by the HTML parser).  Each row carries the report's
        claimed event kind / branch decision / description, plus the source line
        snippet when available.
        """
        pr = getattr(analysis, "parsed_report", None)
        events = getattr(pr, "path_events", None) if pr else None
        if not events:
            return []
        snippets = getattr(pr, "source_snippets", {}) or {}
        # ``source_snippets`` is the **bug file's** window.  Looking a foreign
        # step's line up in it by line number alone showed that step another
        # file's text at the same line — the cross-section bleed, and a
        # particularly bad one here: this block is the prompt's account of the
        # reported path, so a step that reads as the wrong code is a step the
        # LLM audits against the wrong evidence.
        model = code_model_of(pr, getattr(self._analyzer, "_source_root", None))
        bug_file = (getattr(getattr(pr, "metadata", None), "bug_file", "") or "")
        rows: list[dict] = []
        for i, ev in enumerate(events, 1):
            kind = (ev.get("event_kind") or "event")
            desc = " ".join((ev.get("description") or "").split())
            ln = ev.get("line_number")
            bc = ev.get("branch_condition")
            tag = ""
            if kind == "control":
                if bc is True:
                    tag = " [branch: TRUE]"
                elif bc is False:
                    tag = " [branch: FALSE]"
                else:
                    tag = " [branch]"
            elif kind == "report":
                tag = " [BUG REPORTED HERE]"
            loc = f"L{ln} " if ln else ""
            snip = ""
            code = _step_source_line(
                ev.get("file_path"), ln, bug_file, snippets, model,
            )
            if code:
                snip = f"  `{' '.join(code.split())[:120]}`"
            rows.append({"step": i, "text": f"[{kind}]{tag} {loc}{desc}{snip}"})
        return rows

    def _csa_path_steps(self, analysis) -> str:
        """Render the numbered step list the LLM walks (see ``_csa_step_rows``)."""
        rows = self._csa_step_rows(analysis)
        if not rows:
            return "(no ordered CSA path events available in the report)"
        return "\n".join(f"{r['step']}. {r['text']}" for r in rows)

    @staticmethod
    def _selected_control_rows(selected_branches) -> list[dict]:
        """Flatten selected control decisions; call sentinels become context."""
        rows: list[dict] = []
        seen: set[tuple] = set()
        for selection in selected_branches or []:
            if not isinstance(selection, dict):
                continue
            segment = selection.get("segment_index")
            for decision in selection.get("branch_decisions") or []:
                if not isinstance(decision, dict):
                    continue
                kind = str(decision.get("kind") or "").strip().lower()
                condition = str(
                    decision.get(
                        "condition_expr",
                        decision.get("condition", ""),
                    )
                    or ""
                )
                if not kind:
                    kind = "call" if condition.lstrip().startswith("→") else "control"
                if kind == "call":
                    continue
                line = int(
                    decision.get("source_line", decision.get("line", 0)) or 0
                )
                taken = decision.get("branch_taken")
                if not isinstance(taken, bool):
                    branch = str(decision.get("branch") or "").lower()
                    taken = branch == "true" if branch in ("true", "false") else None
                function = str(
                    decision.get("function_name")
                    or selection.get("function")
                    or ""
                )
                source_file = str(
                    decision.get("file")
                    or selection.get("file")
                    or ""
                )
                key = (segment, line, condition, taken, function, source_file)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    "segment": segment,
                    "line": line,
                    "condition": condition or "(condition unavailable)",
                    "branch_taken": taken,
                    "function": function,
                    "file": source_file,
                })
        return rows

    @staticmethod
    def _render_selected_control_rows(rows: list[dict]) -> str:
        if not rows:
            return "(no additional internal control branches were selected)"
        rendered = []
        for index, row in enumerate(rows, 1):
            direction = (
                "TRUE" if row["branch_taken"] is True
                else "FALSE" if row["branch_taken"] is False
                else "UNKNOWN"
            )
            rendered.append(
                f"{index}. segment {row['segment']}, "
                f"{row.get('function') or 'unknown function'} L{row['line']}: "
                f"`{row['condition']}` -> {direction}"
            )
        return "\n".join(rendered)

    def _audit_report_contradiction(self, analysis) -> dict:
        """Audit the report in isolation, without any generated POC state."""
        parsed = analysis.parsed_report
        deterministic = evaluate_control_direction_conflicts(
            parsed, getattr(analysis, "source_root", None),
        )
        if deterministic:
            first = deterministic[0]
            events = sorted({
                number
                for item in deterministic
                for number in item["supporting_events"]
            })
            return {
                "report_contradictory": True,
                "contradiction_events": events,
                "reason": (
                    f"Report control event at L{first['line']} claims "
                    f"{first['reported_branch_taken']}, but report-fixed values "
                    f"and source definitions derive "
                    f"{first['derived_branch_taken']} from "
                    f"{first['condition']!r}."
                ),
            }
        try:
            callee_sources = self._analyzer.extract_callee_sources_for_prompt(
                parsed,
            ) or "(none)"
        except Exception:  # noqa: BLE001 - source context is advisory
            callee_sources = "(none)"
        event_sources = self._path_source_windows(doc=analysis)
        prompt = REPORT_CONTRADICTION_PROMPT.format(
            bug_type=parsed.metadata.bug_type,
            bug_file=parsed.metadata.bug_file,
            bug_line=parsed.metadata.bug_line,
            bug_function=parsed.metadata.function_name,
            csa_path_steps=self._csa_path_steps(analysis),
            source_context=self._source_context(analysis),
            callee_sources=callee_sources,
            event_sources=event_sources,
            macro_definitions=self._referenced_macros(
                analysis,
                "\n".join((
                    event_sources,
                    callee_sources,
                    self._csa_path_steps(analysis),
                )),
            ),
        )
        try:
            raw = self._analyzer.call_llm(
                REPORT_CONTRADICTION_SYSTEM_PROMPT,
                prompt,
                max_tokens=_SIMULATION_MAX_TOKENS,
            )
            data = self._analyzer.parse_json_response(
                raw, "report_contradiction",
            )
        except Exception as exc:  # noqa: BLE001 - audit failure is not FP proof
            logger.warning("Report contradiction audit failed: %s", exc)
            return {
                "report_contradictory": False,
                "contradiction_events": [],
                "reason": f"audit unavailable: {exc}",
            }
        events = [
            int(value)
            for value in (data.get("contradiction_events") or [])
            if isinstance(value, (int, str))
            and str(value).strip().isdigit()
        ]
        return {
            "report_contradictory": (
                bool(data.get("report_contradictory")) and len(set(events)) >= 2
            ),
            "contradiction_events": sorted(set(events)),
            "reason": str(data.get("reason") or "").strip(),
        }

    @staticmethod
    def _path_source_windows(doc) -> str:
        """Render merged source windows around every reported path event."""
        parsed = doc.parsed_report
        events = getattr(parsed, "path_events", None) or []
        model = code_model_of(parsed, doc.source_root)
        by_file: dict[Path, set[int]] = {}
        bug_file = getattr(parsed.metadata, "bug_file", "") or ""
        for event in events:
            line = int(event.get("line_number") or 0)
            if line <= 0:
                continue
            raw_file = event.get("file_path") or bug_file
            local = model.resolve(str(raw_file)).local if raw_file else None
            if local is None and bug_file:
                local = model.resolve(str(bug_file)).local
            if local is not None:
                by_file.setdefault(Path(local), set()).add(line)

        blocks: list[str] = []
        remaining = 240
        for path, lines in sorted(by_file.items(), key=lambda item: str(item[0])):
            source = model.lines(path)
            if not source:
                continue
            ranges: list[list[int]] = []
            for line in sorted(lines):
                lo = max(1, line - 3)
                hi = min(len(source), line + 5)
                if ranges and lo <= ranges[-1][1] + 1:
                    ranges[-1][1] = max(ranges[-1][1], hi)
                else:
                    ranges.append([lo, hi])
            rendered = [f"--- {path} ---"]
            for lo, hi in ranges:
                if remaining <= 0:
                    break
                take = min(hi - lo + 1, remaining)
                rendered.extend(
                    f"{number:>6}: {source[number - 1]}"
                    for number in range(lo, lo + take)
                )
                remaining -= take
            blocks.append("\n".join(rendered))
            if remaining <= 0:
                break
        return "\n\n".join(blocks) or "(source windows unavailable)"

    @staticmethod
    def _referenced_macros(doc, context: str) -> str:
        """Return source definitions for referenced function-like/object macros."""
        root_text = str(getattr(doc, "source_root", "") or "")
        if not root_text:
            return "(source root unavailable)"
        root = Path(root_text)
        if not root.is_dir():
            return "(source root unavailable)"
        definitions = _MACRO_CACHE.get(root_text)
        if definitions is None:
            definitions = {}
            define_re = re.compile(
                r"^\s*#\s*define\s+([A-Za-z_]\w*)"
                r"(?:\([^)]*\))?\s+(.+?)\s*$"
            )
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix not in {
                    ".h", ".hh", ".hpp", ".hxx", ".c", ".cc", ".cpp", ".cxx",
                }:
                    continue
                try:
                    lines = path.read_text(
                        encoding="utf-8", errors="replace",
                    ).splitlines()
                except OSError:
                    continue
                for line in lines:
                    match = define_re.match(line)
                    if match:
                        definitions.setdefault(
                            match.group(1),
                            f"#define {match.group(1)} {match.group(2)}",
                        )
            _MACRO_CACHE[root_text] = definitions

        referenced = {
            match.group(1)
            for match in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", context)
        }
        referenced.update(
            match.group(0)
            for match in re.finditer(r"\b[A-Z][A-Z0-9_]{2,}\b", context)
        )
        selected = sorted(
            text for name, text in definitions.items() if name in referenced
        )
        return "\n".join(selected) or "(none referenced)"

    @staticmethod
    def _format_conformance_mismatches(sim: "SimulationResult") -> str:
        """Render the steps where the POC's execution did NOT reproduce the
        report's expected result, for feedback into the refinement prompt."""
        rows = [
            c for c in (getattr(sim, "path_conformance", None) or [])
            if not bool(c.get("satisfied", True))
        ]
        if not rows:
            if getattr(sim, "parse_degraded", False):
                return (
                    "(no step audit available — the simulation reply was "
                    "truncated at the token limit or unparsable, or its "
                    "`steps_checked` did not match the number of steps, so no "
                    "step evidence survives; re-emit the COMPLETE JSON object "
                    "with `steps_checked` equal to the last step number and a "
                    "`path_mismatches` row for every step that does not conform)"
                )
            return "(none reported)"
        out = []
        for c in rows:
            out.append(
                f"- step {c.get('step', '?')}: report expects → "
                f"{c.get('report_expectation', '?')} | POC produces → "
                f"{c.get('poc_result', '?')}"
                + (f" | note: {c.get('note')}" if c.get("note") else "")
            )
        return "\n".join(out)

    @staticmethod
    def _format_selected_path_mismatches(sim: "SimulationResult") -> str:
        rows = [
            item for item in (getattr(sim, "selected_path_conformance", None) or [])
            if not bool(item.get("satisfied", True))
        ]
        if not rows:
            if getattr(sim, "selected_path_audit_degraded", False):
                return (
                    "(selected internal-branch audit unavailable or incomplete; "
                    "re-emit `selected_branches_checked`, "
                    "`selected_path_mismatches`, and "
                    "`selected_path_conformance_ok`)"
                )
            return "(none reported)"
        return "\n".join(
            f"- branch {item.get('branch', '?')}: segment "
            f"{item.get('segment', '?')} L{item.get('line', '?')} "
            f"`{item.get('condition', '?')}` expects branch "
            f"{item.get('expected_branch_taken')} | POC produces -> "
            f"{item.get('poc_result', '?')}"
            + (f" | note: {item.get('note')}" if item.get("note") else "")
            for item in rows
        )

    @classmethod
    def _format_all_conformance_mismatches(cls, sim: "SimulationResult") -> str:
        return (
            "CSA report path:\n"
            + cls._format_conformance_mismatches(sim)
            + "\nSelected internal controls:\n"
            + cls._format_selected_path_mismatches(sim)
        )

    def _preconditions_str(self, completed) -> str:
        if completed is None:
            return "(none)"
        lines = []
        if getattr(completed, "preconditions", None):
            lines += [f"  - {p}" for p in completed.preconditions]
        if getattr(completed, "concretized_values", None):
            lines += [
                f"  - {k} = {v}"
                for k, v in completed.concretized_values.items()
            ]
        summary = getattr(completed, "final_path_summary", "")
        if summary:
            lines.insert(0, summary)
        return "\n".join(lines) if lines else "(none)"

    # ── simulation ──────────────────────────────────────────────────────────

    def simulate_execution(self, poc_code, completed, analysis,
                           selected_branches=None,
                           generator_note: str = "") -> SimulationResult:
        """Ask the LLM to simulate executing *poc_code* and report whether the
        flagged bug triggers.  Returns a :class:`SimulationResult`.

        *generator_note*: the POC generator's own `POC_UNREACHABLE:` claim (see
        ``prompts.POC_GENERATION_PROMPT`` rule 9), if it made one.  It is passed
        as a CLAIM TO ADJUDICATE, never as a conclusion — otherwise the
        generator could decide the verdict by asserting unreachability.
        """
        info = self._bug_info(analysis)
        system_prompt = SIMULATION_SYSTEM_PROMPT.format(**info)
        step_rows = self._csa_step_rows(analysis)
        csa_path_steps = (
            "\n".join(f"{r['step']}. {r['text']}" for r in step_rows)
            if step_rows
            else "(no ordered CSA path events available in the report)"
        )
        selected_steps = self._selected_control_rows(selected_branches)
        selected_branch_steps = self._render_selected_control_rows(selected_steps)
        user_prompt = SIMULATION_PROMPT.format(
            bug_type=info["bug_type"],
            bug_file=info["bug_file"],
            bug_line=info["bug_line"],
            bug_function=info["bug_function"],
            completed_path_summary=self._preconditions_str(completed),
            preconditions=self._preconditions_str(completed),
            csa_path_steps=csa_path_steps,
            selected_branch_steps=selected_branch_steps,
            poc_code=poc_code,
            source_context=self._source_context(analysis),
        )
        # REAL bodies of the functions the reported path calls into.  The
        # default context is the bug file only, so a callee in a
        # *differently named* file was invisible here — which is how a report
        # claiming an unwritten output parameter survived the audit (the write
        # that refutes it lived in another file).  Advisory: an unresolvable
        # callee yields no block, and the audit rules below decide.
        callee_sources = self._analyzer.extract_callee_sources_for_prompt(
            getattr(analysis, "parsed_report", None)
        )
        if callee_sources:
            user_prompt += (
                "\n\n## Source of the Functions the Reported Path Calls Into\n"
                "These are the REAL bodies of the callees named by the report's "
                "`Calling '…'` steps and by the compiler's return notes. Judge "
                "the report's claims against THEM (e.g. whether a call that "
                "shows as returning without writing an output parameter really "
                "has no path that writes it, and whether the POC's own input "
                "reproduces the call outcome the report assumes). Line numbers "
                "in each body are relative to that body, not to the file:\n"
                f"{callee_sources}\n"
            )
        render_entry = getattr(
            self._analyzer,
            "render_repository_entry_closure",
            None,
        )
        entry_text = render_entry() if callable(render_entry) else ""
        if entry_text:
            user_prompt += (
                "\n\n## Repository Entry Chain to Simulate\n"
                "If the status is `reachable`, simulate the bridge first and "
                "check its guards and parameter bindings before judging the "
                "reported path. A direct call to an internal report function "
                "does not reproduce a proven bridge. A `candidate` or `unknown` "
                "status is advisory evidence only.\n"
                f"{entry_text}\n"
            )

        # The generator's OWN claim of unreachability, if it emitted one.  It is
        # framed as a claim to falsify, never as a finding: an unreachability
        # reason the generator merely *states* (e.g. "no in-tree caller passes
        # this") is worth auditing, but the audit must still reproduce it
        # against the sources above before it can conclude FP.  Without this
        # channel the generation prompt's escape hatch had no consumer, so a
        # POC that knows it cannot reach the bug still had to pretend it did.
        if generator_note:
            user_prompt += (
                "\n\n## The POC Generator's Own Claim (ADJUDICATE, DO NOT ASSUME)\n"
                "The generator of the POC above reported that it could NOT reach "
                "the flag by any legitimate execution, giving this reason:\n"
                f"    {generator_note}\n"
                "Treat this as a CLAIM TO CHECK, not as evidence. Reproduce or "
                "refute it against the sources above and the execution you "
                "simulate. It may only support `conclusion: fp` if your own "
                "simulation independently shows the report's path unrealizable "
                "(e.g. the trigger value can only come from the POC's own "
                "argument, or the report's assumed call outcome is refuted by "
                "the callee body); a claimed-but-unreproduced reason is NOT "
                "grounds for FP. It is never grounds for `triggered: true`.\n"
            )

        # Inject the selected feasible-path branch blueprint so the simulation
        # judges THIS specific branch path (not an arbitrary one).  This is what
        # makes Tier-2 "is this other path infeasible?" a real per-path check.
        if selected_branches:
            blueprint = self._analyzer.format_selected_branch_blueprint(
                selected_branches
            )
            if blueprint:
                user_prompt += (
                    "\n\n## Selected Feasible Path Being Validated\n"
                    "The path selector forced the test case down the following "
                    "branch decisions. Judge whether THIS exact path is feasible "
                    "and whether it reaches the bug; if these branch decisions "
                    "are mutually impossible or cannot reach the flagged state "
                    "in real execution, conclude FP:\n"
                    f"{blueprint}\n"
                )

        # Memory-leak reports get leak-specific semantics; without these the generic (crash-centric)
        # `triggered` rules treat "reaches the allocation" as evidence and the verifier can spin in a
        # "tp but never fires" refine loop → unresolved → UNKNOWN for an actually-decisive leak FP.
        if _is_leak_type(info["bug_type"]):
            user_prompt += "\n\n" + MEMORY_LEAK_SIMULATION_RULES

        # Guard-pinned / finite-domain supplement (semantic completion).  CSA treats some
        # variables (e.g. a file header discriminator compared against an opaque constant
        # factory) as able to take any value, when source pins them to a small fixed set.
        # Surface that advisory domain fact to the auditor so it can judge reachability where
        # CSA saw none.  Set by run_path_selection Step 5.5 on this same FPAnalyzer instance.
        domain_text = self._analyzer.domain_facts_text if self._analyzer else ""
        if domain_text:
            user_prompt += "\n\n" + domain_text
            logger.info("Simulation: appended %d guard-pinned domain-fact lines",
                        domain_text.count("\n") + 1)

        lite_evidence = self._analyzer.lite_evidence if self._analyzer else ""
        if lite_evidence:
            user_prompt += (
                "\n\n## Lightweight AST / PDG-Lite Cross-check\n"
                "This syntax-derived graph may omit macro/template/overload "
                "details. The exact PDG and the reported path remain authoritative.\n"
                f"{lite_evidence}\n"
            )

        raw = self._analyzer.call_llm(
            system_prompt, user_prompt, max_tokens=_SIMULATION_MAX_TOKENS
        )
        parse_degraded = False
        try:
            data = self._analyzer.parse_json_response(raw, "simulated execution")
            result = SimulationResult.from_dict(data, step_rows, selected_steps)
        except Exception as strict_err:  # noqa: BLE001 — try the repairing parse next
            try:
                # A reply cut off at the token limit is a *truncated* document,
                # not a malformed one: repair the JSON prefix instead of dropping
                # to the regex fallback, which loses the entire per-step
                # path-conformance audit.
                data = self._analyzer.parse_json_response_tolerant(
                    raw, "simulated execution"
                )
                result = SimulationResult.from_dict(data, step_rows, selected_steps)
                parse_degraded = True
                logger.warning(
                    "Simulation: strict JSON parse failed (%s) — salvaged a "
                    "repaired JSON prefix; the path-conformance audit may be "
                    "incomplete, so this round cannot certify a TP.", strict_err,
                )
            except Exception as e:  # noqa: BLE001 — fall back to heuristic parse
                logger.warning(
                    "Simulation: LLM JSON parse failed (%s); using heuristic parse.",
                    e,
                )
                result = self._heuristic_parse(raw)
                parse_degraded = True
        # A degraded round is one whose reply was proven incomplete (parse
        # failure / regex fallback) OR whose step audit came back unusable
        # (`from_dict` set the flag: a `steps_checked` that disagrees with the
        # rendered step count, self-contradicting mismatch rows, or no step
        # evidence at all).  In both cases an absent
        # (hence defaulted) `path_conformance_ok=True` is an artifact, not
        # evidence that the POC reproduced the report's path — so force the
        # conformance gate below to treat the round as non-conforming: never a
        # TP, and never flipped to FP.
        if parse_degraded or result.parse_degraded:
            result.parse_degraded = True
            result.path_conformance_ok = False
        if result.selected_path_audit_degraded:
            result.selected_path_conformance_ok = False
        logger.info(
            "Simulation: triggered=%s | fp_likelihood=%s | path_conformance_ok=%s "
            "| parse_degraded=%s | reason=%s",
            result.triggered, result.fp_likelihood, result.path_conformance_ok,
            result.parse_degraded, result.reason[:160],
        )
        # Print the step-by-step path-conformance audit so a hallucinated test
        # case (right crash, wrong path) is visible, not just summarized.
        if result.path_conformance:
            n_bad = sum(
                1 for c in result.path_conformance
                if not bool(c.get("satisfied", True))
            )
            logger.info(
                "Simulation: step-by-step path conformance — %d/%d step(s) matched the CSA report path.",
                len(result.path_conformance) - n_bad, len(result.path_conformance),
            )
            for c in result.path_conformance:
                mark = "✓" if bool(c.get("satisfied", True)) else "✗"
                logger.info(
                    "  %s step %s: report=%s | poc=%s",
                    mark, c.get("step", "?"),
                    str(c.get("report_expectation", "?"))[:120],
                    str(c.get("poc_result", "?"))[:120],
                )
        if result.csa_contradiction:
            logger.info(
                "Simulation: CSA path contradiction → %s",
                result.csa_contradiction[:240],
            )
        if selected_steps:
            selected_bad = sum(
                1 for item in result.selected_path_conformance
                if not item.get("satisfied", True)
            )
            logger.info(
                "Simulation: selected internal controls — %d/%d matched.",
                len(result.selected_path_conformance) - selected_bad,
                len(result.selected_path_conformance),
            )
        return result

    def _heuristic_parse(self, raw: str) -> SimulationResult:
        triggered = bool(re.search(r'"triggered"\s*:\s*true', raw))
        reason = ""
        m = re.search(r'"reason"\s*:\s*"([^"]+)"', raw, re.DOTALL)
        if m:
            reason = m.group(1)
        blocking = None
        m = re.search(r'"blocking_reason"\s*:\s*"([^"]+)"', raw, re.DOTALL)
        if m and m.group(1) not in ("null", ""):
            blocking = m.group(1)
        if not reason:
            reason = raw[:400]
        return SimulationResult(
            triggered=triggered, reason=reason, blocking_reason=blocking,
        )

    # ── refinement ──────────────────────────────────────────────────────────

    def refine_poc(self, poc_code, sim: SimulationResult, completed, analysis,
                   selected_branches=None, path_conformance=None) -> str:
        """Ask the LLM to refine *poc_code* so it actually reaches the bug,
        using the simulation's blocking reason as feedback."""
        info = self._bug_info(analysis)
        system_prompt = SIMULATION_REFINE_SYSTEM_PROMPT
        conformance_text = path_conformance if path_conformance is not None \
            else self._format_conformance_mismatches(sim)
        user_prompt = SIMULATION_REFINE_PROMPT.format(
            bug_type=info["bug_type"],
            bug_file=info["bug_file"],
            bug_line=info["bug_line"],
            bug_function=info["bug_function"],
            poc_code=poc_code,
            triggered=sim.triggered,
            reason=sim.reason,
            blocking_reason=sim.blocking_reason or "unknown",
            suggested_input_change=sim.suggested_input_change or "unknown",
            trace="\n".join(sim.trace) if sim.trace else "(no trace)",
            path_conformance=conformance_text,
            source_context=self._source_context(analysis),
        )
        render_entry = getattr(
            self._analyzer,
            "render_repository_entry_closure",
            None,
        )
        entry_text = render_entry() if callable(render_entry) else ""
        if entry_text:
            user_prompt += (
                "\n\n## Repository Entry Chain\n"
                "If the status below is `reachable`, the refined POC must still "
                "start at that entry and satisfy every listed bridge "
                "constraint. Otherwise use the chain only as advisory evidence:\n"
                f"{entry_text}\n"
            )
        if selected_branches:
            blueprint = self._analyzer.format_selected_branch_blueprint(
                selected_branches
            )
            if blueprint:
                user_prompt += (
                    "\n\n## Keep the POC on the selected feasible path\n"
                    "Refine the POC while still forcing these branch decisions "
                    "(do not silently switch to a different path):\n"
                    f"{blueprint}\n"
                )
        # Same budget as the simulation: the refinement prompt carries the
        # full original POC + the mismatch report, and its reply is a whole
        # C++ file — a truncated file would be compiled/audited as if complete.
        raw = self._analyzer.call_llm(
            system_prompt, user_prompt, max_tokens=_SIMULATION_MAX_TOKENS
        )
        refined = self._analyzer.extract_code(raw)
        if not refined.strip():
            logger.warning("Simulation: LLM returned empty refined POC; keeping original.")
            return poc_code
        return refined

    def _compile_fix(self, code: str) -> str:
        """No-op in LLM-only mode: the POC is deliberately NOT compiled by a real
        toolchain.  The test case's correctness is audited by the LLM during the
        simulated execution instead, so we return *code* unchanged (avoids the
        real-toolchain include-path failures that are unrelated to the bug's
        reachability)."""
        return code

    # ── deterministic fabrication guard ─────────────────────────────────────
    # A deterministic complement to the (nondeterministic) LLM audit rule for
    # "DIRECT CONSTRUCTION of a dependency-produced struct".  The prompt rule
    # catches this in some runs but not others; this code-level check catches
    # the known impossible-state patterns regardless of what the LLM said.
    #
    # Each entry: (compiled regex over the POC, human reason).  The regex MUST
    # only match a state real production code can NEVER produce, so firing it
    # is safe (no false-positive flip of a genuine TP).
    #
    # addrinfo.ai_addr: real folly callers obtain addrinfo only from the OS
    # getaddrinfo, whose success postcondition guarantees a non-null ai_addr
    # (on failure it returns an error instead).  A POC that sets ai_addr to
    # null — whether by hand-building the struct or by mocking getaddrinfo —
    # fabricates a state no real caller can produce, so the reported null
    # dereference is unreachable.
    _FABRICATION_PATTERNS = [
        (
            re.compile(r"\b(?:->|\.)?\s*ai_addr\s*=\s*(?:nullptr|NULL|0)\b"),
            "POC fabricates `addrinfo.ai_addr = null` (directly, or via a "
            "mocked getaddrinfo). Real callers obtain addrinfo only from the OS "
            "getaddrinfo, whose success postcondition guarantees a non-null "
            "ai_addr (on failure it returns an error instead). This state cannot "
            "occur in real usage → the reported dereference is unreachable, so "
            "the report is an FP.",
        ),
        (
            re.compile(
                r"\b[A-Za-z_]*[Aa]ddr(?:info|Info)[A-Za-z_]*\s*\("
                r"[^)]*\b(?:nullptr|NULL|0)\b[^)]*\)"
            ),
            "POC hand-builds an addrinfo via a helper that receives a null "
            "sockaddr (e.g. `createMockAddrInfo(AF_INET, nullptr, ...)`). Real "
            "callers never construct addrinfo manually — it comes only from the "
            "OS getaddrinfo, whose success postcondition guarantees a non-null "
            "ai_addr. A hand-built addrinfo with a null address is an impossible "
            "state that cannot occur in real usage → the reported dereference is "
            "unreachable, so the report is an FP.",
        ),
    ]

    @staticmethod
    def _is_manufactured_trigger(sim: SimulationResult) -> bool:
        """Whether this round both fires the bug and admits the POC made it fire.

        Only the `triggered` + `poc_argument` pair is decisive.  A round that
        reports `poc_argument` *without* a trigger is left alone: that is a
        self-report of a wrong test case (regenerate), not proof of
        unreachability, and treating it as FP would flip genuine TPs whose test
        setup the model was merely unsure about.
        """
        return (sim.bug_value_source == "poc_argument") and bool(sim.triggered)

    def _fabrication_evidence(self, poc_code: str) -> str | None:
        """Return a reason string if *poc_code* fabricates an impossible
        dependency-produced state, else None.  Deterministic (no LLM)."""
        for pat, reason in self._FABRICATION_PATTERNS:
            if pat.search(poc_code or ""):
                return reason
        return None

    # ── feedback loop ───────────────────────────────────────────────────────

    def _is_fp_conclusion(self, sim: SimulationResult) -> bool:
        """Whether a simulation round has *concluded* the report is an FP.

        A round is a definite-FP conclusion when the LLM says the path is
        ``definite_fp`` (no test case can reach it), or it found an internal
        contradiction in the CSA path (self-inconsistent ⇒ cannot hold ⇒ FP).
        A ``likely_fp`` / ``uncertain`` / ``tp``-but-not-triggered round is
        NOT an FP conclusion: the POC setup may simply be wrong (fixable), so
        it warrants refinement.
        """
        if sim.fp_likelihood == "definite_fp":
            return True
        if sim.csa_contradiction:
            return True
        return False

    # ── memory-leak decisive verdict ────────────────────────────────────────
    # A deterministic complement to the LLM audit for memory-leak reports.  The generic rules decide
    # a leak only via `triggered` (crash semantics) or `definite_fp`; a leak that is "reachable but
    # the object is never abandoned on a well-formed path" was getting stuck as `tp` + `not
    # triggered` and refining forever → unresolved → UNKNOWN.  Here the LLM's `leak_chain` fields let
    # us reach a decisive TP/FP per round, mirroring how the deterministic fabrication guard works.
    def _leak_decisive_conclusion(self, sim: SimulationResult):
        """Return ``"tp"`` / ``"fp"`` when *sim*'s ``leak_chain`` decisively settles a memory leak,
        else ``None`` (no leak_chain, or it is not conclusive → fall back to the generic loop).

        A chain that contradicts ITSELF is never decisive.  The fields are read as one ownership
        story, so `leak_fires_on_wellformed` (the object is abandoned-unowned on a real
        well-formed caller path) cannot hold together with `requires_broken_input` (that very
        abandon needs corrupt/truncated input): the leak would then have to happen on an
        in-contract path *and* require an out-of-contract one.  DeepSeek emits that pair when it
        is unsure — on read_index-484-1 the SAME code and the SAME conforming path were read as
        ``leak_fires_on_wellformed=true`` in one run and as
        ``..._stores_to=owner`` + ``requires_broken_input=true`` in another, so which verdict the
        report got was decided by which attempt happened to conclude first.  Voiding the
        self-contradictory chain removes that flip without picking a side (the report then falls
        through to the deterministic path-space machinery).
        """
        lc = getattr(sim, "leak_chain", None)
        if not lc:
            return None
        if (
            lc.get("allocated_object_unowned_at_exit")
            and lc.get("wellformed_continuation_stores_to") in ("return", "owner")
        ):
            logger.warning(
                "Simulation: leak_chain self-contradictory — object is marked "
                "unowned at exit but also stored to an owner; not decisive. chain=%s",
                lc,
            )
            return None
        resource_exhaustion_tp = (
            lc.get("trigger_kind") == "resource_exhaustion"
            and lc.get("allocation_succeeded") is True
            and lc.get("downstream_failure") is True
            and lc.get("allocated_object_unowned_at_exit") is True
            and not lc.get("freed_on_any_path")
            and lc.get("wellformed_continuation_stores_to") not in ("return", "owner")
            and not lc.get("requires_broken_input")
        )
        if resource_exhaustion_tp:
            return "tp"
        if lc.get("leak_fires_on_wellformed"):
            if lc.get("requires_broken_input"):
                logger.warning(
                    "Simulation: leak_chain self-contradictory — leak_fires_on_wellformed=true "
                    "together with requires_broken_input=true (a well-formed leak cannot need "
                    "broken input); not decisive. chain=%s", lc,
                )
                return None
            # A genuine leak on an in-contract caller path → TP.
            return "tp"
        freed = lc.get("freed_on_any_path")
        store = lc.get("wellformed_continuation_stores_to")
        abandon = lc.get("abandon_path")
        broken = lc.get("requires_broken_input")
        if freed:
            # The object is freed/RAII'd on some path before exit → not leaked there.
            return "fp"
        if store in ("return", "owner") and broken:
            # Every well-formed continuation hands the object to a return/owner; the only way it is
            # abandoned is a mid-stream throw on corrupt/truncated input (no cleanup on that
            # exception path).  No well-formed real caller leaks it → FP.
            return "fp"
        if abandon is None and store in ("return", "owner"):
            # No abandon path exists at all — the object always ends up owned → not a leak.
            return "fp"
        return None

    @staticmethod
    def _compose_leak_reason(lc: dict, sim: SimulationResult) -> str:
        """Build a human reason string from a decisive leak_chain + the LLM's own reason."""
        alloc = lc.get("alloc_expr") or f"line {lc.get('alloc_line')}"
        sim_reason = (sim.reason or "").strip()
        if lc.get("trigger_kind") == "resource_exhaustion":
            failure = lc.get("downstream_failure_operation") or "downstream allocation"
            head = (
                f"Memory-leak 判 TP：对象 {alloc} 的报告分配点成功，随后 {failure} "
                "因资源耗尽失败；失败早退前对象既未释放也未移交 owner → "
                "真实可达的失败路径泄漏"
            )
        elif lc.get("leak_fires_on_wellformed"):
            head = (
                f"Memory-leak 判 TP：对象 {alloc} 在 well-formed 的真实调用路径上被 abandon"
                "且无人接管（既未释放、也未移交 owner/return）→ 真实可达的泄漏"
            )
        elif lc.get("freed_on_any_path"):
            head = (
                f"Memory-leak 判 FP：对象 {alloc} 在函数退出前于某条路径上被释放"
                "（delete/RAII/unique_ptr/清理 helper），并未在该路径上泄漏"
            )
        elif lc.get("wellformed_continuation_stores_to") in ("return", "owner") and lc.get(
            "requires_broken_input"
        ):
            head = (
                f"Memory-leak 判 FP：对象 {alloc} 在每条 well-formed 续行上都会存入 "
                f"{lc.get('wellformed_continuation_stores_to')}（如实参被赋给返回值/owner 并随之退出），"
                "绝不在 well-formed 输入下泄漏；唯一 abandon 是中途读/解析抛异常，需 corrupt/truncated"
                "（损坏输入前置条件）。无 well-formed 真实 caller 能到达该泄漏"
            )
        else:
            head = (
                f"Memory-leak 判 FP：对象 {alloc} 无 abandon 路径，在每条路径上都转入 owner/return，"
                "不会被泄漏"
            )
        if sim_reason:
            return f"{head}。模拟依据：{sim_reason[:300]}"
        return head

    def verify_with_feedback(
        self, poc_code, completed, analysis, max_rounds: int = 3,
        selected_branches=None, generator_note: str = "",
    ) -> dict:
        """Run the TP-validation feedback loop.

        Each round simulates the current POC.  The loop stops at the first
        *decisive* judgment:

        - a report-only CSA contradiction is independently audited first; when
          confirmed, stop immediately with FP;
        - **PATH-CONFORMANCE GATE**: the POC must reproduce the CSA report's
          ordered path steps.  If ``path_conformance_ok`` is false — the POC
          reaches its state through a path the report does not describe (e.g. a
          manufactured field value) — the test case is WRONG: it is NOT accepted
          as a TP (even when ``triggered`` is true), and it is NOT an FP either.
          The mismatched steps are fed back and the POC is regenerated.
        - after conformance, ``definite_fp`` is decisive and stops refinement;
        - the memory-leak decisive verdict (``leak_verdict``) is judged AFTER
          the conformance gate, for the same reason: it is the one decisive
          layer that can conclude FP without exhausting the path space, so a
          non-conforming POC (or an unusable step audit) gives it no evidence.
        - ``triggered`` (and conforming) → the test case fires the bug → **TP**
          (conclusion=tp).
        - otherwise the non-trigger is a *fixable* POC (uncertain / POC setup
          wrong) → refine the POC and repeat.

        After ``max_rounds`` with neither a trigger nor an FP conclusion, the
        report is ``UNVERIFIED`` (conclusion=unresolved; the verdict is left to
        the caller, which does not flip an unresolved case to FP).  A POC that
        never conforms therefore degrades to UNRESOLVED — never to FP.

        Returns:
            {"triggered": bool, "conclusion": "tp"|"fp"|"unresolved",
             "leak_verdict": "tp"|"fp"|None,   # this round's leak-layer verdict
             "rounds": [{"round", "sim", "poc_code"}, ...],
             "final_reason": str | None}
        """
        rounds: list[dict] = []
        code = poc_code
        final_reason_override: str | None = None
        # Set when the leak layer (memory-leak reports) reached a decisive verdict in
        # this round.  The caller accumulates it across path attempts: it is a CODE-level
        # ownership judgment, not per-path execution evidence, so the report-level loop
        # requires the attempts' leak verdicts to agree before accepting one.
        leak_verdict: str | None = None
        is_leak = _is_leak_type(self._bug_info(analysis)["bug_type"])
        for rnd in range(1, max_rounds + 1):
            logger.info("Simulation round %d/%d ...", rnd, max_rounds)
            # The generator's note describes the POC *it* produced, so it is
            # shown only while judging that same code.  A refined POC is a
            # different test case and is judged on its own execution.
            sim = self.simulate_execution(
                code, completed, analysis, selected_branches=selected_branches,
                generator_note=generator_note if rnd == 1 else "",
            )
            rounds.append({"round": rnd, "sim": sim, "poc_code": code})

            # A contradiction explicitly attributed to the CSA report itself is
            # independent of the POC and may stop before the conformance gate.
            # A contradiction attributed to POC execution must not: a malformed
            # test case routinely produces false "report contradictions".
            if sim.csa_contradiction and sim.contradiction_basis == "report_only":
                audit = self._audit_report_contradiction(analysis)
                if audit["report_contradictory"]:
                    reason = audit["reason"] or sim.reason or sim.blocking_reason
                    sim.csa_contradiction = reason
                    sim.contradiction_events = audit["contradiction_events"]
                    logger.info(
                        "Simulation round %d: independently verified report-only "
                        "CSA contradiction at steps %s → stopping.",
                        rnd, sim.contradiction_events,
                    )
                    return {
                        "triggered": False, "conclusion": "fp",
                        "rounds": rounds, "final_reason": reason,
                        "leak_verdict": None,
                    }
                logger.info(
                    "Simulation round %d: report-only contradiction claim was "
                    "not confirmed by the report-only audit → continuing.",
                    rnd,
                )
                sim.csa_contradiction = None
                sim.contradiction_basis = None

            # ── Path-conformance gate (hallucination guard) ──────────────────
            # The POC must reproduce the CSA report's path step by step.  When
            # any reported step's expected result is NOT what the POC's execution
            # produces (e.g. the POC reaches a crash through a state the report's
            # path never assumes), the test case is WRONG — its "trigger" is an
            # artifact of a path the report does not describe, so it must NOT be
            # accepted as a TP.  This is checked BEFORE the trigger shortcut, so
            # a right-crash/wrong-path POC cannot sneak through.
            #
            # Safety: a conformance failure NEVER flips the report to FP (the
            # report may still be a genuine TP that a better test case would
            # reach) — it only forces regeneration; if it never conforms the
            # outcome degrades to UNRESOLVED (UNVERIFIED), which does not flip
            # the verdict.
            if not getattr(sim, "path_conformance_ok", True):
                if getattr(sim, "parse_degraded", False):
                    # The reply was incomplete (truncated / regex-parsed) or its
                    # sparse step audit was unusable (steps_checked ≠ step count,
                    # mismatch row contradicting its own bit, no step evidence at
                    # all), so there is no audit to judge.  Regenerate rather than
                    # treat the missing audit as a pass — that is exactly how a
                    # truncated `"triggered": true` was accepted as a TP on
                    # read_index-484.
                    conformance_reason = (
                        "模拟执行的响应被截断/未解析成功，或逐步路径一致性审计不可用"
                        "（位数与步骤数不符/自相矛盾）→ "
                        "重新生成测试用例并要求输出完整 JSON：\n"
                        + self._format_conformance_mismatches(sim)
                    )
                    logger.warning(
                        "Simulation round %d: reply parse degraded (%s) — no "
                        "path-conformance evidence; regenerating.\n%s",
                        rnd, sim.reason[:200],
                        self._format_conformance_mismatches(sim),
                    )
                else:
                    conformance_reason = (
                        "测试用例未复现 CSA 报告的路径：以下步骤的执行结果与报告预期不一致 → "
                        "重新生成测试用例：\n"
                        + self._format_conformance_mismatches(sim)
                    )
                    logger.warning(
                        "Simulation round %d: POC does NOT conform to the CSA report "
                        "path (triggered=%s) — test case is wrong; regenerating.\n%s",
                        rnd, sim.triggered, self._format_conformance_mismatches(sim),
                    )
                if rnd < max_rounds:
                    code = self.refine_poc(
                        code, sim, completed, analysis,
                        selected_branches=selected_branches,
                        path_conformance=(
                            self._format_all_conformance_mismatches(sim)
                        ),
                    )
                    code = self._compile_fix(code)
                    continue
                # Final round still non-conforming: do not accept TP — unresolved.
                final_reason_override = conformance_reason
                break

            if not getattr(sim, "selected_path_conformance_ok", True):
                selected_reason = (
                    "The POC does not reproduce the selected internal feasible "
                    "path. The following internal branch decisions disagree "
                    "with the selector and require POC regeneration:\n"
                    + self._format_selected_path_mismatches(sim)
                )
                logger.warning(
                    "Simulation round %d: POC does not reproduce the selected "
                    "internal path (triggered=%s); regenerating.\n%s",
                    rnd, sim.triggered,
                    self._format_selected_path_mismatches(sim),
                )
                if rnd < max_rounds:
                    code = self.refine_poc(
                        code, sim, completed, analysis,
                        selected_branches=selected_branches,
                        path_conformance=selected_reason,
                    )
                    code = self._compile_fix(code)
                    continue
                final_reason_override = selected_reason
                break

            # A definite-FP conclusion is decisive only after the POC reproduced
            # the reported path.  Otherwise the "unreachable" claim may describe
            # the generated test rather than the report.
            if self._is_fp_conclusion(sim):
                reason = sim.reason or sim.blocking_reason or \
                    "模拟执行判定报告为 FP（测试用例无法触发 bug）"
                logger.info(
                    "Simulation round %d: definite FP (triggered=%s overridden) "
                    "→ stopping (no refine).", rnd, sim.triggered,
                )
                return {
                    "triggered": False, "conclusion": "fp",
                    "rounds": rounds, "final_reason": reason,
                    "leak_verdict": None,
                }

            # ── Memory-leak decisive verdict (AFTER the conformance gate) ────
            # The LLM's leak_chain settles a leak round the generic (crash-centric)
            # rules never reach — a leak whose object is freed/owned on well-formed
            # paths, or is abandoned only on corrupt-input, was previously stuck at
            # `fp_likelihood=tp` + `triggered=false` and refining forever.
            #
            # It is judged only on a round that reproduced the report's path: the leak
            # verdict is the ONE decisive layer that can conclude FP without exhausting
            # the path space, so it must clear the same bar as a `triggered` TP.  A POC
            # that does not follow the reported path (or whose step audit is unusable)
            # says nothing about the reported path — on read_index-484-1 the leak layer
            # returned "decisive FP" off POCs whose audit was 0/92 conforming, and off
            # another whose audit was unusable.  Do not move this back above the gate.
            if is_leak:
                leak_v = self._leak_decisive_conclusion(sim)
                leak_verdict = leak_v
                if leak_v == "tp":
                    reason = self._compose_leak_reason(sim.leak_chain, sim)
                    logger.info(
                        "Simulation round %d: leak_chain → object genuinely leaked on a "
                        "well-formed path → TP.", rnd,
                    )
                    return {
                        "triggered": True, "conclusion": "tp",
                        "rounds": rounds, "final_reason": reason,
                        "leak_verdict": "tp",
                    }
                if leak_v == "fp":
                    reason = self._compose_leak_reason(sim.leak_chain, sim)
                    logger.info(
                        "Simulation round %d: leak_chain decisive FP (stored/owned on "
                        "well-formed paths, or freed) → stopping (no refine).", rnd,
                    )
                    return {
                        "triggered": False, "conclusion": "fp",
                        "rounds": rounds, "final_reason": reason,
                        "leak_verdict": "fp",
                    }

            if sim.triggered and self._is_manufactured_trigger(sim):
                parsed = analysis.parsed_report
                provenance = report_path_literal_trigger(
                    parsed,
                    getattr(analysis, "source_root", None),
                )
                if provenance is not None:
                    sim.bug_value_source = "report_path_argument"
                    sim.bug_value_provenance = provenance
                    logger.info(
                        "Simulation round %d: trigger literal is present in the "
                        "CSA path at event(s) %s; reclassifying POC argument as "
                        "report_path_argument.",
                        rnd,
                        [
                            item["event_number"]
                            for item in provenance["initialization_events"]
                        ],
                    )
                else:
                    # The round says the bug fires AND that the only source of the
                    # triggering value is the test case's own literal/local — no
                    # report path supplies it.  The trigger is an artifact of the
                    # POC's setup, not report reachability.
                    reason = (
                        "Manufactured POC trigger: the round reports "
                        "triggered=true with bug_value_source=poc_argument, "
                        "while the same trigger value is absent from the CSA "
                        "report path. The trigger comes only from the POC setup, "
                        "so it is not report reachability and the result is FP."
                        + (f" Simulation evidence: {sim.reason[:300]}"
                           if sim.reason else "")
                    )
                    logger.info(
                        "Simulation round %d: triggered=true with "
                        "bug_value_source=poc_argument and no report-path "
                        "provenance → overriding TP to FP.", rnd,
                    )
                    return {
                        "triggered": False, "conclusion": "fp",
                        "rounds": rounds, "final_reason": reason,
                        "leak_verdict": None,
                    }

            if sim.triggered:
                # Deterministic fabrication guard: a "trigger" that comes from a
                # POC fabricating a dependency state real code can never produce
                # is an artifact of the fabrication, NOT a reachable real-world
                # state.  Override to FP even though the LLM reported triggered.
                fabric = self._fabrication_evidence(code)
                if fabric:
                    logger.info(
                        "Simulation round %d: POC fabricates an impossible "
                        "dependency state → overriding TP to FP.", rnd,
                    )
                    return {
                        "triggered": False, "conclusion": "fp",
                        "rounds": rounds, "final_reason": fabric,
                        "leak_verdict": None,
                    }
                logger.info("Simulation round %d: bug TRIGGERED → TP.", rnd)
                return {
                    "triggered": True, "conclusion": "tp",
                    "rounds": rounds, "final_reason": None,
                    "leak_verdict": None,
                }

            # Fixable / uncertain non-trigger → refine the POC and continue.
            if rnd < max_rounds:
                logger.info(
                    "Simulation round %d: not triggered, not conclusive — "
                    "refining POC.", rnd,
                )
                code = self.refine_poc(
                    code, sim, completed, analysis,
                    selected_branches=selected_branches,
                )
                code = self._compile_fix(code)

        final_reason = final_reason_override or rounds[-1]["sim"].blocking_reason or (
            rounds[-1]["sim"].reason if rounds else None
        )
        logger.warning(
            "Simulation: neither triggered nor conclusive FP after %d round(s) "
            "→ UNVERIFIED.", max_rounds,
        )
        return {
            "triggered": False,
            "conclusion": "unresolved",
            "rounds": rounds,
            "final_reason": final_reason,
            "leak_verdict": leak_verdict,
        }
