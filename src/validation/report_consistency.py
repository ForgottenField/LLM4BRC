"""Deterministic report-path consistency checks.

A CSA bug report's path asserts a *direction* for every branch condition it
walks.  When the same condition is asserted in **both** directions on one path,
with no write to the condition's variables in between, the reported path cannot
be realized by any input: the report is a false positive, and that conclusion
needs no path enumeration, no POC, and no model call.

The primary same-condition check now consumes Stage 4's
``ConstraintRepresentation.path_constraints``.  Stage 2 has already resolved
each report branch to source, function, line, condition text, and direction;
Stage 4 is therefore the first layer that can compare those claims without
depending on the retired segment branch trees.

Why the other layers miss it
----------------------------
* The report's own step text carries no values — CSA prints ``Assuming the
  condition is true/false`` and ``Taking false branch``, so
  :func:`~graph.cfg.feasibility.extract_assumptions_from_events`
  extracts nothing for those steps (:func:`_check_constraint_conflict` then has
  no constraint to compare, and ``_check_global_path_consistency`` is asked
  about the *selected* combination, not the report's path).
* The branch conditions themselves live in the CFG/PDG layer. The retired
  branch filter compared a branch against its segment postcondition or
  established state, never against another branch of the report path.

The characterization this module exploits: Stage 4's path constraints carry both
the condition text and the report-selected direction.  Two enforceable claims
with the same condition text and opposite directions, on different lines of the
same function, with no intervening write or call, are contradictory.

Measured examples (both labelled FPs in the faiss corpus, both verified in
``index_read.cpp``):

* 484-1: the path reports ``h == fourcc("IHNs")`` **false** at L901 (the
  short-circuit operand that admits the HNSW arm) and the same
  ``h == fourcc("IHNs")`` **true** at L908 (``if (h == fourcc("IHNs")) idxhnsw
  = new IndexHNSWSQ();``), while ``h`` is written only once, at L506.
* 484-2: ``h == fourcc("INSp")`` **false** at L921 (an operand of the
  ``INSf || INSp || INSs`` chain) and **true** at L925 (``if (h ==
  fourcc("INSp")) idxnsg = new IndexNSGPQ();``), which sits *inside* that
  chain's arm — it can only be reached with the chain true.

CSA could not refute either because ``fourcc`` is an out-of-line function
(``faiss/impl/io.cpp``), so its two call results are independent unconstrained
symbols to the analyzer's solver.

Soundness guards (all of them must hold before a contradiction is reported):

1. **Same function and file.**  A different frame may legitimately hold a
   different value for a same-named local.
2. **Different source lines.**  A loop re-entry reads the *same* line twice, so
   same-line occurrences are never paired.
3. **No intervening write** to any variable of the condition — checked against
   the source lines between the two claims (assignments, ``++``/``--``,
   address-of, and subscript stores) *and* against the report's own events
   (``… stored to 'x'``).  Any doubt (unreadable source, missing file) means no
   claim.
4. **No call step between the two claims.**  A call can make the two
   occurrences *different symbol instances*: CSA re-creates an invalidated
   global as a fresh symbol after a call whose effects it cannot model, and a
   recursive re-entry evaluates the condition in a new frame.  Two ``Assuming
   the condition is …`` steps for one condition text then describe two symbols,
   not a contradiction.  Any ``Calling 'x'`` step between the claims vetoes the
   pair (484-1 has none: its two assumptions are adjacent branch steps).
5. **Enforceable evidence only.**  Undirected, jump, switch, and unavailable
   CFG constraints are excluded.  A claim is used only when Stage 4 marked its
   boolean direction as enforceable.

Conservative by construction: every guard fails *closed* (no claim), so a
missed contradiction degrades to the pipeline's existing behaviour, while a
reported one is a proof over the report's own path.
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from graph.cfg.conditions import extract_condition_from_lines
from report.models import code_model_of

logger = logging.getLogger(__name__)

#: Branch expressions that carry no condition: the callee leaf sentinel and the
#: ``branch=True`` fallback that :func:`_infer_condition_from_event` produces
#: when the event text holds no expression.
_NO_CONDITION_RE = re.compile(r"^(\s*)$|^(branch=(True|False|None))$|^→\s")

_IDENT_RE = re.compile(r"[A-Za-z_]\w*")

#: ``Calling 'read_index'`` — CSA's wording for a call step on the path.
_CALLING_RE = re.compile(r"Calling '([^']+)'")
_STRING_LIT_RE = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')
_HEX_OR_NUM_RE = re.compile(r"^(0[xX][0-9a-fA-F]+|\d+)$")

_KEYWORDS = frozenset({
    "if", "else", "elif", "while", "for", "do", "switch", "case", "default",
    "return", "break", "continue", "goto", "sizeof", "alignof", "typeof",
    "const", "static", "inline", "volatile", "mutable", "extern", "register",
    "void", "int", "long", "short", "char", "float", "double", "bool", "auto",
    "unsigned", "signed", "struct", "class", "enum", "union", "namespace",
    "true", "false", "null", "nullptr", "NULL", "new", "delete", "operator",
    "and", "or", "not", "this", "throw", "try", "catch", "using", "typedef",
})

_MACRO_CACHE: dict[str, dict[str, tuple[list[str] | None, str]]] = {}


# ─── Data ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ConditionClaim:
    """One direction the report claims for one branch condition."""

    event_number: int
    line: int
    direction: bool
    condition: str
    function_name: str
    source_file: str
    constraint_id: str = ""
    invocation_id: str = ""
    symbol_versions: tuple[tuple[str, str], ...] = ()

    def describe(self) -> str:
        return (f"{self.condition} → "
                f"{'TRUE' if self.direction else 'FALSE'} "
                f"(event #{self.event_number}, L{self.line})")


@dataclass(frozen=True)
class ReportContradiction:
    """Two claims of one condition that cannot both hold on this path."""

    condition: str
    first: ConditionClaim
    second: ConditionClaim
    variables: list[str] = field(default_factory=list)

    def reason(self) -> str:
        f, s = self.first, self.second
        subjects = _display_vars(self.condition, self.variables)
        return (
            f"报告路径自相矛盾：{self.condition!r} 在 L{f.line} 被判为 "
            f"{'TRUE' if f.direction else 'FALSE'}（事件 #{f.event_number}），"
            f"又在 L{s.line} 被判为 "
            f"{'TRUE' if s.direction else 'FALSE'}（事件 #{s.event_number}），"
            f"而 {', '.join(subjects) or '该条件变量'} 在此期间无写入"
            f"（函数 {f.function_name}，{Path(f.source_file).name}）—— "
            f"该路径不可实现，CSA 无法关联同一条件（判定由 fourcc() 一类跨 TU "
            f"函数/表达式产生，分析器视其为自由符号）"
        )


def evaluate_control_direction_conflicts(
    parsed_report, source_root: str | Path | None = None,
) -> list[dict]:
    """Evaluate control events from report-fixed values and source macros.

    This is intentionally conservative: it returns a result only when every
    identifier in the condition is resolved from a preceding report fact or a
    source macro.  Such a mismatch is a report-level contradiction because the
    path claimed a branch direction opposite to its own established values.
    """
    events = list(getattr(parsed_report, "path_events", None) or [])
    if not events:
        return []
    model = code_model_of(parsed_report, str(source_root) if source_root else None)
    macros = _load_macros(str(source_root or ""))
    returns: dict[str, tuple[int, int]] = {}
    fields: dict[str, tuple[int, int]] = {}
    last_call = ""

    for event in events:
        event_number = int(event.get("path_number") or 0)
        desc = str(event.get("description") or "")
        called = _CALLING_RE.search(desc)
        if called:
            last_call = called.group(1)
        returned = re.search(r"Returning the value\s+(-?\d+)", desc)
        if returned and last_call:
            returns[last_call] = (int(returned.group(1)), event_number)
        assumed = re.search(
            r"Assuming (?:field )?'([^']+)' is equal to\s+([A-Za-z_]\w*|-?\d+)",
            desc,
        )
        if assumed:
            fields[assumed.group(1)] = (assumed.group(2), event_number)

    conflicts: list[dict] = []
    bug_file = getattr(getattr(parsed_report, "metadata", None), "bug_file", "")
    for event in events:
        expected = event.get("branch_condition")
        if not isinstance(expected, bool):
            continue
        line = int(event.get("line_number") or 0)
        raw_file = event.get("file_path") or bug_file
        local = model.resolve_strong(str(raw_file)) if raw_file else None
        if local is None:
            continue
        lines = model.lines(local)
        extracted = extract_condition_from_lines(lines, line)
        if extracted.confidence <= 0 or not extracted.expression:
            continue
        evaluated, used = _evaluate_condition(
            extracted.expression, fields, returns, macros,
        )
        if evaluated is None or evaluated == expected:
            continue
        evidence = [int(event.get("path_number") or 0), *used]
        evidence = sorted({number for number in evidence if number > 0})
        if len(evidence) < 2:
            continue
        conflicts.append({
            "event_number": int(event.get("path_number") or 0),
            "line": line,
            "reported_branch_taken": expected,
            "derived_branch_taken": evaluated,
            "condition": extracted.expression,
            "supporting_events": evidence,
        })
    return conflicts


def _load_macros(source_root: str):
    if not source_root:
        return {}
    if source_root in _MACRO_CACHE:
        return _MACRO_CACHE[source_root]
    root = Path(source_root)
    macros: dict[str, tuple[list[str] | None, str]] = {}
    if root.is_dir():
        function_re = re.compile(r"^\s*#\s*define\s+(\w+)\(([^)]*)\)\s+(.+?)\s*$")
        object_re = re.compile(r"^\s*#\s*define\s+(\w+)\s+(.+?)\s*$")
        enum_re = re.compile(
            r"^\s*([A-Za-z_]\w*)\s*=\s*(-?(?:0[xX][0-9a-fA-F]+|\d+))[uUlL]*\s*,?\s*$"
        )
        for path in sorted(root.rglob("*")):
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
                match = function_re.match(line)
                if match:
                    params = [p.strip() for p in match.group(2).split(",") if p.strip()]
                    macros.setdefault(match.group(1), (params, match.group(3)))
                    continue
                match = object_re.match(line)
                if match:
                    macros.setdefault(match.group(1), (None, match.group(2)))
                    continue
                match = enum_re.match(line)
                if match:
                    macros.setdefault(match.group(1), (None, match.group(2)))
    _MACRO_CACHE[source_root] = macros
    return macros


def _evaluate_condition(expression, fields, returns, macros):
    used: set[int] = set()
    text = expression

    for _ in range(8):
        changed = False
        for name, (params, body) in macros.items():
            if params is None:
                continue
            match = re.search(
                rf"\b{re.escape(name)}\s*\(([^()]*)\)", text,
            )
            if not match:
                continue
            args = [part.strip() for part in match.group(1).split(",")]
            if len(args) != len(params):
                continue
            expanded = body
            for param, arg in zip(params, args):
                expanded = re.sub(rf"\b{re.escape(param)}\b", arg, expanded)
            text = text[:match.start()] + f"({expanded})" + text[match.end():]
            changed = True
        if not changed:
            break

    for name, (value, event_number) in returns.items():
        pattern = rf"\b{re.escape(name)}\s*\([^()]*\)"
        if re.search(pattern, text):
            text = re.sub(pattern, str(value), text)
            used.add(event_number)

    for name, (value, event_number) in sorted(
        fields.items(), key=lambda item: len(item[0]), reverse=True,
    ):
        # Match the final member name as well: a report fact for ``opcode``
        # applies to ``iocb.opcode`` and ``ctx->imsg->opcode``.
        pattern = (
            rf"(?<!\w)(?:[A-Za-z_]\w*\s*(?:->|\.)\s*)*"
            rf"{re.escape(name)}(?!\w)"
        )
        if re.search(pattern, text):
            numeric = _constant_value(value, macros)
            if numeric is None:
                continue
            text = re.sub(pattern, str(numeric), text)
            used.add(event_number)

    for name, (params, body) in macros.items():
        if params is not None:
            continue
        numeric = _constant_value(body, {})
        if numeric is not None:
            text = re.sub(rf"\b{re.escape(name)}\b", str(numeric), text)

    text = re.sub(r"\((?:const\s+)?(?:size_t|int|unsigned|uint\w*_t|ssize_t)\)", "", text)
    text = re.sub(r"\b(?:true)\b", "True", text)
    text = re.sub(r"\b(?:false)\b", "False", text)
    text = re.sub(r"\b(?:NULL|nullptr)\b", "0", text)
    text = text.replace("&&", " and ").replace("||", " or ")
    text = re.sub(r"!(?!=)", " not ", text)
    text = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", text)
    text = text.strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return None, used
    allowed = (
        ast.Expression, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare,
        ast.Constant, ast.And, ast.Or, ast.Not, ast.Invert, ast.USub,
        ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift,
        ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    )
    if any(not isinstance(node, allowed) for node in ast.walk(tree)):
        return None, used
    try:
        return bool(eval(compile(tree, "<report-condition>", "eval"), {"__builtins__": {}})), used
    except (ArithmeticError, TypeError, ValueError):
        return None, used


def _constant_value(value: str, macros) -> int | None:
    text = value.strip()
    for _ in range(4):
        if text in macros and macros[text][0] is None:
            text = macros[text][1].strip()
            continue
        break
    try:
        return int(text.rstrip("uUlL"), 0)
    except (TypeError, ValueError):
        return None


# ─── Claim extraction ─────────────────────────────────────────────────────────


def condition_claims(
    constraints: Iterable,
    path_events: list | None = None,
) -> list[ConditionClaim]:
    """Extract enforceable boolean report claims from Stage 4 constraints.

    Direction is no longer recovered from report text by matching a line against
    a separate branch tree.  Stage 2 resolves the report event to a CFG edge and
    Stage 4 records that decision in ``PathConstraint``; this function consumes
    that single binding.  ``path_events`` remains accepted for call-site
    compatibility but is not needed to build a claim.
    """
    del path_events
    claims: list[ConditionClaim] = []
    seen: set[tuple[str, int, str, bool]] = set()
    for constraint in constraints or ():
        if not bool(getattr(constraint, "enforceable", False)):
            continue
        if getattr(constraint, "operator", "") != "==":
            continue
        raw_value = str(getattr(constraint, "value", "") or "").lower()
        if raw_value not in {"true", "false"}:
            continue
        condition = str(getattr(constraint, "condition", "") or "").strip()
        if _NO_CONDITION_RE.match(condition):
            continue
        if not _IDENT_RE.search(_STRING_LIT_RE.sub("", condition)):
            continue
        line = int(getattr(constraint, "line", 0) or 0)
        if line <= 0:
            continue
        event_numbers = tuple(
            int(number)
            for number in (getattr(constraint, "event_numbers", ()) or ())
            if int(number) > 0
        )
        if not event_numbers:
            continue
        function_name = str(getattr(constraint, "function_name", "") or "")
        source_file = str(getattr(constraint, "file", "") or "")
        direction = raw_value == "true"
        constraint_id = str(
            getattr(constraint, "constraint_id", "") or ""
        )
        invocation_id = str(
            getattr(constraint, "invocation_id", "") or ""
        )
        symbol_versions = tuple(
            tuple(item)
            for item in (
                getattr(constraint, "symbol_versions", ()) or ()
            )
        )
        key = (
            _normalize(condition),
            line,
            constraint_id or function_name,
            direction,
        )
        if key in seen:
            continue
        seen.add(key)
        claims.append(ConditionClaim(
            event_number=min(event_numbers),
            line=line,
            direction=direction,
            condition=condition,
            function_name=function_name,
            source_file=source_file,
            constraint_id=constraint_id,
            invocation_id=invocation_id,
            symbol_versions=symbol_versions,
        ))
    return claims


def _normalize(condition: str) -> str:
    """Condition identity: whitespace-insensitive text."""
    return re.sub(r"\s+", "", condition)


# ─── Contradiction detection ──────────────────────────────────────────────────


def detect_report_contradictions(
    constraints: Iterable, path_events: list, source_root: str | None = None,
    model=None,
) -> list[ReportContradiction]:
    """All same-condition-opposite-direction pairs on the report's own path.

    *constraints* are Stage 4 path constraints.  *source_root* is only used to
    locate a relative source file; when it cannot be read the pair is skipped.

    *model* is the report's code model and is what places that file; passing it
    is what lets the write scan run on a report whose constraint file is the
    build machine's path (see :func:`_read_source`).
    """
    claims = condition_claims(constraints, path_events)
    if not claims:
        return []

    by_condition: dict[
        tuple[str, str, tuple[tuple[str, str], ...]],
        list[ConditionClaim],
    ] = {}
    for c in claims:
        by_condition.setdefault((
            c.invocation_id,
            _normalize(c.condition),
            c.symbol_versions,
        ), []).append(c)

    events = list(path_events or [])
    contradictions: list[ReportContradiction] = []
    seen: set[tuple] = set()
    for (invocation_id, cond, symbol_versions), group in (
        by_condition.items()
    ):
        if len(group) < 2:
            continue
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if a.direction == b.direction or a.line == b.line:
                    continue
                if (a.function_name, a.source_file) != (b.function_name, b.source_file):
                    continue
                lo, hi = (a, b) if a.line <= b.line else (b, a)
                key = (
                    invocation_id,
                    cond,
                    symbol_versions,
                    lo.line,
                    hi.line,
                )
                if key in seen:
                    continue
                variables = _condition_variables(a.condition)
                if not variables:
                    continue
                called = _intervening_call(events, lo, hi)
                if called:
                    logger.debug(
                        "report-consistency: call to %r between L%d and L%d — "
                        "the two assumptions may be about different symbols, "
                        "not a contradiction", called, lo.line, hi.line,
                    )
                    continue
                if not _no_write_between(
                    lo, hi, variables, events, source_root, model
                ):
                    continue
                seen.add(key)
                contradictions.append(ReportContradiction(
                    condition=a.condition,
                    first=a,
                    second=b,
                    variables=variables,
                ))
    contradictions.sort(key=lambda c: c.second.event_number)
    return contradictions


def _display_vars(condition: str, variables: list[str]) -> list[str]:
    """The variables of *variables* that are not callee names in *condition*.

    ``fourcc`` in ``h == fourcc("IHNs")`` is read by the condition but is a
    function, so it is a poor answer to "what could change this value" — the
    guard still watches it, only the human-readable reason drops it.
    """
    stripped = _STRING_LIT_RE.sub("", condition)
    calls = {
        m.group(1) for m in re.finditer(r"\b(\w+)\s*\(", stripped)
    }
    named = [v for v in variables if v not in calls]
    return named or variables


def _condition_variables(condition: str) -> list[str]:
    """Identifiers a write to which would change the condition's value.

    String literals are dropped first (``fourcc("IHNs")`` must not contribute
    ``IHNs``), as are keywords, macro-style all-caps names (``MAX_LEN``, rarely
    assignable) and numeric literals.  A one-letter upper-case identifier is
    kept — ``T`` is a template parameter, and keeping it is the conservative
    side of the guard.
    """
    stripped = _STRING_LIT_RE.sub("", condition)
    out: list[str] = []
    for m in _IDENT_RE.finditer(stripped):
        w = m.group(0)
        if w in _KEYWORDS or (w.isupper() and len(w) > 1) or _HEX_OR_NUM_RE.match(w):
            continue
        if w not in out:
            out.append(w)
    return out


def _no_write_between(
    lo: ConditionClaim, hi: ConditionClaim, variables: list[str],
    events: list, source_root: str | None, model=None,
) -> bool:
    """True when nothing between the two claims can change the condition.

    Two independent sources of evidence, both required to agree that there is
    no write: the source text of the function between the two lines, and the
    report's own events between the two steps (CSA records ``… stored to 'x'``).
    Unreadable source ⇒ ``False`` (no claim).
    """
    if _reported_store_between(events, lo, hi, variables):
        logger.debug(
            "report-consistency: report records a store to %s between "
            "events #%d and #%d", variables, lo.event_number, hi.event_number,
        )
        return False

    lines = _read_source(lo.source_file, source_root, model)
    if lines is None:
        return False
    start = max(0, min(lo.line, hi.line) - 1)
    end = min(len(lines), max(lo.line, hi.line))
    for raw in lines[start:end]:
        for var in variables:
            if _writes_var(raw, var):
                logger.debug(
                    "report-consistency: L? writes %r between L%d and L%d — "
                    "not a contradiction", var, lo.line, hi.line,
                )
                return False
    return True


def _reported_store_between(
    events: list, lo: ConditionClaim, hi: ConditionClaim, variables: list[str],
) -> bool:
    """True when a report step between the two names a store to one of them."""
    first = min(lo.event_number, hi.event_number)
    last = max(lo.event_number, hi.event_number)
    for evt in events:
        if not isinstance(evt, dict):
            continue
        try:
            pn = int(evt.get("path_number", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not (first < pn < last):
            continue
        desc = evt.get("description", "") or ""
        for var in variables:
            if re.search(rf"stored\s+to\s+'{re.escape(var)}'", desc):
                return True
    return False


def _intervening_call(
    events: list, lo: ConditionClaim, hi: ConditionClaim,
) -> str | None:
    """The callee of the first call step between the two claims, if any.

    *Any* call is a write source for the condition: a callee with effects the
    analyzer cannot model invalidates globals (CSA re-creates them as fresh
    symbols), and a recursive re-entry reads the condition in a new frame.
    Either way the second ``Assuming …`` is about a different symbol than the
    first, so the pair proves nothing.
    """
    first = min(lo.event_number, hi.event_number)
    last = max(lo.event_number, hi.event_number)
    for evt in events:
        if not isinstance(evt, dict):
            continue
        try:
            pn = int(evt.get("path_number", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not (first < pn < last):
            continue
        # ``called_function`` is set by the parser's annotation pass; read the
        # description too, so the guard also holds for event lists built
        # elsewhere (and for tests).
        called = evt.get("called_function") or ""
        if not called:
            m = _CALLING_RE.search(evt.get("description", "") or "")
            called = m.group(1) if m else ""
        if called:
            return called
    return None


_SOURCE_CACHE: dict[str, list[str] | None] = {}


def _read_source(
    source_file: str, source_root: str | None, model=None,
) -> list[str] | None:
    """Read the claim's source file, through the one code model.

    The report's ``function_file`` is the *build machine's* path, so it almost
    never exists here: the model's ladder is what places it (``resolve``).  The
    two-candidate ladder this used to walk — the path as given, then
    ``root / path`` — could only ever succeed for a file that was already
    relative *and* already local, and ``root / <absolute>`` is ``<absolute>``,
    so on the real corpus it read nothing for **141 of 211 reports**.  It failed
    closed (``None`` → "cannot verify" → not a contradiction), which is why the
    loss was invisible: the gate simply never fired on two thirds of the corpus.

    *model* is the per-report code model; without one (a hand-built
    ``ParsedReport`` in a test or tool) the historical candidates are still
    tried, so the fallback is the old behaviour rather than no behaviour.
    """
    if not source_file:
        return None
    local: Path | None = None
    if model is not None:
        local = model.resolve_strong(source_file)
        if local is None:
            return None
    candidates: list[str] = []
    if local is not None:
        candidates.append(str(local))
    else:
        candidates.append(source_file)
        if not Path(source_file).is_absolute() and source_root:
            candidates.append(str(Path(source_root) / source_file))
    for cand in candidates:
        if cand in _SOURCE_CACHE:
            cached = _SOURCE_CACHE[cand]
            if cached is not None:
                return cached
            continue
        try:
            text = Path(cand).read_text(encoding="utf-8", errors="replace")
        except OSError:
            _SOURCE_CACHE[cand] = None
            continue
        _SOURCE_CACHE[cand] = text.splitlines()
        return _SOURCE_CACHE[cand]
    return None


_WRITE_PATTERN_SRCS = (
    # assignment, but never the ``==`` of a comparison
    r"\b{var}\b\s*(?:=(?!=)|\+=|-=|\*=|/=|%=|&=|\|=|\^=)",
    r"(?:\+\+|--)\s*(?:(?:[A-Za-z_]\w*|\([^)]*\))\s*(?:->|\.)\s*)*\b{var}\b",
    r"\b{var}\b\s*(\+\+|--)",
    # address taken — a callee may write through the pointer
    r"&\s*\b{var}\b",
    # subscript store: ``v[i] = …``
    r"\b{var}\b\s*\[[^\]]*\]\s*(?<![=!<>])=(?!=)",
)

_WRITE_CACHE: dict[str, tuple] = {}


def _write_patterns(var: str) -> tuple:
    cached = _WRITE_CACHE.get(var)
    if cached is None:
        esc = re.escape(var)
        cached = tuple(re.compile(s.format(var=esc)) for s in _WRITE_PATTERN_SRCS)
        _WRITE_CACHE[var] = cached
    return cached


def _writes_var(line: str, var: str) -> bool:
    """Whether *line* can write *var* (conservatively).

    Covers assignment, ``++``/``--``, address-of (a callee may write through it)
    and subscript stores.  A comparison (``h == …``) is not a write.
    """
    return any(p.search(line) for p in _write_patterns(var))
