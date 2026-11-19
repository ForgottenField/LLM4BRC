"""LLM-powered FP report path analyzer — identifies gaps, completes paths, generates POCs."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from llm_client.base import LLMConfig, LLMRequest, LLMProvider
from llm_client.factory import ProviderFactory

from report.bridge import to_parsed_report
from report.models import (
    AnalysisResult,
    CompletedPath,
    CompletedStep,
    ParsedReport,
    code_model_of,
)
from prompts.templates import (
    SEMANTIC_FEASIBILITY_PROMPT,
    SEMANTIC_FEASIBILITY_SYSTEM_PROMPT,
    ERROR_START_LEGEND_DEFAULT,
    ERROR_START_LEGEND_MEMORY_LEAK,
)
from report.source_context import SourceContextExtractor
from services import (
    AssumptionFeasibilityService,
    ConstraintCompletionService,
    GlobalConstraintService,
    PathSelectionService,
    ReportContextService,
    SemanticAnalysisService,
)
from services.path_selection_service import (
    PathSelectionUnavailable,
    PathSpaceExhausted,
)
from graph.pdg.augment import augment_pdg_sdg
from graph.pdg.loader import load_pdg
from graph.pdg.models import SDG
from semantic.domain_facts import (
    domain_facts_from_lines,
    format_domain_facts,
    _is_macro_noise,
)
from semantic.entry_closure import (
    render_entry_closure as _render_entry_closure,
)
from common.conditions import (
    constraints_conflict as _constraints_conflict,
    merge_state as _merge_state,
)
from path.selection_utils import (
    selected_candidate_index as _selected_candidate_index,
)
from path.rendering import (
    MAX_RENDERED_DECISIONS as _MAX_RENDERED_DECISIONS,
    MAX_RENDERED_STATE_CHARS as _MAX_RENDERED_STATE_CHARS,
    clip_state as _clip_state,
    format_blocked_paths as _format_blocked_paths,
    format_candidates as _format_candidates,
    format_selected_branch_blueprint as _format_selected_branch_blueprint,
    format_selected_decisions as _format_selected_decisions,
)
from common.llm_response import (
    extract_code as _extract_code_response,
    parse_json_response as _parse_json_response_text,
    parse_json_response_tolerant as _parse_json_response_tolerant_text,
)
from poc.generation import PocGenerationService

from graph.pdg.slice_mask import SliceMask

# CFG-based feasibility analysis
from graph.cfg.feasibility import (
    extract_assumptions_from_events,
    register_function_index,
)
from graph.cfg.models import (
    AssumptionFact,
)

# CFG branch filter integration (Step 3+4)
from graph.cfg.branch_models import (
    CFGBranchTree,
)

# Report ingestion (stage 1).  The analyzer no longer parses reports itself:
# it asks the frontend for a `LoadedReport` and renders it through the bridge.
from report_frontend import ReportFrontend, ReportRef

logger = logging.getLogger(__name__)

__all__ = [
    "FPAnalyzer",
    "PathSelectionUnavailable",
    "PathSpaceExhausted",
    "_merge_state",
    "_selected_candidate_index",
]

_DEFAULT_MODEL = "deepseek-chat"

# Project-specific hints for LLM prompts (compile-fix and POC generation)
_PROJECT_HINTS: dict[str, dict[str, str]] = {
    "default": {
        "compile_fix": """- Target project: unknown project
- Compiler: clang++-14 with -std=c++17
- Test framework: gtest
- Compilation mode: -fsyntax-only (type/syntax check only, no linking)
- Fix includes, types, namespaces, and API usage as needed.""",
        "poc_context": """Key headers: project-specific headers and standard C++ headers.""",
    },
    "folly": {
        "compile_fix": """- Target project: folly (Facebook Open Source Library)
- Compiler: clang++-14 with -std=c++17
- Test framework: gtest
- Compilation mode: -fsyntax-only (type/syntax check only, no linking)
- Include paths available: folly/, gtest/, standard C++ headers
- For Endian conversion: use `#include <folly/lang/Bits.h>` (NOT `folly/Endian.h` which does not exist)
- For `testing::MatcherBase`: it lives in `testing::internal::MatcherBase` (in `/usr/include/gtest/gtest-matchers.h`)
- For `RWPrivateCursor`: it is `folly::io::RWCursor<folly::io::CursorAccess::PRIVATE>` defined in `folly/io/Cursor.h`
- For `SocketAddress::setFromLocalAddr`: this method is **private** (accessible only within the class). Use the public wrapper `SocketAddress::setFromLocalAddress(NetworkSocket)` instead, or call through a public function that internally invokes `setFromLocalAddr`.
- For `testing::MatcherBase<T>`: this class has **protected** constructor/destructor. You cannot instantiate it directly. Use `testing::Matcher<T>` (which inherits from MatcherBase) or `testing::internal::MatcherBase<T>` through a valid subclass like `testing::Matcher<T>`.""",
        "poc_context": """folly (Facebook Open Source Library). Use `#include <folly/...>` paths.
Key headers: folly/SocketAddress.h, folly/io/Cursor.h, folly/lang/Bits.h.
Test framework: gtest with `#include <gtest/gtest.h>`.""",
    },
    "aria2": {
        "compile_fix": """- Target project: aria2 (lightweight multi-protocol download utility)
- Compiler: clang++-14 with -std=c++17
- Test framework: gtest or standalone main()
- Compilation mode: -fsyntax-only (type/syntax check only, no linking)
- Include paths: deps/wslay/lib/includes/ (for wslay headers)
- Define WSLAY_VERSION="1.1.0" to avoid missing wslayver.h
- For wslay structures: struct wslay_event_msg_source has a union with field "source"
- wslay_event_queue_fragmented_msg_ex takes: ctx, msg_type, source, user_data
- wslay_queue_push returns: 0 on success, non-zero (WSLAY_ERR_NOMEM) on malloc failure
- The opaque function wslay_queue_push internally calls wslay_queue_cell which calls malloc
- wslay_event_recv(ctx) takes ONLY 1 argument: wslay_event_context_ptr ctx
- wslay_event_recv does NOT take data/buffer arguments — it reads WS frames through callbacks.recv_callback
- wslay_event_send(ctx) also takes ONLY 1 argument: wslay_event_context_ptr ctx""",
        "poc_context": """aria2 project with wslay WebSocket library. Use `#include <wslay/wslay.h>` paths.
Key headers: wslay/wslay.h.
Define WSLAY_VERSION="1.1.0" before including wslay headers.
For wslay callbacks: the on_msg_recv callback signature is:
  int callback(wslay_event_context_ptr ctx, const struct wslay_event_on_msg_recv_arg *arg, void *user_data);
struct wslay_event_msg_source is used for event sources (union with "source" field).
IMPORTANT API signatures:
- wslay_event_recv(wslay_event_context_ptr ctx) — takes ONLY ctx (NO data/buffer args). It reads WS frames from callbacks.recv_callback internally.
- wslay_event_send(wslay_event_context_ptr ctx) — takes ONLY ctx. It sends queued messages via callbacks.send_callback.
- The recv_callback you set in struct wslay_event_callbacks feeds raw WS frame bytes to the library.
- wslay_event_context_server_init(ctx, &callbacks, user_data) — callbacks must be non-null, all fields zero-initialized.
Test with standalone main() or gtest.""",
    },
}


# ---------------------------------------------------------------------------
# Step 3.5 helpers — deterministic anchor-vs-constraint feasibility check
# ---------------------------------------------------------------------------


def _find_variable_in_condition(condition: str) -> str | None:
    """Extract the primary variable name from a branch condition expression.

    Handles:
    - Simple names: ``"blockLength_ <= 0"`` → ``"blockLength_"``
    - Member access: ``"obj->field > 5"`` → ``"obj->field"``
    - Pointer: ``"*ptr == 0"`` → ``"ptr"``
    - Function calls: ``"func(arg) == true"`` → ``None`` (too complex)

    Returns ``None`` when extraction is unreliable (fall back to LLM).
    """
    if not condition:
        return None

    # Strip leading negation operators
    text = condition.lstrip("! ")

    # Try to find a simple pattern: name [operator [value]]
    # The variable name is usually the first identifier before a comparison
    # operator, not preceded by a function call.
    import re

    # Heuristic: match first identifier token before a comparison operator,
    # but NOT if preceded by a function call pattern.
    call_match = re.match(r'^[a-zA-Z_]\w*\s*\(', text)
    if call_match:
        return None  # function call — too complex

    # Match: optionally-dereferenced qualified name + operator
    m = re.match(
        r'^(\*?\s*[a-zA-Z_][\w.]*(?:->[a-zA-Z_][\w.]*)*)\s*(==|!=|<=|>=|<|>)\s',
        text,
    )
    if m:
        return m.group(1).strip().lstrip("*").strip()

    # Simple boolean variable (just a name, no operator)
    # Only return if it looks like a C++ identifier
    simple = re.match(r'^[a-zA-Z_]\w*$', text)
    if simple:
        return None  # Too simple — could be a flag, but no comparison to anchor

    return None


def _evaluate_constraint_against_branch(
    anchor_branch: bool,
    condition: str,
    constraint_str: str,
) -> tuple[str, str]:
    """Check whether a concrete constraint is compatible with a branch decision.

    Args:
        anchor_branch: ``True`` = branch taken is TRUE, ``False`` = FALSE.
        condition: The condition expression, e.g. ``"blockLength_ <= 0"``.
        constraint_str: The concretized constraint value, e.g. ``"> 0"``.

    Returns:
        ``("consistent", msg)`` — constraint supports the branch direction.
        ``("contradictory", msg)`` — constraint contradicts the branch direction.
        ``("insufficient_info", msg)`` — cannot determine (fall back to LLM).
    """
    import re

    # Normalise
    cond_stripped = condition.strip()
    constraint_norm = constraint_str.strip()

    # Extract comparison operator and value from condition
    # Patterns: "var [=!]= value", "var <[=] value", "var >[=] value"
    cond_match = re.match(
        r'^[a-zA-Z_][\w.]*(?:->[a-zA-Z_][\w.]*)*\s*(==|!=|<=|>=|<|>)\s*(.+)$',
        cond_stripped,
    )
    if not cond_match:
        return ("insufficient_info", f"Cannot parse condition: {condition}")

    cond_op = cond_match.group(1)
    cond_rhs = cond_match.group(2).strip().rstrip(".")

    # Extract comparison from constraint string.
    # Handle four forms:
    #   1. "> 0"                   — standard range constraint
    #   2. "> 0, default 1M"       — range with extras (parse first token)
    #   3. ">= 10 (from config)"   — range with parenthetical
    #   4. "42"                    — plain numeric (treat as "== 42")
    #   5. "allocated"             — non-numeric (LLM fallback)
    constr_match = re.match(
        r'^\s*(!=|==|<=|>=|<|>)\s*(.+)$',
        constraint_norm,
    )
    if not constr_match:
        # Check for plain numeric value (treat as "== value")
        plain_num = re.match(r'^\s*(\d+(?:\.\d+)?)\s*$', constraint_norm)
        if plain_num:
            constr_op = "=="
            constr_rhs = plain_num.group(1).strip()
        else:
            # Non-numeric constraint like "allocated", "non-null pointer"
            return _check_non_numeric_constraint(
                anchor_branch, cond_op, cond_rhs, constraint_norm,
            )
    else:
        constr_op = constr_match.group(1)
        constr_rhs = constr_match.group(2).strip().rstrip(".")

        # Strip parenthetical and trailing extras from RHS
        # e.g. "0, default 1M" → "0", "0 (from config)" → "0"
        constr_rhs = re.sub(
            r'[,\s(].*$', '', constr_rhs
        ).strip()

    # Parse both sides numerically — if both succeed, do range-overlap check.
    # If one side is non-numeric, fall back to heuristic.
    def _to_num(s: str):
        try:
            return float(s)
        except ValueError:
            return None

    cond_val = _to_num(cond_rhs)
    constr_val = _to_num(constr_rhs)

    if cond_val is None or constr_val is None:
        return ("insufficient_info",
                f"Cannot parse numeric values: condition '{cond_rhs}' vs "
                f"constraint '{constr_rhs}'")

    # Range-overlap check:
    # Both the constraint and the (possibly negated) condition define numeric ranges.
    # We check whether the intersection of the two ranges is non-empty.

    def _range_intersects(
        op_a: str, val_a: float,
        op_b: str, val_b: float,
    ) -> bool:
        """Check if the ranges defined by ``x op_a val_a`` and ``x op_b val_b`` intersect."""
        # Each constraint defines a half-line or point: x < v, x <= v, x > v, x >= v, x == v, x != v
        # Two half-lines intersect iff their directions overlap.
        # E.g. (x > 0) and (x > 5) intersect at (x > 5).
        #      (x > 0) and (x <= 0) do NOT intersect.

        # Handle "!=" specially: it's all values except one point.
        if op_a == "!=":
            if op_b == "!=":
                return True  # two excluded points can't prevent intersection
            if op_b == "==":
                return val_a != val_b  # !=a and ==b intersect iff a != b
            # !=a and {<, <=, >, >=} b: always intersect unless the only intersection is at val_a
            # We need to check if there's a value ≠ val_a that satisfies op_b/val_b
            # For efficiency, return True (the edge case of val_a being the only value
            # satisfying op_b/val_b is rare and handled by LLM fallback)
            return True
        if op_b == "!=":
            return _range_intersects(op_b, val_b, op_a, val_a)  # symmetric

        if op_a == "==":
            if op_b == "==":
                return abs(val_a - val_b) < 1e-9
            # ==a and {<, <=, >, >=} b
            if op_b == "<": return val_a < val_b
            if op_b == "<=": return val_a <= val_b
            if op_b == ">": return val_a > val_b
            if op_b == ">=": return val_a >= val_b
            return False
        if op_b == "==":
            return _range_intersects(op_b, val_b, op_a, val_a)

        # Both are {<, <=, >, >=}
        # Map each to a canonical half-line
        def _to_interval(op, val):
            if op in ("<", "<="):
                return "left", val
            else:  # >, >=
                return "right", val

        side_a, bound_a = _to_interval(op_a, val_a)
        side_b, bound_b = _to_interval(op_b, val_b)

        if side_a == side_b:
            # Both point same direction: x > 0 and x >= 5 → intersect if max(bound) allows
            if side_a == "right":
                return True  # x > 0 and x > 5 always intersect (just take max bound)
            else:
                return True  # x < 0 and x < 5 always intersect (just take min bound)
        else:
            # Opposite directions: x > 0 and x <= 10 → intersect if bounds cross
            right_bound = bound_a if side_a == "right" else bound_b
            left_bound = bound_b if side_b == "left" else bound_a
            # Need the right bound to be STRICTLY LESS than the left bound
            # (for open intervals), or LESS-OR-EQUAL (for closed).
            # x > 5 and x < 5 → no intersection (5 is not > 5)
            # x >= 5 and x <= 5 → intersection at 5
            # x > 5 and x <= 5 → no intersection
            if (op_a in (">=", "<=") or op_b in (">=", "<=")) and right_bound == left_bound:
                return True
            return right_bound < left_bound

    # The condition as written: x cond_op cond_val
    # If anchor_branch is TRUE, we need x to satisfy the condition.
    # If anchor_branch is FALSE, we need x to satisfy the NEGATION.

    if anchor_branch:
        # Need: x satisfies constraint AND x satisfies cond_op cond_val
        return _check_range_intersection(
            constr_op, constr_val, cond_op, cond_val,
            constraint_norm, cond_stripped,
        )
    else:
        # Need: x satisfies constraint AND x does NOT satisfy cond_op cond_val
        # Negation map:
        negation_map = {
            "==": "!=",
            "!=": "==",
            "<": ">=",
            "<=": ">",
            ">": "<=",
            ">=": "<",
        }
        neg_op = negation_map.get(cond_op)
        if neg_op is None:
            return ("insufficient_info",
                    f"Cannot negate operator '{cond_op}'")
        return _check_range_intersection(
            constr_op, constr_val, neg_op, cond_val,
            constraint_norm, f"NOT ({cond_stripped})",
        )


def _check_range_intersection(
    op_a: str, val_a: float,
    op_b: str, val_b: float,
    label_a: str, label_b: str,
) -> tuple[str, str]:
    """Check whether ``x op_a val_a`` and ``x op_b val_b`` have intersecting ranges."""
    if _range_intersects(op_a, val_a, op_b, val_b):
        return ("consistent",
                f"Constraint '{label_a}' and required state '{label_b}' "
                f"have overlapping ranges — feasible")
    else:
        return ("contradictory",
                f"Constraint '{label_a}' requires range {_describe_range(op_a, val_a)}, "
                f"but required state '{label_b}' requires "
                f"{_describe_range(op_b, val_b)} — no overlap")


def _describe_range(op: str, val: float) -> str:
    """Human-readable description of a numeric range."""
    if op == "==":
        return f"== {val}"
    if op == "!=":
        return f"!= {val}"
    if op == "<":
        return f"< {val}"
    if op == "<=":
        return f"<= {val}"
    if op == ">":
        return f"> {val}"
    if op == ">=":
        return f">= {val}"
    return f"{op} {val}"


# Keep the original _range_intersects name for the helper but define it locally
# inside _evaluate_constraint_against_branch.  We also need it at module level
# for testability.  Let's lift it out.

def _range_intersects(
    op_a: str, val_a: float,
    op_b: str, val_b: float,
) -> bool:
    """Check if the ranges defined by ``x op_a val_a`` and ``x op_b val_b`` intersect."""
    if op_a == "!=":
        if op_b == "!=":
            return True
        if op_b == "==":
            return abs(val_a - val_b) > 1e-9
        return True
    if op_b == "!=":
        return _range_intersects(op_b, val_b, op_a, val_a)

    if op_a == "==":
        if op_b == "==":
            return abs(val_a - val_b) < 1e-9
        if op_b == "<":
            return val_a < val_b
        if op_b == "<=":
            return val_a <= val_b
        if op_b == ">":
            return val_a > val_b
        if op_b == ">=":
            return val_a >= val_b
        return False
    if op_b == "==":
        return _range_intersects(op_b, val_b, op_a, val_a)

    # Both are {<, <=, >, >=}
    if op_a in ("<", "<=") and op_b in ("<", "<="):
        return True  # same direction, always intersect
    if op_a in (">", ">=") and op_b in (">", ">="):
        return True  # same direction, always intersect

    # Opposite directions: one is < or <=, the other is > or >=
    right_bound = val_a if op_a in ("<", "<=") else val_b
    left_bound = val_b if op_b in (">", ">=") else val_a

    # Intersection at boundary point is only valid if BOTH sides are inclusive
    if abs(right_bound - left_bound) < 1e-9:
        return "=" in op_a and "=" in op_b

    return left_bound < right_bound


def _check_non_numeric_constraint(
    anchor_branch: bool,
    cond_op: str,
    cond_rhs: str,
    constraint_norm: str,
) -> tuple[str, str]:
    """Handle non-numeric constraints like ``"allocated"``, ``"NULL"``."""
    cond_rhs_upper = cond_rhs.upper()
    is_null_check = cond_rhs_upper in ("NULL", "NULLPTR", "0", "FALSE")
    is_nonnull_check = cond_op in ("!=", "==") and is_null_check

    if is_nonnull_check:
        constraint_lower = constraint_norm.lower().strip()

        # Helper: does the constraint clearly indicate NULL?
        def _clearly_null(s: str) -> bool:
            return s in ("null", "nullptr", "none", "0")
        def _clearly_nonnull(s: str) -> bool:
            return s.startswith("non-") or "non-null" in s or "allocated" in s or "valid" in s

        if _clearly_null(constraint_lower):
            constraint_has_null = True
        elif _clearly_nonnull(constraint_lower):
            constraint_has_null = False
        else:
            # Ambiguous — let LLM handle it
            return ("insufficient_info",
                    f"Constraint '{constraint_norm}' is ambiguous for "
                    f"null check '{cond_op} {cond_rhs}' — needs LLM check")

        if cond_op == "==":
            # "ptr == NULL"
            if anchor_branch:
                # Branch TRUE: ptr IS null
                if constraint_has_null:
                    return ("consistent",
                            f"constraint '{constraint_norm}' indicates NULL, "
                            f"supports TRUE branch of '== NULL'")
                return ("contradictory",
                        f"condition requires NULL, but constraint "
                        f"'{constraint_norm}' does not indicate NULL")
            else:
                # Branch FALSE: ptr is NOT null
                if constraint_has_null:
                    return ("contradictory",
                            f"condition is FALSE (ptr not NULL), but "
                            f"constraint '{constraint_norm}' indicates NULL")
                return ("consistent",
                        f"non-null constraint '{constraint_norm}' supports "
                        f"FALSE branch of '== NULL'")
        else:  # "!="
            # "ptr != NULL"
            if anchor_branch:
                # Branch TRUE: ptr is NOT null
                if constraint_has_null:
                    return ("contradictory",
                            f"condition is TRUE (ptr != NULL), but "
                            f"constraint '{constraint_norm}' indicates NULL")
                return ("consistent",
                        f"non-null constraint '{constraint_norm}' supports "
                        f"TRUE branch of '!= NULL'")
            else:
                # Branch FALSE: ptr IS null
                if constraint_has_null:
                    return ("consistent",
                            f"constraint '{constraint_norm}' indicates NULL, "
                            f"supports FALSE branch of '!= NULL'")
                return ("contradictory",
                        f"condition requires NULL (FALSE branch of '!= NULL'), "
                        f"but constraint '{constraint_norm}' does not indicate NULL")

    return ("insufficient_info",
            f"Non-numeric constraint '{constraint_norm}' for "
            f"condition '{cond_op} {cond_rhs}' — needs LLM check")


def _check_anchor_against_constraints(
    anchor_branch: bool,
    condition_text: str,
    variable: str | None,
    concretized_values: dict[str, str],
) -> tuple[str, str]:
    """Check one anchor event against the concretized constraints.

    Looks up *variable* (if provided) in *concretized_values*, then calls
    :func:`_evaluate_constraint_against_branch` to determine consistency.

    Returns ``("consistent", ...)``, ``("contradictory", ...)``, or
    ``("insufficient_info", ...)``.
    """
    if variable is None:
        return ("insufficient_info",
                f"No variable extracted from condition '{condition_text}' "
                f"— needs LLM check")

    # Look up variable in concretized values
    constraint = concretized_values.get(variable)
    if constraint is None:
        # Try partial match: check if variable is a suffix of any key
        for k, v in concretized_values.items():
            if k.endswith(variable) or variable.endswith(k):
                constraint = v
                break

    if constraint is None:
        return ("insufficient_info",
                f"Variable '{variable}' not found in concretized values "
                f"— needs LLM check")

    return _evaluate_constraint_against_branch(
        anchor_branch=anchor_branch,
        condition=condition_text,
        constraint_str=constraint,
    )


# ---------------------------------------------------------------------------
# Step 4 helper — merge LLM-established state into cumulative dict
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Step 3+4 helper — apply contradictory CFG branch tags to SliceMask
# ---------------------------------------------------------------------------


def _apply_branch_tags_to_mask(
    tree: CFGBranchTree,
    mask: SliceMask,
) -> SliceMask:
    """Apply contradictory branch tags back to the SliceMask.

    Contradictory-verified branches have their CFG blocks removed
    from the mask so subsequent pipeline stages (constraint completion,
    POC generation) also skip them.
    """
    removals: list[tuple[str, int]] = []
    for node in _walk_branch_nodes(tree.root_branches):
        if node.tag and node.tag.verdict == "contradictory":
            fn = node.function_name
            if fn and fn in mask.cfg_retained_blocks:
                # Parse block ID from node_id like "seg0__f_B3_taken"
                import re as _re
                m = _re.search(r'_B(\d+)(?:_taken|_not_taken)?$', node.node_id)
                if m:
                    bid = int(m.group(1))
                    removals.append((fn, bid))
    return mask.without_blocks(removals)


def _walk_branch_nodes(nodes: list) -> list:
    """Walk all branch nodes in a tree (BFS)."""
    result: list = []
    stack = list(nodes)
    while stack:
        n = stack.pop(0)
        result.append(n)
        stack.extend(n.children)
    return result


# ---------------------------------------------------------------------------
# FPAnalyzer
# ---------------------------------------------------------------------------


class FPAnalyzer:
    """Analyze CSA reports, complete path constraints, check feasibility, and generate POCs.

    Feasibility-driven pipeline:
    1. **analyze** — Parse HTML + extract source context (no LLM gap analysis)
    2. **complete_and_verify** — LLM constraint completion + feasibility check
    3. **generate_poc** — LLM POC code generation (if path is feasible)
    """

    # Keep the historical private API as class attributes for callers and
    # tests that invoke these helpers through ``FPAnalyzer``. The
    # implementations live in :mod:`path.rendering`.
    _MAX_RENDERED_DECISIONS = _MAX_RENDERED_DECISIONS
    _MAX_RENDERED_STATE_CHARS = _MAX_RENDERED_STATE_CHARS
    _format_blocked_paths = staticmethod(_format_blocked_paths)
    _clip_state = staticmethod(_clip_state)
    _format_selected_decisions = staticmethod(_format_selected_decisions)
    _format_candidates = staticmethod(_format_candidates)
    _format_selected_branch_blueprint = staticmethod(
        _format_selected_branch_blueprint
    )

    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        model: str = _DEFAULT_MODEL,
        source_root: str | Path = "",
        temperature: float = 0.0,
        # Completion budget per call.  The pipeline's verbose stages were being cut
        # off at the old 4096 default: on read_index-484 five of eight
        # simulated-execution replies ended mid-string at ~12.2k chars, and
        # constraint completion asked for more than the 8192 it was then given
        # (26,279 chars ≈ 8.3k tokens) and had to be salvaged from a repaired
        # prefix.  Measured on this account: `deepseek-chat` returns
        # finish_reason="stop" after 11,000 completion tokens, so the model's cap
        # is well above 8192 — the budget is ours to set.
        max_tokens: int = 16384,
        pdg_path: str | Path | None = None,
        report_format: str | None = None,
        sdg: SDG | None = None,
        compile_commands: str | Path | None = None,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._source_root = str(Path(source_root).resolve()) if source_root else ""
        # The report frontend owns parsing now; ``report_format`` pins an
        # adapter (``--report-format``) when detection would be ambiguous.
        self._report_format = report_format
        self._compile_commands = (
            str(Path(compile_commands).resolve())
            if compile_commands
            else ""
        )
        self._frontend = ReportFrontend(
            source_root=self._source_root or None, report_format=report_format,
        )
        self._source_extractor = SourceContextExtractor(
            project_root=self._source_root or None
        )
        self._sdg: SDG | None = sdg
        self._lite_evidence = ""
        self._global_constraint_bundle = None
        self._global_constraint_solution = None

        # Load PDG if provided
        if self._sdg is None and pdg_path:
            pdg_file = Path(pdg_path)
            if pdg_file.exists():
                try:
                    pdgs = load_pdg(str(pdg_file))
                    self._sdg = SDG(pdgs=pdgs)
                    augment_pdg_sdg(self._sdg)
                    logger.info(
                        "Loaded PDG from %s (%d functions)",
                        pdg_file, len(self._sdg.pdgs),
                    )
                except Exception as e:
                    logger.warning("Failed to load PDG from %s: %s", pdg_file, e)
            else:
                logger.warning("PDG file not found: %s", pdg_file)
        self._project_name: str = ""

        if llm_config:
            self._provider: LLMProvider = ProviderFactory.create(llm_config)
        else:
            self._provider = None

    # ------------------------------------------------------------------
    # Application-facing API
    # ------------------------------------------------------------------
    #
    # The application pipeline consumes this narrow facade rather than the
    # implementation attributes below.  These wrappers preserve current
    # behavior while giving the large analyzer a stable seam for later
    # decomposition into smaller services.

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def sdg(self) -> SDG | None:
        return self._sdg

    @property
    def project_name(self) -> str:
        return self._project_name

    @property
    def domain_facts_text(self) -> str:
        return getattr(self, "_domain_facts_text", "")

    @property
    def lite_evidence(self) -> str:
        return self._lite_evidence

    def ensure_project_name(self, project_name: str) -> None:
        if not self._project_name:
            self._project_name = project_name

    def set_domain_facts_text(self, text: str) -> None:
        self._domain_facts_text = text

    def set_lite_evidence(self, text: str) -> None:
        self._lite_evidence = text

    def extract_class_names_from_path(self, parsed_report: ParsedReport) -> list[str]:
        return self._extract_class_names_from_path(parsed_report)

    def load_global_constraints(
        self,
        source_root: str | None = None,
        target_classes: list[str] | None = None,
    ) -> str:
        return self._load_global_constraints(
            source_root=source_root,
            target_classes=target_classes,
        )

    def select_combination_segments(
        self,
        analysis_result: AnalysisResult,
        completed: CompletedPath,
        segments: list,
        path_space: dict,
        combo: tuple,
    ) -> list[dict] | None:
        return self._select_combination_segments(
            analysis_result, completed, segments, path_space, combo,
        )

    def select_feasible_path_segments(
        self,
        analysis_result: AnalysisResult,
        completed: CompletedPath,
        slice_mask: SliceMask | None = None,
        max_rounds: int = 3,
        segments: list | None = None,
        cfg_cache: dict | None = None,
        hard_constraints: list[str] | None = None,
        blocked_paths: list[str] | None = None,
        blocked_candidates: list[dict] | None = None,
    ) -> list[dict] | None:
        return self._select_feasible_path_segments(
            analysis_result,
            completed,
            slice_mask=slice_mask,
            max_rounds=max_rounds,
            segments=segments,
            cfg_cache=cfg_cache,
            hard_constraints=hard_constraints,
            blocked_paths=blocked_paths,
            blocked_candidates=blocked_candidates,
        )

    def complete_constraints(
        self,
        analysis_result: AnalysisResult,
        previous_conflicts: list[str] | None = None,
        selected_branches: list[dict] | None = None,
    ) -> CompletedPath:
        return self._complete_constraints(
            analysis_result,
            previous_conflicts=previous_conflicts,
            selected_branches=selected_branches,
        )

    def call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> str:
        return self._call_llm(system_prompt, user_prompt, max_tokens=max_tokens)

    def solve_semantic_obligations(
        self,
        context=None,
        obligations=None,
    ) -> dict:
        """Adjudicate typed semantic obligations with one dedicated LLM call."""

        if context is None and self._global_constraint_bundle is not None:
            context = getattr(
                self._global_constraint_bundle,
                "semantic_context",
                None,
            )
        if context is None:
            return {
                "overall": "unknown",
                "obligations": [],
                "missing_information": [
                    "semantic context is unavailable",
                ],
                "raw_response": "",
            }
        if hasattr(context, "to_dict") is False:
            return {
                "overall": "unknown",
                "obligations": [],
                "missing_information": [
                    "semantic context is not a typed SemanticContext",
                ],
                "raw_response": "",
            }
        if self._provider is None:
            raise RuntimeError("LLM provider is not configured")
        return SemanticAnalysisService.adjudicate(
            self._provider,
            context,
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            obligations=obligations,
        )

    def parse_json_response(self, raw: str, context: str) -> dict:
        return self._parse_json_response(raw, context)

    def parse_json_response_tolerant(self, raw: str, context: str) -> dict:
        return self._parse_json_response_tolerant(raw, context)

    def extract_code(self, raw: str) -> str:
        return self._extract_code(raw)

    def extract_callee_sources_for_prompt(self, parsed) -> str:
        return self._extract_callee_sources_for_prompt(parsed)

    def format_selected_branch_blueprint(
        self, selections: list[dict] | None,
    ) -> str:
        return self._format_selected_branch_blueprint(selections)

    def render_repository_entry_closure(self) -> str:
        """Render the repository-entry bridge stored on the semantic context."""

        bundle = self._global_constraint_bundle
        semantic_context = (
            getattr(bundle, "semantic_context", None)
            if bundle is not None
            else None
        )
        closure = getattr(semantic_context, "entry_closure", None)
        return _render_entry_closure(closure)

    def extract_source_context(self, parsed, max_lines: int = 80) -> str:
        return self._source_extractor.extract(parsed).format_for_llm(
            max_lines=max_lines,
        )

    # ------------------------------------------------------------------
    # Step 1: Parse report and extract context (no LLM gap analysis)
    # ------------------------------------------------------------------

    def analyze(
        self,
        report_path: "str | Path | ReportRef",
        source_root: str | Path | None = None,
    ) -> AnalysisResult:
        """Parse a report and extract context without LLM gap analysis.

        In the new feasibility-driven flow, this method only parses the report
        and extracts source context.  LLM calls happen later in
        ``_complete_constraints()`` and ``_check_feasibility()``.

        Args:
            report_path: Path to a report, or a ``ReportRef``
                (``<path>::<finding>``) selecting one finding of a multi-finding
                document.  Any format the frontend supports.
            source_root: Optional project root for source resolution.

        Returns:
            AnalysisResult containing the parsed report and source root.

        Raises:
            ValueError: If report is missing required metadata.
        """
        source_root = source_root or self._source_root
        if source_root:
            self._source_root = str(Path(source_root).resolve())
            self._source_extractor = SourceContextExtractor(
                project_root=self._source_root
            )
            self._frontend = ReportFrontend(
                source_root=self._source_root,
                report_format=self._report_format,
            )

        loaded = self._frontend.load(report_path)
        parsed = to_parsed_report(loaded)
        return self.analyze_report_view(parsed, report_ref=report_path)

    def analyze_report_view(
        self,
        parsed: ParsedReport,
        report_ref: "str | Path | ReportRef | None" = None,
    ) -> AnalysisResult:
        """Build the stage-10 analysis view from an already parsed report.

        Stage 1 has already performed report parsing and source resolution.
        Re-parsing the same document here produced a second independent model
        whose identity depended on file state rather than on the work item.
        """

        # The frontend builds a code model per report and knows nothing of the
        # PDG (it is format-only); the analyzer does, so it hands its model the
        # answer to "where is this function defined?" before anything reads a
        # function body through it.  Stage 2 registers the same fact on *its*
        # model — this is a second parse of the same report, so it needs its
        # own.
        register_function_index(
            code_model_of(parsed, self._source_root), self._sdg, self._source_root,
        )

        result = AnalysisResult(
            parsed_report=parsed,
            source_root=self._source_root,
        )

        return result

    # ------------------------------------------------------------------
    # SliceMask builder
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Slice variable analysis for constraint completion
    # ------------------------------------------------------------------

    @staticmethod
    def _format_constraints_for_prompt(completed: CompletedPath) -> str:
        """Format completed constraints as a string for LLM prompts."""
        constraints_lines = [
            f"  - [{s.new_event_kind}] {s.description}"
            + (f"  (concretized: {s.concretization})" if s.concretization else "")
            for s in completed.completed_steps
        ]
        constraints_str = "\n".join(constraints_lines) if constraints_lines else "  (none)"

        preconditions_str = "\n".join(
            f"  - {p}" for p in completed.preconditions
        ) if completed.preconditions else "  (none)"

        concretized_str = "\n".join(
            f"  - {k} = {v}" for k, v in completed.concretized_values.items()
        ) if completed.concretized_values else "  (none)"

        return constraints_str, preconditions_str, concretized_str

    # ------------------------------------------------------------------
    # Step 3: Single-Path Feasibility Check (reported path only)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Step 2.7: State Lifecycle Analysis — cross-function state tracking
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Step 3.5: Early Feasibility Check — anchor events vs constraints
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Semantic finite-domain (range-variable) conflict check
    # ------------------------------------------------------------------
    def _semantic_range_conflict_check(self, parsed: ParsedReport) -> list[str]:
        """Check the reported path as a whole for a range/finite-domain conflict.

        CSA may report as "feasible" a path that forces a guard-pinned variable
        (one compared against a small set of fixed constants, often produced by an
        opaque constant factory such as ``fourcc``) to be simultaneously inside and
        outside its pinned set — e.g. a null deref reached by taking every
        pointer-assigning dispatch arm FALSE, while the enclosing region that gates
        the deref is only entered when the variable equals one of those same tags.

        The variable's recovered finite domain (see domain_facts) is injected as
        semantic-completion evidence and the LLM is asked (SEMANTIC_FEASIBILITY)
        whether the reported path constraints conflict on such a variable.  On
        ``contradictory`` the report is FP; the conflict is returned so the caller's
        existing FP short-circuit (before Step 4 path selection) fires.

        Best effort and conservative: if no guard-pinned variable is recovered, or
        the LLM is not decisive, no conflict is returned.
        """
        snippets = getattr(parsed, "source_snippets", None) or {}
        if not snippets:
            return []
        bug_fn = getattr(parsed.metadata, "function_name", "") or ""
        bug_line = int(getattr(parsed.metadata, "bug_line", 0) or 0)

        # Clean control skeleton (drop READ1/READVECTOR macro-expanded noise).
        clean = {
            ln: txt
            for ln, txt in snippets.items()
            if not _is_macro_noise(txt)
        }
        if not clean:
            return []
        skeleton = "\n".join(f"{ln}: {clean[ln]}" for ln in sorted(clean))
        facts_text = format_domain_facts(
            domain_facts_from_lines(clean, function_name=bug_fn)
        )
        if not facts_text:
            # No guard-pinned / finite-domain variable => nothing to conflict.
            return []

        # Reconstruct the reported control decisions over control lines only, so
        # macro-internal READ loops (about `ret`, not the guard variable) are excluded.
        clean_lines = set(clean)
        events: list[str] = []
        for evt in getattr(parsed, "path_events", []) or []:
            if not evt.get("is_control_flow"):
                continue
            line = int(evt.get("line_number", 0) or 0)
            if line <= 0 or line not in clean_lines:
                continue
            desc = evt.get("description", "") or ""
            bc = evt.get("branch_condition")
            if bc in (True, False):
                events.append(f"L{line}: {'TRUE' if bc else 'FALSE'}")
            elif "condition is true" in desc or "is true" in desc:
                events.append(f"L{line}: TRUE (region entry)")
        if not events:
            # No usable control decision over the guard variable.
            return []

        # LLM prompt — scalars are .format()-substituted; skeleton + facts are
        # appended RAW afterwards because C++ source contains '{' / '}'.
        prompt = SEMANTIC_FEASIBILITY_PROMPT.format(
            bug_type=getattr(parsed.metadata, "bug_type", "") or "",
            bug_function=bug_fn or "(unknown)",
            bug_location=getattr(parsed.metadata, "bug_file", "") or "",
            bug_line=bug_line,
            path_decisions="\n".join(events),
        )
        prompt += (
            "\n\n### Bug-Function Control Source (report region)\n"
            f"```cpp\n{skeleton}\n```\n"
        )
        prompt += (
            "\n\n### Recovered Guard-Pinned Finite-Domain Facts (semantic completion)\n"
            f"{facts_text}\n"
        )
        try:
            raw = self._call_llm(SEMANTIC_FEASIBILITY_SYSTEM_PROMPT, prompt)
            data = self._parse_json_response(raw, "semantic_feasibility")
        except (RuntimeError, json.JSONDecodeError) as e:
            logger.warning("Semantic feasibility LLM call failed: %s", e)
            return []

        determination = data.get("determination", "consistent")
        logger.info(
            "Semantic feasibility → %s (guard var: %s)",
            determination,
            data.get("guard_variable", "(unknown)"),
        )
        if determination == "contradictory":
            reason = (
                data.get("detected_contradiction")
                or data.get("reasoning")
                or "guard variable forced into contradictory memberships on the path"
            )
            return [
                "Semantic finite-domain conflict: "
                f"({data.get('guard_variable', 'guard var')}) {reason}"
            ]
        return []

    def semantic_fp_reason(self, parsed: ParsedReport) -> str | None:
        """Decisive pre-enumeration FP gate: reason string or None.

        Runs :meth:`_semantic_range_conflict_check` on the reported path.  When the
        reported path forces a guard-pinned / finite-domain variable into a
        self-contradiction (admitted into a deref region only when ``h ∈ S``, yet
        every pointer-assigning dispatch arm taken FALSE so the pointer stays null),
        returns a human-readable FP explanation so the caller can short-circuit
        BEFORE enumerating the (huge) path space.  Returns ``None`` otherwise
        (no conflict, or the LLM was not decisive) — the pipeline proceeds normally.
        """
        conflicts = self._semantic_range_conflict_check(parsed)
        return " ".join(conflicts) if conflicts else None

    # ------------------------------------------------------------------
    # Step 4: Segment-by-Segment Feasible Path Selection
    # ------------------------------------------------------------------

    def _check_global_path_consistency(
        self,
        analysis_result: AnalysisResult,
        completed: CompletedPath,
        selections: list[dict],
        constraints_str: str,
        global_constraints: str,
        segments: list | None = None,
    ) -> dict:
        """Delegate the global merge check to the path-selection service."""
        return PathSelectionService(self).check_global_consistency(
            analysis_result=analysis_result,
            completed=completed,
            selections=selections,
            constraints_str=constraints_str,
            global_constraints=global_constraints,
            segments=segments,
        )

    def _select_combination_segments(
        self,
        analysis_result: AnalysisResult,
        completed: CompletedPath,
        segments: list,
        path_space: dict,
        combo: tuple,
    ) -> list[dict] | None:
        """Build and conflict-check one deterministic path combination."""
        return PathSelectionService(self).select_combination(
            analysis_result,
            completed,
            segments,
            path_space,
            combo,
        )

    def _select_feasible_path_segments(
        self,
        analysis_result: AnalysisResult,
        completed: CompletedPath,
        slice_mask: SliceMask | None = None,
        max_rounds: int = 3,
        segments: list | None = None,
        cfg_cache: dict | None = None,
        hard_constraints: list[str] | None = None,
        blocked_paths: list[str] | None = None,
        blocked_candidates: list[dict] | None = None,
    ) -> list[dict] | None:
        """Select a globally feasible path with conflict-driven learning."""
        return PathSelectionService(self).select_feasible(
            analysis_result,
            completed,
            slice_mask=slice_mask,
            max_rounds=max_rounds,
            segments=segments,
            cfg_cache=cfg_cache,
            hard_constraints=hard_constraints,
            blocked_paths=blocked_paths,
            blocked_candidates=blocked_candidates,
        )

    # ------------------------------------------------------------------
    # Assumption feasibility checking (between branch filter and path selection)
    # ------------------------------------------------------------------

    def check_assumptions_feasibility(
        self,
        segments: list,
        parsed,
        global_constraints: str = "",
    ) -> tuple[list[str], dict[str, str]]:
        """Check assumptions and derive hard constraints for path selection."""
        return AssumptionFeasibilityService(self).check(
            segments,
            parsed,
            global_constraints,
        )

    def check_global_constraints(self, parsed: ParsedReport) -> dict:
        """Build and solve the report's complete data-constraint bundle."""
        result = GlobalConstraintService(
            source_root=self._source_root,
            sdg_provider=lambda: self._sdg,
            compile_commands=self._compile_commands,
            llm_call=self._call_llm,
            json_parser=self._parse_json_response,
        ).analyze(parsed)
        self._global_constraint_bundle = result.bundle
        self._global_constraint_solution = result.solution
        logger.info(
            "Global constraints: %s (%d facts, %d source effects, %d contradiction(s))",
            result.solution["status"],
            len(result.bundle.facts),
            len(result.bundle.effects),
            len(result.solution["contradictions"]),
        )
        return result.solution

    @property
    def global_constraint_bundle(self):
        return self._global_constraint_bundle

    @property
    def global_constraint_solution(self) -> dict | None:
        return self._global_constraint_solution

    def _build_hard_constraints_from_assumptions(
        self,
        facts: list[AssumptionFact],
        tier2_results: dict | None = None,
    ) -> list[str]:
        """Compatibility wrapper for the assumption-feasibility service."""
        return AssumptionFeasibilityService(self).build_hard_constraints(
            facts,
            tier2_results,
        )

    def _check_constraint_conflict(
        self,
        segment,
        parsed,
        hard_constraints: list[str],
    ) -> str | None:
        """Check whether CSA assumptions in *segment* conflict with *hard_constraints*.

        Returns a human-readable conflict description if a contradiction is
        found, or ``None`` if all assumptions are compatible (or no assumptions
        are extractable).

        This is called from :meth:`_select_all_segments` **before** branch
        candidate computation.  When a conflict is detected, the path selection
        returns ``None`` (FP) — the conflict detection is *part of* path
        selection, not a separate pre-filter.
        """
        if not hard_constraints:
            return None
        if parsed is None or not hasattr(parsed, "path_events"):
            return None

        facts = extract_assumptions_from_events(
            parsed.path_events,
            getattr(segment, "event_range", (0, 0)),
            segment_index=getattr(segment, "segment_index", 0),
        )
        if not facts:
            return None

        for fact in facts:
            for hc in hard_constraints:
                if _constraints_conflict(fact, hc):
                    return (
                        f"Hard constraint '{hc}' contradicts CSA assumption "
                        f"'{fact.variable} {fact.operator} {fact.value}' "
                        f"at Event #{fact.event_number} L{fact.line_number}"
                    )

        return None

    # ------------------------------------------------------------------
    # Tier-1 + Tier-2 (unchanged internals)
    # ------------------------------------------------------------------

    def _layer1_rule_check(
        self,
        fact: AssumptionFact,
        global_constraints: str,
    ) -> str:
        """Compatibility wrapper for the deterministic assumption check."""
        return AssumptionFeasibilityService.layer1_rule_check(
            fact,
            global_constraints,
        )

    def _layer2_llm_check(
        self,
        uncertain_facts: list[AssumptionFact],
        cumulative_state: str,
        global_constraints: str,
        segment,
        parsed,
    ) -> dict:
        """Compatibility wrapper for the LLM assumption check."""
        return AssumptionFeasibilityService(self).layer2_llm_check(
            uncertain_facts,
            cumulative_state,
            global_constraints,
            segment,
            parsed,
        )

    # ------------------------------------------------------------------
    # conflict-driven path selection
    # ------------------------------------------------------------------

    def _select_all_segments(
        self,
        segments: list,
        shortest_pc: object,
        constraints_str: str,
        parsed: object,
        global_constraints: str,
        hard_constraints: list[str] | None = None,
        blocked_paths: list[str] | None = None,
        blocked_candidates: list[dict] | None = None,
    ) -> dict[int, dict] | None:
        """Compatibility wrapper for the extracted selection service."""
        return PathSelectionService(self)._select_all_segments(
            segments=segments,
            shortest_pc=shortest_pc,
            constraints_str=constraints_str,
            parsed=parsed,
            global_constraints=global_constraints,
            hard_constraints=hard_constraints,
            blocked_paths=blocked_paths,
            blocked_candidates=blocked_candidates,
        )

    def _reselect_conflicting(
        self,
        segments: list,
        current_selections: dict[int, dict],
        conflict_segs: set[int],
        shortest_pc: object,
        accumulated_patterns: list,
        learner: object,
        round_num: int,
        constraints_str: str,
        parsed: object,
        blocked_paths: list[str] | None = None,
    ) -> dict[int, dict] | None:
        """Compatibility wrapper for the extracted selection service."""
        return PathSelectionService(self)._reselect_conflicting(
            segments=segments,
            current_selections=current_selections,
            conflict_segments=set(conflict_segs),
            shortest_pc=shortest_pc,
            accumulated_patterns=accumulated_patterns,
            learner=learner,
            round_number=round_num,
            constraints_str=constraints_str,
            parsed=parsed,
            blocked_paths=blocked_paths,
        )

    @staticmethod
    def _is_memory_leak(bug_type: str) -> bool:
        """Check if the bug type is a memory leak."""
        return bug_type.lower().strip() == "memory leak"

    @staticmethod
    def _get_error_start_legend(bug_type: str) -> str:
        """Get the bug-type-specific ⚠ legend for the gap analysis prompt."""
        if FPAnalyzer._is_memory_leak(bug_type):
            return ERROR_START_LEGEND_MEMORY_LEAK
        return ERROR_START_LEGEND_DEFAULT

    # ------------------------------------------------------------------
    # Step 2: Complete path via LLM
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Step 2a (new): Constraint Completion — identify + fill ALL implicit
    #                constraints in one LLM pass (no gap analysis needed)
    # ------------------------------------------------------------------

    def _complete_constraints(
        self, analysis_result: AnalysisResult,
        previous_conflicts: list[str] | None = None,
        selected_branches: list[dict] | None = None,
    ) -> CompletedPath:
        """Delegate LLM constraint completion to the service layer."""
        return ConstraintCompletionService(self).complete(
            analysis_result,
            previous_conflicts=previous_conflicts,
            selected_branches=selected_branches,
        )

    # ------------------------------------------------------------------
    # Step 2b: Verification — check if gaps are resolved after completion
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Step 2c (new): Feasibility Check — verify completed constraints
    #                have no logical contradictions
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Global constraints loading
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_class_names_from_path(parsed_report: ParsedReport) -> list[str]:
        """Extract likely class names from path events (heuristic).

        Looks for ``ClassName::methodName`` patterns in event descriptions,
        bug file paths, and the function name.
        """
        return ReportContextService.extract_class_names(parsed_report)

    def _load_global_constraints(
        self, source_root: str | None = None,
        target_classes: list[str] | None = None,
    ) -> str:
        """Load or mine project-wide constraints for the current project.

        *target_classes* filters the output to include only constraints
        relevant to those classes, keeping the prompt compact.

        Returns formatted text suitable for inclusion in the LLM prompt.
        """
        return self._report_context_service().load_global_constraints(
            source_root,
            target_classes,
        )

    # ------------------------------------------------------------------
    # CFG-based feasibility check (In-Report FP detection)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Step 3: Generate POC via LLM
    # ------------------------------------------------------------------

    def _extract_callee_sources_for_prompt(self, parsed) -> str:
        """Bodies of the path's callees, for the POC and audit prompts.

        Shared by :meth:`generate_poc` and
        :class:`~poc.simulation.SimulationVerifier`
        (via ``self._analyzer``), so the generator and the auditor judge the
        same evidence.  Always best-effort: returns ``""`` on any failure, and
        never raises into the pipeline.
        """
        return self._report_context_service().extract_callee_sources(parsed)

    def generate_poc(
        self, completed: CompletedPath, analysis: AnalysisResult,
        selected_branches: list[dict] | None = None,
    ) -> str:
        """Generate a POC test harness from the completed path.

        Args:
            completed: The result from complete_path().
            analysis: The original analysis result (for source context).
            selected_branches: Optional path selections (per-segment branch
                decisions).  When provided, the generated POC is forced to
                drive the inputs along THIS specific feasible path, so a
                different selection yields a genuinely different test case.

        Returns:
            C++ source code for a POC test case.
        """
        return PocGenerationService(
            self,
            _PROJECT_HINTS,
        ).generate(
            completed,
            analysis,
            selected_branches=selected_branches,
        )

    # ------------------------------------------------------------------
    # Step 4: POC with Compilation Fix Loop
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # One-shot: analyze → complete → generate POC
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Helper: build event source index
    # ------------------------------------------------------------------

    def _build_event_source_index(
        self, parsed: ParsedReport,
    ) -> dict[int, str]:
        """Build ``{line_number: source_line}`` for path events.

        Since path events don't carry ``file_path``, we infer the source file
        from the calling-context class name (e.g. ``Calling 'BitfieldMan::method'``)
        and look up ``ClassName.cc`` / ``ClassName.cpp`` in the project root.

        Returns a dict keyed by line number (for control-flow events).
        """
        return self._report_context_service().build_event_source_index(parsed)

    def _report_context_service(self) -> ReportContextService:
        return ReportContextService(
            source_root=self._source_root,
            project_name=self._project_name,
            source_extractor=self._source_extractor,
        )

    # ------------------------------------------------------------------
    # LLM call helpers
    # ------------------------------------------------------------------

    def _call_llm(self, system_prompt: str, user_prompt: str,
                  max_tokens: int | None = None) -> str:
        """Make an LLM call and return the raw response text.

        *max_tokens* overrides this analyzer's budget for this one call (use it
        for stages whose reply is intrinsically long).  A reply cut off at the
        budget is logged as a warning: without it a truncated response looks
        exactly like a model producing malformed JSON, which is how five of
        eight simulated-execution rounds on read_index-484 lost their verdict and
        silently fell back to a regex over an incomplete document.
        """
        if not self._provider:
            raise RuntimeError(
                "No LLM provider configured. Pass llm_config to FPAnalyzer constructor."
            )

        budget = max_tokens or self._max_tokens
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        request = LLMRequest(
            messages=messages,
            model=self._model,
            temperature=self._temperature,
            max_tokens=budget,
        )

        logger.info("Sending LLM request (model=%s, max_tokens=%d)...",
                    self._model, budget)
        start = time.monotonic()
        response = self._provider.send(request)
        elapsed = time.monotonic() - start
        logger.info(
            "LLM response received in %.1fs (%d chars, finish_reason=%s)",
            elapsed, len(response.content or ""), response.finish_reason,
        )
        if response.finish_reason in ("length", "max_tokens"):
            logger.warning(
                "LLM response TRUNCATED at max_tokens=%d (%d chars): the tail is "
                "missing, so any JSON/code in it is incomplete. Raise the budget "
                "for this call (max_tokens= is accepted by _call_llm) or make the "
                "caller parse tolerantly.",
                budget, len(response.content or ""),
            )

        return response.content

    @staticmethod
    def _parse_json_response(raw: str, context: str) -> dict:
        """Extract JSON from LLM response, handling markdown fences.

        Also handles truncated responses where the closing `` ``` `` fence
        is missing (response cut off at token limit).
        """
        return _parse_json_response_text(raw, context)

    @staticmethod
    def _parse_json_response_tolerant(raw: str, context: str) -> dict:
        """Like :meth:`_parse_json_response`, but attempts to salvage an LLM
        response truncated at the token limit (e.g. an unterminated string) by
        repairing the cut-off JSON instead of failing.  Falls back to the strict
        parse first so fully-valid responses are handled identically."""
        return _parse_json_response_tolerant_text(raw, context)

    @staticmethod
    def _parse_completed_constraints(
        data: dict, analysis_result: AnalysisResult
    ) -> CompletedPath:
        """Parse the LLM's constraint-completion response into a CompletedPath.

        Builds the constraint-completion result consumed by POC generation.
        """
        raw_steps = data.get("completed_steps", [])
        steps: list[CompletedStep] = []
        for s in raw_steps:
            # Sanitize concretization: LLM sometimes returns nested objects
            # (e.g. {"filterBitfield_": {"str": null, "int": null}})
            # instead of flat key-value pairs. Flatten or skip empty entries.
            raw_conc = s.get("concretization")
            conc: dict[str, str | int | float | bool] | None = None
            if isinstance(raw_conc, dict):
                cleaned: dict[str, str | int | float | bool] = {}
                for k, v in raw_conc.items():
                    if isinstance(v, dict):
                        # Nested dict — extract the first non-None leaf value
                        leaf = next((lv for lv in v.values() if lv is not None), None)
                        if leaf is not None:
                            cleaned[k] = leaf
                    elif v is not None:
                        cleaned[k] = v
                if cleaned:
                    conc = cleaned

            steps.append(CompletedStep(
                new_event_kind=s.get("new_event_kind", "event"),
                description=s.get("description", ""),
                file_path=s.get("file_path", ""),
                line_number=int(s["line_number"]) if s.get("line_number") is not None else 0,
                concretization=conc,
            ))

        return CompletedPath(
            completed_steps=steps,
            final_path_summary=data.get("final_path_summary", ""),
            preconditions=data.get("preconditions", []),
            concretized_values=data.get("concretized_values", {}),
        )

    @staticmethod
    def _extract_code(raw: str) -> str:
        """Extract C++ code from LLM response, stripping markdown fences."""
        return _extract_code_response(raw)

    # ------------------------------------------------------------------
    # Enhanced context formatting & validation
    # ------------------------------------------------------------------

    @staticmethod
    def _format_error_start_info(
        error_start_event: dict | None,
        bug_type: str = "",
    ) -> str:
        """Format Error Start event info for the LLM prompt.

        Returns a string section to be included in the prompt, or
        a note that no explicit Error Start marker was found.

        The description is bug-type-aware: for Memory Leak reports the
        Error Start is described as the allocation site rather than an
        undefined/garbage value origin.
        """
        is_memory_leak = FPAnalyzer._is_memory_leak(bug_type)

        if error_start_event:
            if is_memory_leak:
                return (
                    f"\n## Error Start Event (Allocation Site)\n"
                    f"The memory that could be leaked is allocated at:\n"
                    f"- Event #{error_start_event.get('event_number', '?')}\n"
                    f"- Line {error_start_event.get('line_number', '?')}\n"
                    f"- Description: {error_start_event.get('description', '')}\n"
                    f"- File: {error_start_event.get('file_path', '')}\n"
                    f"Trace this allocated pointer through subsequent events "
                    f"to determine if it reaches a free or is leaked.\n"
                )
            return (
                f"\n## Error Start Event (Value Origin)\n"
                f"The undefined/garbage value originates at:\n"
                f"- Event #{error_start_event.get('event_number', '?')}\n"
                f"- Line {error_start_event.get('line_number', '?')}\n"
                f"- Description: {error_start_event.get('description', '')}\n"
                f"- File: {error_start_event.get('file_path', '')}\n"
                f"Trace this value through subsequent events to identify root cause.\n"
            )

        if is_memory_leak:
            return (
                "\n## Error Start (No Explicit Marker)\n"
                "No explicit 'Error Start' event was found in this path. "
                "Infer the allocation site from context:\n"
                "- Look for malloc/calloc/realloc calls near the beginning of the path\n"
                "- The allocated memory that could be leaked must be identified\n"
            )
        return (
            "\n## Error Start (No Explicit Marker)\n"
            "No explicit 'Error Start' event was found in this path. "
            "You MUST infer the origin of the undefined/garbage value from context:\n"
            "- Look for uninitialized local variables near the start of the path\n"
            "- Look for opaque function return values treated as uninitialized\n"
            "- Look for allocated memory assumed to contain garbage\n"
            "- The earliest point where the value could become undefined\n"
        )

    # ------------------------------------------------------------------
    # Classification: TP (real bug) vs FP (false positive)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # convenience: skip LLM and use mock data for testing
    # ------------------------------------------------------------------
