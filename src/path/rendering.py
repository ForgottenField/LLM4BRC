"""Prompt-safe rendering helpers for path selection."""

from __future__ import annotations

MAX_RENDERED_DECISIONS = 40
MAX_RENDERED_STATE_CHARS = 2000


def clip_state(state: object) -> str:
    text = state if isinstance(state, str) else str(state or "")
    if len(text) <= MAX_RENDERED_STATE_CHARS:
        return text
    return (
        f"{text[:MAX_RENDERED_STATE_CHARS]}\n… [state truncated for the prompt: "
        f"{len(text)} characters total]"
    )


def format_selected_decisions(decisions: list) -> str:
    if not decisions:
        return "linear (no branches)"
    shown = decisions[:MAX_RENDERED_DECISIONS]
    parts = [f"L{item['line']}:{item['branch']}" for item in shown]
    hidden = len(decisions) - len(shown)
    if hidden:
        parts.append(f"(+{hidden} more, {len(decisions)} total)")
    return "; ".join(parts)


def format_candidates(candidates: list, postcondition=None) -> str:
    lines: list[str] = []
    if postcondition and getattr(postcondition, "condition_expr", None):
        line = getattr(postcondition, "source_line", 0)
        direction = "TRUE" if getattr(postcondition, "branch_taken", True) else "FALSE"
        lines.extend([
            f"**⚠ Hard constraint**: Branch at L{line} MUST take the "
            f"**{direction}** branch (CSA report direction). "
            "Candidates violating this are INFEASIBLE.",
            "",
        ])
    for index, (decisions, metrics) in enumerate(candidates):
        lines.append(
            f"**Candidate #{index + 1}** "
            f"(S={getattr(metrics, 'S', 0)}, "
            f"C={getattr(metrics, 'C', 0)}, "
            f"V={getattr(metrics, 'V', 0)})"
        )
        if decisions:
            shown = decisions[:MAX_RENDERED_DECISIONS]
            for decision in shown:
                side = "TRUE" if getattr(decision, "branch_taken", True) else "FALSE"
                condition = (
                    getattr(decision, "condition_expr", "")
                    or getattr(decision, "node_id", "?")
                )
                lines.append(f"  - {condition} → {side}")
            hidden = len(decisions) - len(shown)
            if hidden:
                lines.append(
                    f"  - … (+{hidden} more branch decisions in this "
                    f"candidate — {len(decisions)} total)"
                )
        else:
            lines.append("  (no branch decisions — linear path)")
        lines.append("")
    return "\n".join(lines)


def format_blocked_paths(blocked_paths: list[str]) -> str:
    lines = "\n".join(f"  - {path}" for path in blocked_paths)
    return (
        "\n\n### AVOID previously-tried conflict paths\n"
        "The following complete branch combinations were already selected "
        "and their simulated execution was conflicted / could not reach the "
        "bug (abandoned). You MUST NOT re-derive any of these exact "
        f"combinations. Choose a DIFFERENT feasible branch combination.\n{lines}\n"
    )


def format_selected_branch_blueprint(selections: list[dict] | None) -> str:
    if not selections:
        return ""
    lines: list[str] = []
    for selection in selections:
        segment_index = selection.get("segment_index", "?")
        decisions = selection.get("branch_decisions", []) or []
        state = selection.get("established_state", "")
        lines.append(f"Segment {segment_index}:")
        if decisions:
            for decision in decisions[:MAX_RENDERED_DECISIONS]:
                condition = (
                    decision.get("condition", "")
                    or decision.get("condition_expr", "")
                )
                line = (
                    decision.get("line")
                    or decision.get("source_line")
                    or "?"
                )
                if str(decision.get("kind") or "").lower() == "call":
                    lines.append(
                        f"  - L{line}: call `{condition}` (call occurrence; "
                        "its return value is constrained by the callee's "
                        "selected branches)"
                    )
                    continue
                taken = (
                    "TRUE" if decision.get("branch_taken", True) else "FALSE"
                )
                lines.append(f"  - L{line}: condition `{condition}` → {taken}")
            hidden = len(decisions) - MAX_RENDERED_DECISIONS
            if hidden > 0:
                lines.append(
                    f"  - … (+{hidden} more decisions on this segment's path "
                    f"— {len(decisions)} in total)"
                )
        else:
            lines.append("  (linear — no branch decisions)")
        lines.append(
            f"  Established state: {clip_state(state)}"
            if state
            else "  Established state: (none)"
        )
    blueprint = "\n".join(lines)
    return (
        "\n\n## Selected Feasible Path (Branch Blueprint)\n"
        "The path selector chose the following per-segment branch "
        "decisions as a globally-consistent feasible path. You MUST "
        "concretize values / write the test case to force EXACTLY these "
        "decisions (no other branch combination). If these decisions are "
        "mutually impossible, state so rather than silently substituting "
        "a different combination:\n\n"
        f"{blueprint}"
    )
