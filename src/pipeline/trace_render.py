"""Render a CFG-pruned trace as source-oriented code for LLM consumption."""

from __future__ import annotations

from bisect import bisect_left
from pathlib import Path

from pipeline.function_catalog import FunctionCatalog, FunctionTarget
from pipeline.trace_path import (
    BranchAnchor,
    ExecutedCodeRegion,
    TraceAnchor,
    TraceExecution,
)


def render_trace_execution(
    trace: TraceExecution,
    function_catalog: FunctionCatalog,
    *,
    include_line_numbers: bool = True,
    include_cfg_fragments: bool = False,
    include_step_annotations: bool = True,
    max_anchor_message_chars: int = 300,
    selected_branch_outcomes: tuple[dict[str, object], ...] | None = None,
) -> str:
    """Render selected CFG blocks as structured source plus exact fragments."""
    path_specific = selected_branch_outcomes is not None
    coverage = (
        "// Global trace coverage: "
        f"anchors={trace.anchor_coverage.get('function', 0)}/"
        f"{trace.anchor_coverage.get('total', 0)}, "
        f"CFG branches={trace.branch_coverage.get('selected', 0)}/"
        f"{trace.branch_coverage.get('branches', 0)}, "
    )
    coverage += (
        "selected branch outcomes="
        f"{len(selected_branch_outcomes or ())}; "
        "global Stage 2 unknown-branch diagnostics omitted"
        if path_specific else
        f"unknown branches={trace.unknown_branches}"
    )
    sections = [coverage]
    expansion = trace.graph_expansion or {}
    if expansion:
        cache = expansion.get("cache") or {}
        sections.append(
            "// Interprocedural expansion: "
            f"expanded_functions={len(expansion.get('expanded_functions') or ())}, "
            f"call_sites={len(expansion.get('call_sites') or ())}, "
            f"cache_status={cache.get('status') or 'unknown'}"
        )
        call_sites = tuple(expansion.get("call_sites") or ())
        if call_sites:
            sections.append("\n".join([
                "// Resolved call boundaries:",
                *(
                    "// - "
                    f"{site.get('caller') or '<unknown>'}:"
                    f"{site.get('line', 0)} -> "
                    f"{site.get('callee') or '<unknown>'} "
                    f"[{site.get('kind') or 'unknown'}/"
                    f"{site.get('status') or 'unknown'}; "
                    f"confidence={site.get('resolution_confidence') or 'low'}]"
                    for site in call_sites
                ),
            ]))
    connectivity = trace.connectivity or {}
    unknown_branches = tuple(connectivity.get("unknown_branches") or ())
    if path_specific:
        if selected_branch_outcomes:
            sections.append("\n".join([
                "// Selected-path branch outcomes:",
                *(
                    "// - "
                    f"{item.get('function_name') or '<unknown>'}:"
                    f"{item.get('line', 0)} "
                    f"{item.get('outcome') or '?'} "
                    f"{item.get('condition') or '<condition unavailable>'}"
                    + (
                        f" [{item.get('branch_id')}]"
                        if item.get("branch_id") else ""
                    )
                    for item in selected_branch_outcomes
                ),
            ]))
    elif unknown_branches:
        sections.append("\n".join([
            "// Unresolved branch conditions:",
            *(
                "// - "
                f"{item.get('function_name') or '<unknown>'}:"
                f"{item.get('line', 0)} "
                f"{item.get('condition') or '<condition unavailable>'} "
                f"[scope={item.get('execution_scope') or 'unknown'}; "
                f"{(
                    'via=' + str(item.get('caller_function')) + ':' +
                    str(item.get('call_line')) + '; '
                ) if item.get('caller_function') else ''}"
                f"{item.get('cfg_status') or 'unknown'}; "
                f"{(item.get('reason') or '').strip()}]"
                for item in unknown_branches
            ),
        ]))
    uncertain_calls = tuple(connectivity.get("uncertain_calls") or ())
    if uncertain_calls:
        sections.append("\n".join([
            "// Uncertain call boundaries:",
            *(
                "// - "
                f"{item.get('caller') or '<unknown>'}:"
                f"{item.get('line', 0)} -> {item.get('callee') or '?'} "
                f"[{item.get('uncertainty') or 'unknown'}; "
                f"execution={item.get('execution_certainty') or 'unknown'}; "
                f"confidence={item.get('confidence') or 'low'}]"
                for item in uncertain_calls
            ),
        ]))
    backward = connectivity.get("backward_reachability") or {}
    entry_preconditions = tuple(
        backward.get("entry_preconditions") or ()
    )
    if entry_preconditions:
        backward_lines = ["// Backward reachability entry guards:"]
        for item in entry_preconditions:
            backward_lines.append(
                "// - "
                f"{item.get('caller_function') or '<unknown>'}:"
                f"{item.get('call_line', 0)} -> "
                f"{item.get('root_function') or '<unknown>'} requires "
                f"({item.get('condition') or '<condition unavailable>'}) "
                f"[guard_line={item.get('line', 0)}; "
                f"confidence={item.get('confidence') or 'low'}]"
            )
            for source in item.get("supporting_sources") or ():
                backward_lines.append(
                    "// Guard predicate source: "
                    f"{source.get('function') or '<unknown>'} "
                    f"[{source.get('file') or '?'}:"
                    f"{source.get('start_line', 0)}-"
                    f"{source.get('end_line', 0)}]"
                )
                backward_lines.extend(
                    "// " + line
                    for line in str(source.get("source") or "").splitlines()
                )
        sections.append("\n".join(backward_lines))
    if not trace.regions:
        unresolved = _unresolved_branch_lines(trace.branch_anchors)
        if unresolved:
            sections.append("\n".join([
                "// No executable source regions were selected.",
                "// Unresolved CFG branches:",
                *unresolved,
            ]))
        else:
            sections.append("// No executable source regions were selected.")
        return "\n\n".join(section for section in sections if section)
    for region in trace.regions:
        target = function_catalog.target(region.function_id)
        anchors = _region_anchors(trace.anchors, region)
        sections.append(_render_region(
            region,
            target,
            anchors,
            trace.branch_anchors,
            include_line_numbers=include_line_numbers,
            include_cfg_fragments=include_cfg_fragments,
            include_step_annotations=include_step_annotations,
            max_anchor_message_chars=max_anchor_message_chars,
            include_unknown_branch_count=not path_specific,
        ))
    return "\n\n".join(section for section in sections if section)


def _unresolved_branch_lines(
    anchors: tuple[BranchAnchor, ...],
) -> list[str]:
    lines: list[str] = []
    for anchor in anchors:
        if anchor.cfg_status == "selected":
            continue
        detail = f"candidates={list(anchor.candidate_blocks)}"
        lines.append(
            f"// step {anchor.event_number} {Path(anchor.file).name}:"
            f"{anchor.line} status={anchor.cfg_status} {detail}; "
            "all successors retained"
        )
    return lines


def _truncate(text: str, limit: int) -> str:
    if limit > 3 and len(text) > limit:
        return text[:limit - 3].rstrip() + "..."
    return text


def _render_region(
    region: ExecutedCodeRegion,
    target: FunctionTarget | None,
    anchors: tuple[TraceAnchor, ...],
    branch_anchors: tuple[BranchAnchor, ...],
    *,
    include_line_numbers: bool,
    include_cfg_fragments: bool,
    include_step_annotations: bool,
    max_anchor_message_chars: int,
    include_unknown_branch_count: bool = True,
) -> str:
    lines = list(target.source_lines) if target is not None else []
    source_by_line = (
        {
            line: lines[line - target.start_line]
            for line in range(target.start_line, target.end_line + 1)
            if 0 <= line - target.start_line < len(lines)
        }
        if target is not None else dict(region.code)
    )
    reached = set(region.reachable_lines)
    annotations = (
        _step_annotations(
            anchors,
            branch_anchors,
            max_anchor_message_chars,
        )
        if include_step_annotations else {}
    )
    skeleton: set[int] = set()
    if target is not None:
        skeleton.add(target.start_line)
        pairs = _brace_pairs(lines, target.start_line)
        if pairs:
            outer_open, _outer_close = max(
                pairs,
                key=lambda pair: (pair[1] - pair[0], pair[1]),
            )
            skeleton.update(range(target.start_line, outer_open + 1))
        for open_line, close_line in pairs:
            index = bisect_left(region.reachable_lines, open_line)
            if (
                index < len(region.reachable_lines)
                and region.reachable_lines[index] <= close_line
            ):
                skeleton.update({open_line, close_line})
        changed = True
        while changed:
            changed = False
            for open_line, close_line in pairs:
                if open_line in skeleton or close_line in skeleton:
                    before = len(skeleton)
                    skeleton.update({open_line, close_line})
                    changed |= len(skeleton) != before

    included = reached | skeleton | set(annotations)
    rendered_lines: list[str] = []
    omitted = 0
    for line in range(region.start_line, region.end_line + 1):
        if line not in included:
            omitted += 1
            continue
        if omitted:
            rendered_lines.append(_annotation(
                f"// [pruned {omitted} source line(s)]",
                include_line_numbers,
            ))
            omitted = 0
        text = source_by_line.get(line, "")
        text = _mask_unreachable_nodes(text, line, region, target)
        rendered_lines.append(_source_line(
            line,
            text,
            include_line_numbers,
            annotations.get(line, ""),
        ))
    if omitted:
        rendered_lines.append(_annotation(
            f"// [pruned {omitted} source line(s)]",
            include_line_numbers,
        ))

    origin = (
        f"; called from {region.caller_function}:{region.call_line}, "
        f"depth={region.call_depth}"
        if region.discovered_by_call else ""
    )
    heading = (
        f"// ===== {region.function_name} "
        f"[{region.file}:{region.start_line}-{region.end_line}]"
        f"{origin} ====="
    )
    metadata_parts = [
        f"CFG blocks: {list(region.block_order)}",
        f"reachable={len(region.reachable_blocks)}",
    ]
    if include_unknown_branch_count:
        metadata_parts.append(
            f"unknown_branches={region.unknown_branches}"
        )
    metadata_parts.extend([
        f"interpretation={region.branch_interpretation}",
        f"trace_end_line={region.trace_end_line or 'end'}",
    ])
    metadata = "// " + "; ".join(metadata_parts)
    sections = [heading, metadata, *rendered_lines]
    if include_cfg_fragments:
        fragments = _cfg_fragment_lines(region, target)
        if fragments:
            sections.extend([
                "// Executed CFG expressions (authoritative):",
                *fragments,
            ])
    return "\n".join(sections)


def _cfg_fragment_lines(
    region: ExecutedCodeRegion,
    target: FunctionTarget | None,
) -> list[str]:
    if target is None or target.graph is None:
        return [
            f"// - {fragment}" for fragment in region.code_fragments
        ]
    nodes_by_block: dict[int, list[str]] = {}
    for node in target.graph.nodes:
        if node.kind == "entry" or not node.text:
            continue
        nodes_by_block.setdefault(node.block_id, []).append(node.text)
    return [
        f"// - block {block_id}: {' | '.join(nodes_by_block[block_id])}"
        for block_id in region.block_order
        if nodes_by_block.get(block_id)
    ]


def _region_anchors(
    anchors: tuple[TraceAnchor, ...],
    region: ExecutedCodeRegion,
) -> tuple[TraceAnchor, ...]:
    region_file = str(region.file)
    return tuple(
        anchor for anchor in anchors
        if region.start_line <= anchor.line <= region.end_line
        and (
            anchor.function_id == region.function_id
            or (
                not anchor.function_id
                and anchor.function_name == region.function_name
                and anchor.local_file == region_file
            )
        )
    )


def _step_annotations(
    anchors: tuple[TraceAnchor, ...],
    branch_anchors: tuple[BranchAnchor, ...],
    max_message_chars: int,
) -> dict[int, str]:
    branches = {anchor.event_number: anchor for anchor in branch_anchors}
    grouped: dict[int, list[str]] = {}
    for anchor in anchors:
        message = " ".join(anchor.description.split())
        if not message:
            message = anchor.condition or anchor.event_kind
        message = _truncate(message, max_message_chars)
        if (
            anchor.direction is not None
            and "true" not in message.lower()
            and "false" not in message.lower()
        ):
            message += (
                f" (direction={'true' if anchor.direction else 'false'})"
            )
        label = f"step {anchor.event_number} ({anchor.event_kind}): {message}"
        branch = branches.get(anchor.event_number)
        if (
            branch is not None
            and branch.cfg_status not in {"selected"}
        ):
            candidates = list(branch.candidate_blocks)
            label += f" [{branch.cfg_status}; candidates={candidates}; retain all]"
        grouped.setdefault(anchor.line, []).append(_comment_safe(label))
    return {
        line: " | ".join(labels) for line, labels in grouped.items()
    }


def _comment_safe(text: str) -> str:
    return text.replace("*/", "* /").replace("\r", " ").replace("\n", " ")


def _mask_unreachable_nodes(
    text: str,
    line: int,
    region: ExecutedCodeRegion,
    target: FunctionTarget | None,
) -> str:
    if target is None or target.graph is None or not text:
        return text
    reached = set(region.reachable_blocks)
    unreachable = sorted(
        (
            node.text for node in target.graph.nodes
            if node.line == line
            and node.block_id not in reached
            and node.kind not in {"entry", "control"}
            and node.text
        ),
        key=len,
        reverse=True,
    )
    for fragment in unreachable:
        text = text.replace(fragment, "/* pruned */")
    return text


def _brace_pairs(
    lines: list[str],
    start_line: int,
) -> list[tuple[int, int]]:
    stack: list[int] = []
    pairs: list[tuple[int, int]] = []
    block_comment = False
    quote = ""
    escaped = False
    for offset, line in enumerate(lines):
        line_number = start_line + offset
        if line.lstrip().startswith("#"):
            continue
        index = 0
        while index < len(line):
            char = line[index]
            following = line[index + 1] if index + 1 < len(line) else ""
            if block_comment:
                if char == "*" and following == "/":
                    block_comment = False
                    index += 1
            elif quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = ""
            elif char == "/" and following == "/":
                break
            elif char == "/" and following == "*":
                block_comment = True
                index += 1
            elif char in {'"', "'"}:
                quote = char
            elif char == "{":
                stack.append(line_number)
            elif char == "}" and stack:
                pairs.append((stack.pop(), line_number))
            index += 1
    return pairs


def _annotation(text: str, include_line_numbers: bool) -> str:
    return f"     | {text}" if include_line_numbers else text


def _source_line(
    line: int,
    text: str,
    include_line_numbers: bool,
    annotation: str = "",
) -> str:
    suffix = f"  // {annotation}" if annotation else ""
    if not include_line_numbers:
        return f"{text}{suffix}"
    return f"{line:4d} | {text}{suffix}"


__all__ = ["render_trace_execution"]
