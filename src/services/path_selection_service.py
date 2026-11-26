"""Conflict-driven feasible-path selection for one analyzed report."""

from __future__ import annotations

import json
import logging

from common.conditions import merge_state
from constraints.report_bundle import render_bundle
from path.rendering import (
    clip_state,
    format_blocked_paths,
    format_candidates,
    format_selected_decisions,
)
from path.selection_utils import selected_candidate_index
from path.semantics import selected_call_return_violations
from prompts.templates import (
    PATH_MERGE_CHECK_PROMPT,
    PATH_MERGE_CHECK_SYSTEM_PROMPT,
)
from report.models import AnalysisResult, CompletedPath

logger = logging.getLogger(__name__)


class PathSpaceExhausted(Exception):
    """No untried candidate remains in the explored top-k path space.

    This is distinct from a conflict-proven infeasible path. Exhaustion means
    only that the bounded exploration ran out of distinct candidates.
    """


class PathSelectionUnavailable(RuntimeError):
    """The selector could not obtain a usable model response."""


class PathSelectionService:
    """Select and reconcile branch candidates across report path segments."""

    def __init__(self, analyzer) -> None:
        self._analyzer = analyzer

    def check_global_consistency(
        self,
        analysis_result: AnalysisResult,
        completed: CompletedPath,
        selections: list[dict],
        constraints_str: str,
        global_constraints: str,
        segments: list | None = None,
    ) -> dict:
        """Check whether merged selections are globally consistent."""
        analyzer = self._analyzer
        parsed = analysis_result.parsed_report
        semantic_violations = selected_call_return_violations(
            selections,
            segments,
            source_root=(
                analyzer._source_root
                or analysis_result.source_root
            ),
        )
        if semantic_violations:
            segment_indexes = sorted({
                int(item["segment_index"])
                for item in semantic_violations
                if item.get("segment_index") is not None
            })
            return {
                "is_globally_feasible": False,
                "conflicting_segments": segment_indexes,
                "reason": " ".join(
                    item["reason"] for item in semantic_violations
                ),
                "deterministic_constraint_conflicts": semantic_violations,
            }

        segment_parts: list[str] = []
        for selection in selections:
            segment_index = selection.get("segment_index", "?")
            decisions = selection.get("branch_decisions", [])
            state = selection.get("established_state", "(unknown)")
            decisions_text = format_selected_decisions(decisions)
            segment_parts.append(
                f"### Segment {segment_index}\n"
                f"- Branch decisions: {decisions_text}\n"
                f"- Established state: {clip_state(state)}\n"
            )
        segment_selections_text = "\n".join(segment_parts)

        prompt = PATH_MERGE_CHECK_PROMPT.format(
            bug_type=parsed.metadata.bug_type,
            bug_location=parsed.metadata.bug_file,
            bug_line=parsed.metadata.bug_line,
            bug_description=parsed.metadata.bug_description,
            completed_constraints=constraints_str,
            global_constraints=(
                global_constraints
                or "(no project-wide constraints)"
            ),
            structured_constraints=(
                render_bundle(analyzer._global_constraint_bundle)
                if analyzer._global_constraint_bundle is not None
                else "(not extracted)"
            ),
            segment_selections=segment_selections_text,
        )
        try:
            raw = analyzer._call_llm(
                PATH_MERGE_CHECK_SYSTEM_PROMPT,
                prompt,
            )
            return analyzer._parse_json_response(raw, "path_merge_check")
        except (RuntimeError, json.JSONDecodeError) as exc:
            logger.warning("Path merge check failed: %s", exc)
            return {"is_globally_feasible": False}

    def select_combination(
        self,
        analysis_result: AnalysisResult,
        completed: CompletedPath,
        segments: list,
        path_space: dict,
        combo: tuple,
    ) -> list[dict] | None:
        """Build and conflict-check one deterministic whole-path combination."""
        from path.combinations import build_selections_from_combo

        analyzer = self._analyzer
        parsed = analysis_result.parsed_report
        constraints_str, preconditions_str, concretized_str = (
            analyzer._format_constraints_for_prompt(
                completed
            )
        )
        constraints_str = (
            f"{constraints_str}\n\n"
            "## Stage 4 Preconditions\n"
            f"{preconditions_str}\n\n"
            "## Concretized Values\n"
            f"{concretized_str}"
        )
        global_constraints = analyzer._load_global_constraints(
            analyzer._source_root or analysis_result.source_root,
            target_classes=analyzer._extract_class_names_from_path(parsed),
        ) or "(no project-wide constraints)"
        selections = build_selections_from_combo(
            path_space,
            combo,
            segments,
        )
        merge = self.check_global_consistency(
            analysis_result=analysis_result,
            completed=completed,
            selections=selections,
            constraints_str=constraints_str,
            global_constraints=global_constraints,
            segments=segments,
        )
        if merge and merge.get("is_globally_feasible", False):
            return selections
        logger.info(
            "combination: combo %s globally infeasible (whole-path FP).",
            tuple(combo),
        )
        return None

    def select_feasible(
        self,
        analysis_result: AnalysisResult,
        completed: CompletedPath,
        slice_mask=None,
        max_rounds: int = 3,
        segments: list | None = None,
        cfg_cache: dict | None = None,
        hard_constraints: list[str] | None = None,
        blocked_paths: list[str] | None = None,
        blocked_candidates: list[dict] | None = None,
    ) -> list[dict] | None:
        """Select a globally feasible path with conflict-driven learning.

        Non-conflicting segments stay frozen between rounds. Only segments
        named by the global merge check are re-selected.
        """
        from graph.cfg.feasibility import segment_path as split_into_segments
        from path.shortest_path import (
            CalleePathCache,
            ShortestPathComputer,
        )
        from validation.conflict_learner import ConflictPatternLearner

        del slice_mask, cfg_cache
        analyzer = self._analyzer
        parsed = analysis_result.parsed_report
        if segments is None:
            segments = split_into_segments(parsed, sdg=analyzer._sdg)
        if not segments:
            logger.info("Linear path - no segment selection needed.")
            return [{
                "segment_index": 0,
                "branch_decisions": [],
                "established_state": "linear path",
                "function": "",
                "file": "",
            }]

        logger.info(
            "%d segment(s) for conflict-driven path selection.",
            len(segments),
        )
        callee_cache = CalleePathCache(analyzer._sdg)
        shortest_pc = ShortestPathComputer(analyzer._sdg, callee_cache)
        learner = ConflictPatternLearner(
            provider=analyzer._provider,
            model=analyzer._model,
        )

        constraints_str, preconditions_str, concretized_str = (
            analyzer._format_constraints_for_prompt(
                completed
            )
        )
        constraints_str = (
            f"{constraints_str}\n\n"
            "## Stage 4 Preconditions\n"
            f"{preconditions_str}\n\n"
            "## Concretized Values\n"
            f"{concretized_str}"
        )
        global_constraints = analyzer._load_global_constraints(
            analyzer._source_root or analysis_result.source_root,
            target_classes=analyzer._extract_class_names_from_path(parsed),
        ) or "(no project-wide constraints)"

        current_selections: dict[int, dict] = {}
        accumulated_patterns: list = []
        conflicting_segments: list[int] = []

        for round_number in range(1, max_rounds + 1):
            logger.info(
                "Round %d/%d ...",
                round_number,
                max_rounds,
            )
            if round_number == 1:
                new_selections = self._select_all_segments(
                    segments=segments,
                    shortest_pc=shortest_pc,
                    constraints_str=constraints_str,
                    parsed=parsed,
                    global_constraints=global_constraints,
                    hard_constraints=hard_constraints,
                    blocked_paths=blocked_paths,
                    blocked_candidates=blocked_candidates,
                )
                if new_selections is None:
                    return None
                current_selections = new_selections
            else:
                if not conflicting_segments:
                    logger.info(
                        "No conflicting segments identified - accepting current"
                    )
                    break
                new_selections = self._reselect_conflicting(
                    segments=segments,
                    current_selections=current_selections,
                    conflict_segments=set(conflicting_segments),
                    shortest_pc=shortest_pc,
                    accumulated_patterns=accumulated_patterns,
                    learner=learner,
                    round_number=round_number,
                    constraints_str=constraints_str,
                    parsed=parsed,
                    blocked_paths=blocked_paths,
                )
                if new_selections is None:
                    return None
                current_selections = new_selections

            merge_result = self.check_global_consistency(
                analysis_result=analysis_result,
                completed=completed,
                selections=list(current_selections.values()),
                constraints_str=constraints_str,
                global_constraints=global_constraints,
                segments=segments,
            )
            if (
                merge_result
                and merge_result.get("is_globally_feasible", False)
            ):
                logger.info(
                    "Globally consistent path found in round %d",
                    round_number,
                )
                return list(current_selections.values())

            conflicting_segments = (
                merge_result.get("conflicting_segments", [])
                if merge_result
                else []
            )
            logger.info(
                "Round %d global conflict - %d segment(s) conflicting.",
                round_number,
                (
                    len(conflicting_segments)
                    if conflicting_segments
                    else len(segments)
                ),
            )

            segment_states = {
                segment_index: {
                    "postcondition": getattr(segment, "postcondition", ""),
                    "function_name": getattr(
                        segment,
                        "function_name",
                        "",
                    ),
                    "line_start": getattr(segment, "line_start", 0),
                    "line_end": getattr(segment, "line_end", 0),
                }
                for segment_index, segment in enumerate(segments)
            }
            patterns = learner.learn(
                merge_result=merge_result,
                segment_selections=current_selections,
                segment_states=segment_states,
            )
            previous_signatures = {
                pattern.pattern_signature
                for pattern in accumulated_patterns
            }
            current_signatures = {
                pattern.pattern_signature for pattern in patterns
            }
            has_new_hints = any(
                pattern.repair_hints
                for pattern in patterns
                if (
                    not accumulated_patterns
                    or pattern.pattern_signature not in previous_signatures
                )
            )
            if learner._is_stuck(
                previous_signatures,
                current_signatures,
                round_number,
                has_new_hints,
            ):
                logger.info(
                    "Stuck after round %d - path infeasible (FP).",
                    round_number,
                )
                return None
            accumulated_patterns.extend(patterns)

        logger.info(
            "Exhausted max_rounds=%d - path infeasible (FP).",
            max_rounds,
        )
        return None

    def _select_all_segments(
        self,
        *,
        segments: list,
        shortest_pc: object,
        constraints_str: str,
        parsed: object,
        global_constraints: str,
        hard_constraints: list[str] | None = None,
        blocked_paths: list[str] | None = None,
        blocked_candidates: list[dict] | None = None,
    ) -> dict[int, dict] | None:
        """Select one shortest-path candidate for every segment."""
        from prompts.templates import (
            PATH_CANDIDATE_SELECTION_PROMPT,
            PATH_CANDIDATE_SELECTION_SYSTEM_PROMPT,
        )

        del global_constraints
        selections: dict[int, dict] = {}
        cumulative_state: dict[str, str] = {}
        if hard_constraints:
            constraints_str += (
                "\n\nDeterministic hard constraints from Stage 4:\n"
                + "\n".join(f"  - {item}" for item in hard_constraints)
            )

        for segment_index, segment in enumerate(segments):
            if selections:
                last_state = selections[segment_index - 1].get(
                    "established_state",
                    "",
                )
                state_lines = "\n".join(
                    f"  - {variable} {value}"
                    for variable, value in cumulative_state.items()
                )
                preceding_state = (
                    "## Cumulative State from Previous Segments\n"
                    f"{state_lines}\n\n"
                    "## Latest Segment State\n"
                    f"{clip_state(last_state)}\n"
                )
            else:
                preceding_state = "Function entry / no prior events."

            tree = getattr(segment, "cfg_branch_tree", None)
            candidates = []
            if tree is not None and getattr(tree, "root_branches", None):
                postcondition = (
                    getattr(segment, "postcondition", None)
                    or getattr(tree, "postcondition", None)
                )
                for root_branch in tree.root_branches:
                    verdict = (
                        root_branch.tag.verdict
                        if root_branch.tag
                        else "NONE"
                    )
                    logger.info(
                        "Seg %d root: L%d %s | tag=%s | children=%d",
                        segment_index,
                        root_branch.source_line,
                        root_branch.condition_expr[:60],
                        verdict,
                        len(root_branch.children),
                    )
                candidates = shortest_pc.compute_topk(
                    tree,
                    k=3,
                    postcondition=postcondition,
                )
            else:
                candidates = [([], None)]
                postcondition = None

            excluded_indices = self._blocked_indices(
                segment_index,
                blocked_candidates,
                len(candidates),
            )
            candidate_text = format_candidates(
                candidates,
                postcondition=postcondition,
            )

            if (
                not candidates
                or (
                    len(candidates) == 1
                    and not candidates[0][0]
                )
            ):
                selection = self._linear_selection(
                    segment_index,
                    segment,
                    postcondition,
                )
                selections[segment_index] = selection
                merge_state(
                    cumulative_state,
                    selection["established_state"],
                )
                logger.info(
                    "Segment %d - linear (no branches), auto-confirmed.",
                    segment_index,
                )
                continue

            prompt = PATH_CANDIDATE_SELECTION_PROMPT.format(
                constraints=constraints_str,
                preceding_state=preceding_state,
                candidates=candidate_text,
            )
            bug_metadata = getattr(parsed, "metadata", None)
            if bug_metadata:
                prompt += (
                    "\n\n### Bug Context\n"
                    f"- **Type**: {getattr(bug_metadata, 'bug_type', 'unknown')}\n"
                    f"- **File**: {getattr(bug_metadata, 'bug_file', '?')}:"
                    f"{getattr(bug_metadata, 'bug_line', '?')}\n"
                )
            if blocked_paths:
                prompt += format_blocked_paths(blocked_paths)
            if excluded_indices:
                prompt += (
                    "\n\n### AVOID these already-tried candidate numbers "
                    "for this segment\n"
                    "The following candidate number(s) were selected in an "
                    "earlier attempt and their simulated execution reached no "
                    "bug (blocked). You MUST NOT select these numbers; pick a "
                    "different candidate.\n"
                    f"  - {sorted(excluded_indices)}\n"
                )

            data = self._choose_candidate_with_llm(
                system_prompt=PATH_CANDIDATE_SELECTION_SYSTEM_PROMPT,
                prompt=prompt,
                parse_context=f"segment_{segment_index}_selection",
                failure_context=f"Segment {segment_index} LLM selection",
                unavailable_error=False,
            )
            if data is None:
                return None

            selected_index = self._apply_blocked_index_policy(
                data,
                segment_index=segment_index,
                candidate_count=len(candidates),
                excluded_indices=excluded_indices,
                context=f"segment {segment_index} selection",
            )
            chosen_decisions = candidates[selected_index - 1][0]
            selection = self._selected_candidate_payload(
                data,
                segment_index=segment_index,
                segment=segment,
                selected_index=selected_index,
                candidate_count=len(candidates),
                chosen_decisions=chosen_decisions,
            )
            selections[segment_index] = selection
            merge_state(
                cumulative_state,
                selection["established_state"],
            )
            logger.info(
                "Segment %d - candidate #%d/%d selected "
                "(%d branch decisions).",
                segment_index,
                selected_index,
                len(candidates),
                len(selection["branch_decisions"]),
            )
        return selections

    def _reselect_conflicting(
        self,
        *,
        segments: list,
        current_selections: dict[int, dict],
        conflict_segments: set[int],
        shortest_pc: object,
        accumulated_patterns: list,
        learner: object,
        round_number: int,
        constraints_str: str,
        parsed: object,
        blocked_paths: list[str] | None = None,
    ) -> dict[int, dict] | None:
        """Re-select only conflicting segments while freezing the rest."""
        from prompts.templates import (
            PATH_CANDIDATE_SELECTION_SYSTEM_PROMPT,
            SEGMENT_RESELECT_PROMPT,
        )

        del constraints_str, parsed
        new_selections = {
            index: selection
            for index, selection in current_selections.items()
            if index not in conflict_segments
        }
        for segment_index in sorted(conflict_segments):
            segment = segments[segment_index]
            tree = getattr(segment, "cfg_branch_tree", None)
            if tree is not None and getattr(tree, "root_branches", None):
                postcondition = (
                    getattr(segment, "postcondition", None)
                    or getattr(tree, "postcondition", None)
                )
                candidates = shortest_pc.compute_topk(
                    tree,
                    k=3,
                    postcondition=postcondition,
                )
            else:
                candidates = [([], None)]
                postcondition = None

            relevant_rules = [
                pattern
                for pattern in accumulated_patterns
                if segment_index in pattern.conflicting_segments
            ]
            avoidance_text = (
                learner.generate_avoidance_rules(
                    patterns=relevant_rules,
                    current_selections=new_selections,
                )
                if relevant_rules
                else (
                    "(no previously learned rules - select a DIFFERENT "
                    "candidate)"
                )
            )
            frozen_text = "\n".join(
                f"Segment {index}: "
                f"{clip_state(selection.get('established_state', 'N/A'))}"
                for index, selection in sorted(new_selections.items())
            )
            prompt = SEGMENT_RESELECT_PROMPT.format(
                segment_index=segment_index,
                round=round_number,
                avoidance_rules=avoidance_text,
                candidates=format_candidates(
                    candidates,
                    postcondition=postcondition,
                ),
                frozen_context=frozen_text,
            )
            if blocked_paths:
                prompt += format_blocked_paths(blocked_paths)

            data = self._choose_candidate_with_llm(
                system_prompt=PATH_CANDIDATE_SELECTION_SYSTEM_PROMPT,
                prompt=prompt,
                parse_context=(
                    f"reselect_segment_{segment_index}_round{round_number}"
                ),
                failure_context=(
                    f"Segment {segment_index} re-selection"
                ),
                unavailable_error=True,
            )
            if data is None:
                return None
            selected_index = self._apply_blocked_index_policy(
                data,
                segment_index=segment_index,
                candidate_count=len(candidates),
                excluded_indices=set(),
                context=f"segment {segment_index} re-selection",
            )
            selection = self._selected_candidate_payload(
                data,
                segment_index=segment_index,
                segment=segment,
                selected_index=selected_index,
                candidate_count=len(candidates),
                chosen_decisions=candidates[selected_index - 1][0],
                reselected=True,
                round_number=round_number,
            )
            new_selections[segment_index] = selection
            logger.info(
                "Segment %d RE-SELECTED - candidate #%d/%d (round %d).",
                segment_index,
                selected_index,
                len(candidates),
                round_number,
            )
        return new_selections

    def _choose_candidate_with_llm(
        self,
        *,
        system_prompt: str,
        prompt: str,
        parse_context: str,
        failure_context: str,
        unavailable_error: bool,
    ) -> dict | None:
        analyzer = self._analyzer
        try:
            raw = analyzer._call_llm(system_prompt, prompt)
            return analyzer._parse_json_response(raw, parse_context)
        except (RuntimeError, json.JSONDecodeError) as exc:
            logger.warning("%s failed: %s", failure_context, exc)
            if unavailable_error:
                raise PathSelectionUnavailable(
                    f"{failure_context.lower()} failed: {exc}"
                ) from exc
            return None

    @staticmethod
    def _blocked_indices(
        segment_index: int,
        blocked_candidates: list[dict] | None,
        candidate_count: int,
    ) -> set[int]:
        excluded: set[int] = set()
        if not blocked_candidates or candidate_count <= 1:
            return excluded
        for candidate_map in blocked_candidates:
            candidate_index = candidate_map.get(segment_index)
            if (
                isinstance(candidate_index, int)
                and 1 <= candidate_index <= candidate_count
            ):
                excluded.add(candidate_index)
        if excluded:
            logger.info(
                "Seg %d - %d previously-tried candidate index(es) %s "
                "will be avoided (stable indices, %d total candidates).",
                segment_index,
                len(excluded),
                sorted(excluded),
                candidate_count,
            )
        return excluded

    def _apply_blocked_index_policy(
        self,
        data: dict,
        *,
        segment_index: int,
        candidate_count: int,
        excluded_indices: set[int],
        context: str,
    ) -> int:
        selected_index = selected_candidate_index(
            data.get("selected_candidate"),
            candidate_count,
            context,
        )
        if not excluded_indices or selected_index not in excluded_indices:
            return selected_index
        alternative = next(
            (
                index
                for index in range(1, candidate_count + 1)
                if index not in excluded_indices
            ),
            None,
        )
        if alternative is not None:
            logger.info(
                "Seg %d - LLM re-picked blocked candidate #%d; "
                "deterministically remapped to #%d.",
                segment_index,
                selected_index,
                alternative,
            )
            return alternative
        logger.info(
            "Seg %d - all %d candidate(s) already tried; "
            "no new distinct path through this segment (exhaustion).",
            segment_index,
            candidate_count,
        )
        raise PathSpaceExhausted(
            f"seg {segment_index}: all {candidate_count} candidate(s) "
            "already tried"
        )

    @staticmethod
    def _linear_selection(
        segment_index: int,
        segment: object,
        postcondition: object | None,
    ) -> dict:
        function_name = getattr(segment, "function_name", "?")
        label = getattr(segment, "label", f"S{segment_index}")
        line_start = getattr(segment, "line_start", 0)
        line_end = getattr(segment, "line_end", 0)
        postcondition_text = ""
        if postcondition and getattr(
            postcondition,
            "condition_expr",
            None,
        ):
            postcondition_text = (
                f", postcondition: {postcondition.condition_expr}"
            )
        return {
            "segment_index": segment_index,
            "branch_decisions": [],
            "established_state": (
                f"Linear segment {label} "
                f"({function_name} L{line_start}-L{line_end})"
                f"{postcondition_text}"
            ),
            "function": getattr(segment, "function_name", ""),
            "file": getattr(segment, "function_file", ""),
            "is_feasible": True,
        }

    @staticmethod
    def _selected_candidate_payload(
        data: dict,
        *,
        segment_index: int,
        segment: object,
        selected_index: int,
        candidate_count: int,
        chosen_decisions: list,
        reselected: bool = False,
        round_number: int = 0,
    ) -> dict:
        branch_decisions = [
            {
                "line": getattr(decision, "source_line", 0),
                "branch": (
                    "true"
                    if getattr(decision, "branch_taken", True)
                    else "false"
                ),
                "node_id": getattr(decision, "node_id", ""),
                "branch_taken": getattr(decision, "branch_taken", True),
                "condition": getattr(decision, "condition_expr", ""),
                "source_line": getattr(decision, "source_line", 0),
                "kind": getattr(decision, "kind", "control"),
                "callee_name": getattr(decision, "callee_name", ""),
                "function_name": getattr(
                    decision,
                    "function_name",
                    "",
                ),
                "file": getattr(decision, "source_file", ""),
            }
            for decision in chosen_decisions
        ]
        selection = {
            "segment_index": segment_index,
            "branch_decisions": branch_decisions,
            "established_state": data.get("established_state", ""),
            "function": getattr(segment, "function_name", ""),
            "file": getattr(segment, "function_file", ""),
            "reasoning": data.get("reasoning", ""),
            "selected_candidate": selected_index,
            "num_candidates": candidate_count,
            "is_feasible": True,
        }
        if reselected:
            selection["re_selected"] = True
            selection["round"] = round_number
        return selection
