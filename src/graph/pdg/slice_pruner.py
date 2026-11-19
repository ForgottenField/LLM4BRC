"""Anchor-state-driven pruning of a SliceMask."""

from __future__ import annotations

from common.conditions import (
    evaluate_constraint_against_branch,
    find_variable_in_condition,
)
from graph.pdg.slice_mask import SliceMask


_CONTROL_PREDICATE_KINDS = frozenset({
    "if_cond", "while_cond", "for_cond", "binary_op",
})


class SlicePruner:
    """Apply established-state contradictions to retained slice membership."""

    def prune(
        self,
        mask: SliceMask,
        anchor_state: dict[tuple[str, int], bool],
        established_state: dict[str, str],
        *,
        sdg: object | None = None,
    ) -> SliceMask:
        if sdg is None:
            result = mask.copy()
            result.pruning_metadata = {
                "anchor_state": anchor_state,
                "established_state": established_state,
            }
            return result

        removals: list[tuple[str, str]] = []
        for (function_name, line), branch_taken in anchor_state.items():
            pdg = sdg.get_pdg(function_name)  # type: ignore[union-attr]
            if pdg is None:
                continue
            predicate_id = ""
            expression = ""
            for node_id, node in pdg.nodes.items():
                if (
                    node.source_line == line
                    and node.kind in _CONTROL_PREDICATE_KINDS
                ):
                    predicate_id = node_id
                    expression = node.expression or ""
                    break
            if not predicate_id:
                continue
            variable = find_variable_in_condition(expression)
            if variable is None or variable not in established_state:
                continue
            result, _ = evaluate_constraint_against_branch(
                anchor_branch=branch_taken,
                condition=expression,
                constraint_str=established_state[variable],
            )
            if result != "contradictory":
                continue
            removals.append((function_name, predicate_id))
            removals.extend(
                (function_name, edge.target_id)
                for edge in pdg.control_dep_edges
                if edge.source_id == predicate_id
            )

        pruned = mask.without_nodes(removals, sdg=sdg)  # type: ignore[arg-type]
        pruned.pruning_metadata = {
            "anchor_state": anchor_state,
            "established_state": established_state,
        }
        return pruned
