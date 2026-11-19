"""Immutable-style projection of a backward slice over the full SDG.

``SliceResult`` carries provenance and construction details.  ``SliceMask`` is
the query-oriented view consumed by branch filtering, callee expansion, and
domain analysis.  Its canonical data is the retained membership:

* retained PDG nodes;
* retained control predicates;
* retained CFG blocks.

Removed sets are compatibility caches or are derived from the SDG on demand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from graph.pdg.models import SDG, SliceResult


def _copy_mapping(mapping: dict[str, set]) -> dict[str, set]:
    return {key: set(values) for key, values in mapping.items()}


@dataclass
class SliceMask:
    """Retained node, branch, and CFG-block membership for one slice."""

    pdg_retained_nodes: dict[str, set[str]] = field(default_factory=dict)
    pdg_retained_branches: dict[str, set[str]] = field(default_factory=dict)
    cfg_retained_blocks: dict[str, set[int]] = field(default_factory=dict)

    # Compatibility caches. New code must use the removed-* query methods.
    pdg_removed_nodes: dict[str, set[str]] = field(
        default_factory=dict, repr=False,
    )
    pdg_removed_branches: dict[str, set[str]] = field(
        default_factory=dict, repr=False,
    )
    cfg_removed_blocks: dict[str, set[int]] = field(
        default_factory=dict, repr=False,
    )
    pruning_metadata: Optional[dict] = None

    @classmethod
    def from_slice_result(
        cls,
        slice_result: SliceResult,
        sdg: SDG,
    ) -> "SliceMask":
        """Project ``SliceResult`` retained nodes onto the full SDG."""

        retained: dict[str, set[str]] = {}
        for slice_node in slice_result.nodes:
            retained.setdefault(slice_node.function_name, set()).add(
                slice_node.node.id,
            )
        retained_branches: dict[str, set[str]] = {}
        retained_blocks: dict[str, set[int]] = {}
        for function_name in slice_result.involved_functions:
            pdg = sdg.get_pdg(function_name)
            if pdg is None:
                continue
            retained_set = retained.get(function_name, set())
            for edge in pdg.control_dep_edges:
                if edge.source_id in retained_set:
                    retained_branches.setdefault(function_name, set()).add(
                        edge.source_id,
                    )
            retained_blocks[function_name] = {
                pdg.nodes[node_id].block_id
                for node_id in retained_set
                if node_id in pdg.nodes
            }
        return cls(
            pdg_retained_nodes=retained,
            pdg_retained_branches=retained_branches,
            cfg_retained_blocks=retained_blocks,
        )

    @property
    def involved_functions(self) -> frozenset[str]:
        return frozenset(self.pdg_retained_nodes)

    def is_node_retained(self, function_name: str, node_id: str) -> bool:
        return node_id in self.pdg_retained_nodes.get(function_name, set())

    def is_branch_retained(self, function_name: str, predicate_id: str) -> bool:
        return predicate_id in self.pdg_retained_branches.get(
            function_name, set(),
        )

    def is_cfg_block_retained(self, function_name: str, block_id: int) -> bool:
        return block_id in self.cfg_retained_blocks.get(function_name, set())

    def removed_nodes(self, function_name: str, sdg: SDG) -> set[str]:
        cached = self.pdg_removed_nodes.get(function_name)
        if cached is not None:
            return set(cached)
        pdg = sdg.get_pdg(function_name)
        if pdg is None:
            return set()
        return set(pdg.nodes) - self.pdg_retained_nodes.get(
            function_name, set(),
        )

    def removed_branches(self, function_name: str, sdg: SDG) -> set[str]:
        cached = self.pdg_removed_branches.get(function_name)
        if cached is not None:
            return set(cached)
        pdg = sdg.get_pdg(function_name)
        if pdg is None:
            return set()
        predicates = {
            edge.source_id for edge in pdg.control_dep_edges
        }
        return predicates - self.pdg_retained_branches.get(
            function_name, set(),
        )

    def removed_blocks(self, function_name: str, sdg: SDG) -> set[int]:
        cached = self.cfg_removed_blocks.get(function_name)
        if cached is not None:
            return set(cached)
        pdg = sdg.get_pdg(function_name)
        if pdg is None:
            return set()
        blocks = {
            node.block_id for node in pdg.nodes.values()
            if node.block_id is not None
        }
        return blocks - self.cfg_retained_blocks.get(function_name, set())

    def copy(self) -> "SliceMask":
        return SliceMask(
            pdg_retained_nodes=_copy_mapping(self.pdg_retained_nodes),
            pdg_retained_branches=_copy_mapping(
                self.pdg_retained_branches,
            ),
            cfg_retained_blocks=_copy_mapping(self.cfg_retained_blocks),
            pdg_removed_nodes=_copy_mapping(self.pdg_removed_nodes),
            pdg_removed_branches=_copy_mapping(
                self.pdg_removed_branches,
            ),
            cfg_removed_blocks=_copy_mapping(self.cfg_removed_blocks),
            pruning_metadata=self.pruning_metadata,
        )

    def without_nodes(
        self,
        removals: Iterable[tuple[str, str]],
        sdg: SDG | None = None,
    ) -> "SliceMask":
        """Return a copy with nodes removed from retained membership."""

        result = self.copy()
        for function_name, node_id in removals:
            result.pdg_retained_nodes.get(function_name, set()).discard(node_id)
            result.pdg_retained_branches.get(function_name, set()).discard(
                node_id,
            )
            result.pdg_removed_nodes.setdefault(function_name, set()).add(
                node_id,
            )
        if sdg is not None:
            result._rebuild_retained_blocks(sdg)
        return result

    def without_blocks(
        self,
        removals: Iterable[tuple[str, int]],
    ) -> "SliceMask":
        result = self.copy()
        for function_name, block_id in removals:
            result.cfg_retained_blocks.get(function_name, set()).discard(
                block_id,
            )
            result.cfg_removed_blocks.setdefault(function_name, set()).add(
                block_id,
            )
        return result

    def _rebuild_retained_blocks(self, sdg: SDG) -> None:
        for function_name in list(self.pdg_retained_nodes):
            pdg = sdg.get_pdg(function_name)
            if pdg is None:
                continue
            self.cfg_retained_blocks[function_name] = {
                pdg.nodes[node_id].block_id
                for node_id in self.pdg_retained_nodes.get(function_name, set())
                if node_id in pdg.nodes
            }

    def prune_with_anchor_state(
        self,
        anchor_state: dict[tuple[str, int], bool],
        established_state: dict[str, str],
        sdg: object | None = None,
    ) -> "SliceMask":
        """Delegate anchor-state pruning to :mod:`slice_pruner`."""

        from graph.pdg.slice_pruner import SlicePruner

        return SlicePruner().prune(
            self,
            anchor_state,
            established_state,
            sdg=sdg,
        )

    def to_dict(self) -> dict:
        result: dict = {
            "pdg_retained_nodes": {
                function: sorted(nodes)
                for function, nodes in self.pdg_retained_nodes.items()
            },
            "pdg_removed_nodes": {
                function: sorted(nodes)
                for function, nodes in self.pdg_removed_nodes.items()
            },
            "pdg_retained_branches": {
                function: sorted(predicates)
                for function, predicates in self.pdg_retained_branches.items()
            },
            "pdg_removed_branches": {
                function: sorted(predicates)
                for function, predicates in self.pdg_removed_branches.items()
            },
            "cfg_retained_blocks": {
                function: sorted(blocks)
                for function, blocks in self.cfg_retained_blocks.items()
            },
            "cfg_removed_blocks": {
                function: sorted(blocks)
                for function, blocks in self.cfg_removed_blocks.items()
            },
        }
        if self.pruning_metadata is not None:
            metadata = self.pruning_metadata
            serialized_anchor: dict[str, bool] = {}
            for (function, line), value in metadata.get(
                "anchor_state", {},
            ).items():
                serialized_anchor[f"{function}:{line}"] = value
            result["pruning_metadata"] = {
                "anchor_state": serialized_anchor,
                "established_state": metadata.get("established_state", {}),
            }
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "SliceMask":
        raw_metadata = data.get("pruning_metadata")
        pruning_metadata = None
        if raw_metadata is not None:
            anchor_state: dict[tuple[str, int], bool] = {}
            for key, value in raw_metadata.get("anchor_state", {}).items():
                if ":" in key:
                    function, line = key.rsplit(":", 1)
                    anchor_state[(function, int(line))] = value
            pruning_metadata = {
                "anchor_state": anchor_state,
                "established_state": raw_metadata.get(
                    "established_state", {},
                ),
            }
        return cls(
            pdg_retained_nodes={
                function: set(nodes)
                for function, nodes in data.get(
                    "pdg_retained_nodes", {},
                ).items()
            },
            pdg_retained_branches={
                function: set(predicates)
                for function, predicates in data.get(
                    "pdg_retained_branches", {},
                ).items()
            },
            cfg_retained_blocks={
                function: set(blocks)
                for function, blocks in data.get(
                    "cfg_retained_blocks", {},
                ).items()
            },
            pdg_removed_nodes={
                function: set(nodes)
                for function, nodes in data.get(
                    "pdg_removed_nodes", {},
                ).items()
            },
            pdg_removed_branches={
                function: set(predicates)
                for function, predicates in data.get(
                    "pdg_removed_branches", {},
                ).items()
            },
            cfg_removed_blocks={
                function: set(blocks)
                for function, blocks in data.get(
                    "cfg_removed_blocks", {},
                ).items()
            },
            pruning_metadata=pruning_metadata,
        )


# The clearer architectural name for new code. Keep ``SliceMask`` for API
# compatibility with the pipeline and historical artifacts.
SliceView = SliceMask
