"""Integration tests for CFG branch extraction + conflict checking in the pipeline.

Tests the integration points described in the postcondition-cfg-branch-filter design doc:
1. SegmentInfo gains ``postcondition`` and ``cfg_branch_tree`` fields
2. ``FPAnalyzer._build_postcondition()`` correctly constructs from segment + parsed events
3. Step 3+4 logic is properly inserted into the segment loop
"""

from __future__ import annotations

from graph.cfg.branch_models import (
    CFGBranchNode,
    CFGBranchTree,
    Postcondition,
)
from graph.cfg.models import AnchorEvent, SegmentInfo


# ═══════════════════════════════════════════════════════════════════════════════
# Tests 1: SegmentInfo new fields
# ═══════════════════════════════════════════════════════════════════════════════


class TestSegmentInfoPostconditionField:
    """SegmentInfo accepts postcondition and cfg_branch_tree fields."""

    def test_postcondition_field_default_none(self):
        """postcondition defaults to None when not provided."""
        seg = SegmentInfo(segment_index=0, event_range=(1, 1), function_name="f")
        assert seg.postcondition is None

    def test_cfg_branch_tree_field_default_none(self):
        """cfg_branch_tree defaults to None when not provided."""
        seg = SegmentInfo(segment_index=0, event_range=(1, 1), function_name="f")
        assert seg.cfg_branch_tree is None

    def test_postcondition_field_set(self):
        """postcondition field accepts a Postcondition object."""
        pc = Postcondition("f", 100, "r >= 0", branch_taken=True)
        seg = SegmentInfo(
            segment_index=0,
            event_range=(1, 2),
            line_start=90,
            line_end=100,
            function_name="f",
            postcondition=pc,
        )
        assert seg.postcondition is not None
        assert seg.postcondition.function_name == "f"
        assert seg.postcondition.source_line == 100
        assert seg.postcondition.condition_expr == "r >= 0"
        assert seg.postcondition.branch_taken is True

    def test_cfg_branch_tree_field_set(self):
        """cfg_branch_tree field accepts a CFGBranchTree object."""
        pc = Postcondition("f", 100, "r >= 0", branch_taken=True)
        tree = CFGBranchTree(0, "f", 90, 100, pc)
        tree.add_branch(CFGBranchNode("b1", 95, condition_expr="x > 0"))
        seg = SegmentInfo(
            segment_index=0,
            event_range=(1, 2),
            line_start=90,
            line_end=100,
            function_name="f",
            cfg_branch_tree=tree,
        )
        assert seg.cfg_branch_tree is not None
        assert seg.cfg_branch_tree.num_branches == 1
        assert seg.cfg_branch_tree.root_branches[0].condition_expr == "x > 0"

    def test_existing_fields_preserved(self):
        """Existing SegmentInfo fields still work with new fields."""
        seg = SegmentInfo(
            segment_index=0,
            event_range=(1, 3),
            line_start=10,
            line_end=20,
            function_name="f",
            precondition_facts=["x > 0"],
            control_event_number=3,
            control_branch_taken=True,
            anchor_events=[
                AnchorEvent(
                    event_number=3, line=20, branch=True,
                    condition="x > 0", status="pending",
                ),
            ],
        )
        assert seg.precondition_facts == ["x > 0"]
        assert seg.control_event_number == 3
        assert seg.control_branch_taken is True
        assert len(seg.anchor_events) == 1
        assert seg.postcondition is None
        assert seg.cfg_branch_tree is None


# ═══════════════════════════════════════════════════════════════════════════════
# Tests 2: FPAnalyzer._build_postcondition()
# ═══════════════════════════════════════════════════════════════════════════════
