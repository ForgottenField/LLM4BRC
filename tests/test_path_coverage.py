"""Tests for the Stage 6 critical-path coverage engine."""

from __future__ import annotations

from types import SimpleNamespace

from graph.pdg.models import SDG
from pipeline.critical_branches import (
    BranchFact,
    CriticalBranchAnalysis,
)
from pipeline.function_catalog import (
    ControlSite,
    FunctionCatalog,
    FunctionTarget,
)
from pipeline.path_coverage import (
    _branch_obligation,
    _leak_target_blocks,
    _loop_scc_summaries,
    analyze_path_coverage,
)
from pipeline.semantic_constraint_index import build_semantic_constraint_index
from pipeline.semantic_constraints import SemanticConstraintRecovery
from pipeline.semantic_dependencies import (
    BugRelevantSemanticDependencySet,
    SemanticDependencyNode,
    SemanticDependencyVariable,
)
from pipeline.semantic_facts import SemanticConstraint, SemanticFactSet
from pipeline.trace_path import TraceAnchor, TraceExecution
from tree_sitter_backend.models import (
    BasicBlock,
    CFGEdge,
    FunctionGraph,
    GraphNode,
)


def _branch() -> BranchFact:
    return BranchFact(
        function_id="fn",
        function_name="f",
        file="src/f.cc",
        line=10,
        end_line=10,
        node_id="branch-1",
        block_id=1,
        condition="x > 0",
    )


def _target(graph: FunctionGraph | None = None) -> FunctionTarget:
    return FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=20,
        view="configured",
        graph=graph,
        control_sites_by_line={
            10: (
                ControlSite(
                    node_id="branch-1",
                    line=10,
                    end_line=10,
                    statement_start_line=10,
                    statement_end_line=10,
                    block_id=1,
                    true_blocks=(2,),
                    false_blocks=(4,),
                ),
            ),
        },
    )


def test_cover_rule_single_true() -> None:
    catalog = FunctionCatalog(targets={"fn": _target()})

    obligation = _branch_obligation(
        _branch(),
        {"f": {2}},
        catalog,
    )

    assert obligation.cover_groups == (
        frozenset({"T"}),
        frozenset({"F", "N"}),
    )
    assert obligation.true_in_bdef
    assert not obligation.false_in_bdef


def test_no_definition_successor_creates_no_obligation() -> None:
    catalog = FunctionCatalog(targets={"fn": _target()})

    obligation = _branch_obligation(_branch(), {"f": {99}}, catalog)

    assert obligation.cover_groups == ()


def test_cover_rules_single_false_and_double() -> None:
    catalog = FunctionCatalog(targets={"fn": _target()})

    single_false = _branch_obligation(
        _branch(),
        {"f": {4}},
        catalog,
    )
    double = _branch_obligation(
        _branch(),
        {"f": {2, 4}},
        catalog,
    )

    assert single_false.cover_groups == (
        frozenset({"F"}),
        frozenset({"T", "N"}),
    )
    assert double.cover_groups == (
        frozenset({"T"}),
        frozenset({"F"}),
        frozenset({"N"}),
    )


def test_all_patterns_unreachable_is_structural_fp() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[
            GraphNode("n2", "f", "statement", "src/f.cc", 2, 2, "", block_id=2),
            GraphNode("n4", "f", "statement", "src/f.cc", 4, 4, "", block_id=4),
            GraphNode("n3", "f", "statement", "src/f.cc", 3, 3, "*p", block_id=3),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "branch", 10, 10),
            BasicBlock(2, "then", 2, 2),
            BasicBlock(3, "alarm", 3, 3),
            BasicBlock(4, "else", 4, 4),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 4, "false"),
        ],
        entry_block=0,
        exit_block=4,
    )
    target = _target(graph)
    catalog = FunctionCatalog(targets={"fn": target})
    dependency_set = BugRelevantSemanticDependencySet(
        nodes=(
            SemanticDependencyNode(
                node_id="d2", kind="definition", function_name="f",
                file="src/f.cc", line=2,
            ),
            SemanticDependencyNode(
                node_id="d4", kind="definition", function_name="f",
                file="src/f.cc", line=4,
            ),
        ),
        functions=("f",),
    )
    index = build_semantic_constraint_index((), (), None, dependency_set)
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(),
        constraints=(),
        prompt_text="",
        dependency_set=dependency_set,
        constraint_index=index,
    )
    critical = CriticalBranchAnalysis(
        bug_type="Dereference of null pointer",
        fault_variables=(),
        path_branches=(_branch(),),
        critical_branches=(_branch(),),
        dependency_only_branches=(),
        dependency_nodes=(),
        dependency_functions=("f",),
        input_variables=(),
    )
    trace = TraceExecution(
        has_path=True,
        anchors=(
            TraceAnchor(
                event_number=1,
                event_kind="report",
                file="src/f.cc",
                local_file="src/f.cc",
                line=3,
                matched_line=3,
                description="dereference",
                function_name="f",
            ),
        ),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )

    analysis = analyze_path_coverage(
        SimpleNamespace(
            metadata=SimpleNamespace(function_name="f"),
        ),
        trace,
        critical,
        recovery,
        SDG(pdgs={}),
        catalog,
    )

    assert analysis.candidate_pattern_count == 3
    assert analysis.structurally_infeasible == 3
    assert analysis.structural_fp is True


def test_grouped_cover_uses_existential_cfg_paths() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=30,
        nodes=[
            GraphNode(
                "a", "f", "control", "src/f.cc", 10, 10, "a", block_id=1,
            ),
            GraphNode(
                "b", "f", "control", "src/f.cc", 20, 20, "b", block_id=4,
            ),
            GraphNode(
                "alarm",
                "f",
                "call",
                "src/f.cc",
                30,
                30,
                "*p",
                block_id=7,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "branch_a", 10, 10),
            BasicBlock(2, "a_true", 11, 11),
            BasicBlock(3, "a_false", 12, 12),
            BasicBlock(4, "branch_b", 20, 20),
            BasicBlock(5, "b_true", 21, 21),
            BasicBlock(6, "b_false", 22, 22),
            BasicBlock(7, "alarm", 30, 30),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
            CFGEdge(2, 4, "normal"),
            CFGEdge(3, 7, "normal"),
            CFGEdge(4, 5, "true"),
            CFGEdge(4, 6, "false"),
            CFGEdge(5, 7, "normal"),
            CFGEdge(6, 7, "normal"),
        ],
        entry_block=0,
        exit_block=7,
    )
    branches = (
        _branch_at("a", 10, 1, "a > 0", True),
        _branch_at("b", 20, 4, "b > 0", False),
    )
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=30,
        view="configured",
        graph=graph,
        control_sites_by_line={
            10: (
                ControlSite(
                    "a", 10, 10, 10, 10, 1, (2,), (3,),
                ),
            ),
            20: (
                ControlSite(
                    "b", 20, 20, 20, 20, 4, (5,), (6,),
                ),
            ),
        },
    )
    analysis = _analyze_with(
        target,
        branches,
        definition_blocks={"f": {11, 12, 21, 22}},
        alarm_line=30,
    )

    assert analysis.candidate_pattern_count == 9
    assert analysis.feasible == 3
    assert analysis.structurally_infeasible == 6
    assert analysis.report_path_metrics["observed_pattern_survives"] is True


def test_report_metric_uses_partial_directed_evidence() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[
            GraphNode(
                "a", "f", "control", "src/f.cc", 10, 10, "a",
                block_id=1,
            ),
            GraphNode(
                "b", "f", "control", "src/f.cc", 12, 12, "b",
                block_id=3,
            ),
            GraphNode(
                "alarm", "f", "call", "src/f.cc", 18, 18, "*p",
                block_id=5,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "a", 10, 10),
            BasicBlock(2, "a_true", 11, 11),
            BasicBlock(3, "b", 12, 12),
            BasicBlock(4, "b_false", 13, 13),
            BasicBlock(5, "alarm", 18, 18),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 5, "false"),
            CFGEdge(2, 3, "normal"),
            CFGEdge(3, 5, "true"),
            CFGEdge(3, 4, "false"),
            CFGEdge(4, 5, "normal"),
        ],
        entry_block=0,
        exit_block=5,
    )
    branches = (
        _branch_at("a", 10, 1, "a > 0", True),
        BranchFact(
            function_id="fn",
            function_name="f",
            file="src/f.cc",
            line=12,
            end_line=12,
            node_id="b",
            block_id=3,
            condition="b > 0",
            direction=None,
        ),
    )
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=20,
        view="configured",
        graph=graph,
        control_sites_by_line={
            10: (
                ControlSite("a", 10, 10, 10, 10, 1, (2,), (5,)),
            ),
            12: (
                ControlSite("b", 12, 12, 12, 12, 3, (5,), (4,)),
            ),
        },
    )

    analysis = _analyze_with(
        target,
        branches,
        definition_blocks={"f": {11, 13}},
        alarm_line=18,
    )

    metrics = analysis.report_path_metrics
    assert metrics["observed_pattern_available"] is False
    assert metrics["observed_directed_pattern_covered"] is True
    assert metrics["observed_pattern_structural_status"] == "feasible"
    assert metrics["observed_directed_pattern_survives"] is True


def test_numeric_constraint_prunes_concrete_false_outcome() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[
            GraphNode(
                "b", "f", "control", "src/f.cc", 10, 10, "x > 0",
                block_id=1,
            ),
            GraphNode(
                "alarm", "f", "call", "src/f.cc", 15, 15, "*p",
                block_id=4,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "branch", 10, 10),
            BasicBlock(2, "true", 11, 11),
            BasicBlock(3, "false", 12, 12),
            BasicBlock(4, "alarm", 15, 15),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
            CFGEdge(2, 4, "normal"),
            CFGEdge(3, 4, "normal"),
        ],
        entry_block=0,
        exit_block=4,
    )
    branch = _branch_at("b", 10, 1, "x > 0", True)
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=20,
        view="configured",
        graph=graph,
        control_sites_by_line={
            10: (
                ControlSite("b", 10, 10, 10, 10, 1, (2,), (3,)),
            ),
        },
    )
    constraint = SemanticConstraint(
        constraint_id="SC1",
        kind="numeric_bound",
        subject="x",
        expression="x > 0",
        summary={"operator": ">", "bound": "0"},
        function_name="f",
        file="src/f.cc",
        line=10,
        function_role="dependency",
        path_related=True,
    )

    analysis = _analyze_with(
        target,
        (branch,),
        definition_blocks={"f": {11}},
        alarm_line=15,
        constraints=(constraint,),
    )

    assert analysis.candidate_pattern_count == 2
    assert analysis.feasible == 1
    assert analysis.semantically_infeasible == 1
    infeasible = next(
        pattern for pattern in analysis.patterns
        if pattern.status == "semantically_infeasible"
    )
    assert infeasible.outcomes[f"f::{branch.node_id}"] == ("F", "N")


def test_finite_domain_prunes_impossible_true_outcome() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[
            GraphNode(
                "b", "f", "control", "src/f.cc", 10, 10, "mode == 2",
                block_id=1,
            ),
            GraphNode(
                "alarm", "f", "call", "src/f.cc", 15, 15, "*p",
                block_id=4,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "branch", 10, 10),
            BasicBlock(2, "true", 11, 11),
            BasicBlock(3, "false", 12, 12),
            BasicBlock(4, "alarm", 15, 15),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
            CFGEdge(2, 4, "normal"),
            CFGEdge(3, 4, "normal"),
        ],
        entry_block=0,
        exit_block=4,
    )
    branch = _branch_at("b", 10, 1, "mode == 2", True)
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=20,
        view="configured",
        graph=graph,
        control_sites_by_line={
            10: (
                ControlSite("b", 10, 10, 10, 10, 1, (2,), (3,)),
            ),
        },
    )
    constraint = SemanticConstraint(
        constraint_id="SC1",
        kind="finite_domain",
        subject="mode",
        expression="mode == 1",
        summary={"domain": ["1"]},
        function_name="f",
        file="src/f.cc",
        line=5,
        function_role="dependency",
        path_related=True,
    )

    analysis = _analyze_with(
        target,
        (branch,),
        definition_blocks={"f": {11}},
        alarm_line=15,
        constraints=(constraint,),
    )

    assert analysis.feasible == 1
    assert analysis.semantically_infeasible == 1


def test_loop_impact_classifies_relevant_updates() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[
            GraphNode(
                "loop", "f", "control", "src/f.cc", 10, 10, "x--",
                block_id=1,
            ),
            GraphNode(
                "update", "f", "statement", "src/f.cc", 11, 11, "x--",
                block_id=2,
                defines=("x",),
            ),
            GraphNode(
                "alarm", "f", "call", "src/f.cc", 15, 15, "*p",
                block_id=4,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "loop", 10, 10),
            BasicBlock(2, "body", 11, 11),
            BasicBlock(3, "exit", 12, 12),
            BasicBlock(4, "alarm", 15, 15),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
            CFGEdge(2, 1, "loop_back"),
            CFGEdge(3, 4, "normal"),
        ],
        entry_block=0,
        exit_block=4,
    )
    branch = _branch_at("loop", 10, 1, "x > 0", True)
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=20,
        view="configured",
        graph=graph,
        control_sites_by_line={
            10: (
                ControlSite("loop", 10, 10, 10, 10, 1, (2,), (3,)),
            ),
        },
    )

    sensitive = _analyze_with(
        target,
        (branch,),
        definition_blocks={"f": {11}},
        alarm_line=15,
        dependency_variables=("x",),
    )
    insensitive = _analyze_with(
        target,
        (branch,),
        definition_blocks={"f": {11}},
        alarm_line=15,
        dependency_variables=("y",),
    )

    assert sensitive.loop_impact_counts == {"loop_sensitive": 1}
    assert insensitive.loop_impact_counts == {"loop_insensitive": 1}


def test_loop_mixed_outcome_requires_exact_cfg_match() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[
            GraphNode(
                "loop", "f", "control", "src/f.cc", 10, 10, "x > 0",
                block_id=1,
            ),
            GraphNode(
                "body", "f", "statement", "src/f.cc", 11, 11, "x--",
                block_id=2,
                defines=("x",),
            ),
            GraphNode(
                "alarm", "f", "call", "src/f.cc", 15, 15, "*p",
                block_id=4,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "loop", 10, 10),
            BasicBlock(2, "body", 11, 11),
            BasicBlock(3, "exit", 12, 12),
            BasicBlock(4, "alarm", 15, 15),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
            CFGEdge(2, 1, "loop_back"),
            CFGEdge(3, 4, "normal"),
        ],
        entry_block=0,
        exit_block=4,
    )
    branch = _branch_at("loop", 10, 1, "x > 0", True)
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=20,
        view="configured",
        graph=graph,
        control_sites_by_line={
            10: (
                ControlSite("loop", 10, 10, 10, 10, 1, (2,), (3,)),
            ),
        },
    )

    analysis = _analyze_with(
        target,
        (branch,),
        definition_blocks={"f": {11, 12}},
        alarm_line=15,
        dependency_variables=("x",),
    )

    assert analysis.feasible == 2
    assert analysis.structurally_infeasible == 1
    assert analysis.loop_sensitive == 1
    assert analysis.unresolved == 0


def test_pattern_guided_search_avoids_large_cover_product() -> None:
    branches: list[BranchFact] = []
    nodes: list[GraphNode] = []
    blocks: list[BasicBlock] = [BasicBlock(0, "entry", 1, 1)]
    edges: list[CFGEdge] = [CFGEdge(0, 1, "normal")]
    control_sites: dict[int, tuple[ControlSite, ...]] = {}
    definition_lines: set[int] = set()
    branch_count = 10
    for index in range(branch_count):
        branch_line = 10 + index * 5
        true_line = branch_line + 1
        false_line = branch_line + 2
        block_id = len(blocks)
        true_block = block_id + 1
        false_block = block_id + 2
        next_block = block_id + 3
        nodes.append(GraphNode(
            f"branch{index}",
            "f",
            "control",
            "src/f.cc",
            branch_line,
            branch_line,
            f"x{index}",
            block_id=block_id,
        ))
        blocks.extend((
            BasicBlock(block_id, f"branch{index}", branch_line, branch_line),
            BasicBlock(true_block, f"true{index}", true_line, true_line),
            BasicBlock(false_block, f"false{index}", false_line, false_line),
        ))
        edges.extend((
            CFGEdge(block_id, true_block, "true"),
            CFGEdge(block_id, false_block, "false"),
        ))
        if index + 1 < branch_count:
            edges.extend((
                CFGEdge(true_block, next_block, "normal"),
                CFGEdge(false_block, next_block, "normal"),
            ))
        branches.append(_branch_at(
            f"branch{index}",
            branch_line,
            block_id,
            f"x{index}",
            True,
        ))
        control_sites[branch_line] = (
            ControlSite(
                f"branch{index}",
                branch_line,
                branch_line,
                branch_line,
                branch_line,
                block_id,
                (true_block,),
                (false_block,),
            ),
        )
        definition_lines.update((true_line, false_line))
    alarm_block = len(blocks)
    alarm_line = 100
    blocks.append(BasicBlock(alarm_block, "alarm", alarm_line, alarm_line))
    nodes.append(GraphNode(
        "alarm", "f", "call", "src/f.cc", alarm_line, alarm_line, "*p",
        block_id=alarm_block,
    ))
    edges.extend((
        CFGEdge(
            alarm_block - 2,
            alarm_block,
            "normal",
        ),
        CFGEdge(
            alarm_block - 1,
            alarm_block,
            "normal",
        ),
    ))
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=alarm_line,
        nodes=nodes,
        basic_blocks=blocks,
        cfg_edges=edges,
        entry_block=0,
        exit_block=alarm_block,
    )
    target = FunctionTarget(
        function_id="fn",
        qualified_name="f",
        local_file="src/f.cc",
        start_line=1,
        end_line=alarm_line,
        view="configured",
        graph=graph,
        control_sites_by_line=control_sites,
    )

    analysis = _analyze_with(
        target,
        tuple(branches),
        definition_blocks={"f": definition_lines},
        alarm_line=alarm_line,
        max_graph_states=4_096,
    )

    assert analysis.candidate_pattern_count == 3 ** branch_count
    assert analysis.materialized_pattern_count < analysis.candidate_pattern_count
    assert any(
        "generated patterns directly from realizable CFG path masks" in item
        for item in analysis.diagnostics
    )
    assert analysis.unresolved == 0
    assert analysis.feasible > 0
    assert all(
        pattern.witness_blocks_by_function
        and pattern.witness_blocks_by_function["f"][-1] == alarm_block
        for pattern in analysis.patterns
        if pattern.status == "feasible"
    )


def test_loop_scc_summary_records_entries_exits_and_back_edges() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "header", 10, 10),
            BasicBlock(2, "body", 11, 11),
            BasicBlock(3, "exit", 12, 12),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
            CFGEdge(2, 1, "loop_back"),
        ],
        entry_block=0,
        exit_block=3,
    )
    obligation = _branch_obligation(
        _branch_at("loop", 10, 1, "x > 0", True),
        {"f": {11}},
        FunctionCatalog(targets={"fn": _target(graph)}),
    )

    summaries = _loop_scc_summaries(
        graph,
        (obligation,),
        {1: (0,)},
    )

    assert len(summaries) == 1
    assert summaries[0].blocks == frozenset({1, 2})
    assert summaries[0].entry_blocks == frozenset({1})
    assert (1, 3, "false") in summaries[0].exit_edges
    assert summaries[0].back_edges == ((2, 1),)
    assert summaries[0].branch_indices == (0,)


def test_memory_leak_targets_include_early_returns() -> None:
    graph = FunctionGraph(
        function="f",
        file="src/f.cc",
        start_line=1,
        end_line=20,
        nodes=[
            GraphNode(
                "early_return",
                "f",
                "statement",
                "src/f.cc",
                5,
                5,
                "return -1;",
                block_id=2,
            ),
        ],
        basic_blocks=[
            BasicBlock(0, "entry", 1, 1),
            BasicBlock(1, "branch", 3, 3),
            BasicBlock(2, "branch_true", 5, 5),
            BasicBlock(3, "exit", 20, 20),
        ],
        cfg_edges=[
            CFGEdge(0, 1, "normal"),
            CFGEdge(1, 2, "true"),
            CFGEdge(1, 3, "false"),
        ],
        entry_block=0,
        exit_block=3,
    )

    assert _leak_target_blocks(graph) == {2, 3}


def _branch_at(
    node_id: str,
    line: int,
    block_id: int,
    condition: str,
    direction: bool,
) -> BranchFact:
    return BranchFact(
        function_id="fn",
        function_name="f",
        file="src/f.cc",
        line=line,
        end_line=line,
        node_id=node_id,
        block_id=block_id,
        condition=condition,
        direction=direction,
    )


def _analyze_with(
    target: FunctionTarget,
    branches: tuple[BranchFact, ...],
    *,
    definition_blocks: dict[str, set[int]],
    alarm_line: int,
    constraints: tuple[SemanticConstraint, ...] = (),
    dependency_variables: tuple[str, ...] = (),
    max_graph_states: int = 200_000,
):
    catalog = FunctionCatalog(targets={"fn": target})
    dependency_set = BugRelevantSemanticDependencySet(
        variables=tuple(
            SemanticDependencyVariable(
                variable=variable,
                functions=("f",),
            )
            for variable in dependency_variables
        ),
        nodes=tuple(
            SemanticDependencyNode(
                node_id=f"d{function}-{line}",
                kind="definition",
                function_name=function,
                file="src/f.cc",
                line=line,
            )
            for function, lines in definition_blocks.items()
            for line in lines
        ),
        functions=("f",),
    )
    trace = TraceExecution(
        has_path=True,
        anchors=(
            TraceAnchor(
                event_number=1,
                event_kind="report",
                file="src/f.cc",
                local_file="src/f.cc",
                line=alarm_line,
                matched_line=alarm_line,
                description="dereference",
                function_name="f",
            ),
        ),
        branch_anchors=(),
        regions=(),
        executed_code={},
        executed_fragments={},
        branch_decisions={},
    )
    index = build_semantic_constraint_index(
        constraints,
        (),
        trace,
        dependency_set,
    )
    recovery = SemanticConstraintRecovery(
        scope=(),
        summaries=(),
        fact_set=SemanticFactSet(),
        constraints=constraints,
        prompt_text="",
        dependency_set=dependency_set,
        constraint_index=index,
    )
    critical = CriticalBranchAnalysis(
        bug_type="Dereference of null pointer",
        fault_variables=(),
        path_branches=branches,
        critical_branches=branches,
        dependency_only_branches=(),
        dependency_nodes=(),
        dependency_functions=("f",),
        input_variables=(),
    )
    return analyze_path_coverage(
        SimpleNamespace(
            metadata=SimpleNamespace(function_name="f"),
        ),
        trace,
        critical,
        recovery,
        SDG(pdgs={}),
        catalog,
        max_graph_states=max_graph_states,
    )
