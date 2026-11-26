# Stage 6 - Critical Path Coverage

Stage 6 converts the critical branches selected by Stage 3 into Rican-style
path-coverage obligations. It consumes the Stage 5 semantic dependency set and
constraint index; it does not rediscover critical branches.

## Inputs

- `CriticalBranchAnalysis.critical_branches`
- `BugRelevantSemanticDependencySet`
- `SemanticConstraintIndex`
- `TraceExecution`
- the configured Stage 1 `FunctionCatalog` and CFG cache

## Cover-rule construction

The dependency nodes of kinds `definition`, `lifecycle`, `call`, and `alias`
define the bug-relevant definition-block set `Bdef`. For each critical branch,
the true and false CFG successors are intersected with `Bdef`:

- true successor in `Bdef` only: `{(T), (F/N)}`
- false successor in `Bdef` only: `{(F), (T/N)}`
- both successors in `Bdef`: `{(T), (F), (N)}`
- neither successor in `Bdef`: no coverage obligation
- missing CFG successors: unresolved obligation; it cannot contribute to a
  structural FP conclusion

A group such as `{F, N}` is existential: a concrete path may satisfy it with
either `F` or `N`. The implementation never treats the members as simultaneous
outcomes.

The candidate pattern set is the Cartesian product of the per-branch cover
groups. Pattern materialization is capped by `--max-patterns`; truncation
disables structural-FP conclusions.

Small candidate spaces (at most 20,000 combinations) use exhaustive
enumeration. Large spaces use pattern-directed generation:

1. Walk each function CFG from entry to the alarm target.
2. Record the complete T/F/X/not-observed mask at the target and retain one
   witness block path for each distinct mask.
3. Project each realizable mask onto the cover groups it satisfies.
4. Attach Stage 5 constraints and classify the resulting patterns.

This avoids constructing the global cover product before knowing whether its
members are structurally executable. It is the main guard against cases such
as 19 obligations over 524,288 nominal combinations.

## Structural feasibility

The engine applies the Rican structural checks:

1. an alarm site must remain reachable;
2. a pattern that selects only `N` for a strict dominator while requiring
   execution of a dominated branch is rejected;
3. two non-`N` branch outcomes are rejected when their control blocks are
   mutually unreachable.

For memory-leak reports, every terminal `return`/`throw` block is treated as a
possible leak sink. CSA often attributes a leak to the closing line of a
function even when the reported path exits through an earlier return.

The engine searches the finite product of CFG blocks and observed critical
branch outcomes. A state records every critical branch observed as `T`, `F`,
both (`X` in a loop), or not executed. The search therefore checks alarm
reachability, dominance, ordering, and mutually exclusive branch choices
together rather than validating pairs in isolation. If the state limit is not
reached, failure to match a pattern is a structural infeasibility result, not a
missing-edge heuristic.

Non-cyclic branch blocks are pruned against the current cover group. Cyclic
branches remain traversable when a pattern permits `T` or `F`, because separate
iterations can produce the mixed observation `X`. This distinction prevents a
false infeasibility result for loop exit conditions.

## Loop impact

The implementation computes strongly connected CFG components and classifies
each function as:

- `loop_insensitive`: no bug-relevant definition block belongs to a loop, or
  no recovered bug-relevant variable is updated in a critical loop;
- `loop_sensitive`: a critical loop updates a recovered bug-relevant variable;
- `loop_unknown`: a critical loop exists but dependency information is
  insufficient.

Loop-sensitive paths are retained for later dynamic validation. They never
support an FP-by-exhaustion conclusion in this stage.

Each cyclic SCC has a compact summary containing:

- member blocks and internal edges;
- external entry blocks and exit edges;
- contained critical branch indices;
- loop-closing back edges.

The summary identifies loop headers and bounds loop-insensitive traversal
without eagerly enumerating repeated iterations. Loop-sensitive queries keep
exploring until the branch-observation mask stabilizes; the saturated `X` value
then prevents an unbounded cycle in the state graph.

## Semantic pruning

Stage 5 path and global constraints are attached to every pattern. The first
deterministic checks cover:

- finite-domain equality/inequality feasibility;
- numeric interval intersection for simple scalar predicates.

Only concrete outcomes that are structurally possible are checked. A grouped
alternative is semantically feasible when at least one structurally matching
concrete outcome agrees with the recovered constraints.

## Result metrics

`PathCoverageAnalysis` reports:

- critical branch, coverage obligation, and candidate pattern counts;
- cover-rule distribution;
- exact-feasible, structurally infeasible, semantically infeasible,
  loop-sensitive, unresolved, and materialization-truncated counts;
- loop-impact classifications;
- the directed portion of the observed report path, whether it lies inside the
  generated cover groups, and whether it is structurally feasible;
- one concrete witness per feasible pattern when available.

`structural_fp` is true only when all candidate patterns are structurally
infeasible, materialization is complete, the alarm target is present, and no
critical-branch obligation remains unresolved.

## Commands

Run one report:

```bash
.venv/bin/python tools/analyze_path_coverage.py \
  --project aria2 \
  --report-name 'report-BitfieldMan.cc-operator[]-0-1.html' \
  --max-reports 1 \
  --output output/path_coverage_probe/aria2.json
```

The default JSON output is compact. Add `--include-patterns` and adjust
`--pattern-output-limit` to inspect generated combinations.
