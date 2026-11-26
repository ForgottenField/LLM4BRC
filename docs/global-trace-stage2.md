# Stage 2: Global Report Trace Anchoring

Stage 2 no longer defines the analysis unit as a collection of per-segment
verdicts. Its primary output is one project-confined `TraceExecution`.

## Inputs

- Canonical report finding and `BugPath`.
- Resolved source tree and source code model.
- Stage 1 Tree-sitter `CodeIndex` and SDG.
- Stage 1 `FunctionCatalog`, including ordered event bindings, function
  source text, PDG node IDs, and CFG control sites.

## Stage 1 catalog

Stage 1 builds one `FunctionCatalog` after the Tree-sitter index and SDG are
available. Each report event is bound once through:

```text
(reported file, report line, report function)
    -> FunctionInfo
    -> function_id
    -> source span and source text
    -> raw counterpart and raw origin lines
    -> configured graph nodes and preprocessed line numbers
    -> CFG blocks and control sites
    -> PDG node IDs
```

`SourceCFGBinding` records the node-level relation for every mapped source line:

```text
source file + source line
    -> raw function id
    -> configured function id
    -> preprocessed translation-unit lines
    -> configured graph node ids/text
    -> CFG block ids
    -> control node ids
    -> source-level macro names
```

The catalog distinguishes `source_to_function` from `source_to_cfg`: a source
line can belong to a parsed function even when that syntax is absent from the
CFG, such as constructor initializer lists or macro-expanded assertions.

The catalog also provides indexes by event ordinal, reported location, and
normalized report function name. Event-ordinal lookup is the primary Stage 2
path because it preserves report order and avoids guessing when two events
share a source line.

The function identity remains composite. A bare `operator[]`, `test`, or
constructor name is not sufficient to select code across files, classes, or
overloads.

## Outputs

- `TraceAnchor`: every report event mapped to a local file, source line,
  function, PDG nodes, source text, catalog status, and matched line.
- `BranchAnchor`: one CFG decision per unique
  `(file, line, function, condition)` tuple, with the reported direction.
- `ExecutedCodeRegion`: reachable CFG blocks, executed source lines/code
  fragments, pruned lines, and unknown-branch count for one function.
- `TraceExecution.executed_code`: the global union of reachable source lines,
  indexed by file and line.
- `TraceExecution.executed_fragments`: the branch-sensitive global code union.
  These graph-node expressions are authoritative when two branches share one
  source line; `executed_code` remains a convenient line-indexed view.

Anchor match status distinguishes an exact PDG node on the reported line
(`exact`), a PDG node within the resolver's tolerance window (`near_line`), a
function identified by the containing range only (`function_only`), no path
location (`synthetic`), and no usable anchor (`unresolved`).

## LLM rendering

`pipeline.trace_render.render_trace_execution(trace, function_catalog)` converts
the selected regions into source-oriented code for an LLM prompt.

- Reachable CFG blocks determine which source lines are retained.
- Brace spans containing reachable code are retained to preserve structure.
- Function signatures, including multiline declarations, remain as context.
- Report anchors add `step N (kind): message` comments to their source lines;
  multiple anchors on one line are merged in report order.
- Unexecuted ranges collapse into `// [pruned N source line(s)]`.
- Unreachable statements sharing a source line with the selected path are
  replaced with `/* pruned */`.
- A per-basic-block expression section provides the exact executed fragments,
  so same-line branches cannot leak unexecuted expressions.

## Branch handling

The Tree-sitter CFG is walked from each function's entry block.

- The function graph and control block are read directly from the Stage 1
  function binding; Stage 2 does not rescan all functions or graphs.
- `origin_coverage` reports how many anchors reached a function, a
  preprocessed node, and a concrete CFG block.
- A block with one outgoing edge follows that edge.
- A block with two or more outgoing edges uses the report direction when the
  function and source line carry one unique decision.
- `true` edges are selected for a true direction and `false` edges for a false
  direction.
- `Control jumps to 'case N:' at line L` and `Control jumps to 'default:'`
  produce a `SwitchTarget`. Stage 2 selects the matching `switch_case` or
  `switch_default` edge by target line, falling back to the reported case label.
- `Control jumps to line L` and `Execution continues on line L` produce a
  `LineJumpTarget`; CFG goto edges are selected by destination label block.
- Control nodes record both their condition range and owning statement start
  line, mapping anchors on `do {` to the bottom loop condition.
- Branches without a unique report direction keep all successors and are
  counted in `unknown_branches`.
- Functions without a matching CFG are not pruned; their anchor range is kept
  and marked `cfg_matched=False`.
- A control node's Tree-sitter `end_line` spans both branch bodies.  Reachable
  source lines are therefore derived from the CFG's graph nodes: control nodes
  contribute their header line, while ordinary statements retain their full
  source span.

Duplicate report events for the same branch line are coalesced into one
`BranchAnchor`. Each anchor records a `cfg_status`:

- `selected`: the requested true/false CFG edge was found;
- `undirected`: the report did not determine a direction;
- `control_missing`: preprocessing or macro expansion removed the source-level
  control node;
- `edge_missing`: the control block has no requested edge;
- `cfg_missing`: no function graph was available.

Conflicting directions are retained as an undirected anchor and must be
resolved by later global path exploration.

## Compatibility

`runner._stage2_trace` currently creates a temporary legacy segment projection
for downstream stages that have not yet migrated to global exploration. This
projection is not the Stage 2 result contract and is not serialized as the
primary trace representation.
