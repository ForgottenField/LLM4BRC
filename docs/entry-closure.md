# Repository Entry Closure

## Purpose

Repository entry closure connects the function named by a static-analysis
report to a real execution root in the analyzed repository:

```text
repository entry -> caller chain -> report function -> CSA report path
```

The report path itself is not rewritten. The entry bridge is an additional
prefix used for semantic evidence, path preconditions, POC generation, and
simulation.

## Implementation

The implementation has four layers:

1. `graph.callgraph.builder` loads `callgraph_<project>.json` when present and
   otherwise derives a direct-call graph from the available SDG.
2. `graph.callgraph.entrypoints` resolves the report function, identifies
   repository-root candidates, and performs reverse call-chain search.
3. `semantic.entry_closure` converts each chain into context containing call
   edges, guards, and parameter bindings.
4. `services.entry_closure_service` provides the service boundary for
   integration with semantic closure, prompts, and result serialization.

The entry bridge is stored as `SemanticContext.entry_closure`.

## Entry policy

The default policy considers:

- `main`, `wmain`, `WinMain`, and `wWinMain` as executable entries;
- zero-caller external functions as public API candidates;
- callback-like roots as callback entries;
- tests as excluded by default.

A public API candidate in a partial graph is marked `candidate`, not
`reachable`. A proven `unreachable` result requires a complete closed-world
call graph.

## Statuses

- `reachable`: a high-confidence executable or public-header entry path was
  found.
- `candidate`: a low-confidence external root was found in a partial graph.
- `unreachable`: the graph is closed-world and complete, and no entry can
  reach the report function.
- `unknown`: the graph is incomplete or contains unresolved calls.
- `entry_missing`: the report function could not be resolved to a call-graph
  symbol.

Only `reachable` may be treated as a required POC entry. `candidate` and
`unknown` remain advisory evidence.

## Building a Native Call Graph

The native builder records direct calls and unresolved call sites. Build the
binary first:

```bash
bash src/csa_analysis/callgraph/build.sh
```

Then generate the artifact:

```bash
python3 tools/build_callgraph.py \
  --project <project> \
  --projects-dir <projects-dir> \
  --verbose
```

The pipeline automatically looks for `callgraph_<project>.json`. If the
artifact is unavailable, it derives a graph from the SDG and marks the scope as
partial.

## Current limitations

- The SDG-derived fallback covers direct calls present in the PDG.
- Native indirect calls are retained as unresolved entries; virtual dispatch,
  function-pointer target expansion, and callback registration propagation are
  future work.
- Entry classification is conservative and does not yet consume exported-symbol
  metadata from ELF/Mach-O/PE files.
- The semantic layer still treats partial entry closure as advisory and retains
  the bounded caller-context fallback.
