# Architecture Review and Service-Layer Refactor

## 1. Overall Flow

The ten-stage pipeline remains structurally sound:

```text
report frontend
  -> segmentation
  -> PDG/SDG slicing
  -> assumption and branch constraints
  -> deterministic gates
  -> path space
  -> path selection
  -> POC verification
  -> verdict
```

Each stage has a distinct input/output contract, and the pipeline package owns
the verdict.  The main architectural weakness was that `FPAnalyzer` also owned
several secondary workflows:

- global constraint bundle construction;
- deterministic and LLM constraint solving;
- semantic-context construction;
- semantic LLM adjudication;
- internal state used directly by the pipeline.

This mixed orchestration, analysis, prompting, validation, and state storage in
one class.

## 2. Redundant Representations

Two representations coexisted:

- legacy `ConstraintFact` / `ConstraintEffect` / `ConstraintEvidence`;
- typed semantic `StateFact` / `SemanticEffect` / `Evidence`.

They serve different compatibility needs, but leaving them disconnected causes
duplicate semantics and makes LLM evidence IDs inconsistent.

The new `constraints/legacy_adapter.py` provides a one-way compatibility path:

```text
legacy constraint model -> typed semantic IR
```

The semantic IR is now the canonical representation for semantic adjudication.
The legacy model remains the report-specific constraint bundle required by the
existing deterministic solver and result contract.

## 3. Service Layer

### `services/constraint_service.py`

`GlobalConstraintService` owns:

1. build the global constraint bundle;
2. merge the semantic context;
3. run deterministic conflict checks;
4. call the constraint LLM only when needed;
5. validate the response;
6. return bundle and solution together.

`FPAnalyzer` delegates to this service and only stores/exposes the resulting
state.

### `services/semantic_service.py`

`SemanticAnalysisService` owns:

- typed semantic-context construction;
- rendering;
- dedicated semantic LLM adjudication.

`FPAnalyzer.solve_semantic_obligations` delegates to this service.

### `services/path_selection_service.py`

`PathSelectionService` owns:

- shortest-path candidate selection for each report segment;
- deterministic blocked-candidate handling;
- global merge checks across segment selections;
- conflict-pattern learning and conflicting-segment re-selection;
- construction of selected branch payloads for later POC generation.

The path-space exhaustion and model-response failure exceptions are exported by
`services.path_analyzer` as compatibility aliases, but their ownership is now
in the selection service.

### `services/assumption_feasibility_service.py`

`AssumptionFeasibilityService` owns:

- extraction of CSA assumptions from each path segment;
- deterministic checks against known project field values;
- one batched LLM check for assumptions that cannot be decided;
- conversion of violated and consistent assumptions into hard constraints.

`FPAnalyzer` keeps thin compatibility wrappers for existing callers and tests.

### `path/rendering.py`

Prompt-only path rendering is independent of the analyzer facade. It owns
bounded formatting for branch decisions, candidate lists, established state,
blocked paths, and selected branch blueprints.

## 4. State Access

The pipeline now consumes public properties:

```text
analyzer.global_constraint_bundle
analyzer.global_constraint_solution
```

Private attributes remain temporarily for compatibility with existing tests
and external tools, but new code must use the properties.

## 5. Module Boundaries

| Layer | Responsibility |
| --- | --- |
| `pipeline/` | ordered stages, verdict, output, exploration budget |
| `services/` | multi-module analysis workflows |
| semantic extractors | function contracts, aliases, memory state, ownership, invariants |
| deterministic checkers | direct conflicts and proof obligations |
| `semantic/llm_solver.py` | one dedicated LLM adjudication over typed evidence |
| `services/path_analyzer.py` | analysis facade and compatibility API |
| `services/path_selection_service.py` | candidate selection, merge checks, and reselection |
| `services/assumption_feasibility_service.py` | CSA assumption checks and hard constraints |
| `services/entry_closure_service.py` | repository entry discovery and call-chain context |
| `path/rendering.py` | prompt-safe path evidence rendering |

### Slice projection cleanup

`SliceMask` / `SliceView` is now treated as a projection of `SliceResult` over
the full SDG rather than a second graph:

- retained nodes, branches, and CFG blocks are canonical;
- removed membership is derived from the SDG on demand;
- `without_nodes` and `without_blocks` return new masks;
- anchor-state pruning moved to `slice_pruner.SlicePruner`;
- entry ordering no longer matters for the public API.

Shared condition and symbol helpers now live under `common/`:

```text
common/graph_types.py
common/conditions.py
common/literals.py
common/symbols.py
path/selection_utils.py
```

This removes the previous reverse dependency:

```text
slice_mask -> path_analyzer
```

### Canonical call-site identity

Call-site facts are owned by `common.graph_types.CallSite`. A PDG call node
stores `call_site_id` and a direct `call_site` reference; the call graph's
forward and reverse indexes reference the same object. The legacy
`CallGraphEdge` name is an alias for `CallSite`, and `PDGNode.callee` /
`PDGNode.actual_params` remain compatibility projections for existing callers.
No separate call-edge payload is created for a PDG-backed call site.

## 6. Soundness and Compatibility

The refactor does not change:

- stage numbering;
- FP/TP/UNKNOWN exits;
- deterministic conflict semantics;
- report-format behavior;
- POC verification flow;
- existing result JSON keys (with `entry_closure` added as an explicit
  evidence block).

The service layer returns `unknown` when its LLM dependency is unavailable or
its structured response cannot be validated.

## 7. Remaining Refactor Work

`services/path_analyzer.py` is now primarily a facade for parsing, semantic
prechecks, global-constraint orchestration, and compatibility methods. The
constraint completion, path selection, assumption feasibility, report context,
and POC generation workflows have dedicated services.

The next candidates for extraction are:

1. legacy scalar/range feasibility helpers into a validation module;
2. semantic finite-domain conflict prechecking;
3. simulation feedback orchestration;
4. a narrow analyzer protocol that removes service access to private facade
   attributes.

The legacy condition helpers still present in `services/path_analyzer.py` are
compatibility wrappers for existing tests and callers.  They can be reduced to
delegating imports in the next mechanically isolated change because
`slice_mask` and `slice_pruner` no longer depend on them.

State merging and selected-candidate normalization have already moved to
`common.conditions.merge_state` and
`path.selection_utils.selected_candidate_index`.  The old underscored names in
`services/path_analyzer.py` are import aliases, preserving existing tooling and tests.

These modules should be extracted only behind compatibility tests because
`services/path_analyzer.py` currently carries historical behavioral contracts documented
in `pipeline-stages.md`.

## 8. Final Package Layout

The former flat `fp_analysis/` package has been removed.  The canonical source
layout is now:

```text
src/
  common/
  report/
  graph/
    cfg/
    callgraph/
    pdg/
  path/
  validation/
  constraints/
  semantic/
  poc/
  prompts/
  services/
  csa_analysis/
  llm_client/
  pipeline/
  report_frontend/
  tree_sitter_backend/
```

Tests formerly under `tests/test_fp_analysis/` now live under
`tests/test_analysis/`.
