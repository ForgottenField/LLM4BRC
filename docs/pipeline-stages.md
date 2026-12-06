# Stage 1-5 Analysis Pipeline

This document is the authoritative description of the current LLM4BRC analysis
pipeline. The executable entry point is `run_pipeline.py`; the integrated
orchestration is implemented in `src/pipeline/stage1_5.py`.

The pipeline accepts one report finding and one project source tree. It maps
the report to local source, reconstructs the reported execution path, recovers
branch and semantic constraints, enumerates structurally feasible path
patterns, and uses deterministic checks plus targeted LLM solving to classify
the finding as `TP`, `FP`, or `UNKNOWN`.

## Data flow

```text
report finding
    |
    v
Stage 1: canonical report + source root + compile database + graph context
    |
    v
Stage 2: TraceExecution
    |
    v
Stage 3: fault variables + connectivity candidates + critical branches
         + T/F/N path space
    |
    v
Stage 4: unified constraint IR + path/state/semantic extraction
    |
    v
Stage 5: report-path validation + exact-path selection
         + constraint solving + report verdict
```

Structural pruning and rule-based report-path checks run inside Stage 3.
Constraint extraction is deterministic Stage 4. All solver execution is
centralized in Stage 5.

## Stage 1: Report parsing and project assembly

### Inputs

- One CSA HTML report or one SARIF finding.
- A project source root supplied through `--project` or `--source-root`.
- Optional exact PDG, CFG, or call-graph artifacts.
- A project-local `compile_commands.json`, a database found below the source
  root, or permission to reconstruct and validate one.

### Processing

1. `report_frontend` detects the report format and produces a canonical finding,
   path events, source locations, and embedded source text when available.
2. `report/bridge.py` converts the canonical model into the internal
   `ParsedReport` and `BugPath` compatibility structures.
3. The source root is resolved and validated. A report path or host path is
   treated as evidence and mapped into the selected project tree; it is never
   used to switch silently to another project.
4. `pipeline.compile_commands` discovers, reconstructs, and validates the
   compilation database used for preprocessing.
5. The Tree-sitter backend preprocesses report-relevant translation units,
   builds function-scoped CFG/PDG-Lite data, and constructs a `FunctionCatalog`.
6. Exact Clang/LibTooling artifacts are used when explicitly selected or when
   available as the configured fallback.

### Output

- `ParsedReport`
- `BugPath`
- resolved `source_root`
- selected compilation database
- CFG/PDG/SDG context
- `FunctionCatalog`
- executable entry-function resolution

### Important contracts

- The user-selected project directory defines the source boundary.
- Missing or inconsistent paths fail during preflight, before expensive LLM
  analysis begins.
- The configured preprocessed translation unit is the authoritative input for
  CFG construction. Raw source parsing supplies provenance and macro evidence,
  not control-flow edges.
- Existing compilation databases are reused and are never rewritten by the
  automatic generation path.

Implementation: `pipeline.stage1_5.process_report_stage1_5`,
`pipeline.stage_drivers._stage1_parse`, `_stage1_assemble`,
`_stage1_resolve_entry`, `pipeline.lite_graph`, and
`pipeline.compile_commands`.

## Stage 2: Global execution-trace anchoring

### Inputs

- Canonical report finding and `BugPath`.
- Resolved source tree and `FunctionCatalog`.
- Stage 1 CFG/PDG/SDG data and source-to-preprocessed line mappings.

### Processing

Stage 2 treats the report as one directed global trace rather than a collection
of independently analyzed source segments.

1. Every report event is mapped to a `TraceAnchor`: file, source line, resolved
   function, condition text, PDG nodes, preprocessed position, direction, and
   match status.
2. Duplicate events at the same control point are coalesced into
   `BranchAnchor` objects.
3. Concrete true/false branch directions are projected onto CFG edges.
4. Undirected, ambiguous, missing-edge, and missing-control cases remain
   explicit diagnostics. They are not silently treated as pruned code.
5. Each relevant function CFG is walked from entry using known branch
   directions. Undecided branches retain all successors.
6. Before call expansion, load or build a project-wide, syntax-only
   Tree-sitter index over every C/C++ source file in the selected project.
   This index contains function declarations/definitions, signatures, type
   contexts, and call sites, but no CFG, PDG, dependency graph, or compiler
   preprocessing. It is cached independently from detailed graph shards.
7. After anchor and CFG localization, resolve every call encountered on the
   execution trace against the project syntax index and expand
   repository-local callees on demand up to `--max-call-depth`. Compiled
   preprocessing and detailed CFG/PDG construction remain demand-driven.
   Call classification, graph shards, and call-site shards are Stage 2 outputs.
8. Each function region records its report-visible call lines, branch lines,
   and trace cutoff. Calls after a terminal report, or after a call that leaves
   the function without a reported return, are not treated as executed calls.
   A callee reached only by expansion does not recursively invent deeper calls
   without report evidence.
9. Repository-local callee regions are merged into the same `TraceExecution`.
   They retain their caller function, call line, call depth, and
   `expanded_all_successors` interpretation.
10. Report events and expanded call boundaries are rendered over the combined
   interprocedural execution code for downstream LLM context.

Call target matching uses the project syntax index for exact and short-name
candidates, but known libc/compiler names remain external before a same-name
project function can claim them. Member chains are typed from caller parameters,
class fields, and base classes. Report `CallRef` records also recover nested
calls that a single PDG node may collapse, such as
`list->empty() || other_it->list->empty()`.

Each validated call candidate records its control-path guards and execution
certainty. Only `must` and `reported` calls may enter the strict execution trace;
`may` calls remain conditional candidates in connectivity until later path
constraints resolve their guard.

Calls embedded directly in report-fixed branch conditions are retained as
`condition_embedded` candidates even when CSA does not emit a separate
`Calling` event. Their target is resolved through the project syntax index.
A callee with no branches, nested calls, or side effects is folded into its
return contract and does not create an execution region. A complex callee is
expanded as a condition-scope region so its branches and effects remain visible
to path analysis. Stage 4 converts each folded return into a guard-scoped
`function_return` semantic fact, and Stage 5 always retains these path-guard
contracts when constructing the constraint prompt.

Stage 4 also emits a unified `callee_information` audit. Every call site needed
by the execution path is assigned one of `expanded_source`,
`folded_contract`, `external_contract`, `unknown_boundary`, or `missing_body`.
The audit records whether source or contract evidence is available, whether the
callee was explored, and aggregate path coverage so unresolved boundaries are
visible to downstream solving and reporting.

Unknown branches inside an expanded callee are promoted into connectivity only
when the call that entered that callee is `must` or `reported`. Their records
retain caller function, call line, call depth, and inherited execution
certainty. Branches inside `may` callees are not treated as part of the current
execution trace.

Location-only reports do not invent an execution trace. Downstream stages keep
them from becoming `TP`.

### Output

- `TraceExecution`
- anchors and branch anchors
- expanded callee regions linked to caller functions and call lines
- executed code fragments and source lines
- pruned source lines
- unknown-branch counts and diagnostics
- call-site classifications, target confidence, and expansion-cache diagnostics
- project syntax-index counts and cache status
- `connectivity`: consecutive-anchor CFG links, unresolved branch facts, and
  uncertain or missing call sites retained for later path completion

Implementation: `pipeline.trace_path`, `pipeline.trace_expansion`,
`pipeline.graph_expansion`, `pipeline.call_resolution`,
`pipeline.stage2_graph_cache`, `tree_sitter_backend.project_index`,
`pipeline.trace_render`, and `pipeline.function_catalog`.

## Stage 3: Critical branches and path-space analysis

### Inputs

- Stage 2 `TraceExecution`
- Stage 2 `connectivity.unknown_branches`
- Stage 2 `connectivity.call_candidates`
- report bug type and report events
- CFG/PDG/SDG and `FunctionCatalog`
- compilation database

### Processing

1. Extract report-type-specific fault variables from the complete evidence
   chain, including the error start, declarations, null stores, assignments,
   call arguments, allocation results, and return values.
2. Consume the interprocedural `TraceExecution` produced by Stage 2. Call
   classification, repository-local callee expansion, and graph-cache updates
   have already completed at this boundary.
3. Treat Stage 2 unknown branches and accepted call guards as branch candidates.
   Branches inside expanded callees therefore participate only when Stage 2
   inherited `must` or `reported` execution certainty.
4. Prune candidates whose evaluation is provably after every relevant report
   sink. This includes macro-expanded call-result conditions such as
   `DO(check())`, whose true/false counterpart is evaluated only after
   `check()` returns.
5. Run a bounded backward dependency closure from fault variables and critical
   branches over the expanded trace.
6. Project dependency-closure definitions onto CFG blocks to build Rican's
   bug-relevant definition set `Bdef`.
7. Derive T/F/N coverage groups from each critical branch's immediate true and
   false successors:

   - `(T)` and `(F or N)`;
   - `(F)` and `(T or N)`;
   - `(T)`, `(F)`, and `(N)`;
   - no coverage obligation when neither successor affects `Bdef`.

8. Treat every branch direction explicitly supplied by the report as a fixed
   CFG constraint. Fixed branches do not contribute T/F/N alternatives and are
   never combined into the path space. Only branches whose direction is
   unresolved contribute coverage groups.
9. Compose only unresolved-branch cover groups into candidate path patterns and
   keep only patterns with a realizable CFG witness. Every witness must also
   satisfy all fixed report directions. Alarm reachability, execution ordering,
   mutually exclusive outcomes, switch outcomes, SCC loop summaries, and
   graph-state budgets are checked during this step.
   Before CFG search, guard dominance removes impossible Cartesian
   combinations. When one branch control block strictly dominates another and
   the descendant is reachable from only one guard successor, a non-selected
   guard outcome forces the descendant to `N`. This collapses nested and
   else-if branch factors without hard-coding variable names or source lines.
10. Classify every cyclic SCC independently as loop-insensitive,
   loop-sensitive, or loop-unknown. The classifier consumes the fault
   variables and dependency-closure variables already recovered in Stage 3,
   projected to each enclosing function. Loop invariance uses reaching
   definitions at SCC entry plus a lightweight LICM check that recognizes
   stable definitions such as constants, invariant inputs, and loop-invariant
   values.
11. Restrict loop-insensitive SCCs to one back-edge traversal. A path that does
    not enter an unknown-impact loop can still be resolved; only paths that
    actually depend on that loop remain unresolved.
12. Bound sensitive-loop exploration with two configurable heuristics:
    `max_loop_iterations` limits back-edge traversals per SCC and
    `max_loop_paths_per_scc` limits retained unique branch-mask states per SCC.
   Hitting either bound marks the path space as `loop_limited` and truncated
   for diagnostics. A loop-insensitive exploration may still resolve a witness;
   `loop_truncated` alone does not make that witness unresolved. Patterns that
   require an unexamined sensitive-loop state remain outside the materialized
   witness domain.
13. Preserve unresolved calls and low-confidence resolutions as evidence rather
   than forcing a target.
After Stage 4, apply recovered semantic constraints to the existing Stage 3
patterns. Stage 5 filters those witnesses without recombining their branch
outcomes.

The Stage 2 expansion cache is function- and call-site-sharded. Cache keys
include the project root, source content or preprocessing fingerprint, schema
version, and function or call signature.

### Output

- `CriticalBranchAnalysis`
- fault variables
- path-branch and critical-branch counts
- dependency functions
- connectivity call candidates and accepted-call guard branches
- T/F/N coverage obligations
- candidate and CFG-realizable path patterns
- guard-pruned Cartesian combinations and their remaining candidate count
- branches pruned because they occur after the report sink
- structurally or semantically infeasible path patterns
- per-SCC loop classifications with relevant, updated, varying, and invariant
  variables
- loop-expansion limits, loop-limited status, and truncation reasons
- call-site classifications, target confidence, and cache diagnostics

Implementation: `pipeline.critical_branches`,
`pipeline.path_coverage`, `pipeline.semantic_dependencies`, and the Stage 2
expansion contracts.

## Stage 4: Unified constraint extraction

### Inputs

- Stage 2 execution trace
- Stage 3 critical branches and dependency context
- Stage 3 report-path constraint representation and rule findings
- report assumptions and project constraints

### Processing

Stage 4 performs extraction only. It does not produce `sat`, `unsat`, or a
verdict and does not invoke the feasibility solver.

It constructs a linked `ConstraintRepresentation`:

- `path_constraints`: report-derived branch decisions in a canonical Boolean,
  switch, line-jump, or undirected form.
- `state_transitions`: assignments, declarations, calls, returns, and other
  executed state updates, with branch guards attached where applicable.
- `relations`: `guarded_by`, `depends_on_state`, `contradicts`, `precedes`,
  `calls`, and `returns_to`.
- `sequence`: a deterministic ordering based on report events, call depth, CFG
  block order, and node order.
- `conflicts`: incompatible directions or state values at the same control
  point.

It then builds the fine-grained `BugRelevantSemanticDependencySet`, function
semantic summaries, `SemanticFactSet`, typed semantic constraints, and scoped
`SemanticConstraintIndex`.

LLM-assisted semantic facts are available in three bounded categories:
call/memory, state/value, and lifecycle/temporal. The default policy requests
only call/memory; deterministic extraction continues to handle source-visible
state/value and lifecycle/temporal facts. Cases are first deduplicated by
`(function, line, normalized expression)` and multiple callees at one
expression are grouped into one case. When a Stage 2 trace is available, cases
must fall within a traced function's reachable lines. Call cases are then
restricted to unknown boundaries such as `unresolved`, `target_unknown`,
`missing_body`, or an unknown indirect target. Repository-local calls with
existing, expanded, folded, or explicit external-contract evidence stay in the
deterministic extraction path and are not sent to the LLM. Existing call
contracts, pure expressions, and deterministic read-only getters are also
resolved before prompting.
Each LLM request contains at most six cases by default. Each request uses the
standard 16,384-token completion ceiling. The controls are
`--stage4-semantic-cases-per-batch`,
`--stage4-semantic-parallelism`, and `--stage4-semantic-categories`.

Returned facts are canonicalized before they enter the fact IR. Memory accesses
are normalized by `(operation, target, source, length)`, while call contracts
are merged by callee and input/output/effect shape. A merged fact retains every
source callsite in `payload.callsites`; repeated evidence text or duplicated
access rows do not create repeated facts. Memory-effect targets use the
concrete read/write state location rather than the whole call expression.

The extracted facts are also normalized into an SSA-oriented
`SemanticFactIR`. Each fact records its effect type, target, expression,
pre/post state versions, guard, scope, source evidence, certainty, validation
status, and bug relevance. Temporal self-ordering and effects superseded by a
definite assignment are rejected during this normalization.

After building the preliminary callee-information audit, Stage 4 may issue one
additional LLM call for callee boundaries that still have no body or contract.
The prompt contains only the call site, arguments, source excerpt, guards,
platform byte order, and compile command evidence. Returned external contracts
are looked up in a repository-scoped cache before inference. Cache misses are
schema-validated, marked `llm_candidate`, atomically written back, merged into
semantic facts, and then audited again. Cached contract templates do not contain
caller names, report locations, or guards; hits are rebound to the current call
site. Pure contracts cannot declare writes or side effects.

All records are projected into one `UnifiedConstraintIR`. Every atom carries:

- `kind`;
- `scope = report_path | interprocedural | global | candidate`;
- `modality = must | may`;
- stable source/invocation/node identity;
- temporal position;
- provenance and confidence;
- referenced source atoms and evidence IDs.

The IR exposes report-path and semantic projections so later stages do not need
to normalize two independent constraint models.

### Output

- `Stage4UnifiedConstraints`
- `UnifiedConstraintIR`
- serialized constraint representation
- semantic facts, summaries, constraints, and scoped index
- SSA-oriented `SemanticFactIR`
- global facts/effects bundle
- unresolved and candidate evidence

Implementation: `pipeline.execution_constraints`,
`pipeline.semantic_constraints`, `pipeline.semantic_dependencies`,
`pipeline.semantic_facts`, and `pipeline.unified_constraints`.

## Stage 5: Path selection and feasibility solving

### Inputs

- structurally realizable Stage 3 path patterns
- Stage 4 `UnifiedConstraintIR`
- Stage 4 report-path constraints, state transitions, and semantic constraints
- Stage 2 execution trace
- Stage 1 source context

### Processing

Final Stage 5 first runs a deterministic path-constraint precheck. The precheck
canonicalizes nested Boolean formulas, including the sound reductions
`not(or(...)) -> every disjunct false` and `and(..., true) -> every operand
true`. If the report path is contradictory, Stage 5 returns FP before path
selection or any LLM call.

Stage 5 does not recombine branch outcomes or rebuild the Stage 3 Cartesian
path space. It consumes the already materialized Stage 3 patterns, applies the
Stage 4 semantic constraints to each existing witness, and then selects and
solves those paths directly. LLM solving starts at exact-path selection; there
is no separate report-level LLM feasibility call.

After each exact path is selected, Stage 5 activates only the SSA facts whose
function, CFG block, source line, guard, and report execution prefix apply to
that path. A line outside every selected witness block, or after the Stage 2
region cutoff, is discarded even when its function is otherwise present. The
active facts are instantiated as path constraints and passed together with
branch, call, state, and return constraints to the unified solver.

Construction and later source rendering also use a selected-path context.
Global Stage 2 `unknown_branches` diagnostics are omitted from that rendering;
the prompt instead lists the exact branch outcomes from the selected witness.
Per-region global unknown counts are suppressed in path-specific mode. This
prevents solved or unreachable branches from being presented as unresolved to
the construction/TP model.

Path selection uses an observed-first, coverage-guided policy:

1. match branch outcomes from the report trace;
2. maximize unseen `(critical_branch, outcome)` pairs;
3. maximize distance from previously selected branch profiles;
4. penalize loop-sensitive and unresolved paths;
5. prefer smaller constraint bundles as a tie-breaker.

Paths are materialized and solved in bounded batches. Independent paths in one
batch run their LLM analyses concurrently, with a default parallelism of two,
while each path still solves its constraints before construction/TP validation.
Before materializing any per-path prompt, Stage 5 compares the exact feasible
witness count with `--stage5-max-feasible-paths` (default: 128). If the count is
larger, Stage 5 returns `UNKNOWN` immediately without creating paths or calling
the LLM. The cap is a verification-cost guard, not a sampled exploration
budget; setting it to zero disables the guard.
By default, a single scout path is solved first to seed the unsat-core registry;
later paths use bounded parallel batches. Each batch has two phases: all
constraint solves complete first, then only SAT paths run construction/TP
validation concurrently. Unsat cores learned by the scout or an earlier batch
can eliminate compatible paths before another LLM call. The controls are
`--stage5-scout-first/--no-stage5-scout-first` and
`--stage5-split-constraint-construction/--no-stage5-split-constraint-construction`.
Scout scheduling is enabled only when the feasible path count reaches
`--stage5-scout-min-paths` (default: 4).
A path-local selected branch overrides an undirected report branch only within
that invocation; the directed report trace remains authoritative for global
execution order.

Deterministic solving checks equality and disequality conflicts, finite-domain
exhaustion, constant assignments, variable aliases, numeric intervals, return
contracts, and field implications. Only unresolved paths use the two-phase LLM
flow:

1. A constraint-only call receives compact path branches and relevant semantic
   facts. It returns satisfiability, a witness, and explicit conflicting
   constraint IDs.
2. If and only if the first call returns SAT, a construction/TP call receives
   the SAT result and minimized source context. It checks C++ type limits,
   storage, lifetime, caller reachability, and whether the reported operation
   executes.

An explicit constraint conflict ends the path immediately; no construction/TP
call is made. Results that claim `unsat` without explicit conflicts or `sat`
without a witness are downgraded to `unknown`.

SAT witnesses use a strict scalar-per-key schema. The prompt provides required
witness keys and rejects `abstract_model`, prose values, nested witness objects,
and composite strings that encode several assignments. Returned witnesses are
normalized by expanding embedded `key=value` clauses and extracting leading
scalar values. A quality gate checks concrete-key coverage and composite values.
When a witness is empty or still malformed, Stage 5 makes one lightweight
witness-repair call before construction; the constraint system is not solved
again. The result records `witness_quality`, `witness_repair`, and the added
`witness_repair` solver tier.

Constraint-only prompts keep only branch facts that can interact with the
selected semantic facts through shared state symbols or guards. Branches with no
such connection remain enforced by the Stage 3 structural witness and the
post-solver full-path witness checks. Assignment facts omit redundant memory
access expansion and already-materialized guard lists. Control/value facts that
exactly duplicate a branch condition are represented by the branch row only.
Known expanded, folded, and external-contract callees are omitted from the
constraint-only payload; only unknown or missing boundaries are reported.

Constraint solving chooses its strategy from graph features before prompting.
A small constraint graph, a dominant monolithic graph with deterministic source
relations, or a graph whose substantive components were already resolved by the
witness cache goes directly to one complete solve. Otherwise Tier 1 sends the
symbol/guard-relevant subset. A valid Tier 1 UNSAT core is final; SAT, UNKNOWN,
or an invalid UNSAT result triggers the complete-fact Tier 2 solve. A SAT result
still passes the full-path witness checks, including omitted report constraints.
The chosen strategy and features are recorded in
`constraint_solve.solver_strategy`.

Before selecting a tier, Stage 5 partitions facts into connected components by
shared state symbols and referenced guards. A SAT witness is cached per
identical component signature and reused by later paths when the complete
component matches. Components are also reported per path in
`constraint_solve.component_count` and
`constraint_solve.component_cache_hits`.

When source facts reference the standard UTF-8 DFA (`utf8d`,
`UTF8_ACCEPT`, `UTF8_REJECT`), the solver derives a compact transition relation
from the actual source table. The payload contains the accept/reject states,
byte-to-character-class examples, and state/type predecessors that reach
`UTF8_REJECT`. This avoids asking the LLM to infer table reachability from
opaque array-index expressions.

If the normal constraint-solver response is empty or cannot be parsed, Stage 5
does not retry the same broad request. It switches to a conflict-only prompt
containing normalized branch IDs and conditions, with no witness or source
reasoning requirements. This attempt can only return a direct branch conflict
or `unknown`.

Unsat cores discovered by later paths are also matched against earlier paths
that remain `unknown`. A path is upgraded to `unsat` only when its complete
fact set contains the recorded core. Scout selection prefers the observed path
with fewer loop-sensitive outcomes and a smaller branch profile before applying
coverage diversity.

### Output and verdict policy

- `TP`: a selected path is satisfiable, bug-reachable, and supported by
  `path_evidence=trace`.
- `FP`: Stage 3 proves a structural FP; every materialized exact feasible
  pattern contradicts the trace; or the materialized exact feasible path domain
  contains no bug-capable path.
- `UNKNOWN`: the path budget leaves materialized paths unexamined, solver
  evidence remains unresolved, or a bug-capable path cannot be certified
  against a location-only report. Unresolved/truncated patterns outside the
  materialized witness domain are retained as diagnostics only.

The current policy does not allow a single path-local `unknown` result to block
FP when the complete exact feasible path space has otherwise been examined and
contains no bug-capable path.

Implementation: `pipeline.stage5_path_selection`,
`pipeline.llm_constraint_solver`, and `pipeline.unified_constraints`.

### Optional PoC verification

`--generate-poc` runs the legacy PoC generation and simulated-execution stack
only after Stage 5 has already returned `TP`. PoC generation is disabled by
default and is advisory: it never changes the Stage 1-5 verdict. Generated
sources, per-round refinements, and simulation evidence are stored in the
run-specific `pocs/` directory and under the result's `poc_verification` key.
Use `--poc-max-rounds` to bound the optional simulation/refinement loop.

Implementation: `pipeline.optional_poc`, `poc.generation`, and
`poc.simulation`.

## Persistent caches

### Preprocessing cache

Default root:

```text
cache/preprocess/v1/projects/<project>/<root-fingerprint>/
```

Entries store compiler-preprocessed text and a compressed source map. Keys
include source content, compiler identity, preprocessing arguments, relevant
environment variables, and contributing dependency files.

### Graph cache

Default root:

```text
cache/graph/v9/projects/<project>/<root-fingerprint>/
```

Important shards:

```text
cfg/functions/<short-name>/<function-key>.json.gz
callgraph/edges/<caller>/<callsite-key>.json.gz
symbols/<source-snapshot>.json.gz
```

Source or preprocessing changes invalidate only affected shards. An unchanged
report can reuse the symbol index, function graphs, and call edges without
rebuilding the full project graph.

### Project syntax-index cache

The project syntax index is cached separately from detailed graph shards. Its
key includes the project root, every supported C/C++ source file's path, size,
modification time, Tree-sitter versions, and syntax-only schema. A cache hit
loads the complete global symbol/call index without reprocessing or rebuilding
CFG/PDG data.

### External-callee contract cache

Default root:

```text
cache/external-contracts/v1/projects/<project>/<root-fingerprint>/
```

Each entry stores one validated LLM contract template. The cache key includes
the project root, canonical callee, normalized argument expressions, inference
model, platform byte order, and effective compile context. Per-source output
paths are removed from the compile context so different reports can reuse the
same contract. Corrupt, schema-incompatible, or previously invalid results are
treated as misses and regenerated. Stage 4 result JSON exposes the directory
and `cache_hits`, `cache_misses`, `cache_writes`, `invalidations`, `llm_calls`,
and `llm_cases`.

## Result artifact

Each report result serializes:

- `verdict`, `verdict_step`, and `verdict_reason`;
- `constraint_analysis`;
- `semantic_constraints`;
- `path_space_analysis`;
- `constraint_ir`;
- `stage5` with the final report-path and selected-path analysis;
- `trace_execution.connectivity` with anchor links, unknown branches, and
  uncertain calls;
- `callee_information` and `external_contract_cache` coverage statistics;
- `monitoring.stage_totals_ms` and module-level timing;
- per-call LLM tokens, response time, finish reason, and provider/model;
- `total_elapsed_sec`.

Batch execution also writes an aggregate summary, a run manifest, and the run
log.

## Design invariants

1. The selected project source root is the source boundary.
2. Report host paths are evidence, not authoritative local paths.
3. A failed project resolution must fail fast; another project must never be
   substituted silently.
4. Only configured preprocessed code supplies CFG edges.
5. Stage 2 graph expansion happens after report anchors are localized and
   before Stage 3 backward dependency analysis.
6. Every call node encountered in the execution trace is classified in Stage 2
   and repository-local callees are expanded within the call-depth limit before
   Stage 3 closure extraction.
7. Ambiguous and unresolved facts remain explicit.
8. LLM candidates cannot invent unsupported semantic facts or verdicts.
9. A single path-local result cannot prove a global FP.
10. Location-only reports cannot become `TP`.
11. Caches must be reusable at function and call-site granularity.
12. Result evidence must retain source locations and stable constraint IDs.

## Code map

| Area | Primary modules |
|---|---|
| CLI and orchestration | `run_pipeline.py`, `pipeline.stage1_5`, `pipeline.batch` |
| Report ingestion | `report_frontend`, `report.bridge` |
| Source/preprocessing | `pipeline.compile_commands`, `tree_sitter_backend` |
| Function and trace mapping | `pipeline.function_catalog`, `pipeline.trace_path` |
| Interprocedural trace expansion | `pipeline.trace_expansion`, `pipeline.graph_expansion`, `pipeline.call_resolution`, `pipeline.stage2_graph_cache` |
| Project syntax index | `tree_sitter_backend.project_index` |
| Critical analysis | `pipeline.critical_branches` |
| Constraints | `pipeline.execution_constraints`, `pipeline.report_path_solver` |
| Semantics | `pipeline.semantic_*`, `semantic` |
| Path-space algorithm | `pipeline.path_coverage` |
| Path solving | `pipeline.stage5_path_selection`, `pipeline.llm_constraint_solver`, `pipeline.report_path_solver` |
| Monitoring | `pipeline.monitoring`, `pipeline.stage_profiler` |
