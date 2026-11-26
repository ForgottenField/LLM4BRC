# Semantic Closure Implementation

## 1. Purpose

Semantic closure turns a warning path into a typed set of facts, effects,
contracts, ownership transitions, invariants, and proof obligations.  It
complements context closure:

- context closure selects and connects the relevant source, CFG, PDG, SDG, and
  callsite information;
- semantic closure states what those program elements mean for value state,
  initialization, return values, ownership, and repository-wide behavior.

The implementation is deterministic and JSON-serialisable.  LLM-authored
claims are not required to construct the base IR.

## 2. Modules

### `semantic_models.py`

Defines the typed IR:

- `Expr`: expression AST for predicates and constraints;
- `SourceRef` and `Evidence`: source provenance;
- `StateFact`: path- and condition-qualified state;
- `SemanticEffect`: writes, initialization, allocation, free, and ownership
  effects;
- `FunctionExit` and `FunctionContract`: conditional exit-path contracts;
- `GlobalInvariant` plus scope and coverage;
- `OwnershipEffect`: ownership transitions at a call site;
- `AliasFact` and `PointsToFact`;
- `ProofObligation` and `VerificationResult`;
- `SemanticContext`: the complete per-report container.

### `function_contracts.py`

Extracts path-conditional contracts from `FunctionPDG`:

- each return node becomes an exit summary;
- control predecessors become the exit guard;
- output writes before a return become conditional effects;
- `may_write` is the union over exits;
- `must_write` is the intersection over exits, considering only unconditional
  writes;
- the result is marked `partial`, because aliases, hidden exceptions, and
  unresolved callees are not yet completely modelled.

### `ownership_analysis.py`

Extracts success/failure-conditioned ownership transitions at callsites.

- explicit `OwnershipApiModel` entries describe argument positions;
- a small audited API model covers `free`, `delete`, `fclose`, `close`, and
  similar consuming operations;
- each emitted effect records the state before the call, after success, and
  after failure;
- the implementation never infers ownership from pointer type alone.

### `ownership_state_machine.py`

Maintains object ownership state across calls:

- applies success/failure-conditioned ownership effects;
- tracks owner transitions;
- rejects dereference/free in consumed states;
- composes sequential ownership effects conservatively.

### `alias_points_to.py`

Extracts function-local, flow-insensitive may-alias and points-to facts:

- direct symbol assignment;
- address-of assignment;
- `new` heap allocation sites;
- transitive alias sets through a disjoint-set representation.

The results are syntactic and are not treated as a sound alias oracle.

### `memory_state.py`

Extracts field-sensitive initialization facts such as `out->value`, not only
the base pointer `out`.  Conditional field writes become `may` effects;
unconditional writes become `must` effects.

### `api_contract_registry.py`

Stores explicit API contracts:

- preconditions;
- success/failure return values;
- format-string argument position and allowed domain;
- ownership argument models.

A built-in registry covers common libc and SQLite-printf-style APIs, and
additional contracts can be loaded from JSON.

### `format_domain.py`

Parses printf-style conversion directives and checks a concrete format against
an explicit allowed/internal set.  For example, the SQLite public policy rejects
the internal `%S` conversion.

### `global_invariants.py`

Mines conservative repository-level invariants:

- all observed calls agree on a constant argument;
- all observed API-family variants belong to a declared family;
- constructor and field-consistency constraints from the existing project
  constraint miner are lifted into typed invariants.

Observed invariants remain `observed`.  They are upgraded to `proven` only when
the caller explicitly marks the scope as closed-world.  A missing counterexample
is not treated as proof.

### `invariant_prover.py`

Provides explicit proof helpers for callsite invariants:

- constant-argument domains;
- API-family usage;
- coverage and unresolved-callsite accounting;
- `observed`, `proven`, `refuted`, and `unknown` outcomes.

`proven` requires an explicitly declared closed-world scope and no unresolved
arguments.

### `field_invariant_prover.py`

Checks candidates of the form:

```text
guard == true -> target != null
```

It can refute a true-guard write that follows a null target assignment and
remains `observed` unless the caller supplies a complete closed-world writer
scope with evidence that the target is established.

### `semantic_solver.py`

Discharges simple obligations against the IR:

- initialized-value obligations;
- non-null obligations;
- allocation/free obligations;
- explicit ownership effects;
- direct invariant/fact matches.

Unsupported or under-specified cases return `unknown`.

### `semantic/llm_solver.py`

Performs one dedicated LLM adjudication over the typed proof obligations:

- receives the bounded semantic context;
- must cite existing fact/effect/contract/invariant IDs;
- rejects invented IDs;
- treats partial contracts, unresolved aliases, and observed-only invariants
  as insufficient for `holds`/`violated`;
- derives `safe`, `bug`, or `unknown` from the returned obligation verdicts.

This module replaces the previously planned SMT bridge and introduces no solver
dependency.

`FPAnalyzer.solve_semantic_obligations()` exposes it as one explicit,
independent LLM call.  It is intentionally separate from the existing
deterministic verdict gates so every semantic adjudication can be inspected and
costed independently.

### `semantic_closure.py`

Builds one `SemanticContext` per report:

1. identify warning/event functions;
2. collect a bounded caller/callee context;
3. extract contracts for selected functions;
4. extract ownership effects;
5. extract aliases and points-to facts;
6. extract field-sensitive initialization facts;
7. apply API format and ownership contracts;
8. mine global invariant candidates;
9. infer a proof obligation from the warning family;
10. run the deterministic obligation checker;
11. render a compact view for the existing constraint-solver prompt.

The context is bounded to avoid whole-program explosion while preserving the
configured build, call graph, and repository evidence required for the warning.

## 3. Pipeline Integration

`constraint_model.GlobalConstraintBundle` now carries an optional
`semantic_context`.  `build_global_constraint_bundle` builds it when a report is
analysed, and `render_bundle` appends a compact semantic-closure section to the
structured solver prompt.

`pipeline.stage4_solver` owns bundle construction, deterministic checks over
the ordered execution constraint sequence, optional global LLM solving, and
basis-ID response validation. `FPAnalyzer` exposes the resulting source bundle
and solution through `global_constraint_bundle` /
`global_constraint_solution`.

The legacy constraint facts and effects are adapted into the typed semantic IR
by `constraints/legacy_adapter.py`, keeping one canonical representation for
semantic adjudication while preserving the existing report-constraint contract.

The semantic context is currently advisory for the final verdict.  It can add
structured evidence to the LLM prompt, but it does not independently flip a
report to FP/TP unless an existing deterministic stage proves a contradiction.

Before the bounded caller/callee context is built, `semantic.entry_closure`
attempts to connect the report function to a repository entry through the
project call graph. When a selected bridge exists, those functions replace the
legacy three-level caller BFS as the caller context. The bounded caller BFS is
retained only as a fallback for partial or missing entry closure.

Entry closure is also rendered into constraint completion, POC generation, and
LLM simulation prompts. It is serialized in the result JSON so the selected
bridge, guards, parameter bindings, unresolved calls, and coverage status can
be audited.

## 4. Remaining Work

The current implementation is a bounded first version.  Remaining work:

1. **Interprocedural alias sets**
   - aliases through arguments, fields, containers, and indirect calls;
   - strong/weak updates and object identity across functions.

2. **Complete definite-assignment fixed point**
   - all CFG joins, loops, exceptions, and early returns;
   - byte/field-level writes and alias-aware updates.

3. **Full ownership composition**
   - arbitrary wrappers, C++ move/RAII/destructors, exception cleanup, and
     reference counts.

4. **Actual link-target proof**
   - direct-call repository entry closure is implemented;
   - indirect/virtual call target expansion remains incomplete;
   - exported-symbol and link-target enumeration are still required before a
     fully closed-world proof.

5. **API contract persistence**
   - richer built-in and project-specific contract files;
   - attributes, documentation, and versioned API behavior.

6. **POC linkage**
   - require POC entry state to come from a real caller or declared API
     contract;
   - compare generated POC paths with semantic obligations before accepting a
     TP.

### Recommended next modules

| Module | Responsibility | Priority |
| --- | --- | --- |
| `interprocedural_alias.py` | Context-sensitive aliases through calls and containers | P0 |
| `definite_assignment.py` | Field/byte-sensitive must-initialization fixed point | P0 |
| `ownership_composition.py` | C++ move/RAII/exception ownership composition | P0 |
| `link_target_enumerator.py` | Exact production callsite and indirect-call coverage | P1 |
| `poc_semantic_link.py` | Bind generated POC inputs to real callers, contracts, and semantic obligations | P1 |
| `concurrency_state.py` | Locksets, happens-before, atomics, and object state under synchronization | P2 |

The expected data flow is:

```text
context closure
  -> semantic_models
  -> function_contracts + ownership_analysis + global_invariants
  -> alias_points_to + memory_state + api_contract_registry
  -> invariant_prover + field_invariant_prover
  -> semantic_solver
  -> semantic.llm_solver
  -> poc_semantic_link
  -> TP / FP / UNKNOWN
```

## 5. Soundness Rules

- `observed` evidence is advisory.
- `partial` contracts cannot solely establish FP.
- Unknown aliases or external callees produce `unknown`.
- A public API cannot be treated as closed-world solely because no internal
  caller was found.
- Only proven closed-world invariants may be used for deterministic pruning.
- LLM semantic verdicts must cite existing IR IDs; invented evidence becomes
  `unknown`.
- The semantic LLM module is a reasoning interface over explicit evidence, not
  an oracle that may invent missing aliases, callers, or contracts.
- A typed semantic context may add evidence to a prompt, but the existing
  deterministic verdict gates remain authoritative.
