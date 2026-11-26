# Stage 7 - Path Selection and Constraint Feasibility

Stage 7 turns the exact feasible patterns produced by Stage 6 into a
coverage-guided path exploration and asks an LLM to solve each selected path as
a constraint system.

## Inputs

- exact `feasible` patterns from `PathCoverageAnalysis`;
- Stage 4 path constraints;
- Stage 5 typed semantic constraints and their path/global classifications;
- the Stage 2 report execution trace;
- the Stage 1 function catalog and source text.

Structurally or semantically infeasible Stage 6 patterns are never selected.

## Selection policy

The selector uses an observed-first coverage-greedy strategy:

1. match the branch outcomes observed on the reported path;
2. maximize new `(critical_branch, outcome)` coverage;
3. after the first selection, maximize the Hamming distance from already
   selected branch profiles;
4. prefer non-loop-sensitive paths;
5. use smaller constraint bundles as a final tie-breaker.

The score is:

```text
100 * new_outcomes
+ 30 * observed_matches
+ 20 * profile_diversity
- 10 * loop_sensitive
- 0.05 * constraint_count
```

The default path budget is zero, which means exhaustive exploration of the
materialized exact feasible path space. Paths are selected and solved one at a
time rather than selected in a fixed batch before solving. This ordering is
important because deterministic unsat cores learned from earlier paths can
eliminate later paths before an LLM call is made.

A TP terminates exploration early. FP requires every exact feasible pattern to
be examined and conclusively rejected. Selected paths retain their full CFG
block sequence, and each taken control-flow edge is projected into the solver
bundle even when that branch was not a coverage obligation. Path facts also
carry invocation identifiers so that the same function/line from different call
contexts is not silently conflated.

## Constraint bundle

For one selected path, the solver receives:

- the report's original execution trace and bug-site source;
- the selected exact CFG path source with T/F/N branch annotations;
- one assertion per critical branch decision;
- Stage 5 constraints whose function belongs to the selected path or report,
  plus global value-domain constraints matching selected variables.

Path constraints use stable IDs such as `S7-P1:B001`. Stage 5 constraints keep
their `SC...` IDs, so the LLM must cite evidence that can be checked against the
prompt.

The directed report trace is authoritative for global execution ordering. When
a function-local candidate witness disagrees with a resolved report branch at
the same invocation and line, the report fact is used. A local `N` outcome means
that the branch is absent from that function-level witness; it must not be
promoted to a global claim that the branch was never executed.

`guard_effect` facts are inserted only when their CFG activation block occurs on
the candidate path. `call_effect` facts likewise describe pointer-field writes
performed by simple direct callees and are path-gated. This avoids applying a
guard or callee summary from a branch that was not executed.

`state_effect` facts record simple container operations such as `Set` and
`Clear`. A returned SAT witness is checked against active state effects and
against report branch conditions that test the affected container.

`return_contract` facts record callees whose explicit returns all have the same
boolean or integer literal. Such a contract rejects path branches that assume
the opposite result.

For memory-leak reports, a SAT result must include witness evidence of an
allocated object; a reason that says the leak was not triggered is downgraded to
UNKNOWN.

Before accepting SAT, the solver also substitutes the returned witness into:

- selected-path branch formulas;
- simple arithmetic and macro-derived assignments;
- active object invariants.

For example, the `mbedtls_mpi` invariant
`X->n > 0 => X->p != NULL` rejects a witness that simultaneously assigns a
positive limb count and a null limb pointer.

## Dedicated solving

Each path first passes simple deterministic checks:

- equality/disequality conflicts;
- finite-domain exhaustion;
- constant assignments and variable aliases;
- numeric interval intersection;
- return-value contracts propagated to call targets.
- field implications recovered from flag/pointer update patterns.

If those checks are inconclusive, one dedicated LLM solver call is made. The
model returns:

```json
{
  "status": "sat | unsat | unknown",
  "bug_reachable": true,
  "confidence": "high | medium | low",
  "constraint_ids": ["S7-P1:B001", "SC12"],
  "reason": "source-grounded explanation",
  "missing_information": []
}
```

The call is downgraded to `unknown` when it claims `unsat` without citing any
known constraint or claims `sat` without a concrete witness.

## Verdict policy

- `TP`: a solved path is `sat`, is bug-reachable, and the report provides a
  walkable path (`path_evidence=trace`).
- `FP`: Stage 6 already proved every pattern structurally infeasible, or the
  entire exact feasible path space was examined, no path was
  bug-capable, and no structural pattern remained unresolved. Path-local
  `unknown` solver evidence does not block this result under the current
  conservative policy.
- `UNKNOWN`: an explicitly configured positive selection budget leaves exact
  feasible paths unexamined, Stage 6 materialization or structural
  classification is truncated/unresolved, or a bug-capable path cannot be
  certified against a location-only report.

Unsat results record the cited constraint set. Repeated deterministic failures
are summarized by `unsat_core_counts`, and their intersection is exposed as
`common_unsat_core`.

### Unsat-core reuse

Only `unsat` results produced by the deterministic solver are registered as
reusable cores. LLM-produced unsat results are never promoted across paths.

A core is keyed by semantic fact signatures rather than path-local IDs. A new
path reuses a core only when every semantic fact in that core is still present
unchanged. This is monotonic: adding additional path constraints cannot make an
already unsatisfiable conjunction satisfiable.

If a selected branch overrides, removes, or changes any core fact, the
signature set is not a superset and the core is not reused. When reuse is
applied, the path result records:

```text
method = unsat_core_reuse
unsat_core_id = UC...
```

The registry is serialized under `stage7.unsat_core_registry`. Use
`--no-unsat-core-reuse` to run the unoptimized control path.

Selection first maximizes new branch-outcome coverage for a small number of
paths. Once coverage saturates, the remaining paths are ranked once by observed
path agreement, loop sensitivity, and constraint size. This avoids the
quadratic repeated-diversity scan that would otherwise dominate exhaustive
exploration.

## Command

```bash
.venv/bin/python tools/analyze_path_coverage.py \
  --project aria2 \
  --report-name 'report-BitfieldMan.cc-operator[]-0-1.html' \
  --max-reports 1 \
  --run-stage7 \
  --stage7-max-paths 0 \
  --output output/path_coverage_probe/aria2_stage7.json
```

Use a positive `--stage7-max-paths` only for an explicit diagnostic budget.
