# LLM4BRC

LLM4BRC classifies Clang Static Analyzer (CSA) reports as **TP**, **FP**, or
**UNKNOWN** by combining source-grounded program analysis with targeted LLM
constraint solving.

The current analyzer is an integrated **Stage 1-5** pipeline. It resolves each
report against a user-provided project source tree, reconstructs the reported
execution trace and graph context, extracts critical branches and semantic
constraints, enumerates structurally feasible path patterns, and validates
selected paths as a global constraint system.

The current pipeline does not depend on generated POCs.

## Pipeline

```text
CSA report + project source tree
               |
               v
Stage 1  Report parsing and project assembly
Stage 2  Global execution-trace anchoring
Stage 3  Critical branches and path-space analysis
Stage 4  Unified constraint IR and semantic extraction
Stage 5  Path selection and feasibility solving
               |
               v
        TP / FP / UNKNOWN
```

| Stage | Core responsibility | Primary output |
|---|---|---|
| 1 | Parse the report, resolve the source root, obtain a compilation database, and assemble the source and graph context | Canonical finding, source model, CFG/PDG/SDG, function catalog |
| 2 | Load a project-wide syntax-only Tree-sitter index, map report events to detailed source/CFG context, resolve calls, and expand repository-local callees on demand | Interprocedural `TraceExecution` with anchor-to-anchor CFG connectivity, unresolved branches, uncertain calls, callee regions, global symbol evidence, and call-resolution data |
| 3 | Identify report-specific fault variables, consume Stage 2 connectivity candidates, prune post-sink branches, compute critical branches, classify cyclic SCCs with LICM, and materialize/refine their T/F/N path space | Critical branches, fault variables, dependency context, pruned branches, loop summaries, and realizable path patterns |
| 4 | Build one unified constraint IR and normalized SSA semantic fact set from report-path constraints, state effects, semantic evidence, and project constraints without solving it | `UnifiedConstraintIR`, `SemanticFactIR`, and path/global/candidate projections |
| 5 | Validate the report path, semantically filter the already materialized Stage 3 patterns, instantiate SSA facts on each selected path, solve the combined constraints, and derive the verdict | Per-path evidence and final TP/FP/UNKNOWN verdict |

Rule-based report-path feasibility checks and structural path-space pruning run
inside Stage 3. Solver execution is centralized in final Stage 5.

See [`docs/pipeline-stages.md`](docs/pipeline-stages.md) for the authoritative
stage contracts, verdict rules, caches, and implementation map.

Loop-sensitive path exploration is bounded by
`--max-loop-iterations` (default `1`) and
`--max-loop-paths-per-scc` (default `64`). Reaching either bound is recorded as
a coverage diagnostic; patterns outside the materialized witness domain do not
participate in final path verdicts.

## Verdicts

| Verdict | Meaning |
|---|---|
| `TP` | A selected path is satisfiable, reaches the reported bug, and is supported by a walkable report trace. |
| `FP` | A deterministic rule is decisive, or every materialized exact feasible path is infeasible or unable to reach the reported bug. |
| `UNKNOWN` | Solver evidence remains unresolved, the path-selection budget leaves materialized paths unexamined, or the report provides only a source location without a walkable trace. |

## Repository layout

```text
run_pipeline.py                 CLI entry point
src/
  report_frontend/              Canonical report adapters and source resolution
  report/                       Compatibility bridge to the pipeline models
  tree_sitter_backend/          Preprocessing, C/C++ syntax graphs, and caches
  graph/                        CFG, call-graph, and PDG/SDG models
  pipeline/                     Stage orchestration and analysis contracts
  semantic/                     Semantic facts, contracts, and invariants
  constraints/                  Constraint mining and compatibility models
  llm_client/                   Provider-independent LLM clients
  validation/                   Deterministic report and entry-state checks
  csa_analysis/                 Optional native PDG/call-graph artifacts
tools/                          Batch and diagnostic utilities
docs/                           Current method documentation
tests/                          Unit and integration tests
```

## Requirements

- Linux
- Python 3.13 or newer
- A C/C++ compiler capable of preprocessing the analyzed translation units
- An LLM API key for the configured provider
- `clang++-14` and `llvm-config-14` only when building optional exact PDG
  artifacts

Install the project and development dependencies:

```bash
python3 -m pip install -e ".[dev]"
```

## LLM configuration

Create the gitignored `config/api_key.json` file from
`config/api_key.example.json`. A provider entry contains all three required
settings:

```json
{
  "deepseek": {
    "api_key": "...",
    "model": "deepseek-chat",
    "base_url": "https://api.deepseek.com"
  }
}
```

Provider-prefixed flat fields such as `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, and
`DEEPSEEK_BASE_URL` are also accepted. CLI values passed with `--model` or
`--base-url` take precedence over the file.

## Quick start

Analyze one report:

```bash
.venv/bin/python run_pipeline.py \
  --report /path/to/report.html \
  --source-root /path/to/project \
  --output output/result.json
```

Analyze all reports under a project corpus:

```bash
.venv/bin/python run_pipeline.py \
  --project faiss \
  --projects-dir /path/to/projects \
  --output output/faiss \
  --batch-summary output/faiss_summary.json
```

Scan an arbitrary report directory:

```bash
.venv/bin/python run_pipeline.py \
  --scan-dir /path/to/reports \
  --source-root /path/to/project \
  --output output/scanned
```

Build the final Stage 5 selection plan without making LLM calls:

```bash
.venv/bin/python run_pipeline.py \
  --report /path/to/report.html \
  --source-root /path/to/project \
  --stage5-select-only
```

Use `--stage5-max-paths 0` (the default) to examine the complete materialized
exact feasible path space. A positive value is a diagnostic budget and may
produce `UNKNOWN`.

Stage 5 analyzes independent selected paths in bounded batches. The default
parallelism is 2 and can be changed with `--stage5-llm-parallelism`; each path
still runs its constraint solve before its construction/TP validation. By
default, one scout path is solved first so its UNSAT core can prune later
paths, then each batch completes all constraint solves before starting
construction validation. Use `--no-stage5-scout-first` or
`--no-stage5-split-constraint-construction` to disable either optimization.
Scout scheduling starts when at least four feasible paths are available by
default; adjust this with `--stage5-scout-min-paths`.

After a Stage 5 `TP`, PoC generation and simulated execution can be enabled for
debugging with `--generate-poc`. It is disabled by default and never changes the
Stage 1-5 verdict. `--poc-max-rounds` controls the optional refinement loop.

Stage 4 semantic-fact LLM inference defaults to call/memory batches only;
state/value and lifecycle/temporal evidence is handled by deterministic
extractors unless explicit categories are enabled. Callsites are deduplicated
before prompting. Use `--stage4-semantic-cases-per-batch`,
`--stage4-semantic-parallelism`, and `--stage4-semantic-categories` to adjust
the policy.

## Compilation database and caches

The default Tree-sitter backend preprocesses report-relevant translation units
with the compiler before parsing them. It first reuses a project-local
`compile_commands.json`, then searches below the source root, and finally
reconstructs and validates a database from report evidence when permitted.

```bash
# Require a user-provided database instead of reconstructing one
--no-auto-compile-commands

# Select a specific database
--compile-commands /path/to/compile_commands.json
```

Existing databases are never overwritten. Generated databases are retained at
the project root and are reused by later runs.

Persistent caches are enabled by default:

| Cache | Default location | Contents |
|---|---|---|
| Preprocessing | `cache/preprocess/v1/projects/<project>/` | Compiler output and source maps |
| Graph | `cache/graph/v9/projects/<project>/` | Function CFG/PDG shards, call edges, and symbol indexes |
| External contracts | `cache/external-contracts/v1/projects/<project>/` | Validated LLM contracts for callees without repository bodies |

The preprocessing cache can be disabled with `--no-preprocess-cache`. The graph
cache is always enabled; use `--clear-graph-cache` to invalidate it explicitly.
External contracts are reusable across reports in the same repository when the
callee, argument signature, inference model, platform, and effective compile
context match.

See [`docs/dependency-graph-build-guide.md`](docs/dependency-graph-build-guide.md)
for graph construction, cache invalidation, and optional exact-artifact details.

## Results and monitoring

Each report result contains:

- `verdict`, `verdict_step`, and `verdict_reason`;
- Stage 4 unified constraint IR;
- Stage 4 semantic facts and constraints;
- Stage 3 critical-branch, coverage-group, and path-space metrics;
- Stage 5 selected paths and solver evidence;
- per-stage timing and LLM token accounting.

Batch runs additionally write `batch_summary.json`, `run_manifest.json`, and
`run.log` under the timestamped results directory.

## Documentation

| Document | Scope |
|---|---|
| [`docs/pipeline-stages.md`](docs/pipeline-stages.md) | Authoritative current Stage 1-5 contracts, verdict policy, caches, and code map |
| [`docs/report-frontend.md`](docs/report-frontend.md) | Report adapters, source resolution, finding identity, and location-only reports |
| [`docs/dependency-graph-build-guide.md`](docs/dependency-graph-build-guide.md) | Compilation databases, Tree-sitter graphs, on-demand expansion, caches, and exact fallback |
| [`src/tree_sitter_backend/README.md`](src/tree_sitter_backend/README.md) | Syntax backend interface and preprocessing behavior |

## Tests

```bash
python3 -m pytest tests/ -q
python3 -m ruff check src tests run_pipeline.py tools
```
