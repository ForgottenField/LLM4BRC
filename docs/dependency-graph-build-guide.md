# Graph and Compilation Database Guide

The default analyzer uses the Tree-sitter backend. Exact Clang/LibTooling graph
artifacts are optional inputs for compatibility, validation, or
`--no-lite-graph` runs.

## Source-analysis inputs

A run needs:

1. a report finding;
2. the project source root;
3. a preprocessing configuration for each report-relevant translation unit;
4. optionally, exact PDG, CFG, or call-graph artifacts.

The project source root is the path boundary. Report paths copied from another
machine are mapped into that tree and never used to select a different project.

## Compilation database

The default preprocessing path expects entries equivalent to:

```json
[
  {
    "directory": "/absolute/path/to/project",
    "file": "/absolute/path/to/project/src/file.cpp",
    "arguments": [
      "g++",
      "-std=c++17",
      "-I/absolute/path/to/project/src",
      "-DEXPECTED_CONFIG=1",
      "-c",
      "/absolute/path/to/project/src/file.cpp"
    ]
  }
]
```

Discovery order:

1. `--compile-commands <path>`;
2. `<source-root>/compile_commands.json`;
3. the shallowest `compile_commands.json` found below the source root;
4. deterministic reconstruction from report compiler evidence;
5. LLM-assisted reconstruction only when deterministic reconstruction fails.

An automatically generated database is validated with the local compiler and
the Tree-sitter parser before use. Validation covers every report-relevant
source file, including headers, and checks whether report locations can be
attributed to parsed functions.

Existing project databases are authoritative and are not overwritten. Use
`--no-auto-compile-commands` to require a user-provided database.

## Tree-sitter preprocessing

Tree-sitter parses syntax; it does not expand C/C++ macros. The backend therefore
runs only the compiler preprocessor:

```text
compile database command
  -> compiler -E with analysis flags
  -> configured translation unit
  -> source map
  -> Tree-sitter AST/CFG/PDG-Lite
```

Only the configured preprocessed view supplies control-flow edges. Raw source
parsing provides macro names, original function positions, and provenance.

Preprocessing failure or an unmatched report location remains an explicit
diagnostic. It is not silently replaced by raw-source CFG data.

## Preprocessing cache

Default root:

```text
cache/preprocess/v1/projects/<project>/<root-fingerprint>/
```

Each entry stores:

- compressed preprocessed source;
- a source map back to repository files and lines;
- compiler and argument identity;
- relevant environment variables;
- contributing dependency files.

The cache key changes when source content, compiler identity, preprocessing
arguments, or dependency-sensitive include content changes.

Relevant CLI options:

```text
--preprocess-cache-dir
--preprocess-cache-max-gb
--preprocess-cache-max-age-days
--no-preprocess-cache
--clear-preprocess-cache
```

## Graph cache

Default root:

```text
cache/graph/v9/projects/<project>/<root-fingerprint>/
```

The on-demand cache is function-sharded:

```text
cfg/functions/<short-name>/<function-key>.json.gz
callgraph/edges/<caller>/<callsite-key>.json.gz
symbols/<source-snapshot>.json.gz
```

A function shard stores configured and raw graph inputs plus call references.
A call-edge shard stores caller, callee candidates, resolution method,
classification, and confidence. The symbol shard provides bounded lookup for
newly encountered local callees.

Keys include source or preprocessing identity and schema version. A local source
change therefore invalidates only affected shards rather than rebuilding one
project-wide graph file.

Relevant CLI options:

```text
--graph-cache-dir
--graph-cache-max-gb
--graph-cache-max-age-days
--clear-graph-cache
--list-graph-cache
--graph-cache-project
```

## On-demand expansion

Stage 2 first loads a cached project-wide, syntax-only Tree-sitter index. The
index covers every supported C/C++ source file and stores functions, signatures,
type contexts, and call sites without preprocessing or CFG/PDG construction.
Report anchors are then localized to detailed source and CFG nodes before the
global index is used to classify call sites.

Local callees are expanded breadth-first before Stage 3 backward dependency
analysis, subject to `--max-call-depth` (default: 3). Detailed preprocessing and
graph construction remain demand-driven.

Expansion:

- reparses missing local functions;
- merges their CFG/PDG and call edges;
- registers them in the `FunctionCatalog`;
- retains all successors because the report provides no branch anchors inside a
  newly discovered callee;
- merges expanded callee regions and call-boundary evidence into the same
  `TraceExecution` rendered for downstream stages;
- leaves external, vendored, and unresolved calls as labelled boundaries.

The resolver supports common overload, receiver-type, function-pointer, and
virtual-dispatch cases. It is intentionally conservative for templates,
`std::function`, and incomplete conversion ranking.

## Optional exact artifacts

Exact graph artifacts are useful when Tree-sitter cannot provide sufficient
precision or when reproducing an exact-backend experiment.

Build the native tools:

```bash
bash src/csa_analysis/pdg/build.sh
bash src/csa_analysis/checker/build.sh
bash src/csa_analysis/callgraph/build.sh
```

Run an exact-backend analysis:

```bash
.venv/bin/python run_pipeline.py \
  --report /path/to/report.html \
  --source-root /path/to/project \
  --pdg pdg_project.json \
  --compile-commands /path/to/compile_commands.json \
  --no-lite-graph
```

An explicitly requested artifact must match the current artifact schema. Missing
optional CFG data is reported as a warning; an explicitly required exact PDG is
a preflight error.

The helper tool can inspect or build project dependencies:

```bash
python3 tools/build_project_deps.py --project faiss --on-demand /path/to/reports
python3 tools/build_project_deps.py --project faiss --on-demand /path/to/reports --dry-run
python3 tools/build_project_deps.py --check-config
```
