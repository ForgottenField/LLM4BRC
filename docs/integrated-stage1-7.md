# Integrated Stage 1-7 Runner

`run_pipeline.py` now defaults to the integrated Stage 1-7 pipeline:

1. report parsing and project assembly;
2. global execution-trace anchoring;
3. critical-branch and dependency extraction;
4. constraint representation and global solving;
5. semantic constraint recovery;
6. critical-path coverage;
7. path selection and LLM feasibility solving.

The previous Stage 8-10 flow remains available through
`--legacy-stage8-10`, but is not part of the default execution.

## Per-report output

Each result JSON contains:

- `verdict`, `verdict_step`, and `verdict_reason`;
- `constraint_analysis`;
- `semantic_constraints`;
- `path_coverage`;
- `stage7`;
- `monitoring`;
- `llm_usage`;
- `total_elapsed_sec`.

The integrated pipeline also includes:

- typed Boolean ASTs for branch predicates;
- call-context identifiers on path constraints;
- deterministic finite-domain, numeric, alias, return-contract, and field
  implication checks;
- complete control-flow edge projection from each selected CFG witness;
- unsat-core aggregation for repeated deterministic failures;
- one dedicated LLM solve per unresolved path.

`monitoring.stage_totals_ms` contains the elapsed time for each stage.
`monitoring.stage_timings` retains module-level timings and inputs/outputs.
`monitoring.llm` contains every provider call with:

- stage and module;
- provider and model;
- prompt and completion tokens;
- total tokens;
- prompt/completion character counts;
- response time;
- finish reason and error status.

Token aggregation is also available by stage in
`monitoring.llm.by_stage`.

## Batch summary

The batch summary includes per-report timings and token usage plus aggregate LLM
counts:

```json
{
  "llm": {
    "calls": 7,
    "prompt_tokens": 76052,
    "completion_tokens": 4181,
    "total_tokens": 80233
  }
}
```

## Example

```bash
.venv/bin/python run_pipeline.py \
  --report /workspace/dataset/csa_report/confirmed_reports/faiss/report-index_read.cpp-read_VectorTransform-35-1.html \
  --project faiss \
  --projects-dir /workspace/dataset/project \
  --output output/stage1_7/faiss.json \
  --batch-summary output/stage1_7/faiss_batch_summary.json \
  --stage7-max-paths 0
```

Use `--stage7-select-only` to run Stages 1-6 plus deterministic path selection
without making Stage 7 LLM calls.

`--stage7-max-paths 0` is the default and explores all materialized exact
feasible paths. Stage 7 selects and solves paths incrementally so unsat cores
are available to subsequent selections.
