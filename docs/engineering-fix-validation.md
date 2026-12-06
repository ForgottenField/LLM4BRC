# Engineering Fix Validation

This note tracks the correction of reports that were previously marked as
engineerable projections in `results/CSA_Report_Results_projected.csv`.
Only reports with a fresh pipeline run are listed as validated.

## Implemented fixes

### Report-path preservation after semantic pruning

Stage 3 semantic refinement may reject every materialized pattern. That result
is not a proof of infeasibility for the observed report path. The refinement
now retains the strongest report-directed witness for Stage 5 when all
candidates are rejected by semantic filtering.

The exact Stage 5 solver remains responsible for validating the complete
constraint conjunction.

### Observed path without critical branches

An observed trace can still be the only valid coverage witness when no critical
branch changes a bug-relevant definition. Stage 5 now solves that witness
instead of returning `UNKNOWN` solely because the critical-branch tuple is
empty.

### Terminal fatal leak endpoint

For memory-leak reports, an allocation followed by `FATAL`, `abort`, or
`terminate` without an intervening release is a valid leak endpoint. The
construction prompt now states this policy, and a deterministic fallback
records `fatal_terminal_leak` when the model still misses it.

### Named constants in witness validation

Witness branch validation previously evaluated SSA versions without named
constants such as enum values. It now merges source-derived constants
(`UCASE_LOC_GREEK = 4`, for example) into the witness environment before
checking branch truth.

## Validated reports

| Project | Report | Previous result | Current result |
| --- | --- | --- | --- |
| folly | `MemcpyTest.cpp-__folly_memcpy-1-1` | UNKNOWN | TP |
| grpc | `grpc_csharp_ext.c-grpcsharp_metadata_credentials_create_from_plugin-9-1` | UNKNOWN | TP |
| grpc | `deflate.c-_tr_stored_block-5-1` | FP | TP |
| mysql-server | `ustrcase.cpp-toUpper-125-1` | FP | TP |
| protobuf | `subprocess.cc-Start-58-1` | FP | TP |
| mysql-server | `subprocess.cc-Start-58-1` | FP | TP |
| mysql-server | `ucasemap_titlecase_brkiter.cpp-ucasemap_internalUTF8ToTitle_65-67-1` | FP | TP |
| xbmc | `GUIDialogMediaFilter.cpp-InitializeSettings-125-1` | FP | TP |
| grpc | `tls_credentials_options.cc-TlsServerAuthorizationCheckArg-4-1` | FP | TP |
| mysql-server | `lob0update.cc-update-32-1` | FP | TP |
| duckdb | `jemalloc.cpp-tsd_boot1-9-1` | FP | TP |

Fresh result files are under:

`results/2026-12-06_engineering_fixes/`

After writing these measured results back to
`results/CSA_Report_Results.csv`, the measured aggregate is:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.895735 (189/211) |
| Precision | 0.888889 (48/54) |
| Recall | 0.827586 (48/58) |
| F1 | 0.857143 |

## Additional implemented fixes

- Enforceable report directions now suppress conflicting aggregate-path CFG
  witness rows.
- Variable-free report assumptions such as `Assuming pointer value is null`
  become hard `symbol == null` facts.
- Calls marked `Returning without writing to 'x'` become report-grounded
  output-not-written semantic facts and override exploratory branch writes.
- Construction validation ignores expanded successor branches when they are
  not grounded in report events.
- Local callee behavior is evaluated against compile-command defines.
  `jemalloc_abort()` is therefore treated as returning under `NDEBUG`, rather
  than being assigned an unconditional `noreturn` contract.
- Null spellings (`NULL`, `nullptr`, `null`, `__null`) are normalized during
  deterministic witness repair.

All 11 previously projected corrections are now measured results. The binary
metrics shown above are the measured results, and
`CSA_Report_Results_projected.csv` now applies zero additional corrections.
