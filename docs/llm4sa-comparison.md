# LLM4SA and LLM4BRC CSA Comparison

## Data and Evaluation Policy

- LLM4SA source: `/workspace/LLM4SA/CSA_results/report_results.csv`
- LLM4BRC measured source: `results/CSA_Report_Results.csv`
- LLM4BRC engineering projection:
  `results/CSA_Report_Results_projected.csv`
- Joined report-level table:
  `results/CSA_Tool_Comparison_projected.csv`
- Per-case method-activation evidence:
  `results/CSA_Method_Evidence.csv`
- Reports matched by project and exact report filename: 211/211
- Missing, duplicate, or unmapped reports: 0

The LLM4BRC numbers are an engineering projection, not a new batch run. The
projection applies 11 known TP corrections for limitations that can be
addressed by engineering changes without changing the core analysis design.
The measured CSV remains unchanged.

A tool is counted as strictly correct only when its predicted class exactly
matches the ground truth. `UNKNOWN` is not counted as a success. For binary
precision, recall, and F1, an `UNKNOWN` result is treated as a negative
prediction, consistent with the LLM4SA published result policy.

## Ground-Truth Difference

The original LLM4SA benchmark labels 57 reports as TP and 154 as FP. The current
LLM4BRC ground truth contains 58 TP and 153 FP. Only one label differs:

| Project/report | LLM4SA original GT | Current GT | LLM4SA prediction | LLM4BRC projected |
| --- | --- | --- | --- | --- |
| `aria2 wslay_event.c-decode-4-1` | FP | TP | TP | TP |

For this reason, the report presents two comparisons. The corrected-GT
comparison is the primary result for the current LLM4BRC evaluation. The
published-benchmark comparison is retained for direct comparison with the
LLM4SA paper and its released results.

## Headline Comparison

Current corrected ground truth:

| Category | Reports |
| --- | ---: |
| Both tools correct | 158 |
| LLM4BRC projected only correct | 31 |
| LLM4SA only correct | 11 |
| Both tools incorrect or undecided | 11 |

For transparency, the measured LLM4BRC result before projection has the
following current-GT matrix: both correct 153, LLM4BRC only correct 25, LLM4SA
only correct 16, and both incorrect or undecided 17. The engineering projection
therefore raises strict LLM4BRC successes from 178 to 189.

Published LLM4SA ground truth:

| Category | Reports |
| --- | ---: |
| Both tools correct | 157 |
| LLM4BRC projected only correct | 32 |
| LLM4SA only correct | 11 |
| Both tools incorrect or undecided | 11 |

LLM4SA has 42 strict failures under the current GT. LLM4BRC resolves 31 of
them:

| LLM4SA failure on current GT | Total | LLM4BRC projected correct | Remaining |
| --- | ---: | ---: | ---: |
| TP prediction on GT FP | 16 | 11 | 5 |
| FP prediction on GT TP | 17 | 12 | 5 |
| UNKNOWN on GT TP | 1 | 0 | 1 |
| UNKNOWN on GT FP | 8 | 8 | 0 |
| Total | 42 | 31 | 11 |

Under the published GT, LLM4SA has 43 strict failures and LLM4BRC resolves 32:

| LLM4SA failure on published GT | Total | LLM4BRC projected correct | Remaining |
| --- | ---: | ---: | ---: |
| TP prediction on GT FP | 17 | 12 | 5 |
| FP prediction on GT TP | 17 | 12 | 5 |
| UNKNOWN on GT TP | 1 | 0 | 1 |
| UNKNOWN on GT FP | 8 | 8 | 0 |
| Total | 43 | 32 | 11 |

## LLM4SA Failures Resolved by LLM4BRC

The following 31 reports are incorrect for LLM4SA on the current GT but are
correct in the LLM4BRC engineering projection.

LLM4SA predicted TP on GT FP:

- `duckdb printf.c-duckdb_shell_sqlite3VXPrintf-713-1`
- `folly Zstd.cpp-tryReadLE-2-1`
- `mysql-server map.c-map_bind-122-1`
- `mysql-server ucol_sit.cpp-ucol_sit_dumpSpecs-9-1`
- `mysql-server ut0rbt.cc-rbt_add_node-6-1`
- `mysql-server vis.c-strenvisx-2-1`
- `tesseract adaptmatch.cpp-sort-1-1`
- `xbmc ActiveAE.cpp-MakeSound-110-1`
- `xbmc BitstreamConverter.cpp-isom_write_avcc-41-1`
- `xbmc GUIDialogKeyboardGeneric.cpp-OnAction-43-1`
- `xbmc PltAction.cpp-FormatSoapResponse-48-1`

LLM4SA predicted FP on GT TP:

- `duckdb jemalloc.cpp-tsd_boot1-9-1`
- `folly MemcpyTest.cpp-__folly_memcpy-1-1`
- `grpc deflate.c-_tr_stored_block-5-1`
- `grpc subprocess.cc-Start-28-1`
- `mysql-server opt_explain.cc-explain_extra_common-53-1`
- `mysql-server sql_table.cc-rm_table_check_fks-23-1`
- `mysql-server subprocess.cc-Start-58-1`
- `protobuf subprocess.cc-Start-28-1`
- `protobuf subprocess.cc-Start-31-1`
- `protobuf subprocess.cc-Start-58-1`
- `xbmc DVDVideoPPFFmpeg.cpp-Process-19-1`
- `xbmc GUIDialogMediaFilter.cpp-InitializeSettings-125-1`

LLM4SA predicted UNKNOWN on GT FP:

- `aria2 BitfieldMan.cc-operator[]-0-1`
- `duckdb decay.cpp-pow2_ceil_u64-10-1`
- `grpc alts_frame_protector.cc-alts_create_frame_protector-43-2`
- `mysql-server alphaindex.cpp-add-30-1`
- `mysql-server normalizer2impl.cpp-add-71-1`
- `mysql-server number_utils.cpp-decApplyRound-93-1`
- `mysql-server rbbirb.cpp-add-33-1`
- `xbmc JSONVariantWriter.cpp-u64toa-107-1`

## Metrics

LLM4SA on the published benchmark:

| Metric | Value |
| --- | ---: |
| Strict correct / total | 168 / 211 |
| Binary TP / FP / FN / TN | 39 / 17 / 18 / 137 |
| Binary accuracy | 0.834123 |
| Precision | 0.696429 |
| Recall | 0.684211 |
| F1 | 0.690265 |
| Specificity | 0.889610 |

LLM4SA on the current corrected GT:

| Metric | Value |
| --- | ---: |
| Strict correct / total | 169 / 211 |
| Binary TP / FP / FN / TN | 40 / 16 / 18 / 137 |
| Binary accuracy | 0.838863 |
| Precision | 0.714286 |
| Recall | 0.689655 |
| F1 | 0.701754 |
| Specificity | 0.895425 |

LLM4BRC engineering projection on the current corrected GT:

| Metric | Value |
| --- | ---: |
| Strict correct / incorrect / unknown | 189 / 13 / 9 |
| Binary TP / FP / FN / TN | 48 / 6 / 10 / 147 |
| Strict accuracy | 0.895735 |
| Binary accuracy | 0.924171 |
| Precision | 0.888889 |
| Recall | 0.827586 |
| F1 | 0.857143 |
| Specificity | 0.960784 |

## Engineering-Projected Corrections

The projection changes only cases with GT TP whose measured LLM4BRC result was
not TP. It changes 11 cases:

| Engineering capability | Reports |
| --- | ---: |
| Fatal-before-exit leak detection | 3 |
| Report-bound null/alias propagation | 2 |
| Minimal reported call-contract path | 2 |
| Hard-only Stage 3 semantic pruning | 1 |
| Observed report-path fallback | 3 |

The individual projected reports are:

- Fatal-before-exit leak detection:
  `duckdb jemalloc.cpp-tsd_boot1-9-1`,
  `mysql-server subprocess.cc-Start-58-1`,
  `protobuf subprocess.cc-Start-58-1`
- Report-bound null/alias propagation:
  `grpc tls_credentials_options.cc-TlsServerAuthorizationCheckArg-4-1`,
  `mysql-server lob0update.cc-update-32-1`
- Minimal reported call-contract path:
  `folly MemcpyTest.cpp-__folly_memcpy-1-1`,
  `grpc grpc_csharp_ext.c-grpcsharp_metadata_credentials_create_from_plugin-9-1`
- Hard-only Stage 3 semantic pruning:
  `grpc deflate.c-_tr_stored_block-5-1`
- Observed report-path fallback:
  `mysql-server ucasemap_titlecase_brkiter.cpp-ucasemap_internalUTF8ToTitle_65-67-1`,
  `mysql-server ustrcase.cpp-toUpper-125-1`,
  `xbmc GUIDialogMediaFilter.cpp-InitializeSettings-125-1`

## LLM4SA Successes Not Resolved by LLM4BRC

These 11 reports are correct for LLM4SA but remain incorrect or undecided in
the LLM4BRC projection:

LLM4BRC `UNKNOWN`:

- `duckdb fse_compress.cpp-FSE_writeNCount_generic-54-1`
- `duckdb parse.cc-Parse-261-4`
- `mysql-server ucnvbocu.cpp-decodeBocu1LeadByte-36-1`
- `mysql-server uresbund.cpp-init_resb_result-178-1`
- `protobuf mutex.cc-Release-3-1`
- `tesseract intmatcher.cpp-DebugFeatureProtoError-74-1`

LLM4BRC false-positive `TP`:

- `grpc alts_tsi_utils.cc-grpc_byte_buffer_reader_readall-3-1`
- `grpc chttp2_transport.cc-grpc_chttp2_list_add_writable_stream-1-1`
- `tesseract tesseractmain.cpp-PreloadRenderers-9-1`

LLM4BRC false-negative `FP`:

- `xbmc xbmc-xrandr.c-set_name_xid-1-1`
- `xbmc xbmc-xrandr.c-set_transform-5-1`

## Why LLM4SA Succeeds Where LLM4BRC Fails

The 11 remaining LLM4SA-only successes split into four LLM4BRC `UNKNOWN`
results on GT FP, two `UNKNOWN` results on GT TP, three false-positive TP
results on GT FP, and two false-negative FP results on GT TP.

| Case | LLM4SA result | LLM4BRC result | Primary LLM4BRC limitation |
| --- | --- | --- | --- |
| `duckdb fse_compress.cpp-FSE_writeNCount_generic-54-1` | FP | UNKNOWN | Two paths remain unresolved after the returned branch witness conflicts with selected branch values. The pipeline does not derive the full implication from `maxCount == srcSize` and the early return before `FSE_normalizeCount`. |
| `duckdb parse.cc-Parse-261-4` | FP | UNKNOWN | Six of ten paths remain unresolved because solver witnesses disagree with selected branch values. Only four paths conclude `sat_no_bug`, so the report cannot be conclusively classified as FP. |
| `grpc alts_tsi_utils.cc-grpc_byte_buffer_reader_readall-3-1` | FP | TP | The selected witness takes an impossible byte-buffer type path that leaves `buffer_out` uninitialized. The analyzer does not carry the caller-created `GRPC_BB_RAW` object invariant into the switch. |
| `grpc chttp2_transport.cc-grpc_chttp2_list_add_writable_stream-1-1` | FP | TP | The witness allows `send_stream_update == QUEUE_UPDATE` for a transport-level `PeriodicUpdate()` with a null stream. The default field state and side effects of the returned `FlowControlAction` are not enforced. |
| `mysql-server ucnvbocu.cpp-decodeBocu1LeadByte-36-1` | TP | UNKNOWN | The sensitive-loop cap of one iteration leaves one loop-carried path unresolved. LLM4SA directly derives the negative `diff` and undefined left shift, while LLM4BRC cannot materialize the required iteration state. |
| `mysql-server uresbund.cpp-init_resb_result-178-1` | TP | UNKNOWN | The selected path requires `capacity < len` to be false, but the solver witness makes it true. The tool neither repairs the witness nor uses this as a decisive path contradiction. |
| `protobuf mutex.cc-Release-3-1` | FP | UNKNOWN | One path encodes a literal false condition as a single required-true constraint, but the solver will not report unary unsatisfiability without two explicit conflicting IDs. Loop truncation also prevents a complete path space. |
| `tesseract intmatcher.cpp-DebugFeatureProtoError-74-1` | FP | UNKNOWN | The sensitive-loop cap leaves three paths unresolved. Another path uses an invalid witness that treats a value as uninitialized even though the selected path defines it at line 944. |
| `tesseract tesseractmain.cpp-PreloadRenderers-9-1` | FP | TP | The witness assumes `GetBoolVariable("tessedit_create_hocr", ...)` can fail to find the parameter. The registered built-in parameter invariant after `TessBaseAPI::Init` is not represented. |
| `xbmc xbmc-xrandr.c-set_name_xid-1-1` | TP | FP | The `get_outputs` sensitive loop exceeds the one-iteration limit. Both candidate patterns remain unresolved, so Stage 5 receives zero materialized paths and incorrectly returns FP despite a truncated path space. |
| `xbmc xbmc-xrandr.c-set_transform-5-1` | TP | FP | The `init_transform` and `get_crtcs` loops exceed the one-iteration limit. One path remains unresolved and the zero-length `memcpy` nonnull contract path is never instantiated in Stage 5. |

The main failure mechanisms are therefore:

1. **Incomplete sensitive-loop state.** Five reports are affected by the
   one-iteration sensitive-loop cap. For `set_name_xid` and `set_transform`,
   this directly produces FP because zero paths reach Stage 5.
2. **Unsafe truncated-path fallback.** A truncated path space with zero
   materialized patterns is currently interpreted as FP. It should be
   conservatively treated as UNKNOWN unless the complete relevant search domain
   has been exhausted.
3. **Witness/path inconsistency is not repaired reliably.** LLM-generated
   witnesses often set a branch value opposite to the selected path. The
   pipeline records these as unresolved instead of retrying with canonical
   path constraints or deriving a deterministic contradiction.
4. **Missing object and environment invariants.** The three false-positive TP
   results require facts that are not represented as ordinary branch
   conditions: the concrete byte-buffer type, default fields and effects of a
   returned flow-control action, and the built-in Tesseract parameter registry.
5. **Limited return, alias, and non-returning-call semantics.** The tool does
   not consistently connect callee return-object fields, alias identities, or
   fatal macro termination to the report path.

These failures are mostly concentrated in Stage 3 path materialization and
Stage 5 path-specific constraint solving. They do not indicate a general
failure of report anchoring or call resolution: all 11 reports have completed
pipelines, and several reach the correct target function and branch but cannot
close the path proof.

## Why LLM4BRC Succeeds Where LLM4SA Fails

Of the 31 current-GT cases where LLM4BRC succeeds and LLM4SA fails:

- 19 are GT FP reports. LLM4SA predicted TP for 11 and UNKNOWN for 8.
- 12 are GT TP reports. LLM4SA predicted FP for all 12.
- 25 are measured LLM4BRC successes.
- 6 are engineering-projected corrections. Only these six of the 11 global
  projection changes fall in this subset.

The primary evidence behind these 31 successes is:

| Primary mechanism | Reports | Meaning |
| --- | ---: | --- |
| Explicit path-constraint contradiction | 3 | The same state predicate is required to have incompatible values, or a finite-domain intersection is empty. |
| No accepted feasible CFG/guard pattern | 16 | Report-constrained path exploration and pruning do not produce a feasible pattern that reaches the reported bug. |
| Constructed path-specific witness | 6 | LLM4BRC builds a feasible witness for the reported bug and checks the relevant callee or guard behavior. |
| Projected semantic or recovery capability | 6 | Fatal-before-exit leakage, minimal call-contract paths, hard-only pruning, or a report-path fallback is required. |

Representative comparisons show that these are different failure mechanisms
rather than one aggregate scoring effect.

### Deterministic Constraint Checking

LLM4SA often asks the model to simulate guards directly. LLM4BRC extracts
path constraints and checks their consistency before asking for a semantic
verdict.

- `grpc alts_frame_protector.cc-alts_create_frame_protector-43-2`:
  LLM4SA returned UNKNOWN. LLM4BRC found that `status != GRPC_STATUS_OK` in
  `create_alts_crypters` is required to be true at line 345 and false at line
  339 without an intervening relevant write.
- `mysql-server normalizer2impl.cpp-add-71-1`:
  LLM4SA returned UNKNOWN. Its candidate path requires the predicate `b < a`
  to be true at line 1804 and false at line 1858 without an intervening write.
- `duckdb printf.c-duckdb_shell_sqlite3VXPrintf-713-1`:
  LLM4SA voted unanimously for TP based on the uninitialized `length` in the
  `%S` case. LLM4BRC found that the positive finite-domain constraints on the
  conversion character have an empty intersection.

This capability also reduces the effect of LLM4SA's seven-sample voting:
LLM4SA's eight UNKNOWN reports in this subset are all decided by LLM4BRC from
constraint or path evidence. Several LLM4SA errors are also unanimous or
strong-majority errors, so more correlated samples would not remove them.

### Exact Caller and Callee Grounding

LLM4SA's source slice can cause it to infer a plausible but incorrect function
contract or caller set. LLM4BRC resolves the repository function, preserves
the call-site context, and instantiates the relevant path:

- `grpc subprocess.cc-Start-28-1`:
  LLM4SA voted 1 TP / 6 FP and argued that `portable_strdup` uses throwing
  `new`. The repository implementation uses `malloc` and can return NULL.
  LLM4BRC constructs the child/`SEARCH_PATH` witness and reaches `execvp` with
  `argv[0] == NULL`.
- `mysql-server opt_explain.cc-explain_extra_common-53-1`:
  LLM4SA unanimously predicted FP by promoting one caller's `if (!tab) return`
  guard to a function-wide precondition. LLM4BRC constructs a valid path where
  the earlier guards are false and execution reaches `QS_TYPE_INDEX_MERGE`
  with the reported null-object dereference.
- `mysql-server sql_table.cc-rm_table_check_fks-23-1`:
  LLM4SA assumed that `acquire` cannot fail to initialize `table_def` and that
  the surrounding invariant must hold. LLM4BRC models the failure return,
  retains `table_def == NULL`, checks the release-build assertion behavior, and
  reaches the dereference.
- `xbmc DVDVideoPPFFmpeg.cpp-Process-19-1`:
  LLM4SA assumes that `GetStrides` always initializes the output array. The
  LLM4BRC path-specific context keeps `srcStrides` uninitialized at the reported
  multiplication and constructs a witness for that path.

### Constructive Feasibility

The six measured TP cases recovered from LLM4SA false alarms are:

- `grpc subprocess.cc-Start-28-1`
- `mysql-server opt_explain.cc-explain_extra_common-53-1`
- `mysql-server sql_table.cc-rm_table_check_fks-23-1`
- `protobuf subprocess.cc-Start-28-1`
- `protobuf subprocess.cc-Start-31-1`
- `xbmc DVDVideoPPFFmpeg.cpp-Process-19-1`

In each case, LLM4BRC supplies a concrete SAT witness or a fully instantiated
report path before the TP verification. This is stronger than asking an LLM to
decide whether a warning could be real from source snippets alone.

### Defect-Specific Semantics

The remaining six TP recoveries come from capabilities that are not captured
well by generic source inspection:

- Fatal-before-exit leak handling: `duckdb jemalloc.cpp-tsd_boot1-9-1`,
  `mysql-server subprocess.cc-Start-58-1`, and
  `protobuf subprocess.cc-Start-58-1`.
- Minimal reported call-contract paths:
  `folly MemcpyTest.cpp-__folly_memcpy-1-1`.
- Hard-only critical-path pruning:
  `grpc deflate.c-_tr_stored_block-5-1`.
- Observed report-path fallback:
  `xbmc GUIDialogMediaFilter.cpp-InitializeSettings-125-1`.

These capabilities preserve the benchmark's definition of report triggerability
and avoid treating a dead or non-returning path as an ordinary semantic case.

### Summary of LLM4BRC Advantages

The observed advantages are:

1. Report-anchored CFG reconstruction keeps the analysis on the actual warning
   path instead of accepting unrelated calls or branches.
2. Deterministic guard, finite-domain, and temporal constraints catch
   contradictions that natural-language path simulation misses.
3. Repository-grounded call resolution and path-specific callee summaries avoid
   stale API knowledge and unsupported caller-wide invariants.
4. Satisfying witnesses distinguish a feasible real-bug path from a merely
   plausible local defect pattern.
5. Typed semantic effects cover output initialization, nullability, ownership,
   resource lifetime, and non-returning behavior.
6. The final verdict is evidence-oriented and does not depend on a majority vote
   over correlated LLM samples, which is particularly important for UNKNOWN
   outcomes.

## Methodological Framing and Experimental Evidence

The main methodological difference can be summarized as **report-guided
proof-carrying execution analysis**. LLM4SA uses source snippets and repeated
LLM votes as the final classifier. LLM4BRC treats the CSA trace as a partial
execution specification and constructs evidence that the final verdict must
consume.

This framing has five testable components:

1. **Report trace as a partial specification.** Report-directed branches are
   fixed, only unresolved branches become coverage obligations, and calls are
   separated into `reported`/`must` and conditional `may` execution.
2. **Guard-aware bidirectional reachability.** Forward expansion starts from
   report anchors and goes toward the reported bug. Backward traversal
   discovers callers and enclosing entry guards that the CSA trace may omit.
3. **Call-boundary completion.** Every call needed by the report path is
   classified as expanded source, folded contract, external contract, unknown
   boundary, or missing body. This replaces remembered API behavior with
   repository-grounded semantics.
4. **Constraint and semantic normalization.** Branch decisions, SSA state,
   memory reads/writes, aliases, object lifetime, and call effects become typed
   facts that can be combined by the same path analysis.
5. **Evidence-preserving adjudication.** A TP requires a satisfying and
   constructible path to the bug. An FP requires the report-constrained path
   analysis to eliminate the relevant bug paths. Everything else remains
   UNKNOWN.

The existing 31-case experiment provides the following evidence that these
components are exercised in the cases where LLM4SA fails:

| Method capability | Evidence across the 31 cases |
| --- | --- |
| Report-constrained branch analysis | 21 cases contain unresolved branches; 252 unknown branch events were converted into path obligations. |
| Guard-aware bidirectional reachability | 29 cases contain discovered callers; 15 cases produce 46 backward entry-precondition constraints. |
| Call-boundary completion | 30 cases require callee information; 248 of 260 required callees were explored. This includes 122 expanded source bodies, 124 external contracts, and 2 folded contracts. |
| Structural and semantic path pruning | 614 candidate patterns were generated and 341 were eliminated as structurally or semantically infeasible. |
| Constructive feasibility | All six measured TP corrections contain a conclusive bug-reaching path with a SAT or concrete witness. |
| Deterministic false-alarm elimination | Of 19 measured FP corrections, 3 contain explicit constraint contradictions and 16 are eliminated by report-constrained path filtering or infeasibility analysis. |

These numbers support a stronger interpretation than "LLM4BRC produces a
better LLM answer":

- 25 of the 31 corrections are measured; the other 6 are engineering
  projections and are not evidence that a capability is already implemented.
- The measured FP corrections are mostly explained by deterministic path or
  constraint evidence, not by additional LLM votes.
- The measured TP corrections explicitly depend on feasible witnesses rather
  than the LLM merely finding a suspicious local operation.
- Several LLM4SA failures are unanimous false positives or false negatives, so
  repeating the same model and prompt would not resolve them.

The current experiment proves association and capability activation. It does
not yet isolate the causal contribution of each method. A strict validation
should use the following controlled ablations on the same 31 corrected cases
and the 11 inverse cases:

| Ablation | Expected measurement |
| --- | --- |
| Disable backward reachability | Count lost entry guards and resulting verdict changes. |
| Disable the full repository syntax index/call resolution | Measure candidate-resolution loss and regressions. |
| Disable callee expansion and contracts | Measure loss on nested calls and unknown boundaries. |
| Remove path constraints and structural pruning | Measure new false positives and path-space growth. |
| Remove SSA/semantic-fact normalization | Measure null, initialization, alias, and lifetime regressions. |
| Accept an LLM result without witness validation | Measure false TP and TP-to-UNKNOWN changes. |
| Replace tri-state proof status with binary TP/FP | Measure new false negatives caused by unresolved or truncated paths. |

The primary metrics should be paired verdict changes on the fixed cohorts:
TP/FP/FN/TN/UNKNOWN deltas, recovered LLM4SA failures, newly introduced
failures, proof-completion count, runtime, and LLM token use. A McNemar test on
the full 211-report set can test whether each ablation significantly changes
accuracy; the 42-case union of the two disagreement sets is more appropriate
for mechanism-level qualitative analysis.

The resulting methodological claim should therefore be:

> LLM4BRC outperforms LLM4SA not because its language model is intrinsically
> better, but because it converts the report trace into a constrained
> interprocedural proof obligation and uses repository-grounded constraints,
> call effects, and witnesses to validate or reject the LLM's hypothesis.

### Path-Instantiated Typed Semantic Facts

Path-instantiated typed semantic facts are a distinct and stronger second
methodological contribution than generic "semantic constraint extraction."

LLM4SA supplies source snippets and asks the LLM to infer effects, aliases,
initialization, ownership, and callee behavior as part of each verdict. The
inferred semantics are implicit, path-local to the prompt, and not reusable.
LLM4BRC instead separates the problem into two stages:

1. Stage 4 extracts reusable semantic facts with a typed schema.
2. Stage 5 instantiates only the facts active in a selected CFG path, based on
   the selected functions, branch outcomes, witness blocks, and line status.

The fact schema distinguishes:

- value assignment and finite-domain constraints;
- function calls, call contracts, and return effects;
- memory reads, writes, initialization, release, and read-write operations;
- state versions and pre/post states for SSA-style ordering;
- alias, control, lifecycle, and temporal effects;
- definite, possible, and unknown certainty;
- source location, validation status, and bug relevance.

This makes the method a form of **path-conditioned semantic reduction**, not
just extraction. Facts that belong to untaken branches, unreachable functions,
or irrelevant callees are removed before solver reasoning, while the discarded
facts remain auditable.

The measured results support that path instantiation is active in the cases
where LLM4SA fails:

- All six measured TP corrections have one selected path with instantiated
  semantic facts.
- Those six paths retain 330 instantiated facts and discard 4,389 inactive
  facts.
- `mysql-server sql_table.cc-rm_table_check_fks-23-1` retains 169 path-specific
  facts and discards 4,052 others. The retained evidence includes 58 memory
  effects, 44 calls, 14 control effects, 8 return effects, and 9 temporal
  facts, which jointly support the concrete null-object witness.
- Across all 31 cases, 30 require call/contract information and 248 of 260
  required callees are expanded or represented by contracts.

The expected advantages over LLM4SA are therefore testable:

| Property | LLM4SA | Path-instantiated fact IR |
| --- | --- | --- |
| Semantics | Implicit in natural-language reasoning | Explicit typed facts |
| State ordering | Inferred from snippet order | SSA state versions and temporal indices |
| Path relevance | Model decides from the prompt | Facts filtered by CFG witness and branch outcome |
| Memory model | Natural-language description | Separate read/write/init/release and definedness |
| Callee behavior | Model knowledge or source inference | Expanded source, folded contract, or external contract |
| Auditability | Final textual explanation | Source location, evidence, certainty, and validation status |
| Reuse | Repeated inference per report/path | Reusable facts instantiated per path |

A strict evaluation should isolate this contribution with these ablations:

1. Full path-instantiated fact IR.
2. All semantic facts passed without path filtering.
3. Path filtering without SSA state versions.
4. Facts with memory reads/writes collapsed into a generic side effect.
5. Source snippets with no structured facts, approximating LLM4SA.

Measure verdict changes, prompt tokens, completion tokens, reasoning tokens,
and the number of facts needed to recover the same witness. This directly tests
whether the advantage comes from semantic structure, path reduction, or merely
from providing more context.

### Evidence-Carrying Verdicts

The final LLM4BRC verdict can be presented as an **Evidence-Carrying Verdict**:
a machine-readable certificate that records why a path is feasible, why the
witness triggers the reported bug, whether the witness is constructible, and
how path-level evidence is aggregated into the report-level result.

LLM4SA produces a label plus a natural-language explanation. Its explanation
does not separate path infeasibility, failed bug triggering, and failed
constructibility. LLM4BRC can make these three proof obligations independent:

| Evidence dimension | Required evidence |
| --- | --- |
| Path feasibility | SAT/UNSAT/UNKNOWN status, cited constraints, unsat core or satisfying assignment, and path-space coverage. |
| Bug triggerability | The reported bug site is reached and the witness state violates the relevant defect contract, such as null nonnull arguments, uninitialized reads, or ownership loss. |
| TP constructibility | Witness values are realizable from the entry state through the selected call chain, callee contracts, aliases, and source-level state transitions. |

A proposed certificate is:

```text
VerdictCertificate
  final_verdict
  path_space
    complete
    truncated
    unknown_obligations
  paths[]
    path_id
    feasibility
      status
      witness_or_unsat_core
      evidence_ids
    triggerability
      status
      bug_site
      violated_contract
      dataflow_evidence_ids
    constructibility
      status
      entry_state
      call_contract_evidence_ids
      source_state_evidence_ids
  aggregation
    rule
    decisive_path_ids
    rejected_path_ids
    unknown_path_ids
```

The aggregation rule should be deterministic and should not be allowed to
collapse uncertainty into FP:

- TP if at least one path has `feasible + triggered + constructible`, with valid
  source evidence for all three dimensions.
- FP only when the relevant report-constrained path space is exhausted, no path
  is TP, and every path is conclusively infeasible, non-triggering, or
  non-constructible.
- UNKNOWN if no TP path exists and any required path is unresolved, omitted, or
  truncated.

This provides several advantages over LLM4SA:

1. **Failure localization.** A result can distinguish "the path is infeasible"
   from "the path is feasible but the bug is not triggered" and "the bug is
   triggered but the witness is not constructible."
2. **Independent verification.** Feasibility, triggering, and construction can
   be audited separately instead of being inferred from one final label.
3. **Deterministic aggregation.** The report-level TP/FP/UNKNOWN rule is
   explicit and can be checked independently of the model.
4. **Evidence provenance.** Every decisive conclusion references constraint
   IDs, semantic fact IDs, source locations, and witness bindings.
5. **Faithful evaluation against data.** This targets the different failure
   modes observed in LLM4SA instead of treating all errors as one LLM
   classification problem.

The current implementation already contains most of the required ingredients:

- `constraint_solve` records SAT/UNSAT, witness, conflicts, and solver tiers.
- `construction_validation` records `bug_reachable`, `constructible`, reasons,
  and textual construction evidence.
- Stage 5 path results and `Stage5Analysis` aggregate those fields into the
  final verdict.

The remaining gap is representation and enforcement:

- `bug_reachable` is currently nested inside construction validation rather
  than modeled as a separate triggerability obligation.
- `construction_evidence` is primarily textual rather than a normalized set of
  evidence IDs.
- Aggregation currently lives in procedural Stage 5 logic rather than a single
  reusable certificate rule.
- The final report does not yet expose one complete certificate containing all
  three dimensions for every decisive path.

The next implementation step should therefore be a small schema and aggregation
refactor:

1. Add `PathFeasibilityEvidence`, `BugTriggerEvidence`,
   `ConstructionEvidence`, and `VerdictCertificate` models.
2. Populate structured evidence IDs from existing constraints, semantic facts,
   callee contracts, and witness bindings.
3. Implement one deterministic report-level aggregation function.
4. Emit the certificate in the Stage 5 JSON and rendered report.
5. Validate it on the six measured TP cases, nineteen measured FP corrections,
   and the eleven inverse cases before claiming the innovation empirically.

## Research-Level Contributions

The individual implementation mechanisms need to be organized around a small
number of research claims. Otherwise they read as engineering components
rather than a distinct method.

### 1. Report-Relative Abductive Execution Semantics

The report should be treated as a partial execution specification rather than
as a source of hints for an LLM. Let `C(R)` be the set of executions that are
consistent with the report's anchors and explicitly observed branch decisions.
LLM4BRC then asks whether a completion exists inside `C(R)` under which:

```text
path constraints are satisfiable
AND the reported bug operation is triggered
AND the required entry/call state is constructible
```

This changes the classification problem from "is this source snippet
suspicious?" to "does the reported warning admit an abductive completion of its
partial execution trace?"

The existential and universal directions are different:

- TP is an existential result: one valid completion is sufficient.
- FP is a universal result: every report-consistent completion must fail to
  trigger the bug.
- Incomplete enumeration or unresolved obligations must produce UNKNOWN.

This is a genuine semantic distinction absent from LLM4SA's per-path LLM voting.
LLM4SA can accept a locally suspicious path that is not consistent with the
report context, or reject a valid completion because its source slice omitted
the required caller state.

Evidence from the 31 successful cases:

- Of 25 measured successes, 19 false alarms are eliminated by report-relative
  constraints or structural/semantic infeasibility.
- Three of those cases contain explicit constraint contradictions.
- The remaining six measured successes are TP paths with constructible
  witnesses.
- LLM4SA's errors include both false alarms from irrelevant paths and missed
  real bugs from incomplete path context.

### 2. Bidirectional Interprocedural Evidence Closure

LLM4SA receives a trace-oriented source slice. LLM4BRC instead closes the
evidence around each report anchor in two directions:

- forward from the anchor through report-consistent calls to the reported bug;
- backward from the anchor to callers and enclosing entry guards.

The important concept is not merely bidirectional graph traversal. The
boundaries discovered in either direction become explicit proof obligations.
Every call on a proof path must be classified as expanded source, folded
contract, external contract, unknown boundary, or missing body. Every backward
caller guard can become an entry-state precondition.

This makes the method different from "give the LLM more context." It constructs
the smallest closed interprocedural context required to justify or refute the
warning, while retaining unresolved boundaries as evidence.

Evidence from the 31 successful cases:

- 29 cases contain discovered backward callers and 15 produce 46 backward
  entry-precondition constraints.
- 30 cases require callee information; 248 of 260 required callees are expanded
  or represented by contracts.
- `subprocess`: backward callers plus repository source show that
  `portable_strdup` can return NULL before `execvp`.
- `opt_explain`: the accepted path avoids an over-generalized caller guard.
- `sql_table`: the exact `acquire` failure contract retains a null output and
  reaches the dereference.
- `DVDVideo`: a path-specific callee boundary preserves an uninitialized output
  array until the reported read.

### 3. Path-Indexed State-Transition Semantics

Typed semantic facts should be described as a semantic model, not as a feature
extraction pipeline. Each fact is a guarded state transformation with:

- pre-state and post-state;
- SSA state version;
- `must`, `may`, or unknown modality;
- memory read/write/initialize/release behavior;
- alias, call, return, lifecycle, and temporal effects;
- source provenance and validation status.

A selected path induces an instantiated transition system by activating only
facts compatible with its CFG witness and branch outcomes. The solver then
operates on the composition of these transformations rather than on a bag of
independent facts.

This addresses a fundamental weakness of LLM4SA: it has no compositional state
model. The LLM must implicitly infer assignment order, conditional writes,
aliasing, and callee effects from unstructured snippets. LLM4BRC can expose
timeline conflicts, partial initialization, null propagation, and
ownership-transfer effects explicitly.

Evidence from the six measured TP corrections:

- The six selected paths retain 330 instantiated facts and discard 4,389 facts
  that are inactive on those paths.
- `sql_table` retains 169 path facts, including 58 memory effects, 44 calls,
  14 control effects, 8 return effects, and 9 temporal effects.
- This path-indexed state model supplies the null output and ownership facts
  needed by the concrete witnesses.

### 4. Proof-Carrying Three-Valued Adjudication

The final verdict should be the conclusion of a proof calculus, not an
aggregation of LLM votes. Each path has three independent evidence dimensions:

```text
Feasibility:     SAT | UNSAT | UNKNOWN
Triggerability:  TRIGGERED | NOT_TRIGGERED | UNKNOWN
Constructibility: CONSTRUCTIBLE | INCONSTRUCTIBLE | UNKNOWN
```

The report-level rule is:

```text
TP      iff some path is feasible, triggered, and constructible
FP      iff the report-relevant path space is complete, no TP path exists,
           and every path is conclusively infeasible, non-triggering,
           or non-constructible
UNKNOWN otherwise
```

This is stronger than binary classification because it distinguishes:

- an infeasible path;
- a feasible path that does not reach or trigger the reported operation;
- a triggered operation whose witness cannot be realized from the entry state;
- an unresolved or truncated path.

LLM4SA's aggregation is coarse by comparison: any path voted TP can make the
report TP, while unknown votes are folded into the negative class. The proposed
calculus preserves the logical roles of existential TP evidence and universal
FP evidence.

The current implementation already has most fields needed for this calculus:
constraint SAT/UNSAT status, unsat cores, witnesses, `bug_reachable`,
`constructible`, construction evidence, and path-level aggregation. The main
missing step is to promote them into a unified `VerdictCertificate` and enforce
the three-valued rule centrally.

### Contributions Not Yet Claimed

The 11 cases where both tools fail expose the current research boundary:

- loop-carried state and multi-iteration temporal summaries;
- ownership transfer and alias-sensitive memory ownership;
- dynamic dispatch and output initialization through concrete callees;
- parser/API contracts and environment-provided object invariants.

These cases should not be used as evidence that LLM4BRC already has a
methodological advantage. They instead motivate a future extension:
**effect-closed temporal and resource summaries**, in which loops and opaque
callees are represented as state transformers with fixed-point summaries
rather than dropped paths or text-only contracts.

These results do not imply that LLM4BRC currently solves every semantic case.
The 11 remaining LLM4SA-only successes show that dynamic dispatch,
loop-carried state, and some output-initialization contracts still require
stronger modeling.

## Cases Both Tools Fail

- `bitcoin net_processing.cpp-Contains-1-1`
- `faiss IndexPQ.cpp-search-48-1`
- `folly Zlib.cpp-tryReadBE-2-1`
- `grpc adig.c-main-120-1`
- `grpc ahost.c-main-39-1`
- `mysql-server map.c-map_bind-76-1`
- `mysql-server mysql_string_service.cc-convert_from_buffer-16-1`
- `mysql-server xcom_base.cc-apply_xdr-21-1`
- `tesseract intproto.cpp-WriteIntTemplates-56-2`
- `tesseract recodebeam.cpp-ContinueContext-7-1`
- `xbmc VideoSyncOML.cpp-Run-7-1`

These cases cluster around loop-carried state, cross-iteration call-return
semantics, dynamic dispatch, ownership transfer, and output-initialization
contracts.
