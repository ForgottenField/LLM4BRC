# P0/P1 Path Analysis Hardening

## Implemented controls

- Stage 3 semantic refinement only removes a path for definite or verified
  contradictions. Candidate, possible, and unresolved facts remain available
  to Stage 5 as advisory evidence.
- If structural branch obligations cannot realize the observed report path,
  the observed report path is retained as a Stage 5 candidate instead of being
  converted directly into a false positive.
- Report assumptions are normalized into path facts for nullability, boolean
  values, switch targets, and quoted fields.
- Stage 5 solver payloads include version-aware branch values, closed enum
  domains, report-bound values, and literal call arguments.
- SAT witnesses are checked against every selected branch before construction.
  Deterministic repair is followed by one constraint-guided repair only when
  required.
- Conservative callee-expansion facts are marked possible and cannot become
  hard solver or construction facts.
- Construction receives only witness keys required by the selected path.
- Call contracts support return values, output writes, initialization, fatal
  behavior, and ownership-transfer fields.
- Source-grounded object invariants are shared by semantic extraction and
  witness provenance.
- Sensitive-loop back-edge exploration defaults to two iterations.
- Path coverage results include structured pruning details and constraint IDs.

## Validation

| Report | Before | After |
| --- | --- | --- |
| `folly GroupVarintTest.cpp-CmpHelperEQ` | FP misreported as TP | Correct FP |
| `tesseract renderer.cpp-GetBoxText` | FP misreported as TP | Correct FP |
| `aria2 BitfieldMan.cc-operator[]` | FP misreported as TP | Correct FP |
| `protobuf subprocess.cc-Start-28` | TP misreported as FP | Correct TP |
| `protobuf subprocess.cc-Start-31` | TP misreported as FP | Correct TP |
| `grpc subprocess.cc-Start-28` | TP misreported as FP | Correct TP |
| `mysql task.cc-announce_tcp` | TP misreported as FP | Correct TP |
| `mysql sql_table.cc-rm_table_check_fks` | TP misreported as FP | Correct TP |

The latest persisted CSV has 178 correct, 22 incorrect, and 11 undecided
reports. Accuracy is 0.843602, precision is 0.860465, recall is 0.637931, and
F1 is 0.732673.

## Remaining limitations

- Cross-iteration call-return and switch-target reconstruction still affects
  `grpc adig`.
- Full virtual-dispatch resolution requires concrete receiver-type propagation
  across constructors and factories.
- Complete ownership transfer modeling remains limited to explicit lifecycle
  facts and contract summaries.
