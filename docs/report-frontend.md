# Report Frontend

`src/report_frontend` converts static-analysis reports into one canonical model.
It is the first part of Stage 1 and has no verdict logic.

The frontend separates three responsibilities:

1. adapters parse a report container;
2. the canonical model records what the report claims and where it points;
3. source resolution maps report locations into the user-selected project tree
   and records which resolution strategy succeeded.

## Canonical model

| Model | Responsibility |
|---|---|
| `ReportModel` | All findings in one document |
| `BugFinding` | One analysis finding and its metadata |
| `TraceStep` | One report path event and its semantic step kind |
| `SourceLocation` | Reported file, line, column, and embedded source |
| `ResolvedFile` | Local source file plus the resolution strategy and evidence |

A `ReportRef` identifies one work item as:

```text
<document path>::<finding id>
```

When a document has no explicit finding selector, the document path remains the
report identity for CSA compatibility. Multi-finding SARIF documents still
produce one result per finding.

## Adapters

Current adapters:

- `csa_html`: Clang Static Analyzer HTML reports.
- `sarif`: SARIF documents and individual SARIF findings.

`registry.py` detects the format by content. `--report-format` can pin an adapter
when detection is ambiguous. `--list-formats` prints the registered formats and
`--list-findings` prints finding selectors accepted by `--report`.

Adapters only normalize report evidence. They must not fabricate CSA-specific
fields, infer a bug verdict, or convert one analyzer's meaning into another.

## Source resolution

The canonical model is resolved against the project source root selected by the
user or batch configuration. Resolution considers:

- exact source paths and normalized relative suffixes;
- the reported basename and source-directory structure;
- source text embedded in the report;
- unique filename matches within the source boundary;
- SHA/content evidence when available.

The resolved model records the selected strategy and confidence. Weak or
ambiguous matches remain visible to downstream stages and must not be promoted
to authoritative source evidence.

The report's original host path is never treated as a path on the analysis
machine. It is useful only as a structural or content-based clue inside the
selected project tree.

## Report path evidence

Report metadata distinguishes:

- `path_evidence=trace`: the report provides ordered execution events.
- `path_evidence=location`: the report identifies a location but no walkable
  path.

A location-only finding can still be analyzed for deterministic FP evidence, but
it cannot establish `TP` because there is no report trace to validate the
selected path against.

## Event semantics

The adapter classifies report events into stable `StepKind` values rather than
making every downstream stage decode CSA-specific prose. CSA's synthetic
end-of-path event is represented in both forms supported by the pipeline:

- `event_kind == "report"`;
- the compatibility `path_number == 9999` value.

This keeps the canonical model useful for multiple formats while preserving the
existing CSA bridge contract.

## Bridge to the pipeline

`report/bridge.py` renders the canonical finding into:

- `ParsedReport`;
- `BugPath`;
- report metadata;
- path events consumed by Stage 2.

The bridge is a compatibility boundary, not a second parser. Source resolution
and report semantics are decided in the frontend, then projected once into the
pipeline representation.

## Extending the frontend

A new adapter should:

1. parse only its own document format;
2. populate canonical locations, path events, metadata, and embedded source;
3. preserve finding boundaries and stable finding IDs;
4. avoid pipeline-specific verdict or graph assumptions;
5. add registry detection and focused adapter tests.

Tests for the current frontend live under `tests/test_report_frontend/`.
