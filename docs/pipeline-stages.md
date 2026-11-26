# CSA report-classification pipeline

The pipeline classifies one Clang Static Analyzer (CSA) finding as
**TP / FP / UNKNOWN** and can generate a POC for TP. Stage numbers are historical
identifiers: Stage 6 builds critical-path coverage, Stage 7 selects and solves
the exact path space, and Stages 8-10 remain transitional legacy stages.

> 行号锚点均针对基线提交 `6017755`；重构后请以**函数名**为准（行号会漂移）。

---

## 0. 总览

```
                 ┌──────────────────────────────────────────────────────┐
  report.html ──▶│ 阶段 1  报告解析与工程装配                            │
                 │    report_frontend → 规范模型 → report_bridge 渲染    │
                 │    → ParsedReport + bug_path                          │
                 │    校验 source_root / pdg_<proj>.json / cfg_cache     │
                 └───────────────────────┬──────────────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────────────┐
                 │ 阶段 2  global trace anchoring                       │
                 │    → TraceExecution + pruned executed code           │
                 └───────────────────────┬──────────────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────────────┐
                 │ Stage 3  critical branches → SliceMask               │
                 └───────────────────────┬──────────────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────────────┐
                 │ Stage 4  constraints + deterministic consistency     │
                 │    → path constraints, state, global sat/unsat       │
                 │    → report-path and fatal-guard checks              │
                 └───────────────────────┬──────────────────────────────┘
                                         │
                     deterministic FP   │
                                      ▼  │
                                 ┌─────────┐
                                 │  FP     │
                                 └─────────┘
                                         │ no decisive conflict
                                         ▼
                 ┌──────────────────────────────────────────────────────┐
                 │ Stage 5  Semantic Constraint Recovery               │
                 │    trace/dependency scope → function summaries       │
                 │    → finite domains, bounds, nullability, implications│
                 └───────────────────────┬──────────────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────────────┐
                 │ Stage 6  Critical Path Coverage                      │
                 │    T/F/N cover groups → structural and semantic       │
                 │    pruning → path patterns and consistency metrics    │
                 └───────────────────────┬──────────────────────────────┘
                                         ▼
                 ┌──────────────────────────────────────────────────────┐
                 │ Stage 7  Path Selection and Feasibility              │
                 │    coverage-guided exact paths → constraints         │
                 │    → deterministic/LLM solve → TP / FP / UNKNOWN     │
                 └───────────────────────┬──────────────────────────────┘
                                         ▼
                                    ┌───────────────────────────┐
                                    │ 阶段 8  路径空间收集与压缩│
                                    │  → bound / reduced_bound  │
                                    └───────────┬───────────────┘
                                                ▼
                                    ┌────────────────────────────────────────┐
                                    │ 阶段 9  路径选择（组合枚举 + 重选）    │
                                    │   ↺ 每条可行路径交给阶段 10            │
                                    └───────────┬────────────────────────────┘
                                                ▼
                                    ┌────────────────────────────────────────┐
                                    │ 阶段 10 POC 验证与结论                 │
                                    │  约束补全→生成 POC→审计→模拟执行+反馈  │
                                    └───────────┬────────────────────────────┘
                                                ▼
                                   TP  /  FP  /  UNKNOWN  +  result JSON
```

---

## 1. 阶段一览

Orchestration lives in `pipeline/`. `process_report` in
`pipeline/runner.py` calls the active stage adapters in order.

| # | 阶段 | 输入 | 产出 | 代码位置 |
|---|------|------|------|----------|
| 1 | 报告解析与工程装配 | `report.html`（或 `.sarif[::finding]`）+ `--project`/`--source-root` | `ReportRef`, `LoadedReport`, `ParsedReport`, `bug_path`, `SDG`, `CFGCacheSet` | `runner._stage1_parse`/`_stage1_assemble`/`_stage1_resolve_entry`；`project_paths`（`_resolve_paths`, `_infer_source_root`, `_check_pdg_artifact_version`, `load_sdg`, `_resolve_cfg_cache`）；`stages.parse_report`/`_infer_entry_function`；`batch._collect_reports`；`ReportFrontend` → `report_bridge` |
| 2 | Global trace anchoring | `ParsedReport`, `bug_path`, `SDG`, and Stage 1 `FunctionCatalog` | `TraceExecution` with report anchors, branch decisions, reachable code fragments, pruned lines, and unknown branches | `runner._stage2_trace`/`_stage2_extend_caches`; `pipeline.trace_path.build_trace_execution`; `pipeline.function_catalog`; `CFGCacheSet.ensure` |
| 3 | Critical Branch Extraction | `ParsedReport`, `TraceExecution`, `SDG` | `CriticalBranchAnalysis`, compatibility `SliceMask`/`SliceResult` | `runner._stage3_slice`; `pipeline.critical_branches`; `pipeline.graph_expansion`; `pipeline.call_resolution` |
| 4 | Constraint sequence solve and deterministic consistency | `TraceExecution`, `CriticalBranchAnalysis`, CFG/PDG, report events, bug source | `ConstraintRepresentation`, global `sat/unsat/unknown`, report-path contradiction evidence, fatal-guard entry-state evidence | `runner._stage4_constraints`; `pipeline.execution_constraints`; `pipeline.stage4_solver`; `validation.report_consistency`; `validation.entry_state` |
| 5 | Semantic Constraint Recovery | `TraceExecution`, `CriticalBranchAnalysis`, Stage 4 constraints, function catalog, PDG/SDG | Function semantic summaries and typed semantic constraints | `runner._stage5_semantic_recovery`; `pipeline.semantic_constraints`; `semantic.domain_facts` |
| 6 | Critical Path Coverage | Stage 3 critical branches, Stage 5 semantic dependencies/constraints, CFG, report trace | T/F/N coverage obligations, structurally pruned path patterns, semantic conflicts, loop-impact status, and report-path consistency metrics | `pipeline.path_coverage`; `tools.analyze_path_coverage` |
| 7 | Path Selection and Constraint Feasibility | Stage 4 path constraints, Stage 5 semantic constraints, Stage 6 exact path patterns | Coverage-guided path selection, deterministic checks, one LLM solve per unresolved path, report verdict | `pipeline.stage7_path_selection`; `pipeline.llm_constraint_solver` |
| 8 | 路径空间收集与压缩 | 段的可行候选 | `whole_path_bound`, `node_relevance`, CI 分组 | `runner._stage8_path_space`；`collect_path_space`, `classify_branch_relevance`, `reduce_path_space`, `annotate_ci_groups`, `iter_combinations` |
| 9 | 路径选择 | 压缩后的路径空间 | 可行 `selections`（或各推广结论） | `exploration._run_path_attempts`；`selection.run_path_selection`；`FPAnalyzer._select_feasible_path_segments`, `_reselect_conflicting` |
| 10 | POC 验证与结论 | `selections` | **TP / FP / UNKNOWN** + `poc_*.cpp`（无路径报告直接 UNKNOWN，不生成 POC） | `exploration._run_path_attempts`/`_aggregate_exploration`；`selection._verify_path`/`_no_path_verdict`；`FPAnalyzer._complete_constraints`/`generate_poc`, `SimulationVerifier` |

裁决的**归属**要在读代码前先说清：表里 9/10 那两行是**驱动**，报告级 TP/FP/UNKNOWN 由
`_run_path_attempts` 里的四处 `concl` 分支写下，再由 `_aggregate_exploration`（扫过若干条不同
路径之后）在必要处改写；`runner._build_output_dict` 只做序列化，不参与判断。

Stages 1-3 are deterministic assembly. Stage 4 builds the global constraint
representation, solves it, and runs the two deterministic report checks that
were formerly a separate consistency stage. A decisive Stage 4 result writes FP
immediately. Stage 5 recovers semantic constraints that are not explicit in the
reported linear path and injects them into later prompts. Stages 8-10 own
path-space reduction, selection, and POC verification.

---

## 2. 逐阶段详解

### 阶段 1 — 报告解析与工程装配

**做什么**：调用**报告前端**（`report_frontend`，见 [`report-frontend.md`](report-frontend.md)）
把任意一种静态分析器的报告读成规范模型（一个**工作单元 = 一个 finding**：`ReportRef` 形如
`<path>::<finding>`），再由兼容层 `report_bridge` 渲染成各阶段一直在读的
`ParsedReport` + `bug_path`；随后向上装配三份数据：

- A bounded Tree-sitter AST / PDG-Lite SDG covering the report's resolved
  source files
- `pdg_<project>.json` when available, as the exact Clang/LibTooling fallback
- `cfg_cache/<project>/*.json`（按 `bug_file` 解析出入口函数对应的那份）
- `source_root`（源码根）

The default graph-selection rule is: use Tree-sitter when it covers the report
entry location; otherwise fall back to an exact PDG. `--pdg` and
`--no-lite-graph` force the exact backend. The syntax graph is built in an
isolated worker with a timeout, so a native parser failure cannot terminate the
main report process. Each project must provide its compilation database at
`<project-root>/compile_commands.json`; `--compile-commands` may override that
path. Reports that reference headers also need compilation entries for those
headers.

The configured source is translated into basic blocks before dependencies are
computed. Branch targets, loop backedges, switch cases, break/continue, and
unreachable statements are represented explicitly. Data dependencies use
per-block reaching-definition `IN/OUT` fixed points, so mutually exclusive
branch definitions remain distinct at a join instead of being serialized by
source order.

C++ constructor `field_initializer_list` entries are emitted as `initializer`
nodes before body statements in the entry block. Each member initializer
defines its field, reads its argument expressions, contributes call references,
and participates in reaching-definition analysis. Initializers are represented
in source order; constructor member initialization order is still governed by
field declaration order in C++, which the bounded function graph does not
reconstruct.

Structured goto/label edges are represented explicitly. A label starts its own
basic block, `goto label` records a pending edge, and resolved edges use kind
`goto`. Control nodes retain the owning statement start line separately from
the condition range, allowing anchors on `do {` to map to the bottom condition.

Stage 1 also builds a `FunctionCatalog` for the report. Each ordered path event
is bound once to a `FunctionInfo`, function source span/text, PDG node IDs, a
`FunctionGraph`, and source-line `ControlSite` entries carrying true/false CFG
successors. The catalog is indexed by event ordinal and by composite
`(reported file, line, function name)`, so Stage 2 does not rescan the SDG or
all function graphs.

Each mapped source line also has a `SourceCFGBinding`: raw function identity,
configured function identity, compiler-preprocessed line numbers, configured
graph node IDs and text, CFG block IDs, control-site IDs, and raw macro names.
This keeps preprocessing provenance attached to every CFG lookup. Graph cache
schema v9 is required because graph nodes now persist both original and
preprocessed positions, include constructor initializer nodes, and the function
index records declaration-only and virtual method metadata.

Configured AST scope traversal uses the node's complete generated-byte span to
test for target-file origins. It no longer prunes a cross-file `namespace`,
`declaration_list`, or Tree-sitter `ERROR` node solely because that node starts
in an included header. Mixed-origin containers are traversed until target-file
functions are recovered, while containers with no target origin remain pruned.

Before configured parsing, C++ explicit instantiation declarations such as
`extern template class Foo<T>;` and `extern template T f<T>(...);` are replaced
with equal-length spaces. The installed Tree-sitter C++ grammar rejects these
declarations and can absorb following namespaces/functions into an `ERROR`
subtree. They emit no executable body, so masking them preserves byte offsets,
source maps, and CFG semantics while keeping the configured frontend usable.
CFGs are built exclusively from the configured preprocessed view. Raw parsing
provides macro, raw-function, and source-origin evidence only; it never supplies
CFG nodes or graph edges.

**关键约束（防静默错跑）**：源根必须可解析。
`_resolve_paths` 只在推断出的根目录带有
`deps/ lib/ src/ .git CMakeLists.txt Makefile meson.build configure setup.py` 之一时才接受它，
否则**报错退出**并给出 `--project` / `--source-root` 的修法。A missing exact
PDG is allowed on the default Tree-sitter path; an explicitly supplied exact
artifact is still validated against `PDG_ARTIFACT_VERSION`.
历史事故：曾把无法解析的 faiss 报告静默换成 `project/aria2`，跑出一个"看起来合理"的错误结果。
`main()` 在**第一次 LLM 调用之前**就预解析全部报告，误调用在秒级失败而不是几十分钟后的 ERROR 行。

**多格式的两个直接后果**（细节见 `report-frontend.md` §5–§7）：

- 一份文档可以有多个 finding（CodeQL 的 SARIF 导出），所以结果 JSON 的身份、输出文件名与批处理
  汇总都带 `report` / `report_file` / `finding` 三个字段。**无 selector 时 `report` 仍是原来的
  文件名**，既有 CSA 产物逐字节不变。
- SARIF 报告没有 `FUNCTIONNAME`，于是 `_infer_entry_function` 从 PDG 反推入口函数（同文件、行区间
  **最紧包含** bug 行的那个），写回 `parsed_report.metadata.function_name`；报告自己说了就绝不猜。

**"报告本身那一步"必须在两条表示里都成立**：`cfg_feasibility.build_bug_report_path` 历史上只认
CSA 的 `path_number == 9999`，而桥给 SARIF 渲染的路径不带该值 → CodeQL finding 被切成 **0 段**
（静默，不是报错）。现在桥对 `StepKind.REPORT` 写 `9999`，阶段同时接受
`event_kind == "report"`；对 CSA 两者恒一致，故第二个判据只可能确认第一个。

### Stage 2 — Global trace anchoring and executed-code extraction

**What it does**: maps every report event onto the resolved local source tree and
the Stage 1 SDG/CFG, then treats the finding as one global execution trace rather
than a collection of independently analysed path segments. The primary result is
`TraceExecution`.

The stage performs three deterministic operations:

1. `TraceAnchor` records the resolved file, line, function, condition, PDG node
   IDs, source text, direction, and match status for each report event.
2. `BranchAnchor` coalesces duplicate report events at the same control point and
   records whether its reported direction selected a concrete true/false CFG
   successor.
3. `ExecutedCodeRegion` walks each relevant function CFG from its entry block,
   follows the reported branch direction where available, retains both successors
   for undecided branches, and emits reachable code fragments, reachable source
   lines, and pruned source lines.

`executed_fragments` is the branch-sensitive code authority when two branches share
a source line. `executed_code` is the line-indexed convenience view. A branch
anchor that cannot be mapped to a CFG edge is never treated as pruned: it is marked
`control_missing`, `edge_missing`, `undirected`, or `cfg_missing` and contributes
to `unknown_branches`.

**Location-only reports**: when `ReportMetadata.path_evidence == "location"`, no
execution trace is invented. The result contains no anchors or regions and the
downstream pipeline preserves its existing UNKNOWN handling.

**Compatibility boundary**: Stage 3–10 still consume `SegmentInfo` objects. The
runner therefore derives a temporary legacy projection after constructing the
global trace. That projection is compatibility plumbing, not the Stage 2 contract.
`CFGCacheSet.ensure` continues to merge the CFGs of files referenced by that
projection.

### Stage 3 - Critical Branch Extraction

Stage 3 no longer treats the complete Weiser backward slice as its primary
result. It first extracts category-specific fault variables from the report,
then runs a bounded backward dependency closure over the Stage 2 execution
trace.

Fault-variable extraction uses the complete evidence chain rather than only the
final report anchor. It includes `Error Start`, declaration-without-initializer
events, null-store events, explicit assignments, pass-null call events, and
allocation/return events. Positional argument errors are resolved first from
the bound call expression's actual arguments, with source-text recovery used
only as a fallback.

`FaultVariable.kind` distinguishes named variables from `call_result` and
`allocation` expressions. This preserves precise roots for reports such as a
null return value or a temporary allocation that has no named source variable.

The closure includes:

- data and control dependencies in the configured CFG/PDG;
- caller actual-to-callee formal mappings;
- call-result and return-value dependencies;
- member/state flows needed to connect aggregate objects across calls.

Repository-local calls encountered while walking execution regions are expanded
on demand. Every encountered call site is classified as
`internal`, `vendored`, or `external`;
unresolved symbols remain `unknown` rather than being asserted as third-party.
An internal callee without a CFG/PDG or without an execution region triggers a
bounded source parse, CFG/PDG merge, FunctionCatalog registration, and a
conservative `ExpandedCodeRegion`. External and vendored callees are labelled
but are not expanded.

The construction order is call-site classification and graph expansion first,
dependency analysis second. Every call node in the initial execution trace and
every newly expanded region is classified and traversed up to the depth limit;
expansion is not triggered from the direction in which the backward closure
happens to walk.

Graph expansion is bounded by `--max-call-depth` (default 3). Expanded regions
retain all CFG successors because the report has no branch anchors inside those
newly discovered functions; this is recorded as
`branch_interpretation=expanded_all_successors`.

Stage 3 stores expanded state as independently addressable shards under
`cache/graph/v<schema>/projects/<project>/<root-fingerprint>/`:

- `cfg/functions/<short-name>/<function-key>.json.gz` contains one function's
  configured and raw CFG/PDG inputs and call references;
- `callgraph/edges/<caller>/<callsite-key>.json.gz` contains one classified
  call edge, its resolution decision, and confidence;
- `symbols/<source-snapshot>.json.gz` contains the immutable project symbol
  index used for bounded callee discovery.

Function and call-site keys include the dependency-sensitive preprocessing
fingerprint for their source file, source identity, schema version, and call
signature. The symbol index is keyed by a lightweight project snapshot. A
source change therefore invalidates only shards whose source or preprocessing
dependencies changed, rather than rewriting one project-wide graph.

On a cache hit, Stage 3 loads the symbol index once and fetches only the
function and call-site shards reached by the current execution trace. An
unchanged report performs no function parsing or call-target resolution and
writes no graph payload. The `graph_expansion.cache` result exposes
`sharded-hit` or `sharded-miss` plus per-shard hit, miss, and write counters.

Call-target resolution is syntax- and source-assisted rather than a complete
C++ frontend. It combines candidate names, formal parameter signatures,
approximate actual argument types, receiver types, simple function-pointer
aliases, class inheritance, and a CHA pass for virtual member calls. Ambiguous
or unsupported dynamic calls remain explicit low-confidence/unknown results
instead of being forced onto an unrelated internal function.

The resolver supports common cases of:

- overload selection using parameter count and approximate type compatibility;
- member calls using inferred receiver types;
- simple function-pointer and member-function-pointer assignments;
- virtual dispatch through loaded class hierarchies using CHA.

It does not attempt complete template instantiation, `std::function` internals,
or full overload conversion ranking. Resolved candidates and confidence are
preserved in each `graph_expansion.call_sites` entry.

Path branches are every reachable control/case node in `TraceExecution`.
Critical branches are the subset reached by the fault-variable dependency
closure. The normal result JSON records both counts and all diagnostic reasons,
so a large branch reduction can be audited rather than inferred.

`CriticalBranchAnalysis` is projected into `SliceMask` and `SliceResult` only
for downstream compatibility. Path reports no longer fall back to a full
backward slice when critical extraction is empty; an empty closure is reported
explicitly. Location-only reports, which have no Stage 2 execution trace, keep
the legacy slice path.

### Stage 4 - Constraint Sequence Solve

Stage 4 consumes the Stage 2 `TraceExecution` and the Stage 3 critical-branch
analysis directly. Its primary output is a `ConstraintRepresentation` with
three linked collections:

- `path_constraints`: every report-derived branch anchor, canonicalized as a
  deterministic condition and expected direction. Boolean, switch, line-jump,
  and undirected anchors use the same representation; only anchors with a
  matched CFG edge are enforceable.
- `state_transitions`: assignments, declarations, calls, and returns from the
  executed regions. Each transition records its source node, expression,
  subject, and the path constraints reached through PDG control dependencies.
  Transitions with at least one guard are marked `branch_induced`.
- `relations`: graph edges linking a state transition to its guard
  (`guarded_by`), linking a branch predicate to the latest preceding state
  definition it reads (`depends_on_state`), and linking conflicting direction
  constraints (`contradicts`).
- `sequence`: a stable execution-order projection combining report event order,
  executed-region call depth, CFG block order, and node order. The projection
  also emits `precedes`, `calls`, and `returns_to` relations at callee
  boundaries. `sequence_complete` means every extracted constraint received a
  sequence position; it does not erase conservative/undirected branch
  diagnostics.
- `conflicts`: incompatible directions reported for the same branch location.

The representation also carries report assumptions together with source-grounded
facts/effects. Path constraints with simple boolean or relational predicates
are projected into the legacy hard-constraint list so existing path-selection
prompts can consume them without a second parser.

`pipeline.stage4_solver` performs one global solve over the ordered sequence.
Deterministic checks run first. If they do not prove `sat` or `unsat`, one LLM
solve receives the complete sequence, relations, source facts/effects, and
project constraints. An LLM `unsat` is accepted only when at least two known
constraint IDs prove the contradiction and the cited evidence includes both a
path constraint and a state/source constraint. Missing information remains
`unknown`.

The unified representation is attached to `Stage4ConstraintAnalysis`, serialized
under `constraint_analysis.constraint_representation`, and forwarded through
`SelectionContext` for downstream consumers.

### Stage 5 - Semantic Constraint Recovery

Stage 4 captures constraints that are explicit on the reported execution path.
Stage 5 first builds a fine-grained
`BugRelevantSemanticDependencySet`, then recovers source-grounded constraints
that the report does not print.

The dependency set starts from report anchors, critical branches, and
bug-relevant variables, then recursively adds:

- definitions and uses connected by PDG data/control dependencies;
- calls whose actual arguments or results are bug-relevant;
- callee parameters affected by relevant call arguments;
- allocation, deallocation, nullification, and release operations;
- temporal ordering between relevant definitions, calls, lifecycle operations,
  and branch decisions.

The initial dependency node kinds are `anchor`, `path_branch`,
`critical_branch`, `dependency_branch`, `dependency`, `definition`, `call`,
`lifecycle`, `parameter`, and `statement`. Edge kinds include `data_dep`,
`control_dep`, `call_parameter`, `call_result`, `call_side_effect`,
`temporal_order`, and `unresolved_call`.

The dependency graph is lowered into a typed `SemanticFactSet`. Initial fact
kinds are `value_domain`, `numeric_relation`, `nullability`, `implication`,
`alias`, `memory_effect`, `lifecycle`, `call_contract`, `temporal`, and
`unresolved_call`. A fact carries its subject, predicate, condition, modality,
source location, dependency-node IDs, provenance, and confidence.

`SemanticConstraint` objects are lowered from facts rather than directly from
source text. The initial mapping is:

| Fact | Constraint |
|---|---|
| `value_domain` | `finite_domain` |
| `numeric_relation` | `numeric_bound` |
| `nullability` | `nullability` |
| `implication` | `state_implication` |
| `alias` | `alias` |
| `memory_effect` | `function_side_effect` |
| `lifecycle` | `object_lifecycle` |
| `temporal` | `temporal_order` |
| `call_contract` | `call_contract` |

LLM assistance is optional and limited to candidate facts at semantic
boundaries: unresolved calls, external APIs, complex side effects, and implicit
state relations. Candidate facts must cite supplied case IDs, remain marked
`provenance=llm_candidate`, and cannot independently establish an FP verdict.
Use `--no-semantic-llm-candidates` to disable this enrichment.

Facts then pass through `semantic_fact_normalization`:

- canonicalize aliases and tracked subjects;
- reject unsupported kinds, missing evidence, invalid temporal endpoints,
  unresolved call contracts, and kind-specific payloads that lack their required
  fields;
- merge duplicate aliases, side effects, contracts, and definitions;
- collapse temporal edges into one ordered sequence per function/subject;
- retain rejected facts and normalization statistics in result JSON.

The complete fact/constraint sets remain available in JSON. The prompt receives
a compact view that groups lifecycle actions, deduplicates call contracts, and
summarizes repeated side effects and temporal sequences.

The final Stage 5 result also includes `constraint_index`, a classified lookup
structure with:

- `report_path`: constraints whose source location belongs to the report trace;
- `path_dependency`: same-function facts outside the executed lines that define
  or constrain a report-path value;
- `interprocedural_context`: caller/callee and expanded-function context;
- `global`: function/project-level constraints such as call contracts and
  finite domains that remain applicable independently of one selected path;
- `candidate`: LLM-proposed facts and constraints.

Every classification records applicability (`conditional`, `unconditional`, or
`event_specific`), priority, function, line, variables, and fact IDs. Indexes
exist by scope, function, variable, and kind.

Later path enumeration can request a compact constraint bundle through
`SemanticConstraintIndex.constraints_for_path()` with the selected
`{function: source_lines}` map. Path constraints, same-function path
dependencies, global constraints, optional interprocedural context, and optional
LLM candidates can be included independently.

The initial version applies no function, node, edge, or constraint-count cap.
The complete dependency graph and counts are serialized under
`semantic_constraints.semantic_dependency_set`; facts are serialized under
`semantic_constraints.semantic_facts`.

Each selected function receives a summary. The initial summary format supports:

| Kind | Summary payload |
|---|---|
| `finite_domain` | finite constant set from equality guards or `switch` cases |
| `numeric_bound` | subject, relational operator, and numeric bound |
| `nullability` | condition plus the state implied by its true and false arms |
| `state_implication` | guard condition implying a non-null target state |

Example serialized constraint:

```json
{
  "kind": "finite_domain",
  "subject": "h",
  "summary": {
    "domain": ["fourcc(\"rrot\")", "fourcc(\"PCAm\")"],
    "source": "guards"
  },
  "function_name": "faiss::read_VectorTransform",
  "line": 82
}
```

The result is serialized as `semantic_constraints` and rendered once into the
prompt context consumed by path selection and simulation. Stage 5 does not
produce a verdict in the initial version.

Implementation: `runner._stage5_semantic_recovery` and
`pipeline.semantic_constraints`.

### Stage 6 - Critical Path Coverage

Stage 6 reuses Stage 3 critical branches and Stage 5 semantic dependencies and
constraints. It does not recompute criticality. It derives the Rican
`Single-True`, `Single-False`, and `Double` cover rules from the bug-relevant
definition-block set, enumerates the Cartesian product of T/F/N cover groups,
and rejects only patterns with a concrete structural conflict.

The compact result records exact CFG witnesses. The search state is the product
of CFG blocks and observed critical-branch outcomes, so dominance, ordering,
alarm reachability, mutually exclusive paths, and loop outcomes are checked
together. Finite-domain and numeric semantic constraints prune outcome
alternatives that have no structurally possible concrete realization.
`structural_fp` is enabled only when every generated pattern is structurally
infeasible and the enumeration is complete.

See [`stage6-path-coverage.md`](stage6-path-coverage.md) for the algorithm,
status vocabulary, metrics, limitations, and command-line examples.

### Stage 7 - Path Selection and Constraint Feasibility

Stage 7 consumes only exact feasible Stage 6 patterns. It orders them with an
observed-first coverage-greedy policy:

1. prefer the pattern closest to the report's directed branch outcomes;
2. prefer unseen `(critical_branch, outcome)` pairs;
3. among equal coverage gains, prefer the greatest branch-profile distance from
   already selected paths;
4. penalize loop-sensitive paths and paths carrying larger constraint bundles.

Each selected path contributes:

- the concrete branch outcomes and CFG block sequence;
- report execution source plus the selected exact CFG source;
- one path constraint per critical branch decision;
- Stage 5 path/global semantic constraints filtered to the selected functions
  and variables.

The deterministic solver first checks equality/disequality conflicts,
finite-domain exhaustion, constant assignments, aliases, numeric intervals, and
propagated return-value contracts. Only unresolved paths are sent to one
dedicated LLM solver call. The LLM is asked for strict JSON (`sat`, `unsat`, or
`unknown`), bug reachability, a witness, cited constraint IDs, and missing
information.

The report verdict is:

- `TP` when a solved result proves a feasible path that reaches the reported
  bug and the report contains a walkable path;
- `FP` when Stage 6 is a structural FP, or when every exact feasible path has
  been conclusively shown infeasible/unable to reach the bug;
- `UNKNOWN` when an explicitly configured selection budget leaves paths
  unexamined, solver evidence is unresolved, coverage was truncated, or a
  bug-capable path cannot be certified against a report that only provides a
  location.

See [`stage7-path-selection.md`](stage7-path-selection.md).

---

## 3. Pre-enumeration FP exits

These exits avoid path-space enumeration and POC generation. Stage 4 owns two
deterministic checks: a report-path contradiction check and a fatal-guard
entry-state check.

### Stage 4 - Report-path condition contradiction

CSA records a direction for each branch step but does not print the condition's
value. Stage 2 resolves that report step to source, function, line, condition
text, and direction; Stage 4 stores the result as a `PathConstraint`. If the same
normalized condition is asserted in opposite directions at different lines of
the same function, with no intervening write or call, no input can realize the
reported path.

**为什么 CSA 自己推不出来**：当操作数来自**跨 TU 的函数**时（如 `fourcc` 在
`faiss/impl/io.cpp`），两次调用结果对求解器是**独立的自由符号**，无法互相约束。

**为什么既有三层一致性检查都看不见**（这是当初它漏掉的原因）：
报告步骤文本不含值 ⇒ `_check_constraint_conflict` 无从比较；
已删除的 branch filter **从不比较分支与分支**；LLM 合并检查判的是**被选中的组合**，不是报告路径。

**实测**（faiss 13 份报告只命中 2 份，都是 ground-truth FP）：
- `read_index`-484-1：`h == fourcc("IHNs")` 在 L901 判 **FALSE**（事件 #77）、在 L908 判 **TRUE**（事件 #84）；`h` 只在 L506 被写过。
- `read_index`-484-2：`h == fourcc("INSp")` 在 L921（`INSf || INSp || INSs` 短路链内）判 FALSE、在 L925（该臂内的 `if`）判 TRUE。

TP 的 `clone_index` 与其余十份 FP 均不命中。

**五道 soundness 护栏（全部 fail-closed，缺一即不判定）**：

1. 同函数 + 同文件；
2. 不同源码行（同一行的二次出现可能是循环重入）；
3. 其间**无写入**——源码扫描 *与* 报告自身的 `stored to 'x'` 事件都要干净；源码不可读 ⇒ 不产生 claim；
4. 其间**无 call step**——未建模的调用会把全局量重建成新符号（递归是特例），
   故**任何** call step 都否决该配对；
5. Only enforceable boolean `PathConstraint` records participate. Undirected,
   switch, jump, and CFG-unavailable constraints are excluded.

**Exit**: `verdict="FP"` with `verdict_step` using the Stage 4 label. The result
JSON carries a `report_self_contradiction` block with the condition, variables,
lines, directions, and event numbers, and returns before Stage 5.

#### 条件同一性的两段历史（均已修，已实测）

faiss 的两次命中（484-1/484-2）是有效的：条件是 19 字符的真谓词 `h == fourcc("IHNs")`。

protobuf 21 份的批次实验里曾出现 **5 次命中没有一次建立在有效同一性上**——3 次把 ground-truth
**TP** 判成 FP（`subprocess.cc-Start-{28,31,58}-1`），另 2 次答案虽是 FP 但理由同样无效
（`stringprintf.cc-StringPrintfVector-24-1`、`time_test.cc-CmpHelperEQ-1-1`）。两个成因，**都已从
源头修掉，不需要 Python 侧护栏**：

1. **陈旧产物**（`pdg_protobuf.json` 声明 1.0，是旧的 `build/pdg_builder_local` 二进制产出的，
   而源码已是 1.2）。同一份 compile db 重建 1.2 后：控制依赖边 23,746 → 33,729（+42%），分支谓词
   从宏记账节点回到真谓词（`v.size()` → `!(!((v.size()) <= (kStringPrintfVectorMaxArgs)))`，
   `pipe(...) != -1` 的 `event` 节点 → 真正的 `if_cond`）。版本已加三道闸门，见
   [`docs/dependency-graph-build-guide.md`](dependency-graph-build-guide.md) §3.1。
2. **表达式截断**（`PDGBuilder.cpp` 的 `> 120` → `substr(0,117) + "..."`，3 处）。重建 1.2 之后
   仍留下 `time_test.cc-CmpHelperEQ-1-1` 的 6 次命中：L62/L64/L65（判 FALSE）与 L66/L67（判 TRUE）
   其实是五条**不同**的 `EXPECT_EQ`（`1970==time.year`…`1==time.second`），但 gtest 断言宏的失败臂
   调用 `AssertHelper(...)`，截断后五条逐字节相同。**v1.3 去掉截断后它们变回 10 个互不相同的串**
   （各自带 `62/64/65/66/67`），假同一性无法再形成；顺带修好了引号被切半导致 `_STRING_LIT_RE` 失效、
   `_condition_variables` 返回路径碎片（`home`、`project`…）从而让护栏 3 形同放行的问题。

**实测基线（`tools/probe_report_consistency.py`，v1.3 产物）**：protobuf 21 份**全部 0 命中**；
faiss 4 份不变——484-1 / 484-2 各 1 处（claims 55 / 56），`fourcc_inv_printable-5-1` 与
`clone_index-2-1` 各 0 处。任何后续改动都必须让这两组数字保持不变。

### Stage 4 - Fatal-guard entry-state check

`entry_state.detect_fabricated_entry_state` is a Stage 4 deterministic check.

**原理**：报告的**第一步**是 `Assuming pointer value is null`——CSA 把该函数当成自己的入口，
假设形参进来就是 null。若**该函数自己的函数体**在这条解引用之前带一个**无条件编译**的致命检查
（`ABSL_RAW_CHECK` / `ABSL_INTERNAL_CHECK` / `ABSL_CHECK` / `GOOGLE_CHECK` / `CHECK` /
`FAISS_THROW_IF_NOT{,_FMT,_MSG}`），条件要求这个形参**非 null**，而**报告自己的路径**又记录了在该行
取得 **TRUE 分支**（对 `if (!(cond)) FATAL` 家族，TRUE 就是**失败臂**），则：失败臂**不返回**
（absl 的 FATAL 处理器落到 `raw_logging.cc:183` 的 `abort()`；`FAISS_THROW_IF_NOT` 抛异常），
于是「检查失败」与「继续解引用」**不可兼得** ⇒ 该路径不可实现 ⇒ **FP**。

这条正是阶段 10「POC 自造前提」缺陷的**确定性一半**：见 §6 的说明。

**为什么既有的三层都看不见**：

- 模拟审计的"制造入口"规则是按 **POC 调用了哪个函数**分档的（内部/叶子/template helper、
  被 stub 的库函数、丢掉了 override 的子类）。当被标记的函数**本身就是一个公开 API**（absl 的
  `SimpleAtob`）时，POC 直接调用它正是提示词要求做的，一条规则都不匹配；而提示词里既没有调用方
  证据、也没有被调函数的函数体，审计**没有证据**说明这个 null 无法到达。
- The internals of a `CHECK` family macro are not the ordinary predicate
  comparison used by the report-path contradiction check.

**六道 soundness 护栏（全部 fail-closed，缺一即不判定）**：

1. bug 类型必须含 `null`，且入口 null 假设是报告的**第 1（容忍 `Error Start` 在前时第 2）**个事件；
2. 被解引用的变量必须取自报告**最后一个 `report` 事件**的 `loaded from variable 'V'`，且必须是
   被标记函数的**指针形参**（成员、局部变量、无法解析的签名一律不判定）；错极性（`V == nullptr`）
   与复合条件（`V != nullptr && x`）一律不判定——`!V` 也**不算**（它只在 V 为 null 时成立，
   与报告假设一致而非反驳），只有偶数个 `!` 才剥；
3. 检查必须来自**无条件编译**的家族：`assert` / `DCHECK` / `FAISS_ASSERT` **故意排除**——它们
   在 NDEBUG 下被编译掉，这正是 CSA 的 null 得以存活的原因，据其判 FP 是不成立的；
4. 检查必须在**解引用之前**、且在**同一函数体内**（函数范围由签名 + 花括号体求出，多行/宏生成的
   签名直接放弃）；
5. 宏调用必须**在本行闭合**（多行 `CHECK(a,\n b)` 放弃）且首个实参可证"要求非 null"
   （`V != nullptr` / `NULL != V` / `V != 0` / `!!V` / 裸 `V`）；`CHECK_EQ` 这类**双操作数**
   形式由 `(?![_A-Z])` 排除——"要求非 null"无法从首个实参表达，宁可不判；
6. 报告**自己**必须在该行记录 `branch_condition is True`。

**调用点扫描只是旁证，永不单独定论**：`scan_call_sites` 统计该函数在源码树里的真实调用点数
（跳过注释行、`build/`、`.git` 等，有 40k 文件 / 512 MB 上限；超限返回 `None` = **未知**，绝不当作 0），
结果只写进 reason（"共 0 个真实调用点"）。公开库 API 的调用方可能在语料之外，**"无树内调用方"**
单独不足以判 FP——定论只来自上述 6 条（全部局部、可在报告与 bug 文件内验证）。

**实测**（`tools/probe_report_consistency.py` 的 `entry-state` 段）：protobuf 21 份命中 **2** 份
——`numbers.cc-SimpleAtob-11-1` 与 `-5-1`（形参 `out`，`ABSL_RAW_CHECK(out != nullptr, …)` @
`numbers.cc:109`，1.0 秒内）；faiss 13 / aria2 11 / folly 8 份**全部 0 命中**（含最尖锐的回归样本
`clone_index`——那里的 null 来自真实调用方的数据通路，按用户定标属 TP，不得命中）。

---

## 4. 阶段 8 — 路径空间收集与压缩（纯确定性）

**做什么**：把各段候选求**整路径叉积**得到 `whole_path_bound`，
然后逐层压缩：

1. **`classify_branch_relevance`** — 用 SDG 切片把每个枚举分支标成
   **relevant / irrelevant**（谓词到 bug 触发点有无数据/控制通路）。irrelevant 的分支**固定**，不参与枚举。
   实测 SocketAddress 75% 分支无关，9216 → 16。
2. **`reduce_path_space`** — 按相关性压缩，得到 `reduced_bound`。
3. **`annotate_ci_groups`** — **上下文不敏感折叠**：多个段若携带**完全相同**的分支集
   （同一函数的分支在多段重复出现，如某循环的 4 个段），则它们的方向被**绑在一起**（全路径一致），
   叉积从 ∏counts 塌成一个分支集（GlogFormatter 4096 → 8）。
   **只在真正的重复调用点（`callee_`/`call_`）折叠；循环重入（`seg_`/`pdg_`）绝不折叠**——那曾不健全地把
   GlogFormatter 从 TP 翻成 FP。
4. **`iter_combinations`** — 提供整路径组合枚举器（有枚举上限），供阶段 9 逐组合推进。

> **bound 只反映压缩后的相关空间**，且受每段候选 **cap（`_MAX_CANDIDATES`）** 截断——
> **跨运行比较 bound 前必须先固定 cap**，否则比的是两个截断位置。

**Exploration budget**: the effective attempt count is
`min(requested_max_path_attempts, reduced_bound, 10)`.  Ten attempts is a hard
cap, and a reduced space is considered exhausted only when `reduced_bound` fits
inside that cap.  Otherwise the run is a bounded sample and cannot aggregate
all-FP observations into a report-level FP.  This distinction determines
whether stage 9 may conclude FP.

---

## 5. 阶段 9 — 路径选择

**做什么**：冲突驱动的**整路径组合枚举**。第 1 次用 LLM 选"最优可行路径"；
之后每次**屏蔽整个整路径组合**（绝不屏蔽单段分支——不可行性是组合相关的：
`(segA=b1, segB=c1)` 是 FP 不代表 `b1` 不可行），再枚举下一个不同组合。

**为什么屏蔽的是"整路径组合"**：阶段 10 对一条路径判 FP 只说明**那条**路径不可行，
不能证明报告是 FP——其它组合可能真的能到达 bug。

**Cross-procedure return constraint**: a call sentinel records that a call
occurs; it is not itself a boolean branch.  For a caller condition such as
`!callee()`, the selector derives the required callee return value and compares
it with the return path implied by the callee's selected branches.  A mismatch
makes the whole combination infeasible before POC generation.

阶段 9 的出口（按优先级）：

| 情形 | 结论 |
|---|---|
| LLM 找到全局一致可行路径 | 交给阶段 10 |
| 该组合**全局不可行**（`combo_infeasible`） | 屏蔽该组合，枚举下一个（**不是**报告级 FP） |
| **真·冲突式不可行**（冲突检查器/卡死，无任何全局一致路径） | **FP**（sound） |
| 枚举器耗尽 / 穷尽且无新组合 | 转交阶段 9 末尾的聚合 |
| 模拟执行判 FP + `reduced_bound == 1` | **路径空间压缩推广 → FP** |
| 模拟执行判 FP + 结构性矛盾 + 根因指针不变 | **结构性FP根因不变性推广 → FP** |
| 单路径 FP（其它情形） | 屏蔽该路径继续探索（**单路径永不单独定案**） |
| 模拟执行 unresolved | 屏蔽该路径，重选 |
| 验证出错（环境问题，非分类结论） | 保留该路径为 **TP（未证实）** |

### 阶段 9 末尾的聚合（Tier 2）

| 情形 | 结论 |
|---|---|
| leak 层跨路径**一致**判 FP（≥2 个见证，且无 TP 见证） | **leak 层一致性推广 → FP** |
| 全空间探索 + 全部路径均为决定性 FP + 无 unresolved | **路径探索聚合 → FP** |
| A bounded sample that cannot exhaust the reduced space within the ten-attempt hard cap | **UNKNOWN** |
| 探索中存在 unresolved | **UNKNOWN** |
| leak 层跨路径**自相矛盾** | leak 层证据作废，落到其它判据 |

**四条"推广"的证据基础**（都不是文本匹配，都是图/结构证据）：

1. **路径空间压缩推广**（`reduced_bound == 1`）——压缩后只剩**一个根因等价类**，
   枚举到的分支全部经切片确认与根因无关 ⇒ 没有别的组合能改变结论。
2. **结构性FP根因不变性推广**——决定性结构性 FP（`csa_contradiction` 或 LLM 标 `definite_fp`）
   是关于**根因指针**的报告级断言；若相关空间里**没有任何相关分支**改变该指针的方向，
   则该矛盾在每个组合上都成立。前置：结构性 FP + 成功取回指针 + 切片未截断。
3. **leak 层一致性推广**——leak 层判的是**对象的 ownership chain**（谁最终持有它、
   是否为 abandon 需要越界输入），这是关于 **callee 代码**的断言、已对整个空间普遍成立，
   且枚举分支只改变"读哪种索引类型"、不改变该对象的归属。故**不需要空间穷尽**，
   但需要多次尝试**一致**（leak chain 每次重读，484-1 曾 FP/FP/TP ——单次定案会让结论取决于尝试顺序）。
4. **路径探索聚合**——压缩相关空间已**穷尽**，全部探索路径均为决定性 FP。
   **仅在全空间探索时成立**：对巨大空间的有界采样，即使全部 FP 也不能证明 FP（未试的组合可能有解）。

---

## 6. 阶段 10 — POC 验证与结论

**报告没有路径时，阶段 10 不跑，直接 UNKNOWN**（`_no_path_verdict`，进入本阶段前唯一的前置判定）。
理由不是"省钱"而是"这条证据链缺了对照物"：阶段 9 总能**自己构造**出一条可行路径，而阶段 10 把
候选路径变成 TP 的关键仪器是**逐步路径一致性对照**——它对照的是**报告走过的路径**。报告只给了
位置（`path_evidence=location`）时，可对照的只剩报告那一步，审计**必然空过**，`triggered` 于是
立在我们自己选的路径上，而不是分析器声称的那条上；这正是"POC 自造前提"的失败模式，只是从调用
尺度升到报告尺度——**而本来能抓住它的仪器恰恰就是那个对照**。所以不生成 POC、不写
`poc_<stem>.cpp`，直接 `verdict=UNKNOWN`，`verdict_step` 用 `报告未给出路径`（与
`遍历超限` **刻意区分**：那条的含义是探索预算耗尽，语义不同，摘要工具按关键词取值）。

**Why this drops no sound conclusion**: the path-independent checks have already
run in Stage 4, and Stage 5 has supplied semantic context to later selection.
Stage 9 then performs its true conflict-driven infeasibility analysis. FP proves
that a claimed path is unrealizable; TP asserts that a particular path is
realizable.

对阶段 9 交来的每一条可行 `selections` 跑一遍（`_verify_path`）：

| 子步 | 做什么 |
|---|---|
| 10a | 抽取源码上下文（`FPAnalyzer.analyze`） |
| 10b | **约束补全** → `CompletedPath`（preconditions + 具体化取值），**锚定所选路径**，不同选择产生不同 POC |
| 10c | **生成 POC**（纯 LLM，**不真编译**）→ 写 `poc_<stem>.cpp` |
| 10d | **LLM 模拟执行 + 反馈循环**（≤3 轮）：`SimulationVerifier.verify_with_feedback` |
| 10e | 返回 `conclusion ∈ {tp, fp, unresolved, None}`，**不改判定**——由阶段 9 的循环决定 |

**模拟审计是防幻觉的核心**，两条硬约束：

- **逐步路径一致性**（`path_conformance`）：POC 必须复现 CSA 报告路径的**每一步**，
  否则该轮不接受（回灌重生成），**triggered 也不接受 TP**。
- **Selected internal-path conformance**: the CSA audit covers only the
  report's numbered events.  The simulator separately checks every selected
  internal control branch (`selected_path_conformance`) and the callee return
  implied by the caller condition.  Missing or incomplete evidence regenerates
  the POC and cannot certify TP.
- **绝不因解析失败翻 FP**：回复被截断/需修复时标 `parse_degraded`，
  强制 `path_conformance_ok=False` ⇒ 该轮重生成；退化为 **UNRESOLVED 而非 FP**。
  （历史事故：截断的回复被正则抠出 `triggered: true`、`path_conformance_ok` 默认 `True`，
  静默解除幻觉闸门，两次假 TP 都来自这样的轮次。）
- **稀疏审计格式**：模拟回复是全线最长最贵的一次调用。审计只报
  `steps_checked` + `path_mismatches` 列表（未列出即视为满足），
  由 `_expand_sparse_audit` 还原成完整 `path_conformance`。
  `steps_checked` **必须等于**渲染的步数（局部审计不能伪装成通过）；
  `False` 配空列表、重复/越界步号、计数不符 ⇒ `parse_degraded` ⇒ 重生成。
  曾试过"位串"与"满足计数"两种更省的聚合，**都因格式差错丢掉决定性轮次而回退**——不要重新引入。
- `SimulationVerifier._csa_step_rows` 是步号**唯一来源**（渲染的清单与回复的索引编号绝不能各自独立）。

**leak 层**：内存泄漏类报告额外走一条 `leak_chain`（alloc → abandon → unowned）判定层，
**仅损坏输入才能触发的泄漏判 FP**。

#### "POC-manufactured precondition" defect and four-layer fix

阶段 10 原来问的是**"有没有代码能让 CSA 的前提出现在那里？"**，而不是**"真实调用方能到达这里吗？"**——
于是**POC 自己把病理入口值传进去**也算"触发"。protobuf 的 `numbers.cc-SimpleAtob-{11,5}-1`
（ground-truth FP）正是这样拿到 TP 的：POC 直接 `SimpleAtob(str, nullptr)`，
而函数体 L109 的 `ABSL_RAW_CHECK(out != nullptr, …)` 是无条件编译的致命检查、失败即 `abort()`。
四层修复（每层都可独立生效，都不加模式开关）：

| 层 | 位置 | 做什么 |
|---|---|---|
| F1 | Stage 4 (`entry_state.py`) | Deterministic check: a null entry assumption that continues past an always-terminating guard returns FP before enumeration. |
| F2 | `source_context.extract_callee_sources` | 把报告 `Calling 'X'` 事件的**真实函数体**同时喂给 10c 生成器与 10d 审计器（原来两边都只看到 bug 文件，`time.cc` 等**异名文件**里的被调函数对审计器不可见——这正是"输出参数未写入"的错误断言得以存活的原因） |
| F3 | `prompts/templates.py` | 生成提示词新增禁用捷径 (e)（按**取值来源**判：不能靠"自造入口状态"让前提成立）；规则 9 改为把 `// POC_UNREACHABLE: <理由>` 写在**首行**；模拟提示词新增"入口状态制造"条款与**调用结果的 ASSUMPTION** 条款（报告假设某次调用"返回但未写输出参数"时必须对照真实函数体验证） |
| F4 | `poc.simulation._is_manufactured_trigger` | The audit emits `bug_value_source` and distinguishes `report_path_argument` from `poc_argument`. A null literal explicitly initialized in the reported path is validated deterministically against the report events and cannot be reclassified as POC invention. Only a trigger absent from the report path and supplied solely by the POC may flip TP to FP. |

**生成器自我声明的通道**（F3 的消费者）：`// POC_UNREACHABLE:` 首行由
`prompts.templates.parse_poc_unreachable_note` 解析后，作为**"待裁决的主张"**注入审计提示词
（只在该 POC 自己的第 1 轮生效，精化后的 POC 另行判定）。它**不能**单独定案：
审计器必须自己复现该理由才可判 FP，措辞里明写"主张而未复现的理由不是 FP 的依据、更不是 `triggered` 的依据"。
（历史：这条出口此前**没有消费者**——生成器明知不可达也必须假装可达。）

---

## 7. verdict 总表

| verdict | 可由哪些阶段得出 |
|---|---|
| **FP** | Stage 4 (report-path contradiction / fatal-guard entry state / global UNSAT), Stage 9 conflict-driven infeasibility and its generalizations, and Stage 10d manufactured POC arguments |
| **TP** | 阶段 9：模拟执行判定触发 bug；leak 层一致判 TP；验证出错时保留为 TP（未证实） |
| **UNKNOWN** | 阶段 9 聚合：巨大空间的有界采样、探索中存在 unresolved |

---

## 8. 设计不变量（防回归，勿随重构删除）

1. **无模式开关**。冲突驱动选路是唯一的选路机制，POC 验证恒开。历史上的
   `--verify`/`--no-verify`/`--v2`/`FP_USE_CONFLICT_LEARNING` 全部已删——不要再加。
2. Stage 5 is Semantic Constraint Recovery. It enriches prompts and does not
   directly set a report verdict.
3. **单路径 FP 永不单独定案**；FP 必须来自"冲突式不可行"或"全空间穷尽/推广"。
4. **模拟审计**：稀疏格式 + `steps_checked` 必须等于渲染步数；`parse_degraded` ⇒ 重生成、
   退化为 UNRESOLVED，**绝不翻 FP**。
7. **渲染上限**（`_MAX_RENDERED_DECISIONS`/`_MAX_RENDERED_STATE_CHARS`、
   `path_space._MAX_SERIALIZED_DECISIONS`）不可移除——真实路径空间可达数万分支/段，
   `established_state` 可达 MB 级。注意 `signature` 与 `ci_branch_keys` 用的是**完整**分支列表，
   只有写进结果 JSON 的那份被截断。
8. **默认 max_tokens 是 8192**（`_SIMULATION_MAX_TOKENS` 用于模拟/精修调用）；
   `finish_reason` 为 `length`/`max_tokens` 时 `_call_llm` 必须告警。
9. **阶段 1 的路径解析必须 fail-fast**：绝不替换成别的 project（见阶段 1 的历史事故）。
10. **产物存全量、只在渲染时截断**。`pdg_<project>.json` 里的 `expression` 是完整文本
    （v1.3 起不再有 117 字符 cap）；需要短文本的消费者——prompt、结果 JSON——必须在**渲染**
    时截断，绝不靠存一份被截断的产物。反例就是 Stage 4 曾出现的那次误判：截断把 gtest 断言宏的五条
    不同 `EXPECT_EQ` 压成同一段文本，"同一条件"于是被凭空建立。
11. **Stage 4 的致命检查家族只收无条件编译的**：`assert`/`DCHECK`/`FAISS_ASSERT` 在 NDEBUG 下
    被编译掉（那正是 CSA 的 null 得以存活的原因），据其判 FP 不成立——不要再往里加；
    `CHECK_EQ` 这类**双操作数**形式也故意不判（首实参表达不了"要求非 null"）。
    **调用点扫描永远只是旁证**（写进 reason），"树内无调用方"单独不足以判 FP，也不许升级成独立判据
    （公开库 API 的调用方可能在语料之外）。`_requires_non_null` 对 `!V`（奇数个 `!`）必须返回 False。
12. **`bug_value_source` 的覆写是单向的**：只有 `poc_argument` **且** `triggered` 同时成立，
    and the same trigger value is absent from the CSA report path, may flip to
    `triggered=False`/FP. `report_path_argument`, `real_caller`, `api_return`,
    `member_state`, `unknown`, or a missing value never triggers the flip.
    这条不变量保护的是 `clone_index` 那类样本——null 来自**真实调用方的数据通路**时属 TP，
    不得因为"值最终来自某个调用"就被判 FP。
13. **被调函数体是"证据"不是"结论"**：`extract_callee_sources` 解析不出来时只输出空块，
    由审计规则自行判断；生成器的 `POC_UNREACHABLE` 主张同样只作为**待裁决的主张**注入，
    审计器必须自己复现才可判 FP，也不得据其判 TP。
14. **报告前端只做"容器 → 规范模型"的归一化**（`report-frontend.md` §8）：
    **绝不把一种分析器的报告翻译成另一种的形状**；规范模型里没有的信号（SARIF 没有分支方向、
    没有 `ERROR_START`）下游必须拿不到，从而停在保守态，而**不是**补一个值让它看起来完整。
    CSA 的下游输入必须逐字节不变（`test_csa_fidelity` 的黄金对照 + 211 份语料不变量）。
15. **代码路径解析只有一套阶梯**（`report_frontend.code_model.SourceCodeModel`）：流水线、构建工具
    与任何新消费者共用它。`basename` 是**弱策略**（`STRONG_STRATEGIES` 不含它），歧义时用
    `rivals`/`is_ambiguous` 判断；**绝不再自建第二套解析**（构建侧曾因缺 `relative` 一级而只能靠
    文件名猜 SARIF 的文件）。
15b. **交给 LLM 或闸门的项目代码也只从代码模型读**（`report-frontend.md` §7.3）：报告模型是
    **索引**（哪个文件、哪几行），代码模型是**唯一读者**（那是什么代码）。Stage 2/4/8/9/10 的
    每一处取码都已收敛（`code_model_of(parsed)` → `model.resolve`/`lines`/`snippet`/
    `function_body`）。**三处声明式例外**：`entry_state.scan_call_sites`（全树找调用点，结果只是
    旁证）、`cfg_feasibility._build_class_to_file_map`（只探测存在性、不读码，放宽会改变分段）、
    `constraint_miner`（跨报告复用的约束知识库）。**内存出口**：结果 JSON 的
    `code_model.code_set`（预读装下了什么）与 `code_model.lazy_reads`（之后又补读了什么）——
    后者非空即说明这一轮不"由报告提到的文件封顶"。
16. **一个 finding 一个工作单元**：多 finding 文档必须逐 finding 寻址（`ReportRef.key` 命名输出），
    不许回到"报告文件 = 工作单元"。**寻址要一路走到阶段 1**：`process_report` 为了打印横幅会把参数
    重绑成 `report_ref.path`，别再把这个裸路径传给 `parse_report`——selector 丢在这里，前端收到
    无 selector 的 ref 面对多 finding 文档就会（正确地）拒收，于是 `--report '<doc>::<finding>'`
    与 `--scan-dir` 展开**在阶段 1 之前全军覆没**（真语料上实测：62 个 finding 一个都跑不了）。
17. **报告没有路径 ⇒ 不作 POC 验证 ⇒ UNKNOWN**（`_no_path_verdict`）。方向是不对称的：
    FP 是"可达性被证伪"、不需要自己的路径，TP 才是关于某条路径的断言；而阶段 9 总能自己造出
    一条可行路径，那条路径的 POC 过不了"对照报告路径"这道仪器（对照物不存在，必然空过）。
    所以无路径报告可以停在 Stage 4/7 或 Stage 9 的冲突式 FP，但**绝不能成 TP**。
    这条 UNKNOWN 的 `verdict_step` 关键词是 `报告未给出路径`，**与 `遍历超限` 区分**。

---

## 9. 复现与回归工具

Compatibility exports from `run_path_selection` remain part of the public
tooling surface. `tests/test_analysis/test_pipeline_shim.py` pins that contract.

| 脚本 | 用途 |
|---|---|
| `tools/audit_stage1_3.py` | Runs the deterministic Stage 1-3 audit and records anchor/source coverage. |
| `tools/audit_semantic_constraints.py` | Runs deterministic Stages 1-5 and records function summaries plus typed semantic constraints without an LLM solve. |
| `tools/summarize_faiss_eval.py` | Summarizes result JSON files and scores them against ground truth. |

**回归集**：`484-2`、`484-1`、`clone_index`（必须保持 2 段 / 4 分支 / bound 16）、
`fourcc`、`IndexFastScan`、`read_VectorTransform`、`test_merge`。

```bash
python3 -m pytest tests/ -q
python3 tools/audit_stage1_3.py
```

**报告前端自查**（不需要 API key）：

```bash
python3 run_pipeline.py --list-formats                  # 已注册的适配器
python3 run_pipeline.py --list-findings --report x.sarif # 一份文档里的 finding
```

**种子集回归**（改 `build_project_deps` 或解析阶梯后必跑）：把改动前后的
`collect_seeds` 对同一批报告各跑一遍，比较 `bug_file` / `local_file` / `event_files` /
`callees` / 对齐比 / `problems` / host TU。前端重构后的实测：faiss(13) / folly(8) / aria2(11) /
protobuf(21) 共 53 份报告**全部 0 处变化、TU 集完全相同**（见 `report-frontend.md` §9）。

**Stage 4 report-path contradiction baseline**:

| 语料 | 期望 |
|---|---|
| faiss 4 份 | `484-1` / `484-2` 各 **1** 处矛盾（claims 55 / 56），`fourcc_inv_printable-5-1` / `clone_index-2-1` 各 **0** |
| protobuf 21 份 | **全部 0**（含曾误报的 `subprocess.cc-Start-{28,31,58}-1` 与 `time_test.cc-CmpHelperEQ-1-1`） |

**Stage 4 fatal-guard entry-state baseline**:

| 语料 | 期望 |
|---|---|
| protobuf 21 份 | **2** 份命中：`numbers.cc-SimpleAtob-11-1` 与 `-5-1`（形参 `out`，`ABSL_RAW_CHECK`，调用点 0） |
| faiss 13 / aria2 11 / folly 8 份 | **全部 0**（含 `clone_index`——那里的 null 来自真实调用方数据通路，不得命中） |

判定阶段 1–9 的计数基线（v1.2 = v1.3 逐项相同）：`IndexFastScan` 44 分支、`fourcc` 1152、
`484-1` 34 段 10152 分支、`484-2` 45 段 10136 分支、`read_VectorTransform` 119、
`test_merge` 34、`clone_index` 2 段 4 分支 bound 16；A/B/C 在 faiss 这 7 份上是 no-op。

评估脚本按 **`verdict_step` 里的中文关键字**打标记（如 `"遍历超限" in row["step"]` 标
`traversal-limit`）——**改阶段编号时必须保留这些关键字短语**。
