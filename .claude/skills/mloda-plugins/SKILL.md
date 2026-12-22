---
name: mloda-plugins
description: mloda plugin development guides. Use when creating FeatureGroups, ComputeFrameworks, Extenders, building plugins, sharing plugins, or understanding the mloda plugin system.
---

# mloda Plugin Development Guides

Location: `docs/guides/`

## Top-Level Guides (01-12)

| # | Guide | Description |
|---|-------|-------------|
| 01 | `01-use-existing-plugin.md` | Install and use a community plugin |
| 02 | `02-discover-plugins.md` | Find available plugins and explore installed ones |
| 03 | `03-create-plugin-in-project.md` | Add feature groups inline without separate package |
| 04 | `04-create-plugin-package.md` | Create standalone installable plugin from template |
| 05 | `05-share-with-team.md` | Distribute via private git repo |
| 06 | `06-publish-to-community.md` | Submit to mloda-registry |
| 07 | `07-contribute-to-official.md` | Improve existing plugins |
| 09 | `09-create-feature-group.md` | Decision tree for choosing the right feature group pattern |
| 10 | `10-create-compute-framework.md` | Decision tree for creating a compute framework plugin |
| 11 | `11-create-extender.md` | Guide for creating extender plugins (logging, tracing, metrics) |
| 12 | `12-export-telemetry.md` | Export OTel (spans, metrics) and OpenLineage telemetry to any backend: Collector, sampling, privacy defaults, multiprocessing |
| -- | `index.md` | Your Plugin Journey: step-by-step progression overview |

---

## Feature Group Decision Tree (Guide 09)

```
Q1: Does it load external data (file, DB, external API)?
    YES → Pattern 1: Root Feature (if data passed at runtime, also see Q18)
    NO  → Continue

Q2: How many input features?
    0 → Pattern 1: Root Feature (or DataCreatorFeatureGroup, see 01-root-features)
    1+ → Pattern 2: Derived (see Q3)

Q3: Should it be reusable via naming pattern (input__operation)?
    YES → Add Pattern 3: FeatureChainParserMixin (if 2+ inputs, use Pattern 4)
    NO  → Continue

Q4: How many output columns?
    1 → Standard
    N → Pattern 5: Multi-output (feature~0, feature~1)

Q5: Does it need fitted/trained state between runs?
    YES → Add Pattern 6: Artifact

Q6: Does it need time ordering or group-by?
    YES → Add Pattern 7: Index

Q7: Does it join data from multiple feature groups?
    YES → Add Pattern 8: Links/Joins

Q8: Framework-specific API needed?
    YES → Pattern 9: Framework-specific

Q9: Does the feature name come from configuration vs naming pattern?
    Configuration → Pattern 3 with PROPERTY_MAPPING

Q10: Does it need custom matching logic beyond class name?
    YES → See 14-feature-matching

Q11: Does it need to filter data (time ranges, categories)?
    YES → See 15-filter-concepts

Q12: Does it need input/output validation?
    YES → See 16-validators

Q13: Does it need to match against a data connection?
    YES → See 17-data-connection-matching

Q14: Does it need explicit data type declaration?
    YES → See 18-datatypes

Q15: Could multiple FeatureGroups handle the same feature name?
    YES → See 19-domain

Q16: Do you need to track changes or ensure reproducibility?
    YES → See 20-versioning

Q17: Need to understand calculate_feature() and runtime context?
    YES → See 12-calculate-feature

Q18: Does it receive data programmatically at runtime (e.g. via API call)?
    YES → See ApiDataFG docs: https://mloda-ai.github.io/mloda/in_depth/access-feature-data/#apidatafg

Q19: Need to create feature groups dynamically or simplify complex input sources?
    YES → See 21-experimental-shortcuts

Q20: Need to define features via JSON config (e.g., for AI agents or config-driven pipelines)?
    YES → See 22-feature-config

Q21: Need to consume results incrementally as each feature group completes?
    YES → See 23-streaming

Q22: Need to build the execution plan once at startup and reuse it for repeated calls with fresh data?
    YES → See 24-realtime

Q23: Need both plan reuse and incremental per-group delivery?
    YES → Use session.stream_run(), see 23-streaming and 24-realtime

Q24: Need conditional aggregation that nulls out non-matching values instead of removing rows?
    YES → See 25-masking

Q25: Reading a file format, database or API with a source FeatureGroup (pointing, custom format, non-file / HTTP source)?
    YES → See 27-input-data-readers

Q26: Does it declare another feature group's feature (source, connector) in input_features(), and need to control which of its own options forward to that input?
    YES → See 26-input-feature-forwarding

Q27: Several interchangeable backends for one feature (e.g. BM25 vs. FAISS)?
    YES → See 28-backend-families

Q28: Is it a standard column transform (binning, window/scalar/frame aggregate, rank, offset, percentile, string op, time bucketization, ffill, EMA, resample, sessionization, key lookup)?
    YES → See Data Operation Patterns below

Q29: Ready to test your implementation?
    YES → See 10-testing-guide

Q30: Need to decide whether an option affects feature identity/resolution (group) vs is runtime-only metadata (context)?
    YES → See 11-options

Q31: Need to define what feature names your FeatureGroup provides (beyond the default class name)?
    YES → See 13-feature-naming

Q32: Is the model a compiled binary (shipped as a wheel, possibly license-gated) that must stay a black box?
    YES → See 29-binary-backed-features

Q33: Does it need a secret (token, key, password) while it runs?
    YES → See 11-options (Secrets): a credential handle option, read with read_credential

Q34: Building an output table from several files (clean, join, return)?
    YES → See 30-table-pipelines
```

### Feature Group Pattern Guides

Location: `docs/guides/feature-group-patterns/`

| # | Guide | Description |
|---|-------|-------------|
| 01 | `01-root-features.md` | Data sources (CSV, DB, API, synthetic) |
| 02 | `02-derived-features.md` | Transform inputs with static output name |
| 03 | `03-chained-features.md` | Reusable transforms via `input__op` naming |
| 04 | `04-multi-input-features.md` | Combine inputs using `&` separator |
| 05 | `05-multi-output-features.md` | Multiple outputs using `~` separator |
| 06 | `06-artifact-features.md` | Save/load fitted state (scalers, models) |
| 07 | `07-index-features.md` | Ordering, grouping, joining columns |
| 08 | `08-links-joins.md` | Join data from multiple feature groups |
| 09 | `09-framework-specific.md` | Restrict to certain frameworks |
| 10 | `10-testing-guide.md` | Shipped `mloda.testing` kit map; unit, framework, integration testing; plan locks |
| 11 | `11-options.md` | Group vs context configuration; secrets by credential handle |
| 12 | `12-calculate-feature.md` | Core computation method |
| 13 | `13-feature-naming.md` | Define feature names |
| 14 | `14-feature-matching.md` | Resolve name to FeatureGroup |
| 15 | `15-filter-concepts.md` | Filter data by conditions |
| 16 | `16-validators.md` | Input/output validation |
| 17 | `17-data-connection-matching.md` | Match against data sources |
| 18 | `18-datatypes.md` | Arrow-based type system |
| 19 | `19-domain.md` | Disambiguate matching |
| 20 | `20-versioning.md` | Version tracking |
| 21 | `21-experimental-shortcuts.md` | Dynamic creation helpers |
| 22 | `22-feature-config.md` | JSON-based feature definition |
| 23 | `23-streaming.md` | Incremental results with `stream_all` |
| 24 | `24-realtime.md` | Reuse execution plans with `prepare` + `run` |
| 25 | `25-masking.md` | Conditional aggregation via FilterMask |
| 26 | `26-input-feature-forwarding.md` | Consume another group's root feature; option forwarding |
| 27 | `27-input-data-readers.md` | Source FeatureGroups: pointing, custom file formats, non-file / HTTP sources, credential binding vs run-time reads; required declarations |
| 28 | `28-backend-families.md` | Pick one sibling backend: name, discriminator option, or source group |
| 29 | `29-binary-backed-features.md` | Compiled, license-gated binary as a black-box model over Arrow IPC |
| 30 | `30-table-pipelines.md` | Several CSVs, cleaning, joins and one output table |

---

## Data Operation Patterns

Location: `docs/guides/data-operation-patterns/`

Built-in feature groups that transform existing columns: row-preserving analytics (binning, ranks, windows, offsets, percentiles), row-changing operations (resample), group-reducing aggregations, element-wise string transforms.

| # | Guide | Description |
|---|-------|-------------|
| 01 | `01-overview.md` | Categories, naming patterns, code layout |
| 02 | `02-row-preserving-contract.md` | Output row count/order must match input |
| 03 | `03-reference-implementation.md` | PyArrow as source of truth |
| 04 | `04-supported-ops.md` | Ops excluded per framework |
| 05 | `05-binning.md` | `bin` vs `qbin` |
| 06 | `06-window-aggregation.md` | Partitioned aggregates broadcast per row |
| 07 | `07-percentile-rank-offset.md` | Analytic window family |
| 08 | `08-scalar-and-frame-aggregate.md` | Global/rolling aggregates, arithmetic |
| 09 | `09-string-operations.md` | Element-wise string transforms |
| 10 | `10-adding-new-operation.md` | End-to-end recipe for a new operation |
| 11 | `11-time-bucketization.md` | Floor/ceil/round timestamp to a bucket |
| 12 | `12-ffill-by-time.md` | Forward fill across time gaps |
| 13 | `13-ema.md` | Exponential moving average |
| 14 | `14-resample.md` | Collapse events onto a regular time grid |
| 15 | `15-sessionization.md` | Gap-threshold session id |
| 16 | `16-return-data-type-rule.md` | Fail-fast return-type contract |
| 17 | `17-lookup.md` | Key lookup with an unmatched-key policy and a mapping hook |

See also `framework-support-matrix.md` (op x framework support) and `known-divergences.md` (audited framework divergences).

---

## Compute Framework Decision Tree (Guide 10)

```
Q1: Does your framework require a connection/session object?
    YES → Q2
    NO  → Q3

Q2: Is it a data lake table format (Iceberg, Delta, Hudi)?
    YES → Category 5: Data Lake
    NO  → Category 3: Stateful Connection

Q3: Does your framework use lazy evaluation?
    YES → Category 2: Stateless Lazy
    NO  → Q4

Q4: Does your framework have external dependencies?
    YES → Category 1: Stateless Eager
    NO  → Category 4: Zero Dependency

Q5: Do you need cross-framework conversion?
    YES → See 08-framework-transformer

Q6: Does your library have built-in PyArrow conversion?
    YES → Simplifies transformer (use .to_arrow()/.from_arrow())
    NO  → Manual conversion in 08-framework-transformer

Q7: Need to understand merge/join operations?
    YES → See 06-merge-engine

Q8: Do you need multi-column index support for joins?
    YES → See 06-merge-engine (Index with tuple)

Q9: Need to understand filter operations?
    YES → See 07-filter-engine

Q10: Should connections be auto-created or user-provided?
    AUTO  → Add fallback in set_framework_connection_object()
    USER  → Require via data_connections parameter

Q11: Ready to test your implementation?
    YES → See 09-testing-guide

Q12: Need to map a native column type (e.g. pandas dtype, Arrow type) to mloda's DataType?
    YES → See 10-data-type-extraction
```

### Compute Framework Pattern Guides

Location: `docs/guides/compute-framework-patterns/`

| # | Guide | Description |
|---|-------|-------------|
| 01 | `01-stateless-eager.md` | In-memory immediate (Pandas, PyArrow) |
| 02 | `02-stateless-lazy.md` | Deferred execution (Polars Lazy, Ibis) |
| 03 | `03-stateful-connection.md` | Connection required (DuckDB, Spark) |
| 04 | `04-zero-dependency.md` | Pure Python (List[Dict]) |
| 05 | `05-data-lake.md` | Catalog-based (Iceberg, Delta, Hudi) |
| 06 | `06-merge-engine.md` | JOIN and UNION operations |
| 07 | `07-filter-engine.md` | Filter operations |
| 08 | `08-framework-transformer.md` | Cross-framework conversion |
| 09 | `09-testing-guide.md` | Testing your implementation |
| 10 | `10-data-type-extraction.md` | Mapping native column types to mloda `DataType` |

---

## Extender Decision Tree (Guide 11)

```
Q1: What do you want to wrap?
    Feature calculation → FEATURE_GROUP_CALCULATE_FEATURE
    Input validation   → VALIDATE_INPUT_FEATURE
    Output validation  → VALIDATE_OUTPUT_FEATURE
    Feature matched    → FEATURE_GROUP_MATCHED
    Input data loads   → INPUT_DATA_LOAD
    Source matching    → INPUT_DATA_MATCH
    Data joins         → JOIN

Q2: Need execution order control?
    YES → Set custom priority (lower runs first, default 100)

Q3: Need state with ParallelizationMode.MULTIPROCESSING?
    YES → Use class-level storage (pickle-safe)

Q4: Does it need a secret (a hashing or signing key)?
    YES → Take it as a constructor argument, see 11-create-extender (Secrets)
```

Full guide: `docs/guides/11-create-extender.md`. Running the shipped OTel and OpenLineage extenders against a backend: `docs/guides/12-export-telemetry.md`
