# Percentile, Rank, Offset

Three related row-preserving families for analytic windows: percentile (value-at-rank), rank (rank-of-value), and offset (shift-relative-to-row). They share naming and parameter conventions.

**What**: Three feature groups that each compute a per-row analytic value within a partition. `partition_by` is required for all three (none has a whole-table fallback), unlike `ema`, `ffill`, `sessionization`, and `resample`, which treat `partition_by` as optional and fall back to the whole table when it's omitted. `partition_by` must be present and non-empty; the matcher rejects the feature otherwise.
**When**: You need percentiles, ranks, lags, or cumulative positions alongside the original rows.
**Why**: These are the core analytic-window primitives that power feature engineering for time series and grouped analytics.
**Where**: `mloda/community/feature_groups/data_operations/row_preserving/{percentile,rank,offset}/`.
**How**: Encode the op and its parameter N into the feature name. Pass `partition_by` (and `order_by` where relevant) via `Options(context=...)`.

---

## Percentile

`PercentileFeatureGroup` computes the value at percentile N within each partition and broadcasts it to every row. It is one `OperationFeatureGroup` (shared `percentile` loop, no `SUBTYPES`) with `Implementation` classes such as `PandasPercentile`; there is no PyArrow implementation.

| Pattern | Example |
|---|---|
| `{col}__p{N}_percentile` where N is 0..100 | `latency__p95_percentile` |

```python
from mloda.user import Feature, Options, PluginLoader, mloda

PluginLoader.all()

feature = Feature(
    "latency__p95_percentile",
    Options(context={"partition_by": ["service"]}),
)
```

All rows of the same `service` share the same P95 value. Percentiles use the framework's native method (linear interpolation by default in Pandas, DuckDB and Polars; PyArrow is not a supported percentile backend). Cross-framework tests allow `pytest.approx` tolerance for floating-point comparisons. Config-style features report a wrong-typed or out-of-range `percentile` as a rejection reason in the resolution error.

---

## Rank

`RankFeatureGroup` assigns each row a rank within its partition. It is one `OperationFeatureGroup` (shared `rank` loop, `SUBTYPES` on `rank_type`) with `Implementation` classes such as `PandasRank`; there is no PyArrow implementation. `PythonDictRank` declares `divergences` for `rank`, `dense_rank` and `percent_rank` (None and NaN `order_by` values tie) as a `nan_as_null` variant; Pandas and SQLite tie them through `nan_is_null()` instead (see [known divergences](known-divergences.md)).

| Pattern | Example |
|---|---|
| `{col}__{rank_type}_ranked` | `score__dense_rank_ranked` |

Rank types:

| Type | Semantics |
|---|---|
| `row_number` | Unique 1-based position, ties broken by input order |
| `rank` | Standard rank with gaps (1, 2, 2, 4) |
| `dense_rank` | Standard rank without gaps (1, 2, 2, 3) |
| `percent_rank` | `(rank - 1) / (n - 1)` in `[0, 1]` |
| `ntile_N` | Split into N buckets, return 1..N |
| `top_N` | Boolean: row is in top N by `order_by` |
| `bottom_N` | Boolean: row is in bottom N by `order_by` |

`row_number`, `ntile_N`, `top_N` and `bottom_N` break `order_by` ties by input order, so at a `top_N` / `bottom_N` cut the earlier input row wins.

```python
Feature(
    "score__dense_rank_ranked",
    Options(context={"partition_by": ["region"], "order_by": "score"}),
)
```

`order_by` is required for every rank type; the matcher rejects the feature if it is missing. That includes `ntile_N` as well as the standard numeric and boolean variants. Framework test classes may restrict `supported_rank_types` (and an Implementation may set `supported`) when their engine does not implement one variant; see [Supported ops](04-supported-ops.md). `supported` on a rank or offset Implementation restricts by family name (core collapses `ntile_4` to `ntile`), so a parametric family is restricted as a whole.

---

## Offset

`OffsetFeatureGroup` shifts a column by a fixed number of rows inside each partition. It is one `OperationFeatureGroup` (shared `offset` loop, `SUBTYPES` on `offset_type`) with `Implementation` classes such as `PandasOffset`; there is no PyArrow implementation. Pandas and SQLite tie NaN and null in `order_by` and treat a NaN value as null because they hold NaN as null (`nan_is_null()`), see [known divergences](known-divergences.md). A `diff_N` outside the int64 range raises, except on pandas (wraps) and SQLite (REAL), see [Offset diff does not raise on int64 overflow](known-divergences.md#offset-diff-does-not-raise-on-int64-overflow).

| Pattern | Example |
|---|---|
| `{col}__{offset_type}_offset` | `value__lag_1_offset` |

Offset types:

| Type | Semantics |
|---|---|
| `lag_N` | Value from N rows earlier (NULL for first N rows per partition) |
| `lead_N` | Value from N rows later |
| `diff_N` | `value - lag_N(value)`; integer source gives int64, float gives float64, timestamp gives a duration, other types raise (bool on every backend, except an all-null bool column on pandas and PythonDict, which has no type to read and gives nulls); a uint64 source is subtracted exactly (pandas rejects values of 2**63 or more); SQLite rejects a timestamp source (no duration type); a timestamp diff on DuckDB is an INTERVAL, and DuckDB rejects `TIMESTAMP_NS` with sub-microsecond digits and `TIMESTAMPTZ_NS` |
| `pct_change_N` | `(value - lag_N(value)) / lag_N(value)`; a bool source raises as for `diff_N`; SQLite also rejects any other non-numeric source |
| `first_value` | First value in the partition by `order_by` |
| `last_value` | Last value in the partition by `order_by` |

```python
Feature(
    "revenue__lag_1_offset",
    Options(context={"partition_by": ["customer_id"], "order_by": "month"}),
)
```

All offset types require `order_by`; partition ordering is what "previous row" means.

All offset types break `order_by` ties by input position (stable-sort order); `first_value` / `last_value` take the first / last non-null in that order.

---

## Both creation paths accept the same operations

Every rank and offset type above is accepted identically whether it arrives in the feature name (`value__lag_1_offset`) or in Options (`{"offset_type": "lag_1", ...}`). The parametric families are part of that: `ntile_N`, `top_N`, `bottom_N`, `lag_N`, `lead_N`, `diff_N` and `pct_change_N` are validated by the same predicate on both paths, declared as an `element_validator` on the `rank_type` / `offset_type` PROPERTY_MAPPING entry.

Unsupported values are rejected at match time, not at compute: `offset_type="banana"`, a zero or negative suffix (`lag_0`), and a malformed token (`ntile_abc`) are all non-matches on both paths.

## Shared semantics

- **NULL in offsets**: Offsets reference *other* rows, so the current row being NULL does not force a NULL result. `lag_N` on a NULL row returns whatever sits N rows earlier (possibly non-NULL). `first_value` and `last_value` skip NULL source values and return the first or last non-NULL in the partition; the result is NULL only when every value in the partition is NULL. A NULL result from `lag_N`/`lead_N` happens when the referenced position falls outside the partition (first or last N rows).
- **NULL in ranks**: NULL values in the order column sort *last* in both ascending and descending directions; they still receive a rank. Null-like order values rank after every real value (NaN before None), so a `top_N` / `bottom_N` flag reaches them only once N exceeds the partition's real-valued rows.
- **Partition boundaries**: Operations never cross partitions. `lag_1` at the first row of a partition yields NULL, not a value from the previous partition.
- **Empty partitions**: Impossible by construction (a partition exists only if a row has its key).

---

## Related

- [Row-preserving contract](02-row-preserving-contract.md) - Analytic windows must preserve input order.
- [Window aggregation](06-window-aggregation.md) - Aggregates broadcast per partition; the same `partition_by` semantics apply.
- [Scalar and frame aggregate](08-scalar-and-frame-aggregate.md) - Aggregates over the whole frame, rolling, or expanding windows.
