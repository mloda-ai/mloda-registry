# Resample

Resample collapses an irregular event stream onto a regular time grid: it floors each row's timestamp to a fixed bucket, groups by that bucket (and any partitions), and aggregates. Unlike every other data operation, it **changes the row count**.

**What**: `ResampleFeatureGroup` accepts feature names of the form `{col}__resample_{n}_{unit}_{agg}` (e.g. `value__resample_1_hour_mean`). It reads `time_column` (required) and optional `partition_by` from `Options(context=...)` and emits one row per non-empty bucket.
**When**: You want fixed-interval features ("hourly mean", "15-minute sum", "daily count") from timestamped events.
**Why**: Regridding consistently across frameworks requires pinning the bucket anchor, the empty-bucket policy, and the null-aggregation behavior; these all diverge by default.
**Where**: `mloda/community/feature_groups/data_operations/row_changing/resample/`.
**How**: The feature name carries the bucket size, unit, and aggregation; the time column and partitions come from Options.

---

## A new category: `row_changing`

Resample is the first member of the `row_changing/` category. Existing categories either preserve the row count (`row_preserving/`, `string/`) or reduce to one row per group (`aggregation/`). Resample is neither: it collapses events onto a regular grid, producing one row per occupied time bucket per partition. The standard row-by-row cross-framework comparison does not apply; resample is verified with a result-map comparison (keyed by partition + bucket) against the kit reference (`reference_resample`), mirroring how `aggregation` is tested.

---

## Pattern

```text
value__resample_1_hour_mean
value__resample_15_minute_sum
value__resample_1_day_count
```

| Segment | Domain |
|---|---|
| `n` | Any positive integer bucket size. |
| `unit` | `minute`, `hour`, `day` (fixed-frequency only in v1). |
| `agg` | `mean`, `sum`, `count`, `min`, `max` (order-independent only in v1). |

| Option | Required | Meaning |
|---|---|---|
| `time_column` | yes | The timestamp column to bucket on. |
| `partition_by` | no (default `[]`) | Extra group keys alongside the bucket. |
| `in_features` | config form only | The source value column to aggregate. |

`first` / `last` and calendar units (`week` / `month` / `year`) are intentionally out of scope for v1: the former reintroduce intra-bucket tie-break ambiguity, the latter need non-uniform bucket widths.

---

## Semantics

- **Bucket anchor.** The `time_column` is floored to its `n * unit` bucket using the same epoch-anchored fixed-frequency floor as [time bucketization](11-time-bucketization.md), so buckets align identically across backends for naive and UTC columns.
- **Temporal inputs.** `mean` and `sum` over any temporal source (timestamp, date, time of day, duration) raise `ValueError`, and a `time_column` that is not a timestamp raises for every agg. A null-typed `time_column` raises on the typed backends, and so does a Pandas object column of Python datetimes (convert it with `pd.to_datetime`). A PythonDict column holding no value is not rejected. `min` / `max` over a duration raise on PyArrow and DuckDB (use `count`).
- **Source equal to `time_column`.** Aggregates the floored bucket start, so `min` / `max` equal the bucket label. To aggregate raw event times, copy the time column under another name.
- **One row per non-empty bucket.** Empty (gap) buckets are not emitted. The pandas backend groups by the floored timestamp rather than using `.resample()`, which would otherwise materialize gap rows that the group-by backends omit.
- **Output columns.** The `partition_by` columns, the bucketed `time_column` (same name, holding the bucket start, keeping the source column's type), and the aggregated column named exactly `{col}__resample_{n}_{unit}_{agg}`. Output row order is not guaranteed. The keys are also output parts (`value__resample_1_hour_sum~region`), with `__` in a key written `_~_`; requesting an aggregate together with a chain over it returns these parts next to it.
- **Several features in one request.** Resample features sharing `partition_by`, `time_column` and bucket size are aggregated together (one output column each). A different `partition_by` or `time_column` computes in a separate call; a different bucket size raises a `ValueError` (use a separate `run_all` call or `Options(group=...)`). Different features that differ only in `data_type` or allowed frameworks batch into one step when one framework serves them all. The same name requested with two data types splits into two steps, and each reads the unreduced input.
- **Null handling (the reference contract).** `mean` / `sum` / `min` / `max` skip nulls; `count` counts non-null values. A bucket that has rows but whose values are all null still emits, with `count = 0` and `mean` / `sum = None`. NaN, unlike null, propagates into `mean` / `sum` and counts toward `count`. `min` / `max` skip NaN (a mixed bucket ignores it), but an all-NaN bucket keeps NaN for `min` / `max` / `sum` / `mean`. Pandas cannot tell NaN from null and diverges here as the `nan_as_null` variant (opt in with `allow_variants: "nan_as_null"`); see [known divergences](known-divergences.md).

The all-null `sum` cell is the one place backends disagree by default (pandas → `0.0`, PyArrow → `None`); the implementation forces every backend to the reference `None` (pandas `min_count=1`, polars `when(count > 0)` guard, DuckDB/SQL `SUM` returns `NULL` natively).

The reference takes ms and us timestamps with no zone, UTC or a fixed offset; named zones and ns are not judged. A ns `time_column` buckets exactly on PyArrow, Pandas, Polars and PythonDict; DuckDB takes a `TIMESTAMP_NS` column of whole microseconds, but rejects sub-microsecond values (it rounds ns to us before flooring) and any `TIMESTAMPTZ_NS` column (cast it to microseconds). Buckets follow the column's own wall clock and are labelled in the column's zone. DuckDB does the same on its recorded zone.

---

## Backend support

| Backend | Mechanism |
|---|---|
| PyArrow | `floor_temporal` → `group_by([*partition, bucket]).aggregate(...)` (rejects a null-typed `time_column` and `min` / `max` over a duration source). |
| Pandas | `dt.floor` → `groupby([*partition, bucket], dropna=False).agg(...)` (`sum` and `mean` widen their source to the reference sum type, as `widen_source` does for aggregation, window and scalar; `sum` uses `min_count=1`; `min`/`max` over an object string column run on the pandas string dtype and return object; an object column mixing value types is rejected with a `ValueError`; a `time_column` that is not datetime64 is rejected). |
| Polars (lazy) | floor via `dt.truncate` → `group_by(maintain_order=True)` with an all-null `sum` guard (a Float32 `mean` source widens to Float64; rejects a null-typed `time_column`). |
| DuckDB | epoch-anchored floor (not the native `time_bucket` 2000-01-03 anchor) → `GROUP BY` (rejects a null-typed, `TIMESTAMPTZ_NS` or sub-microsecond `TIMESTAMP_NS` `time_column` and `min` / `max` over an INTERVAL source). |
| Python dict | epoch-anchored floor (shared with time bucketization) → row indices grouped by `(*partition_by, bucket_start)` in first-occurrence order, each group reduced skipping nulls. |
| SQLite | not implemented in v1. |

The PyArrow backend before 22.0.0 (including the declared 14.0.1 minimum) rejects numeric fixed-offset time-column zones such as `+05:00` with a `ValueError`; see [known divergences](known-divergences.md#pyarrow-before-22-cannot-run-temporal-kernels-on-numeric-fixed-offset-zones).

---

## Usage

```python
from datetime import datetime

from mloda.user import Feature, Options, PluginLoader, mloda

PluginLoader.all()

data = {
    "ts": [datetime(2023, 1, 1, 10, 5), datetime(2023, 1, 1, 10, 35), datetime(2023, 1, 1, 11, 10)],
    "symbol": ["A", "A", "A"],
    "price": [1.0, 3.0, 5.0],
}

features = [
    Feature(
        "price__resample_1_hour_mean",
        Options(group={"allow_variants": "nan_as_null"}, context={"time_column": "ts", "partition_by": ["symbol"]}),
    ),
]
result = mloda.run_all(features, compute_frameworks=["PandasDataFrame"], api_data={"Src": data})
```

The result has one row per occupied hour per symbol, not one row per input event.

---

## Chained names

A chained name writes the child inline: `value__resample_1_hour_mean__resample_1_day_max` builds `value__resample_1_hour_mean` as its own input feature. Context options stay local, so the child never receives `time_column` and fails resolution, with the missing key named in the error. List the key in `propagate_context_keys` to push it to that child (one hop; for a longer chain use `cascade_context_keys` (mloda 0.16.0+) or group options; both split features into separate feature sets per value at every level, and group options also change feature hashing).

See [Context Propagation](../feature-group-patterns/11-options.md#context-propagation).

---

## Related

- [Time bucketization](11-time-bucketization.md) - The row-preserving floor that resample reuses for bucket alignment.
- [Adding a new data operation](10-adding-new-operation.md) - Step 1 covers choosing a top-level category for a row-count-changing op.
- [Reference implementation pattern](03-reference-implementation.md) - Where the resample reference lives.
