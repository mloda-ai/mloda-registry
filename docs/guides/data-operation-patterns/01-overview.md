# Overview

Data operations are feature groups that transform existing columns using declarative feature names. They ship in `mloda.community` and run unchanged across every supported compute framework.

**What**: Four categories of built-in feature groups: row-preserving analytics, row-changing operations (resample), row-reducing aggregations, and element-wise string transforms.
**When**: You want common analytic transforms (binning, windows, rolling aggregates, group-bys, string cleanup) without writing a custom feature group.
**Why**: A single feature name like `value_int__sum_agg` produces the same result on every supported framework. Users pick the framework; the operation contract is identical.
**Where**: `mloda/community/feature_groups/data_operations/{row_preserving,aggregation,row_changing,string}/`.
**How**: Request the operation as a feature (e.g. `value_int__p95_percentile`), pass any extra parameters via `Options(context=...)`, and call `mloda.run_all()`.

---

## The operation categories

| Category | Location | Row behavior | Examples |
|---|---|---|---|
| Row-preserving | `row_preserving/` | Output row count and order match input | binning, window aggregation, rank, offset, percentile, scalar aggregate, scalar arithmetic, point arithmetic, frame aggregate, datetime, time bucketization, ffill, ema, sessionization, lookup |
| Aggregation | `aggregation/` | Reduces to one row per group | sum, avg, count, min, max, std, var, median, mode, nunique, first, last |
| Row-changing | `row_changing/` | Output row count differs from input | resample (collapse events onto a regular time grid) |
| String | `string/` | Row-preserving, element-wise on strings | upper, lower, trim, length, reverse |

Row-preserving is the largest category because analytic transforms that broadcast a computed value back onto each row (ranks, running totals, bin labels) all share the same invariant. `row_preserving/` also holds `arithmetic`, a shared base rather than a category.

---

## Naming patterns

Every data operation encodes its parameters directly in the feature name. The prefix pattern is how the matcher locates the right feature group.

| Category | Pattern | Example |
|---|---|---|
| Aggregation | `{col}__{agg}_agg` | `value_int__sum_agg` |
| Window aggregation | `{col}__{agg}_window` | `value_int__avg_window` |
| Scalar aggregate | `{col}__{agg}_scalar` | `value_int__max_scalar` |
| Scalar arithmetic | `{col}__{op}_constant` | `value_int__divide_constant` (with `constant=2` in Options) |
| Point arithmetic | `{col_a}&{col_b}__{op}_point` | `value_int&amount__add_point` (also via `arithmetic_op` + `in_features=[a,b]` in Options) |
| Rank | `{col}__{rank_type}_ranked` | `score__dense_rank_ranked` |
| Offset | `{col}__{offset_type}_offset` | `value__lag_1_offset` |
| Percentile | `{col}__p{N}_percentile` | `latency__p95_percentile` |
| Frame aggregate | multiple forms | `value__sum_rolling_3`, `value__avg_7_day_window`, `value__cumsum`, `value__expanding_avg` |
| Binning | `{col}__{bin_op}_{N}` | `value_int__bin_5`, `value_int__qbin_10` |
| DateTime | `{col}__{part}` | `ts__year`, `ts__dayofweek` |
| Time bucketization | `{col}__{op}_{n}_{unit}` | `ts__floor_1_day`, `ts__ceil_15_minute` |
| Forward fill | `{col}__ffill` | `price__ffill` (with `order_by` / `partition_by` in Options) |
| EMA | `{col}__ema_{span}` | `price__ema_10` (with `order_by` / `partition_by` in Options) |
| Key lookup | `{col}__lookup` | `product_code__lookup` (with `lookup_mapping` in Options) |
| Resample | `{col}__resample_{n}_{unit}_{agg}` | `value__resample_1_hour_mean` (with `time_column` in Options) |
| String | `{col}__{str_op}` | `name__upper`, `text__length` |

The full pattern regex for each category is `PREFIX_PATTERN` in the corresponding `base.py`.

Aggregation is one `AggregationFeatureGroup` (an `OperationFeatureGroup`) with one `Implementation` per framework, named like `PandasAggregation`; pin one with `Feature(..., implementation=PandasAggregation)` (the class) or the qualified string `"module:Class"`. A bare name such as `"PandasAggregation"` works only when it is unique among loaded classes; core ships Implementations with the same names. Window, scalar and frame aggregate have the same shape (`WindowAggregationFeatureGroup`, `ScalarAggregateFeatureGroup`, `FrameAggregateFeatureGroup`, Implementations named like `PandasWindowAggregation`), and so do point and scalar arithmetic and lookup (`PointArithmeticFeatureGroup`, `ScalarArithmeticFeatureGroup`, `LookupFeatureGroup`, Implementations named like `PandasPointArithmetic` or `PandasLookup`), time bucketization, ffill, EMA, resample and sessionization (`TimeBucketizationFeatureGroup`, `FfillFeatureGroup`, `EmaFeatureGroup`, `ResampleFeatureGroup`, `SessionizationFeatureGroup`, Implementations such as `PandasFfill`), rank, offset and percentile (`RankFeatureGroup` with `PandasRank`, `OffsetFeatureGroup` with `PandasOffset`, `PercentileFeatureGroup` with `PandasPercentile`), and string, datetime and binning (`StringFeatureGroup` with `PyArrowStringOps`, `DateTimeFeatureGroup` with `DuckdbDateTimeExtraction`, `BinningFeatureGroup` with `PandasBinning`).

All patterns, subtypes, and per-framework support are also queryable at runtime via `DataOperationsCatalog`; see [Framework support matrix](framework-support-matrix.md#querying-capabilities-at-runtime).

---

## A minimal example

```python
from mloda.user import Feature, Options, PluginLoader, mloda

PluginLoader.all()

data = {"region": ["A", "A", "B"], "value_int": [10, 20, 30], "name": ["ann", "bob", "cy"]}

# Row-preserving operations, and reducing ones with them, share one request.
features = [
    Feature("value_int__p95_percentile", Options(context={"partition_by": ["region"]})),
    Feature("name__upper"),
]
result = mloda.run_all(features, compute_frameworks=["PandasDataFrame"], api_data={"Src": data})

# Aggregations with the same partition_by run together: one row per group, one column each,
# and each feature may carry its own mask. Features that split into separate steps (for example the same
# name with two data types) each read the unreduced input.
grouped = [
    Feature(
        "value_int__sum_agg", Options(group={"allow_variants": "nan_as_null"}, context={"partition_by": ["region"]})
    ),
    Feature(
        "value_int__max_agg", Options(group={"allow_variants": "nan_as_null"}, context={"partition_by": ["region"]})
    ),
]
grouped_result = mloda.run_all(grouped, compute_frameworks=["PandasDataFrame"], api_data={"Src": data})
```

Each feature name resolves to one of the built-in data-operation feature groups. The `partition_by` option is consumed by the base class; no framework-specific code runs in user space. Aggregations with a different `partition_by` compute in separate calls. The keys of an aggregation are its output parts (`value_int__sum_agg~region`), with `__` in a key written `_~_`; requesting an aggregate together with a chain over it returns these parts next to it. The `sum_agg` feature sets `allow_variants: "nan_as_null"` in its group options because Pandas cannot tell NaN from null; without it Pandas is not a candidate for that feature (see [known divergences](known-divergences.md)).
