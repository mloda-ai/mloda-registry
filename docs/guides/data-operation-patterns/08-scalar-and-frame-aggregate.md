# Scalar Aggregate, Frame Aggregate, Scalar Arithmetic, and Point Arithmetic

Four row-preserving single-column-or-pair families. Scalar aggregate broadcasts one value across the whole table. Frame aggregate broadcasts a value computed over a bounded window (rolling, time-window, cumulative, or expanding). Scalar arithmetic combines each value with a numeric constant element-wise. Point arithmetic combines two source columns element-wise.

**What**: `ScalarAggregateFeatureGroup`, `FrameAggregateFeatureGroup`, `ScalarArithmeticFeatureGroup`, and `PointArithmeticFeatureGroup` compute single-column-or-pair transforms without reducing rows.
**When**: You need a reference value on every row (scalar), a moving aggregate (frame), a per-row arithmetic combination with a constant (scalar arithmetic), or a per-row arithmetic combination between two columns (point arithmetic).
**Why**: All four preserve row count, which lets them chain with other row-preserving ops. The group-reducing variant lives in `aggregation/` and is covered separately.
**Where**: `mloda/community/feature_groups/data_operations/row_preserving/{scalar_aggregate,frame_aggregate,scalar_arithmetic,point_arithmetic}/`.
**How**: Encode the operation in the feature name. Aggregate variants also encode the window kind and size; scalar arithmetic carries the constant in `Options(context={"constant": <number>})`; point arithmetic uses the `&` separator to name two source columns. Both arithmetic families are one `OperationFeatureGroup` each, served by one `Implementation` per framework (`PyArrowPointArithmetic`, `SqliteScalarArithmetic`, ...); see [Pattern 9](../feature-group-patterns/09-framework-specific.md).

---

## Scalar aggregate

Pattern: `{col}__{agg}_scalar` (regex `r".*__([\w]+)_scalar$"`).

Every row receives the same aggregate value. No partitioning, no windowing.

```python
from mloda.user import Feature, PluginLoader, mloda

PluginLoader.all()

# Every row gets the global max
feature = Feature("value_int__max_scalar")
```

Scalar and frame aggregate are each one group with one `Implementation` per framework (`PandasScalarAggregate`, `PolarsLazyFrameAggregate`, ...). Supported aggregations are `sum`, `min`, `max`, `avg`/`mean`, `count`, `std`/`std_pop`/`std_samp`, `var`/`var_pop`/`var_samp`, and `median`. `mode`, `nunique`, `first`, and `last` are not supported on scalar aggregate, only on aggregation (`{col}__{agg}_agg`) and [window aggregation](06-window-aggregation.md); they need ordering or group structure that a single global scalar does not provide.

Pandas and SQLite skip NaN in `sum` and `avg`/`mean` and exclude it from `count`. Pandas also skips NaN in `std`/`std_pop`/`std_samp` and `var`/`var_pop`/`var_samp`. To use these implementations for those operations, set `Options(group={"allow_variants": "nan_as_null"})` on the feature. See [Declared divergence records](known-divergences.md#declared-divergence-records).

Scalar aggregate accepts the `mask` option. Masked rows have their source value replaced with NULL before the aggregate computes; the output still has the same row count.

---

## Scalar arithmetic

Pattern: `{col}__{op}_constant` (regex `r".*__([\w]+)_constant$"`). The regex does not enumerate the ops; the op token is validated separately via `match_guard: is_op_token` plus `allowed_values: ARITHMETIC_OPERATIONS`.

Each row gets `source {op} constant`. Null in the source propagates to the result. Single source column only (`MIN_IN_FEATURES = MAX_IN_FEATURES = 1`).

```python
from mloda.user import Feature, Options, PluginLoader, mloda

PluginLoader.all()

# value_int / 2 element-wise, null preserved
feature = Feature("value_int__divide_constant", Options(context={"constant": 2}))
```

Supported operations are `add`, `subtract`, `multiply`, and `divide`. The constant is carried in `Options(context={"constant": <number>})` and must be `int` or `float` (`bool` is rejected explicitly because it is an `int` subclass that almost certainly indicates a user mistake). `divide` rejects `constant == 0` at validation, before dispatch to any backend.

The source column must be numeric; passing a string or boolean column raises `ValueError` at validation.

`constant` is strict on its `PROPERTY_MAPPING` entry with an element validator, so a mistyped value on a config-style feature is reported as a rejection reason in the resolution error. A pattern match skips property validation, so `value_int__add_constant` still matches without a constant and feature names compose into chains before the constant is bound; the missing-constant check then fires at compute time with a clear error.

Type semantics across backends:

- `add`, `subtract`, `multiply`: source dtype is preserved for in-range results when an integer constant fits the source type. An integer overflow does not raise on Pandas, Polars lazy, PythonDict or SQLite (DuckDB and PyArrow raise); see [Integer arithmetic does not raise on overflow](known-divergences.md#integer-arithmetic-does-not-raise-on-overflow). For NaN and null handling on Pandas and SQLite, see the "Both arithmetic groups" paragraph under [Point arithmetic](#point-arithmetic).
- `divide`: result is always `float64`. PyArrow casts the source via `pc.cast`, DuckDB and SQLite wrap the source in `CAST(... AS DOUBLE/REAL)`, and Pandas / Polars / Python dict rely on Python's `/` semantics. This is the [cross-backend type-drift mitigation](known-divergences.md) for integer division.

Scalar arithmetic does **not** accept the `mask` option in this initial cut; the source column is passed through unfiltered.

---

## Point arithmetic

Pattern: `{col_a}&{col_b}__{op}_point` (regex `r".*&.*__([\w]+)_point$"`).

Each row gets `col_a {op} col_b`. Null in either source propagates to the result. Exactly two source columns (`MIN_IN_FEATURES = MAX_IN_FEATURES = 2`); the `&` between column names is mloda's standard `INPUT_SEPARATOR` for multi-source feature names (the same one used by chained patterns like `point1&point2__haversine_distance`).

```python
from mloda.user import Feature, Options, PluginLoader, mloda

PluginLoader.all()

# String form: parsed via mloda's chain parser
f1 = Feature("value_int&amount__add_point")

# Option-based form: feature name is arbitrary
f2 = Feature(
    "my_diff",
    Options(
        context={
            "arithmetic_op": "subtract",
            "in_features": ["value_int", "amount"],
        }
    ),
)
```

Supported operations are `add`, `subtract`, `multiply`, and `divide`. Both source columns must be numeric; passing a string or boolean column raises `ValueError` at validation. The error names the offending column. Missing source columns are rejected with a `ValueError` naming the missing column.

Type semantics across backends:

- `add`, `subtract`, `multiply`: each backend's native operator is used. Integer + integer stays integer; mixed int/float promotes to float on every backend. DuckDB and PyArrow raise on integer overflow; the other backends wrap or widen (see [Known divergences](known-divergences.md#integer-arithmetic-does-not-raise-on-overflow)).
- `divide`: both operands are cast to float (`float64` on PyArrow, `DOUBLE` on DuckDB, `REAL` on SQLite). Per-row divide-by-zero is allowed, with the contract that PyArrow / Pandas / Polars lazy / DuckDB return IEEE-754 `inf` / `-inf` / `NaN` and propagate `null` from null operands. **SQLite returns `NULL` for any divide-by-zero**, because SQLite has no native IEEE-754 inf/nan storage; this is documented as a known divergence in [Known divergences](known-divergences.md). `SqlitePointArithmetic` declares it as a `Divergence` for `divide` in `divergences`, so with several frameworks enabled `divide` runs on a non-divergent framework first, and the test suite reads the expectation from that declaration.

Both arithmetic groups: Pandas and SQLite hold NaN as null (`ComputeFramework.nan_is_null()`), so a NaN operand or result becomes null there. No `allow_variants` is needed.

Point arithmetic does **not** accept the `mask` option in this initial cut, for parity with scalar arithmetic.

---

## Frame aggregate

Frame aggregate supports four window kinds. The feature name encodes which kind and its size.

| Kind | Pattern | Example |
|---|---|---|
| Rolling (row-count window) | `{col}__{agg}_rolling_{N}` | `value__sum_rolling_3` |
| Time-based window | `{col}__{agg}_{size}_{unit}_window` | `value__avg_7_day_window` |
| Cumulative | `{col}__cum{agg}` | `value__cumsum`, `value__cummax` |
| Expanding | `{col}__expanding_{agg}` | `value__expanding_avg` |

Pandas and SQLite tie NaN and null in `order_by` because they hold NaN as null (`nan_is_null()`), which is a framework declaration, not a variant. They also skip NaN in the aggregates listed under [Declared divergence records](known-divergences.md#declared-divergence-records) (`sum`, `avg`, `count`, and `std`, `var` on Pandas); those are `nan_as_null` variants, so a feature using them needs `allow_variants: "nan_as_null"` in its group options, as in [window aggregation](06-window-aggregation.md#usage). Polars lazy, DuckDB and Python dict need nothing.

### Rolling

`value__sum_rolling_3` computes the sum of the current row plus the two preceding, giving a 3-row rolling sum. The first `N-1` rows per partition return NULL (incomplete window).

```python
Feature(
    "value__sum_rolling_3",
    Options(context={"partition_by": ["customer_id"], "order_by": "ts"}),
)
```

### Time window

`value__avg_7_day_window` computes an average over all rows whose `order_by` timestamp falls in `(t - 7 days, t]` for the current row's timestamp `t` (the window start is excluded). Units `second`, `minute`, `hour`, `day`, `week` are supported on every framework. `month` and `year` use calendar arithmetic (a 1-month window from Mar 31 reaches back to Feb 28, not 30 days) and are only available on Polars-lazy, DuckDB and Python dict; the Pandas and SQLite Implementations reject those units through `accepts`, because neither engine has a native calendar-anchored window primitive that matches the reference, unless `calendar_units="fixed_length"` makes them elapsed (30 and 365 days). See [Known divergences: SQLite + Pandas reject calendar month/year time windows](known-divergences.md#sqlite--pandas-reject-calendar-monthyear-time-windows) and the [framework support matrix](framework-support-matrix.md). The `order_by` column must be a timestamp or a date; another type raises a `ValueError` (cast epoch integers to a timestamp first). SQLite has no timestamp type, so it also reads ISO 8601 text (other text raises a `ValueError`).

The `time_rule` group option (a mapping of core's `TimeRule` knobs: `calendar_units`, `gap`, `repeated`, `month_end`) sets how the span is shifted; it applies to time frames only. Python dict follows every knob; other backends reject a knob they cannot follow (DuckDB follows every knob; Polars and Pandas: `repeated="earlier"`/`"later"` when a calendar bound falls in a repeated hour; SQLite: `calendar_units="fixed_length"`, which lifts its day/week refusal on named zones other than UTC). A raise knob (`gap`, `repeated`, `month_end`) raises on Polars and DuckDB (Pandas for `repeated="raise"`) exactly where the reference does, after a check over the data. See [Known divergences](known-divergences.md#pandas-sqlite-and-polars-lazy-reject-time-windows-they-cannot-place-on-a-zone).

On a zone-aware column, `second`, `minute` and `hour` count elapsed time, while `day`, `week`, `month` and `year` follow the column's wall clock (a 1-day window over a spring-forward day is 23 hours). Pandas, SQLite and Polars-lazy raise a `ValueError` for calendar windows they cannot place on such a zone (Polars: any unit whose window start steps back; SQLite: day/week on any named zone but UTC); Polars also refuses a sub-hour fixed offset such as `+05:30` at frame creation. See [Known divergences](known-divergences.md#pandas-sqlite-and-polars-lazy-reject-time-windows-they-cannot-place-on-a-zone).

### Cumulative

`value__cumsum` is the running sum from the start of the partition to the current row. Cumulative variants: `cum{agg}` for any frame aggregation type (`sum`, `avg`, `count`, `min`, `max`, `std`, `var`, `median`); Polars lazy rejects `cumstd`, `cumvar` and `cummedian`, and SQLite rejects `std`, `var` and `median` on every frame type (see [Known divergences](known-divergences.md#sqlite--polars-reject-stdvarmedian-frame-aggregates-at-match-time)).

### Expanding

`value__expanding_avg` is the aggregate of all rows from the start of the partition up to and including the current row. Any frame aggregation type works; Polars lazy and SQLite reject `std`, `var` and `median`, as for cumulative.

---

## Shared options

All frame-aggregate variants accept:

| Key | Type | Purpose |
|---|---|---|
| `partition_by` | `list[str]` | Resets the window at each partition boundary. An empty list (`[]`) means one whole-table partition. |
| `order_by` | `str` | Required for rolling, time-window, cumulative, and expanding |
| `mask` | tuple or list of tuples | Conditional aggregation; see [Masking](../feature-group-patterns/25-masking.md) |

### Config-based frame features

A frame feature built from Options instead of a name declares its window explicitly, and PROPERTY_MAPPING is what enforces it: `aggregation_type`, `frame_type` and `in_features` are always required, `order_by` is always required on both the name and config paths, `frame_size` (a positive integer) is required for `rolling` and `time`, and `frame_unit` is required for `time` and must be one of the units above. Name-based features carry all of that in the name, so they need only `partition_by` and `order_by`. An own `frame_size` or `frame_unit` that the frame type does not use raises on both paths, and `expanding` and `cumulative` are aliases that agree with either name.

---

## Scalar vs scalar arithmetic vs point arithmetic vs frame vs window vs aggregation

Six nearby concepts; easy to mix up.

| Feature group | Pattern suffix | Row behavior | Scope |
|---|---|---|---|
| Scalar aggregate | `_scalar` | Preserves (broadcasts one value globally) | Whole table |
| Scalar arithmetic | `_constant` | Preserves (per-row source `op` constant) | Each row independently |
| Point arithmetic | `_point` | Preserves (per-row col_a `op` col_b) | Each row independently |
| Window aggregation | `_window` | Preserves (broadcasts per partition) | Partition |
| Frame aggregate | `_rolling_N`, `_{size}_{unit}_window`, `cum*`, `expanding_*` | Preserves (broadcasts per bounded window) | Row-relative window |
| Aggregation | `_agg` | Reduces to one row per group (`partition_by: []` gives one whole-table row) | Partition |

Pick by what your downstream step needs: same row count and a reference value (scalar), same row count with an element-wise arithmetic adjustment by a constant (scalar arithmetic) or by another column (point arithmetic), same row count and per-partition context (window), same row count with a moving window (frame), or a collapsed group-by table (aggregation).

---

## Related

- [Window aggregation](06-window-aggregation.md) - Per-partition aggregates without the rolling/expanding dimension.
- [Row-preserving contract](02-row-preserving-contract.md) - Why the output row count matches the input for all frame kinds.
- [Masking](../feature-group-patterns/25-masking.md) - Conditional aggregation for all of these variants.
