# Time bucketization

Time bucketization maps a timestamp column onto coarser interval boundaries. Three modes ship: `floor` (round down), `ceil` (round up), and `round` (round to nearest, half-up).

**What**: `TimeBucketizationFeatureGroup` accepts feature names of the form `{src}__{op}_{n}_{unit}`, where `op` is `floor` / `ceil` / `round`, `n` is a positive integer bucket size, and `unit` is one of `minute` / `hour` / `day` / `week` / `month` / `year`.
**When**: You need to align timestamps to a common interval for grouping, sessionization, or feature engineering (e.g. "events per hour", "first of the month", "ISO week").
**Why**: Doing this consistently across every supported framework is harder than it looks: tie-breaking, week-start convention, calendar-unit ceil semantics, and timestamp-type fidelity all diverge by default.
**Where**: `mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/`.
**How**: Feature name encodes the op, bucket size, and unit; the framework implementation computes the bucket-aligned timestamp per row and preserves input order, tz, and resolution.

---

## Three bucketization modes

| Mode | Semantics |
|---|---|
| `floor` | Snap to the start of the enclosing bucket. `floor(14:37, 5_minute) = 14:35`. |
| `ceil` | Snap to the start of the next bucket. Per-unit idempotency rules below. |
| `round` | Pick whichever of `floor` / `ceil` is closer. Half-way values always go UP. |

---

## Pattern and bucket size

Feature names follow `{src}__{op}_{n}_{unit}` with an explicit `n` (no implicit `_1_`).

| Unit | Supported `n` |
|---|---|
| `minute`, `hour`, `day` | Any positive integer |
| `week`, `month`, `year` | Only `n=1` (other values do not match) |

`n > 1` is rejected for calendar units because their length is not uniform (months have 28-31 days; years differ by leap day). A non-aligned multi-week / multi-month / multi-year bucket would be epoch-anchored, which is rarely what users intend. The constraint is enforced through `_parse_bucket_op` at match time: such a name (or `bucket_op` option) does not match, so the feature fails resolution unless another feature group matches it.

---

## Week start: ISO Monday

`week` floors to the most recent Monday at midnight. This is the ISO 8601 convention and matches PyArrow's `floor_temporal(..., week_starts_monday=True)`. The most surprising case is the transition around new year:

```python
# Sun 2023-01-01 → Mon 2022-12-26 (the previous Monday)
# Mon 2023-01-02 → Mon 2023-01-02 (idempotent)
```

Pandas' default `Period` alias for "week starting Monday" is `W-SUN` (week *ending* Sunday); the FG uses that alias internally. DuckDB's `DATE_TRUNC('week', col)` is already Monday-anchored. Polars' `dt.truncate('1w')` is also Monday-anchored. SQLite has no native week truncation, so the implementation computes `date(col, '-N days')` where `N = (weekday + 6) % 7`.

---

## Round tie-breaking: half-up

Every midpoint rolls toward the *next* (higher) bucket. On naive, UTC and fixed-offset columns the midpoint lies on the column's own wall clock. For those columns PyArrow uses `round_temporal` except for month and year, where `round_temporal` moves the midpoint by the UTC offset, so it composes the result from floor and next boundary; named zones use the floor/next-boundary comparison. Polars, Pandas, DuckDB and SQLite implement an explicit midpoint comparison (`2 * (value - floor) >= bucket length`), because their native rounding differs or does not exist. In a named zone the boundaries stay on the column's wall clock: a boundary in a gap moves forward, a repeated one keeps the value's offset, and the midpoint is taken in elapsed time (a 23 hour day's midpoint is 12:30, a 25 hour day's 11:30).

| Input | Bucket | Output |
|---|---|---|
| `14:25:00` | 10 minute | `14:30:00` |
| `14:35:00` | 10 minute | `14:40:00` |
| `14:45:00` | 10 minute | `14:50:00` |
| `00:30:00` | 1 hour | `01:00:00` |

Pandas' built-in `Series.dt.round` is banker's rounding (half-to-even), so the FG bypasses it and computes `floor` / `ceil` directly, then picks via midpoint comparison.

---

## Ceil idempotency rule

The pure Python reference pins a unit-dependent behaviour across all backends:

| Unit family | Aligned input behaviour |
|---|---|
| Fixed-freq (`minute`, `hour`, `day`) | Idempotent. `ceil(2023-01-01, 1_day) = 2023-01-01`. |
| Calendar (`week`, `month`, `year`) | Advances. `ceil(2023-01-01, 1_year) = 2024-01-01`. |

For the day case, the test fixture's day-aligned rows (00:00:00) return themselves under `ceil_1_day`. For the year case, the same year-aligned `2023-01-01` returns `2024-01-01`. Every backend reproduces this; DuckDB / SQLite / Pandas / Polars special-case the calendar units to always offset by one bucket.

---

## NULL propagation

A NULL timestamp yields NULL on every backend; DuckDB guards each CASE projection with `col IS NULL`, SQLite fixed-unit ceil / round let NULL propagate through the arithmetic and `NULL || suffix` (floor and calendar ceil / round keep a guard), and pandas masks `NaT` to `None` after the half-up round.

---

## Timezone fidelity

Bucket math runs on the column's own wall clock and PyArrow, Pandas and Polars return the input timezone. Exceptions: the PyArrow backend before 22.0.0 (including the declared 14.0.1 minimum) rejects numeric fixed-offset zones such as `+05:00` with a `ValueError` (naive, `UTC` and named zones work; see [known divergences](known-divergences.md#pyarrow-before-22-cannot-run-temporal-kernels-on-numeric-fixed-offset-zones)); DuckDB computes on the column's own wall clock and returns the source zone; SQLite rejects non-UTC offsets up front; DuckDB rejects a `TIMESTAMPTZ_NS` source up front (no kernel; cast it to `TIMESTAMPTZ`) and rejects a `TIMESTAMP_NS` value with sub-microsecond digits with a `ValueError` naming the column (floor the values to whole microseconds first); Polars cannot hold a sub-hour fixed offset, so such a column fails in the framework transfer with a `ValueError` naming the column and zone. See [known divergences](known-divergences.md). Pandas' `PeriodIndex` strips tz, so `_calendar_floor` re-localises after `to_timestamp()`.

### DST boundaries

Every backend except SQLite (which rejects non-UTC zones) resolves each wall-grid boundary like core's `localize` with its default rule: a gap moves forward by the gap length, and a repeated wall time keeps the value's offset (the earlier instant if neither matches). There is no `time_rule` option. Consequences:

- In a repeated hour the first-pass bucket runs 01:00-04:00 to 02:00-05:00 (two elapsed hours), so it overlaps the second-pass bucket.
- A bucket that starts inside a gap can floor after the value: New York 2023-03-12 03:20 floors to 03:40 under 70 minute buckets, and round returns that floor.
- In a zone that repeats midnight (America/Havana 2023-11-05) one calendar day has two floors.

For SQLite, all timestamps are stored as TEXT in ISO 8601. The bucketization SQL emits ISO 8601 strings directly (bucket math on the wall-clock portion, timezone suffix reattached), so the result column comes back from `to_arrow_table()` as `pa.string()`, on a plain `SqliteRelation`. There is no Python-side re-parse into `pa.timestamp` and no `SqliteRelation` subclass; see `tests/test_sqlite_result_type.py` for the contract. Non-text values (such as a BLOB) and values without a time of day (such as an Arrow `date32` column) are rejected; a trailing `Z` is read as UTC and returned as `+00:00`.

SQLite minute / hour / day buckets use integer epoch microseconds of the wall clock: the bucket is a multiple of `n` units counted from 1970-01-01 00:00 (flooring downward before 1970), and `round` compares `2 * (value - floor)` against the bucket width. Week / month / year use date functions on the 19-character `YYYY-MM-DD HH:MM:SS` slice, and `round` compares integer epoch microseconds of the offset against the bucket width.

## Range edge

On a nanosecond source (PyArrow, Pandas, Polars, DuckDB `TIMESTAMP_NS`, PythonDict `pd.Timestamp` values) a row is rejected when its value (UTC instant, a naive value read as UTC) lies within the bucket width plus 7 days of the representable range (1677-09-21 to 2262-04-11); the width is `n * unit` for minute/hour/day and 7, 31 and 366 days for week, month and year. The `ValueError` names the column and the first offending value, so no kernel can return a wrapped boundary; millisecond and microsecond sources are unaffected. DuckDB also rejects sub-microsecond `TIMESTAMP_NS` values (see Timezone fidelity). SQLite buckets ISO text and has no nanosecond range, so on SQLite these values are computed, not rejected.

---

## Usage

```python
from datetime import datetime, timezone

from mloda.user import Feature, PluginLoader, mloda

PluginLoader.all()

data = {
    "event_time": [
        datetime(2023, 1, 1, 14, 37, tzinfo=timezone.utc),
        datetime(2023, 1, 2, 9, 5, tzinfo=timezone.utc),
    ]
}

features = [
    Feature("event_time__floor_1_hour"),  # bucket events per hour
    Feature("event_time__floor_1_week"),  # ISO week start (Monday)
    Feature("event_time__ceil_1_day"),  # next-day boundary (idempotent on midnight)
    Feature("event_time__round_5_minute"),  # nearest 5-minute boundary, half-up
]

result = mloda.run_all(features, compute_frameworks=["PyArrowTable"], api_data={"Src": data})
```

Row count matches the input; each new column has the same timestamp type (resolution and tz) as the source.

---

## Related

- [Row-preserving contract](02-row-preserving-contract.md) - Output row count and order must match input.
- [Reference implementation pattern](03-reference-implementation.md) - the pure Python reference (`reference_time_bucketization`) is the cross-framework reference for time bucketization.
- [Adding a new data operation](10-adding-new-operation.md) - Template for extending time bucketization to a new framework or new unit.
