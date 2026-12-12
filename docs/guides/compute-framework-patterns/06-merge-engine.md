# Concept 6: Merge Engine

The merge engine handles join operations between datasets.

**What**: Component that implements JOIN and UNION operations.
**When**: Every compute framework needs a merge engine.
**Why**: Combines data from multiple feature groups during pipeline execution.
**Where**: Returned by `ComputeFramework.merge_engine()`.
**How**: Subclass `BaseMergeEngine`, implement the underscore join hooks.

## Join Hooks

| Hook | Called by | SQL Equivalent | Behavior |
|------|-----------|----------------|----------|
| `_merge_inner()` | `merge_inner()` | INNER JOIN | Only matching rows |
| `_merge_left()` | `merge_left()` | LEFT JOIN | All left rows, matching right |
| `_merge_right()` | `merge_right()` | RIGHT JOIN | All right rows, matching left |
| `_merge_full_outer()` | `merge_full_outer()` | FULL OUTER JOIN | All rows from both |
| `_merge_append()` | `merge_append()` | UNION ALL | Concatenate (with duplicates) |
| `_merge_union()` | `merge_union()` | UNION | Concatenate (deduplicated) |
| `_merge_asof()` | `merge_asof()` | ASOF JOIN | Point-in-time / as-of match (by-key equi + nearest-time); opt-in |

Each base hook raises `ValueError` until overridden. The public methods and `merge()` run the checks, then call the hook: inner, left, right and outer check the index lengths and the key pairs' time zones ([Column Classifier](#column-classifier)), append and union only `check_import()`. Never override a public method: `merge()` raises `TypeError` for an engine that does. Calling `engine.merge_inner(...)` directly stays valid and runs the same checks.

Override `get_column_names(data)` to return the frame's column names. The base returns `None` (cannot tell), which skips three as-of steps: the missing-column check, the by-key zone check and keeping the original text after coercion.

## As-Of Joins (Opt-In)

Implement `_merge_asof()` only for frameworks that need point-in-time joins. It takes an extra `asof_config: AsOfJoinConfig` (`left_time_column`, `right_time_column`, `direction`, `tolerance`, `allow_exact_matches`, `coerce_time_columns`):

```py
def _merge_asof(
    self, left_data, right_data, left_index: Index, right_index: Index, asof_config: AsOfJoinConfig
) -> Any: ...
```

`merge_asof()`, which `merge()` calls, validates once before the hook: `validate_asof_time_columns()` returns `(left_data, right_data, asof_config)`, and the hook gets that checked data and normalized config. Do not call the validator from the hook.

- A column is ordered when its kind is a quantity: a point in time, a duration, a number or a time of day; `BOOLEAN` is excluded, and `TEXT` is never ordered, even when every value parses as ISO-8601.
- The as-of time columns must be as-of keys, the ordered kinds without time of day: `INSTANT`, `WALL_TIME`, `DATE`, `DURATION` or `NUMBER`, both of one kind and timezone compatible. Any other kind raises `TimeValueError`. With `coerce_time_columns=True`, a `TEXT` column is parsed into a date, wall time or instant for matching, and the result keeps the text (the engine implements `_coerce_asof_time_column()`, plus `get_column_names()` and `_project_columns()` to keep the text).
- Tolerance: a `timedelta` on date, timestamp and duration columns, a number on number columns.

See `pandas_merge_engine.py` (linked below) for a reference implementation.

## Complete Example

```python
from typing import Any

from mloda.provider import BaseMergeEngine, ColumnKind, ColumnSemantics, zone_name_or_none
from mloda.user import Index

try:
    import pandas as pd
except ImportError:
    pd = None


def my_column_classifier(data: Any, column: str) -> ColumnSemantics | None:
    dtype = data[column].dtype
    if isinstance(dtype, pd.DatetimeTZDtype):
        return ColumnSemantics(ColumnKind.INSTANT, zone=zone_name_or_none(dtype.tz))
    if pd.api.types.is_datetime64_dtype(dtype):
        return ColumnSemantics(ColumnKind.WALL_TIME)
    if pd.api.types.is_timedelta64_dtype(dtype):
        return ColumnSemantics(ColumnKind.DURATION)
    if pd.api.types.is_bool_dtype(dtype):
        return ColumnSemantics(ColumnKind.BOOLEAN)
    if pd.api.types.is_numeric_dtype(dtype):
        return ColumnSemantics(ColumnKind.NUMBER, is_integer=pd.api.types.is_integer_dtype(dtype))
    if isinstance(dtype, pd.StringDtype):
        return ColumnSemantics(ColumnKind.TEXT)
    return ColumnSemantics(ColumnKind.OTHER)


class MyMergeEngine(BaseMergeEngine):
    """Merge engine for MyFramework."""

    column_classifier = my_column_classifier

    def check_import(self) -> None:
        if pd is None:
            raise ImportError("Pandas is not installed.")

    def get_column_names(self, data: Any) -> list[str] | None:
        return [str(name) for name in data.columns]

    def _merge_inner(self, left_data, right_data, left_index: Index, right_index: Index) -> Any:
        return self._join("inner", left_data, right_data, left_index, right_index)

    def _merge_left(self, left_data, right_data, left_index: Index, right_index: Index) -> Any:
        return self._join("left", left_data, right_data, left_index, right_index)

    def _merge_right(self, left_data, right_data, left_index: Index, right_index: Index) -> Any:
        return self._join("right", left_data, right_data, left_index, right_index)

    def _merge_full_outer(self, left_data, right_data, left_index: Index, right_index: Index) -> Any:
        return self._join("outer", left_data, right_data, left_index, right_index)

    def _merge_append(self, left_data, right_data, left_index, right_index) -> Any:
        return pd.concat([left_data, right_data], ignore_index=True)

    def _merge_union(self, left_data, right_data, left_index, right_index) -> Any:
        return self._merge_append(left_data, right_data, left_index, right_index).drop_duplicates()

    def _join(self, how: str, left_data, right_data, left_index, right_index) -> Any:
        left_on = list(left_index.index) if left_index.is_multi_index() else left_index.index[0]
        right_on = list(right_index.index) if right_index.is_multi_index() else right_index.index[0]
        return pd.merge(left_data, right_data, left_on=left_on, right_on=right_on, how=how)
```

An object column needs its values inspected (dates, mixed values); see the pandas classifier `pandas_type_semantics.py` in mloda.

## Test

```python
from datetime import datetime, timezone

import pytest
from mloda.provider import TimeValueError
from mloda.user import Index


def test_merge_engine():
    engine = MyMergeEngine()
    left = pd.DataFrame({"idx": [1, 2], "a": ["x", "y"]})
    right = pd.DataFrame({"idx": [2, 3], "b": ["p", "q"]})
    index = Index(("idx",))

    result = engine.merge_inner(left, right, index, index)
    assert len(result) == 1  # Only idx=2 matches


def test_aware_key_against_naive_key_raises():
    engine = MyMergeEngine()
    left = pd.DataFrame({"ts": [datetime(2024, 1, 1, tzinfo=timezone.utc)]})
    right = pd.DataFrame({"ts": [datetime(2024, 1, 1)]})
    index = Index(("ts",))

    with pytest.raises(TimeValueError):
        engine.merge_inner(left, right, index, index)
```

## Column Classifier

A classifier is a function `(data, column) -> ColumnSemantics | None` (type `ColumnClassifier`). Set the same function as `column_classifier` on the framework, its merge engine and its filter engine (and its mask engine, if it has one); `DtypeExtractionSuite` checks that all of them hold that one function. Import `ColumnClassifier`, `ColumnKind` and `ColumnSemantics` from `mloda.provider`:

```py
from mloda.provider import BaseFilterEngine, ColumnClassifier, ComputeFramework

classifier: ColumnClassifier = my_column_classifier


class MyFramework(ComputeFramework):
    column_classifier = classifier


class MyFilterEngine(BaseFilterEngine):
    column_classifier = classifier
```

`ColumnSemantics(kind, unit=None, zone=None, is_integer=False)` describes one column. `kind` is a `ColumnKind`: `INSTANT` (aware timestamp), `WALL_TIME` (naive timestamp), `DATE`, `TIME_OF_DAY`, `DURATION`, `NUMBER` (never bool), `TEXT`, `BOOLEAN` or `OTHER`. `unit` (a `TimeUnit`: `s`, `ms`, `us`, `ns`) fits instant, wall time, time of day and duration; `zone` only an instant (`None` is an unknown zone); `is_integer` only a number. Return `None` for a column with nothing to classify (a null-typed column); the as-of and filter checks skip it.

With a classifier:

- Equi-joins (inner, left, right, outer): when both keys are temporal, they must agree on timezone awareness, and a date key never meets a timestamp key. Other keys are unaffected.
- As-of joins: the checks in [As-Of Joins](#as-of-joins-opt-in).
- Filters: the bound checks in [07-filter-engine](07-filter-engine.md#column-classifier).

Without one, an as-of join or a filter with a native `datetime` bound raises `TimeValueError`, and equi-joins skip the zone check. A merge or filter engine that still defines the removed `_column_semantics`, `_schema_maybe_temporal` or `provides_column_semantics` raises `TypeError` at class creation.

Full model: upstream
[comparison contract](https://github.com/mloda-ai/mloda/blob/main/docs/docs/in_depth/comparison-contract.md).

## Stateful Connection

For frameworks with connections, use `self.framework_connection`:

```python
class MyStatefulMergeEngine(BaseMergeEngine):
    def _merge_inner(self, left_data, right_data, left_index, right_index):
        conn = self.framework_connection  # Passed from framework
        # Use connection for SQL-based join...
```

## Real Implementations

| File | Description |
|------|-------------|
| [pandas/pandas_merge_engine.py](https://github.com/mloda-ai/mloda/blob/main/mloda_plugins/compute_framework/base_implementations/pandas/pandas_merge_engine.py) | Pandas |
| [polars/polars_merge_engine.py](https://github.com/mloda-ai/mloda/blob/main/mloda_plugins/compute_framework/base_implementations/polars/polars_merge_engine.py) | Polars |
| [duckdb/duckdb_merge_engine.py](https://github.com/mloda-ai/mloda/blob/main/mloda_plugins/compute_framework/base_implementations/duckdb/duckdb_merge_engine.py) | DuckDB |
