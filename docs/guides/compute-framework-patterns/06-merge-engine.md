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

Base hooks raise `ValueError` until overridden. The public methods and `merge()` run the checks, then the hook. Do not override a public method: `merge()` raises `TypeError`. A direct `engine.merge_inner(...)` call stays valid.

Override `get_column_names(data)`; the base returns `None`, which skips some as-of checks.

## As-Of Joins (Opt-In)

Implement `_merge_asof()` only for point-in-time joins. It also takes `asof_config: AsOfJoinConfig`:

```py
def _merge_asof(
    self, left_data, right_data, left_index: Index, right_index: Index, asof_config: AsOfJoinConfig
) -> Any: ...
```

`merge_asof()` validates before the hook (`validate_asof_time_columns()` returns `(left_data, right_data, asof_config)`); the hook must not validate again.

- Time columns must be one kind of `INSTANT`, `WALL_TIME`, `DATE`, `DURATION` or `NUMBER`; others raise `TimeValueError`. `TEXT` is never ordered, even as ISO-8601; `coerce_time_columns=True` parses it (`_coerce_asof_time_column()`).
- Tolerance: a `timedelta` on temporal columns, a number on number columns.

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

Object columns need value inspection; see mloda's `pandas_type_semantics.py`.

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

A classifier is a function `(data, column) -> ColumnSemantics | None` (`ColumnClassifier`). Set the same one as `column_classifier` on the framework and its engines:

```py
from mloda.provider import BaseFilterEngine, ColumnClassifier, ComputeFramework

classifier: ColumnClassifier = my_column_classifier


class MyFramework(ComputeFramework):
    column_classifier = classifier


class MyFilterEngine(BaseFilterEngine):
    column_classifier = classifier
```

`ColumnSemantics(kind, unit=None, zone=None, is_integer=False)`; `kind` is a `ColumnKind` (`INSTANT`, `WALL_TIME`, `DATE`, `TIME_OF_DAY`, `DURATION`, `NUMBER`, `TEXT`, `BOOLEAN`, `OTHER`). Return `None` when there is nothing to classify.

With a classifier, temporal equi-join keys must agree on timezone awareness, and the as-of and [filter](07-filter-engine.md#column-classifier) checks run. Without one, an as-of join or a `datetime` filter bound raises `TimeValueError`, and equi-joins skip the zone check. The removed `_column_semantics`, `_schema_maybe_temporal` and `provides_column_semantics` raise `TypeError`.

Full model: [comparison contract](https://github.com/mloda-ai/mloda/blob/main/docs/docs/in_depth/comparison-contract.md).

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
