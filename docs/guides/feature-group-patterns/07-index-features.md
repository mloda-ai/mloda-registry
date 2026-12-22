# Pattern 7: Index Features (Index Columns)

**What**: Features that require specific columns for ordering, grouping, or joining.
**When**: Time series operations, group-by aggregations, window functions, join operations.
**Why**: Many computations need data ordered or grouped by specific columns.
**Where**: Rolling aggregations, lag/lead features, time windows, grouped calculations.
**How**: Return `List[Index]` from `index_columns()` method.

## Complete Example

```python
from typing import Any
from mloda.provider import FeatureGroup
from mloda.provider import FeatureChainParserMixin, FeatureSet
from mloda.user import Feature, Options, FeatureName, Index
import re


class LagFeature(FeatureChainParserMixin, FeatureGroup):
    """Lag feature: input__lag_N → previous N rows."""

    PREFIX_PATTERN = r"^.+__lag_(\d+)$"
    MIN_IN_FEATURES = 1
    MAX_IN_FEATURES = 1

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("timestamp",))]

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        source = str(feature_name).rsplit("__lag_", 1)[0]
        return {Feature.not_typed(source), Feature.not_typed("timestamp")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        feature_name = str(features.name_of_one_feature)
        match = re.match(cls.PREFIX_PATTERN, feature_name)
        lag_n = int(match.group(1))
        source = feature_name.rsplit("__lag_", 1)[0]
        return data[source].shift(lag_n)
```

## Test

```python
import pandas as pd
from mloda.user import FeatureName, Index


def test_lag_feature():
    assert LagFeature.index_columns() is not None
    assert Index(("timestamp",)) in LagFeature.index_columns()

    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=5), "price": [10, 20, 30, 40, 50]})

    class MockFeatures:
        name_of_one_feature = FeatureName("price__lag_1")

    result = LagFeature.calculate_feature(df, MockFeatures())
    assert list(result[1:]) == [10.0, 20.0, 30.0, 40.0]
```

The community data operations declare their `partition_by`, `order_by`, `time_column` and mask columns as input features, so a column-selective source group serves them.

## Index Types

```python
Index(("user_id",))  # single column
Index(("user_id", "date"))  # composite key
```

`index_columns()` may return several indexes (e.g. a primary and a foreign key); an `_on` link picks one by position.

## Real Implementations

| File | Description |
|------|-------------|
| [time_window/base.py](https://github.com/mloda-ai/mloda/blob/main/mloda_plugins/feature_group/experimental/time_window/base.py) | Time window aggregations |
| [aggregated_feature_group/base.py](https://github.com/mloda-ai/mloda/blob/main/mloda_plugins/feature_group/experimental/aggregated_feature_group/base.py) | Group-by aggregations |

## Indexes as Join Keys

A link built with `JoinSpec` names its keys itself and needs no `index_columns()`. Both sides of an `_on` link must define `index_columns()`; `left_index` / `right_index` pick which index to join on. See [Using _on Methods](08-links-joins.md#using-_on-methods-convenience).

## Combines With

- **Chained** (Pattern 3): `price__rolling_mean_7d`
- **Artifact** (Pattern 6): Time-based model checkpoints
- **Framework-specific** (Pattern 9): Pandas-only window functions
- **Links and Joins** (Pattern 8): For joining feature groups using indexes, see [Pattern 8: Links and Joins](08-links-joins.md)
