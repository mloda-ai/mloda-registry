# Pattern 30: Table Pipelines (CSVs to an Output Table)

**What**: Read several CSVs, clean each one, join them, and return one output table.
**When**: Batch jobs whose steps have fixed input and output columns.
**Why**: Each cleaning rule is its own group, and all joins are declared in one place.
**Where**: Reference tables, reports, small ETL jobs.
**How**: One reader subclass and one cleaning group per file, `JoinSpec` links, one output group.

## Complete Example

```python
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from mloda.provider import FeatureGroup, FeatureSet
from mloda.user import Feature, FeatureName, JoinSpec, Link, Options, PluginCollector, mloda
from mloda.user.pandas import PandasDataFrame
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG

folder = Path(tempfile.mkdtemp())
CUSTOMERS, ORDERS = str(folder / "customers.csv"), str(folder / "orders.csv")
Path(CUSTOMERS).write_text("customer_id,name\n1, Ada\n1, Ada\n2,Bob\n", encoding="utf-8")
Path(ORDERS).write_text("order_id,customer_id,amount\n10,1,5\n11,2,7\n12,1,9\n", encoding="utf-8")


class CustomersCsv(CsvFG):
    """Reads customers.csv."""


class OrdersCsv(CsvFG):
    """Reads orders.csv."""


def clean_customers(df: Any) -> Any:
    df = df.drop_duplicates("customer_id")
    return pd.DataFrame({"customer_key": df["customer_id"], "customer_name": df["name"].str.strip()})


def clean_orders(df: Any) -> Any:
    return pd.DataFrame({"order_customer": df["customer_id"], "order_amount": df["amount"]})


def build_report(df: Any) -> Any:
    return pd.DataFrame({"report_customer": df["customer_name"], "report_amount": df["order_amount"]})


class CustomersClean(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"customer_key", "customer_name"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, options={"CustomersCsv": CUSTOMERS}) for name in ("customer_id", "name")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return clean_customers(data)


class OrdersClean(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"order_customer", "order_amount"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, options={"OrdersCsv": ORDERS}) for name in ("customer_id", "amount")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return clean_orders(data)


class Report(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"report_customer", "report_amount"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("customer_name"), Feature("order_amount")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return build_report(data)


def run_report(orders: type[FeatureGroup], customers: type[FeatureGroup], report: type[FeatureGroup]) -> Any:
    result = mloda.run_all(
        ["report_customer", "report_amount"],
        compute_frameworks=[PandasDataFrame],
        links={Link.left(JoinSpec(orders, "order_customer"), JoinSpec(customers, "customer_key"))},
        plugin_collector=PluginCollector.enabled_feature_groups({CustomersCsv, OrdersCsv, orders, customers, report}),
    )
    assert len(result) == 1  # one output table, one frame
    return sorted(zip(result[0]["report_customer"], result[0]["report_amount"]))


expected = [("Ada", 5), ("Ada", 9), ("Bob", 7)]
assert run_report(OrdersClean, CustomersClean, Report) == expected
```

Each further file adds a reader subclass, a cleaning group and a link.

- **No `index_columns()`**: the links name their keys with `JoinSpec` (see [Links and Joins](08-links-joins.md)).
- **One `CsvFG` subclass per file**: joined files usually share a header such as `customer_id`. When two cleaning groups read it through plain `CsvFG`, the run returns one frame per output column, or fails with a `ValueError` about a conflicting `CsvFG` option if a cleaning group keeps the header as its output name. Point each feature by the subclass name; with several subclasses loaded, `{"CsvFG": path}` is ambiguous.
- **`replaces_rows()`**: a group that drops or deduplicates rows, or returns its own table instead of adding columns to `data`, declares it (see [Returning Other Rows](12-calculate-feature.md#returning-other-rows-replaces_rows)).

## Recipe: a Base Class for Table Groups

With many such groups, a small base class in your project replaces the repeated methods. It is not part of mloda.

```python
from typing import ClassVar


class TableGroup(FeatureGroup):
    """A group with fixed columns that returns its own table."""

    INPUTS: ClassVar[tuple[str, ...]] = ()
    OUTPUTS: ClassVar[tuple[str, ...]] = ()
    CSV: ClassVar[tuple[type[CsvFG], str] | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        for names in (cls.INPUTS, cls.OUTPUTS):
            if not names or isinstance(names, str):  # ("name") without a comma is a string
                raise TypeError(f"{cls.__name__} must declare INPUTS and OUTPUTS as tuples of names.")
        super().__init_subclass__(**kwargs)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(cls.OUTPUTS)

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        source = {self.CSV[0].get_class_name(): self.CSV[1]} if self.CSV else {}
        return {Feature(name, options=dict(source)) for name in self.INPUTS}


class CustomersTable(TableGroup):
    CSV = (CustomersCsv, CUSTOMERS)
    INPUTS = ("customer_id", "name")
    OUTPUTS = ("customer_key", "customer_name")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return clean_customers(data)


class OrdersTable(TableGroup):
    CSV = (OrdersCsv, ORDERS)
    INPUTS = ("customer_id", "amount")
    OUTPUTS = ("order_customer", "order_amount")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return clean_orders(data)


class ReportTable(TableGroup):
    INPUTS = ("customer_name", "order_amount")
    OUTPUTS = ("report_customer", "report_amount")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return build_report(data)


assert run_report(OrdersTable, CustomersTable, ReportTable) == expected
```

Keep a plain `FeatureGroup` when inputs or outputs depend on options or on the feature name.

## Test

The cleaning rules are plain functions, so test them directly:

```python
import pytest


def test_clean_customers_drops_duplicates():
    raw = pd.DataFrame({"customer_id": [1, 1], "name": [" Ada", " Ada"]})
    assert clean_customers(raw)["customer_name"].tolist() == ["Ada"]


@pytest.mark.parametrize("columns", [{"INPUTS": ("x",)}, {"OUTPUTS": ("y",)}, {"INPUTS": ("x"), "OUTPUTS": ("y",)}])
def test_table_group_requires_inputs_and_outputs(columns):
    with pytest.raises(TypeError, match="must declare INPUTS and OUTPUTS"):
        type("Incomplete", (TableGroup,), columns)
```

## Combines With

- **Links and Joins** (Pattern 8): join types, as-of joins, self-joins
- **Source FeatureGroups** ([guide 27](27-input-data-readers.md)): other file formats and databases
