# Domain

How to use domains to match features with specific FeatureGroups.

**What**: A filter mechanism to match features with their corresponding FeatureGroups.
**When**: Multiple FeatureGroups could handle the same feature name.
**Why**: Disambiguate feature-to-FeatureGroup matching; separate business/logical contexts.
**Where**: Different data sources for same feature, testing vs production, business domains.

## How It Works

- A feature with a domain only matches FeatureGroups with the same domain
- A feature without a domain can match any FeatureGroup
- FeatureGroups default to `"default_domain"` if not overridden

## Setting Domains

On features:

```python
from mloda.user import Feature

Feature("Revenue", domain="Sales")
```

On FeatureGroups:

```python
from mloda.user import Domain
from mloda.provider import FeatureGroup


class SalesRevenueGroup(FeatureGroup):
    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("Sales")
```

## Domain Propagation

When a feature depends on others via `input_features()`, the parent's domain propagates automatically to children. Override with an explicit domain.

| Child Definition | Parent Domain | Result |
|------------------|---------------|--------|
| `"child"` (string) | `"Sales"` | Inherits "Sales" |
| `Feature("child")` | `"Sales"` | Inherits "Sales" |
| `Feature("child", domain="Finance")` | `"Sales"` | Keeps "Finance" |
| Any | None | No domain |

### Cross-Domain Dependency

```python
class SalesRevenueGroup(FeatureGroup):
    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("Sales")

    def input_features(self, options, feature_name):
        return {
            "base_amount",  # Inherits "Sales"
            Feature("exchange_rate", domain="Finance"),  # Uses "Finance"
        }
```

### Same Intermediate Name in Two Groups

Two cleaning groups can both compute `clean_name` when each has its own domain. The domain also reaches their raw inputs, while source groups such as `CsvFG` serve `default_domain`, so set `domain="default_domain"` on each raw input and pin it to its file:

```python
from mloda.user import DataAccessCollection, PluginCollector, mloda
from mloda.user.pandas import PandasDataFrame
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG


class CleanCityName(FeatureGroup):
    SOURCE = "cities"

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("city")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"clean_name"}

    def input_features(self, options, feature_name):
        return {Feature("name", domain="default_domain", options={"data_access_handle": self.SOURCE})}

    @classmethod
    def calculate_feature(cls, data, features):
        data["clean_name"] = data["name"].str.title()
        return data


class CleanCountryName(CleanCityName):
    SOURCE = "countries"

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("country")


def test_two_groups_share_an_intermediate_name(tmp_path):
    (tmp_path / "cities.csv").write_text("name\nberlin\n", encoding="utf-8")
    (tmp_path / "countries.csv").write_text("name\ngermany\n", encoding="utf-8")
    files = {"cities": str(tmp_path / "cities.csv"), "countries": str(tmp_path / "countries.csv")}
    result = mloda.run_all(
        [Feature("clean_name", domain="city"), Feature("clean_name", domain="country")],
        compute_frameworks=[PandasDataFrame],
        data_access_collection=DataAccessCollection(files=files),
        plugin_collector=PluginCollector.enabled_feature_groups({CsvFG, CleanCityName, CleanCountryName}),
    )
    assert sorted(frame["clean_name"][0] for frame in result) == ["Berlin", "Germany"]
```

A domain separates the features, not the columns: do not join the two groups and read `clean_name`, see [Columns Both Sides Return](08-links-joins.md#columns-both-sides-return).

### Test Isolation

```python
# In test code: all children inherit "Test" and use mock implementations
Feature("ProcessPayment", domain="Test")
```

## Troubleshooting

**"Multiple feature groups found"**: Child feature has no domain and matches multiple FeatureGroups. Set domain on the parent feature or explicitly on the child.

**Unexpected FeatureGroup resolution**: Child inherited parent's domain but you wanted a different one. Set explicit domain: `Feature("child", domain="CorrectDomain")`.

**"CsvFG (domain): declares domain 'default_domain', but the run requested ..."**: A raw input inherited its consumer's domain. Set `domain="default_domain"` on it.

**Domain not propagating**: Parent feature doesn't have a domain set. Ensure the top-level feature has an explicit domain.

## Full Documentation

See [Domain](https://mloda-ai.github.io/mloda/in_depth/domain/) for detailed patterns and best practices.
