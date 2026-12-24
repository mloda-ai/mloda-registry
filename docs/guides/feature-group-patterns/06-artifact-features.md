# Pattern 6: Artifact Features (BaseArtifact)

**What**: Features that persist computed state (fitted parameters, trained models, cached results, embeddings, categorical variables).
**When**: Use when computation is expensive or state must be reused (training vs inference).
**Why**: Avoid refitting scalers/models on each run; ensure consistency between train and predict.
**Where**: Fitted sklearn transformers, trained ML models, expensive API responses, lookup tables.
**How**: Pickle, Joblib, Parquet, JSON, or cloud storage (S3, GCS, Azure Blob).

## Key Characteristic

| Member | Behavior |
|--------|----------|
| `artifact()` | Returns `BaseArtifact` subclass |
| `features.save_artifact` | Set it in `calculate_feature` when training; mloda passes it to `custom_saver()` |
| `cls.load_artifact(features)` | Call it when `features.artifact_to_load` is set |
| `custom_saver()` | Stores the artifact and returns its path, which the run lists in `result.artifacts` |
| `custom_loader()` | Opens the path in `features.artifact_value` |

Pass a run's `artifacts` to a later `session.run(artifacts=...)`, see [Realtime](24-realtime.md#composability).

## Complete Example

```python
from typing import Any
from mloda.provider import FeatureGroup
from mloda.provider import FeatureChainParserMixin, BaseArtifact, FeatureSet
from mloda.user import Feature, Options, FeatureName
import pickle
import uuid
from pathlib import Path

# A real plugin would take this location from an option
ARTIFACT_DIR = Path("artifacts")


class ScalerArtifact(BaseArtifact):
    """Store fitted scaler params (mean, std)."""

    @classmethod
    def custom_saver(cls, features: FeatureSet, artifact: Any) -> str | None:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        path = str(ARTIFACT_DIR / f"scaler_{features.name_of_one_feature}_{uuid.uuid4().hex}.pkl")
        with open(path, "wb") as f:
            pickle.dump(artifact, f)
        return path

    @classmethod
    def custom_loader(cls, features: FeatureSet) -> Any | None:
        # pickle runs code on load, so load only artifacts you trust
        with open(features.artifact_value, "rb") as f:
            return pickle.load(f)


class StandardScaledFeature(FeatureChainParserMixin, FeatureGroup):
    """Standardize: input__standard_scaled → (x - mean) / std."""

    PREFIX_PATTERN = r"^.+__standard_scaled$"

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return ScalerArtifact

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        source = str(feature_name).replace("__standard_scaled", "")
        return {Feature.not_typed(source)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        feature_name = str(features.name_of_one_feature)
        source = feature_name.replace("__standard_scaled", "")
        col = data[source]

        if features.artifact_to_load is not None:
            artifact = cls.load_artifact(features)
            mean, std = artifact["mean"], artifact["std"]
        else:
            mean, std = col.mean(), col.std()
            # mloda passes this to custom_saver
            features.save_artifact = {"mean": mean, "std": std}

        return (col - mean) / std
```

## Test

```python
import pytest
from mloda.provider import ApiDataFG
from mloda.user import PluginCollector, mloda
from mloda.user.pandas import PandasDataFrame


def test_each_run_uses_the_artifact_it_is_given(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ARTIFACT_DIR is relative
    name = "price__standard_scaled"

    def prices(*values):
        return {"Prices": {"price": list(values)}}

    session = mloda.prepare(
        [name],
        compute_frameworks=[PandasDataFrame],
        api_data=prices(0),
        plugin_collector=PluginCollector.enabled_feature_groups({StandardScaledFeature, ApiDataFG}),
    )

    first = session.run(api_data=prices(10, 20, 30))
    assert list(first[0][name]) == [-1, 0, 1]
    second = session.run(api_data=prices(100, 200, 300))

    assert list(session.run(api_data=prices(40), artifacts=first.artifacts)[0][name]) == [2.0]
    assert list(session.run(api_data=prices(40), artifacts=second.artifacts)[0][name]) == [-1.6]
    with pytest.raises(FileNotFoundError):
        session.run(api_data=prices(40), artifacts={name: "no/such/file.pkl"})
```

## Real Implementations

| File | Description |
|------|-------------|
| [sklearn_artifact.py](https://github.com/mloda-ai/mloda/blob/main/mloda_plugins/feature_group/experimental/sklearn/sklearn_artifact.py) | sklearn model artifact |
| [forecasting_artifact.py](https://github.com/mloda-ai/mloda/blob/main/mloda_plugins/feature_group/experimental/forecasting/forecasting_artifact.py) | Forecasting model artifact |

## Combines With

- **Chained** (Pattern 3): `price__standard_scaled`
- **Multi-output** (Pattern 5): Fitted encoder producing multiple columns
- **Index** (Pattern 7): Time-based model checkpoints
