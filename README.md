[![CI](https://github.com/mloda-ai/mloda-registry/actions/workflows/ci.yaml/badge.svg)](https://github.com/mloda-ai/mloda-registry/actions/workflows/ci.yaml)
[![PyPI](https://img.shields.io/pypi/v/mloda-community.svg)](https://pypi.org/project/mloda-community/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![mloda](https://img.shields.io/badge/built%20with-mloda-blue.svg)](https://github.com/mloda-ai/mloda)

# mloda-registry

Community plugins, registry tooling, and development guides for [mloda](https://github.com/mloda-ai/mloda).

> **New to mloda?** Visit [mloda.ai](https://mloda.ai) for business context or the [core repository](https://github.com/mloda-ai/mloda) for technical details.

## Quick start

```bash
pip install mloda-community pandas
```

```python
from mloda.user import Feature, PluginLoader, mloda

PluginLoader.all()  # discover installed plugins

result = mloda.run_all(
    [Feature("name__upper"), Feature("name__length")],
    compute_frameworks=["PandasDataFrame"],
    api_data={"orders": {"name": ["alice", "bob"]}},
)
print(result[0])
#   name__upper  name__length
# 0       ALICE             5
# 1         BOB             3
```

Plugins are requested by feature name (usually `{column}__{operation}`) and run on PyArrow, Pandas, Polars lazy, DuckDB, SQLite, and Python dict, each backend checked against a shared [reference](docs/guides/data-operation-patterns/03-reference-implementation.md) (a pure Python reference per operation). Some operations have no backend, or only some subtypes, on some frameworks (EMA has none on PyArrow, DuckDB or SQLite; SQLite string ops lack `upper`, `lower` and `reverse`); per-operation coverage is in the [framework support matrix](docs/guides/data-operation-patterns/framework-support-matrix.md). Swap `compute_frameworks` between `PyArrowTable`, `PandasDataFrame`, `PolarsLazyDataFrame`, and `PythonDictFramework` as-is; `DuckDBFramework` and `SqliteFramework` also need a connection passed via `data_access_collection` ([stateful connections](docs/guides/compute-framework-patterns/03-stateful-connection.md)). See [Use an existing plugin](docs/guides/01-use-existing-plugin.md) for streaming, realtime, and column ordering.

## Upgrading

Upgrading with pip from a `mloda-community` release that still shipped the plugin code inside the bundle deletes the plugins' files, and `pip check` reports nothing (`uv` is not affected). After upgrading, reinstall with the extras you use; an extender left out of the command stays deleted:

```bash
pip install --force-reinstall "mloda-community[otel]"
```

With an older `mloda-community` still installed alongside `mloda-enterprise`, `mloda-testing[binary-model]` or anything else that depends on the mixin, uninstalling or pip-upgrading `mloda-community` can delete the binary-model mixin's files; fix it with `pip install --force-reinstall mloda-community-binary-model`.

If you installed one of the old standalone 0.2.7 example packages (`mloda-community-example-b`, `mloda-community-compute-frameworks-example`, `mloda-community-extenders-example`, `mloda-enterprise-example`, `mloda-enterprise-compute-frameworks-example`, `mloda-enterprise-extenders-example`), uninstall it; it shares files with the old bundles, so a pip upgrade of the bundle deletes them and leaves it broken.

Keep `mloda-community`, `mloda-enterprise` and any plugin installed on its own at the same version, and upgrade them together. The bundle pins the packages it owns exactly, so upgrading one alone leaves a version conflict that pip reports without stopping the install.

The OTel and OpenLineage extenders now ship only through `mloda-community[otel]` / `[openlineage]` / `[all]`, or their own distributions: a bare `mloda-community` install contains neither, even if `opentelemetry-api` or `openlineage-python` is already installed.

## Plugins

`mloda-community` installs all plugins below in one go. Each also ships as its own distribution for a minimal install, with the backend as an extra (`pip install "mloda-community-ema[pandas]"`); the bundle pins each one to its own version, so its files come from exactly one installed distribution.

| Plugin | Feature name | Guide |
|--------|--------------|-------|
| `mloda-community-aggregation` | `{col}__{agg}_agg` (sum, avg, count, min, max, std, median, ...; one row per group) | [aggregation](docs/guides/data-operation-patterns/framework-support-matrix.md#aggregation) |
| `mloda-community-window-aggregation` | `{col}__{agg}_window` (partitioned aggregate broadcast per row) | [window aggregation](docs/guides/data-operation-patterns/06-window-aggregation.md) |
| `mloda-community-scalar-aggregate` | `{col}__{agg}_scalar` (global aggregate broadcast per row) | [scalar and frame aggregate](docs/guides/data-operation-patterns/08-scalar-and-frame-aggregate.md) |
| `mloda-community-frame-aggregate` | `{col}__sum_rolling_3`, `{col}__cumsum`, `{col}__expanding_avg`, `{col}__avg_7_day_window` | [scalar and frame aggregate](docs/guides/data-operation-patterns/08-scalar-and-frame-aggregate.md) |
| `mloda-community-scalar-arithmetic` | `{col}__{op}_constant` (add, subtract, multiply, divide by a constant) | [scalar and frame aggregate](docs/guides/data-operation-patterns/08-scalar-and-frame-aggregate.md) |
| `mloda-community-point-arithmetic` | `{a}&{b}__{op}_point` (element-wise two-column arithmetic) | [scalar and frame aggregate](docs/guides/data-operation-patterns/08-scalar-and-frame-aggregate.md) |
| `mloda-community-rank` | `{col}__{rank_type}_ranked` (row_number, rank, dense_rank, percent_rank, ntile_N, top_N, bottom_N) | [percentile, rank, offset](docs/guides/data-operation-patterns/07-percentile-rank-offset.md) |
| `mloda-community-offset` | `{col}__lag_1_offset` (lag_N, lead_N, diff_N, pct_change_N, first_value, last_value) | [percentile, rank, offset](docs/guides/data-operation-patterns/07-percentile-rank-offset.md) |
| `mloda-community-percentile` | `{col}__p95_percentile` | [percentile, rank, offset](docs/guides/data-operation-patterns/07-percentile-rank-offset.md) |
| `mloda-community-binning` | `{col}__bin_5`, `{col}__qbin_10` (equal-width, quantile) | [binning](docs/guides/data-operation-patterns/05-binning.md) |
| `mloda-community-datetime` | `{col}__year`, `{col}__dayofweek`, ... | [datetime](docs/guides/data-operation-patterns/framework-support-matrix.md#datetime) |
| `mloda-community-string` | `{col}__upper`, `{col}__lower`, `{col}__trim`, `{col}__length`, `{col}__reverse` | [string operations](docs/guides/data-operation-patterns/09-string-operations.md) |
| `mloda-community-time-bucketization` | `{col}__floor_1_day`, `{col}__ceil_15_minute`, `{col}__round_5_minute` | [time bucketization](docs/guides/data-operation-patterns/11-time-bucketization.md) |
| `mloda-community-ffill` | `{col}__ffill` (forward fill across time gaps, per partition) | [forward fill](docs/guides/data-operation-patterns/12-ffill-by-time.md) |
| `mloda-community-ema` | `{col}__ema_10` (exponential moving average, per partition) | [EMA](docs/guides/data-operation-patterns/13-ema.md) |
| `mloda-community-sessionization` | `{ts}__sessionize_30_minute` (gap-threshold session id) | [sessionization](docs/guides/data-operation-patterns/15-sessionization.md) |
| `mloda-community-lookup` | `{col}__lookup` (replace keys with mapped values, with an `on_unmatched` policy) | [key lookup](docs/guides/data-operation-patterns/17-lookup.md) |
| `mloda-community-resample` | `{col}__resample_1_hour_mean` (events onto a regular time grid) | [resample](docs/guides/data-operation-patterns/14-resample.md) |

Options such as `partition_by` and `order_by`, plus the shared contracts, are in the [data operation patterns](docs/guides/data-operation-patterns/index.md). Also published: `mloda-community-data-operations` (the shared base classes), `mloda-community-binary-model` (the mixin for binary-backed FeatureGroups) and the example packages `mloda-community-example` and `mloda-community-example-a`. `config/packages.toml` is the source of truth for the package list.

## PyPI packages

| Package | Description | License | Install |
|---------|-------------|---------|---------|
| `mloda-community` | All community plugins (bundle) | Apache 2.0 | `pip install mloda-community` (add `[otel]`, `[openlineage]`, `[german-ledger]` or `[eforms]` (the experimental german-ledger and eforms packages), or `[all]` for all four) |
| `mloda-community-<plugin>` | One plugin from the table above | Apache 2.0 | `pip install "mloda-community-rank[pandas]"` |
| `mloda-registry` | Plugin discovery and search | Apache 2.0 | `pip install mloda-registry` |
| `mloda-testing` | Test utilities for plugin development | Apache 2.0 (its `[binary-model]` extra installs pyarrow and the `mloda-community-binary-model` mixin package, nothing from enterprise) | `pip install mloda-testing` (the extender test bases need the `[pyarrow]` extra and skip without it; the data-operation kit imports without it and only its Arrow parts, reference comparisons and Arrow-only tests, skip) |
| `mloda-enterprise` | All enterprise plugins (bundle) | [Source-available](mloda/enterprise/LICENSE) ([Get license](https://mloda.ai/enterprise)) | `pip install mloda-enterprise` (add `[ed25519]` for the Ed25519 manifest signer and the license token module, `[otel]` for the OTel audit log sink, `[openlineage]` for the lineage facets extender, `[anonymizer]` for the anonymizer wheel and pyarrow) ([quick start](mloda/enterprise/README.md)) |

> **Note:** Only `mloda/enterprise/`, its PyPI packages and the binary wheels they use need a license agreement, and only for production use; installing, developing and testing against them is free (see [mloda/enterprise/LICENSE](mloda/enterprise/LICENSE)). Everything else in this repository is Apache 2.0 (see [LICENSE](LICENSE)), except the third-party material listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

`mloda-community-otel`, `mloda-community-openlineage` and the experimental `mloda-community-german-ledger` and `mloda-community-eforms` ship only through `mloda-community[otel]` / `[openlineage]` / `[german-ledger]` / `[eforms]` / `[all]`, or their own distributions; a bare `mloda-community` install contains none of the four. Each extender extra pulls in the extender's own distribution, which hard-depends on its third-party package (`opentelemetry-api`, `openlineage-python`). If that dependency is missing or broken anyway, PluginLoader skips the entry point with a WARNING instead of failing the rest of the bundle's entry-point loading; importing `OtelExtender` or `OpenLineageExtender` from the package still raises `ModuleNotFoundError`. german-ledger's and eforms' packages and manifests need `pyarrow`; without it PluginLoader skips their entry points with a WARNING, and importing either package raises `ModuleNotFoundError`.

`cryptography`, behind `[ed25519]`, behaves differently: the audit extender still loads without it, and only constructing `Ed25519Signer` raises `ImportError`. `opentelemetry-api`, behind `mloda-enterprise[otel]`, behaves the same way: only constructing `OtelLogAuditSink` raises `ImportError`. The license token module (`mloda.enterprise.licensing.license_token`) has no entry points and requires `[ed25519]` on import.

`mloda-community-openlineage`, behind `mloda-enterprise[openlineage]`, is what the lineage facets extender (`mloda-enterprise-lineage`) builds on; without the extra, or with a community OpenLineage of another major.minor, its entry point registers nothing.

## Guides

[`docs/guides/`](docs/guides/index.md) covers the whole plugin journey: using and discovering plugins, creating FeatureGroups in-project or as a package, sharing with a team or the community, and the advanced ComputeFramework and Extender plugins. Pattern references: [feature groups](docs/guides/feature-group-patterns/index.md), [compute frameworks](docs/guides/compute-framework-patterns/index.md), [data operations](docs/guides/data-operation-patterns/index.md).

## Development

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # once
uv venv
source .venv/bin/activate
uv sync --all-packages --extra dev
tox                                               # the gate: pytest, ruff, mypy --strict, bandit
```

Use `uv run tox` instead of `tox` after changing dependencies. Per-package envs (`tox -e registry`, `tox -e testing`, ...) and `tox -e lint-docs` are listed in `tox.ini`.

Every package `pyproject.toml` is generated (the root one only partly, see packaging): edit `config/shared.toml` or `config/packages.toml`, then run `python scripts/generate_pyproject.py`. Maintainer docs: [packaging](docs/packaging.md), [releasing](docs/releasing.md).

## Contributing

New plugins, plugin improvements, guide fixes, and registry tooling fixes are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) for the PR workflow and code style; scaffold a standalone plugin with the [mloda-plugin-template](https://github.com/mloda-ai/mloda-plugin-template).

- [Open an issue](https://github.com/mloda-ai/mloda-registry/issues/new/choose) for bugs and feature requests
- Looking for a first task? Browse [`good first issue`](https://github.com/mloda-ai/mloda-registry/labels/good%20first%20issue) and [`help wanted`](https://github.com/mloda-ai/mloda-registry/labels/help%20wanted)
- [Code of Conduct](CODE_OF_CONDUCT.md) and [Security policy](SECURITY.md)

## Related repositories

- **[mloda](https://github.com/mloda-ai/mloda)**: the core library. Declare what data you need, not how to get it; mloda resolves features, dependencies, and compute frameworks.
- **[mloda-plugin-template](https://github.com/mloda-ai/mloda-plugin-template)**: GitHub template for standalone FeatureGroup, ComputeFramework, and Extender packages.
