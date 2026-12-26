# Known Divergences

Authoritative list of cases where a framework would, without intervention, produce a different result from the reference on realistic inputs. For each one, this page records the mitigation and how to detect a regression.

**What**: Every audited case where a framework's native operator diverges from the operation's reference.
**When**: Read this before adding a new data-operation implementation, a new framework, or changing null or tie-breaking behavior in an existing one.
**Why**: Divergences of this kind are the most dangerous class of bug: the feature resolves, the pipeline succeeds, the output is silently wrong. Keeping a single list prevents that category from growing unnoticed.
**Where**: Audit of the data operations under `mloda/community/feature_groups/data_operations/`.
**How**: Each entry records the divergence, the mitigation, and the test (or `supported` / `accepts` exclusion on the Implementation) that keeps it from silently regressing. Every entry also carries a machine-checked block (see [When to add to this page](#when-to-add-to-this-page)) so a `tox` test can verify the cited regression test still exists.

---

## Categories of divergence

Divergences fall into four kinds, each with its own mitigation.

| Kind | Example | Mitigation |
|---|---|---|
| Implementation fix | Polars `sum()` returns `0` for an all-null group; the reference returns `null`. | The framework implementation detects the edge case and returns the reference's result. |
| Excluded op | SQLite `UPPER`/`LOWER` are ASCII-only; `REVERSE` has no native function. | `SqliteStringOps.supported` makes the group refuse to resolve the feature; the suite reads that declaration and skips the corresponding tests. See [Supported ops](04-supported-ops.md). |
| Accepted tolerance | Float accumulation order differs between columnar reductions and SQL window functions. | Cross-framework comparison uses `pytest.approx(rel=1e-6)` when the test flips `use_approx=True`. |
| Collision-free helper naming | Row-preserving implementations tag rows with helper columns (to restore input order after a reordering window function). A user column with the same name would collide silently. | Every backend picks a collision-free helper name at runtime, so any user column name is accepted. The SQL backends (DuckDB, SQLite) use `pick_helper_column_name`; the pandas/polars/pyarrow backends use `unique_helper_name` (`helper_columns.py`). |

`sum` and `mean` over a null-typed (all-None) source return int64 on PyArrow, object on pandas and Null on Polars instead of the reference's float64; the values are correct, and the type is not pinned because `DataType` has no null member.

An entry is added here only after a cross-framework test or an explicit audit has confirmed the divergence.

---

## Entries

### Polars `sum()` on an all-null group returns `0`

<!-- machine-checked
operation: aggregation, scalar_aggregate, window_aggregation, frame_aggregate
framework: polars_lazy
condition: sum() on an all-null group returns 0 instead of the reference's null
mitigation_location:
- mloda/community/feature_groups/data_operations/aggregation/polars_lazy_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/polars_lazy_scalar_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/polars_lazy_window_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/polars_lazy_frame_aggregate.py
regression_test:
- mloda/testing/feature_groups/data_operations/aggregation/aggregation.py::AggregationTestBase::test_all_null_column_per_group
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_cross_framework_time_window_with_mask
-->

- **Operations**: `aggregation`, `scalar_aggregate`, `window_aggregation`, `frame_aggregate`.
- **Where it lives**: `mloda/community/feature_groups/data_operations/aggregation/polars_lazy_aggregation.py`, `.../row_preserving/scalar_aggregate/polars_lazy_scalar_aggregate.py`, `.../row_preserving/window_aggregation/polars_lazy_window_aggregation.py`, `.../row_preserving/frame_aggregate/polars_lazy_frame_aggregate.py`.
- **Reference behavior**: the reference returns `null` when every input value in the group is null (PyArrow's `pc.sum` does too).
- **Native Polars behavior**: `pl.col(...).sum()` returns `0` for the same input; `rolling_sum_by` likewise returns `0` for an all-null window.
- **Mitigation kind**: Implementation fix.
- **How**: The Polars implementation wraps the `sum` expression with `pl.when(count > 0).then(sum).otherwise(None)`, so an all-null group maps back to `null`. The frame aggregate time window applies the same guard using a rolling non-null count.
- **Regression signal**: The canonical 12-row fixture has a `score` column that is all-null. `test_all_null_column_per_group[sum]` in `mloda/testing/feature_groups/data_operations/aggregation/aggregation.py` asserts `score__sum_agg` is all-null per region, and fails if this correction is removed. The `fully_masked_window` case of `test_cross_framework_time_window_with_mask` in `mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py` asserts a fully masked time window sums to null, not 0.

### Polars `rank()` returns null for null inputs

<!-- machine-checked
operation: rank
framework: polars_lazy
condition: rank() propagates null instead of assigning a nulls-last integer rank
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/rank/polars_lazy_rank.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py::RankTestBase::test_row_number_ranked
- mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py::RankTestBase::test_rank_ranked
- mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py::RankTestBase::test_dense_rank_ranked
- mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py::RankTestBase::test_percent_rank_ranked
-->

- **Operations**: `rank` (all rank types: `row_number`, `rank`, `dense_rank`, `percent_rank`, `ntile_N`, `top_N`, `bottom_N`).
- **Where it lives**: `mloda/community/feature_groups/data_operations/row_preserving/rank/polars_lazy_rank.py`.
- **Reference behavior**: PyArrow and every SQL engine assign null rows a real integer rank at the end of the ordering (nulls-last).
- **Native Polars behavior**: `pl.col(x).rank(...)` propagates nulls: null rows get `null` rank.
- **Mitigation kind**: Implementation fix.
- **How**: An internal `_NULL_FLAG_COL` helper counts nulls per partition; null rows are assigned `non_null_count + k` where `k` depends on the rank method. See `_row_number_nulls_last` and the `rank_type` branches in `polars_lazy_rank.py`.
- **Regression signal**: Group B in the canonical fixture has `value_int = [None, 50, 30, 60]`. Tests like `test_row_number_ranked`, `test_rank_ranked`, `test_dense_rank_ranked`, `test_percent_rank_ranked` in `mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py` assert the null row receives the last rank integer, not a null.

### Mode tie-breaking by first occurrence

<!-- machine-checked
operation: aggregation, window_aggregation
framework: polars_lazy, pandas, duckdb
condition: native mode() breaks ties differently from the reference's first-occurrence rule
mitigation_location:
- mloda/community/feature_groups/data_operations/polars_mode_helpers.py
- mloda/community/feature_groups/data_operations/pandas_helpers.py
- mloda/community/feature_groups/data_operations/duckdb_helpers.py
regression_test:
- mloda/testing/feature_groups/data_operations/aggregation/aggregation.py::AggregationTestBase::test_cross_framework_agg
- mloda/testing/feature_groups/data_operations/row_preserving/window_aggregation/window_aggregation.py::WindowAggregationTestBase::test_cross_framework
-->

- **Operations**: `aggregation` (`mode` agg type), `window_aggregation` (`mode` agg type).
- **Where it lives**: `mloda/community/feature_groups/data_operations/polars_mode_helpers.py` (shared Polars Lazy helpers used by both `polars_lazy_aggregation.py` and `polars_lazy_window_aggregation.py`); Pandas uses the vectorized `compute_mode_winners` helper in `pandas_helpers.py`.
- **Reference behavior**: `aggregation_helpers.mode` (shared by the aggregation, window_aggregation, frame_aggregate and scalar_aggregate references) breaks ties by first occurrence in the input ordering. This is the reference's own convention, not `pc.mode`'s, which returns the smallest value among ties (see [When PyArrow has no kernel](03-reference-implementation.md#when-pyarrow-has-no-kernel-or-is-the-outlier)). For NaN the policy follows `pc.mode`, which counts NaN as one value, as the reference, Polars, and PythonDict all do (`[1.0, nan, nan]` gives `nan`); see `DataOpsTestBase.nan_policy_table` for the NaN-mixed fixture (Pandas diverges here, see the entry below).
- **Native framework behavior**: Polars' `.mode()` and Pandas' `.mode()` break ties differently (sorted order / multiple returned values / unspecified).
- **Mitigation kind**: Implementation fix.
- **How**: Both frameworks explicitly rank candidate values by `(count desc, first_occurrence_index asc)` and take the head. The Polars Lazy implementation stays inside the lazy / vectorised path: it adds per-`(partition, value)` count and first-index columns via `.over()`, then uses `sort_by([cnt, first_idx], descending=[True, False], maintain_order=True).first()` (no Python callback). On Pandas this is a single vectorized groupby over `(partition_by, value)` that aggregates count and first-occurrence index, avoiding a per-group Python reducer. DuckDB 2's `MODE` picks the largest tied value (1.x picked the first occurrence), so the DuckDB backends pass a row-number `ORDER BY` (`nan_policy_agg_sql` in `duckdb_helpers.py`).
- **Regression signal**: The canonical fixture has values that tie; `test_cross_framework_agg[mode]` and `test_cross_framework[mode]` compare against the reference via `_compare_with_reference`.

### SQLite divide-by-zero returns NULL instead of IEEE-754 inf/nan

<!-- machine-checked
operation: point_arithmetic
framework: sqlite
condition: divide-by-zero on float operands returns NULL instead of inf/-inf/nan
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/sqlite_point_arithmetic.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_security.py::TestDivideByZeroPerRow::test_sqlite_divide_by_zero_per_row
-->

- **Operations**: `point_arithmetic` (`divide` op).
- **Where it lives**: `mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/sqlite_point_arithmetic.py`.
- **Reference behavior**: The pure Python reference returns IEEE-754 `inf` / `-inf` for `N/0` (`sign(a) * sign(b)`) and `NaN` for `0/0`. Pandas, Polars lazy, and DuckDB all match this when both operands are cast to float / DOUBLE; Python dict matches through an explicit IEEE-754 divide helper.
- **Native SQLite behavior**: `CAST(a AS REAL) / CAST(b AS REAL)` returns `NULL` for any divide-by-zero or null operand. SQLite has no native IEEE-754 inf/nan storage; the engine substitutes `NULL` for results that would otherwise be a non-finite float.
- **Mitigation kind**: Accepted divergence (no mitigation attempted; the contract is documented and the test base accommodates both behaviors).
- **How**: `SqlitePointArithmetic.divergences` holds a `Divergence` for `divide`, so with several frameworks enabled mloda ranks a non-divergent implementation first. `PointArithmeticTestBase.divide_zero_propagates_inf()` reads that declaration, so the cross-framework divide-by-zero row at index 5 of the canonical fixture (`value_int=50, amount=0.0`) is asserted as `inf` on the five other backends and `None` on SQLite. Forcing SQLite into inf-emitting behavior would require an out-of-band float library; the cost outweighs the benefit for an operation whose primary callers will pick a non-SQLite backend when they need IEEE-754 semantics anyway.
- **Regression signal**: `TestDivideByZeroPerRow.test_sqlite_divide_by_zero_per_row` in `mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_security.py` pins the SQLite-specific `NULL` expectation; its PyArrow, Pandas, Polars lazy and DuckDB tests pin `inf`/`-inf`/`nan` per the truth table. If a future SQLite implementation begins returning a different non-NULL value, the assertion fails.
- **Scope note**: `scalar_arithmetic` does not appear here because its divisor is a validated `Options` constant; `divide_by_zero` is rejected up front before dispatch reaches any backend, so the per-row divergence cannot arise there.

### SQLite arithmetic and binning cannot reject a boolean computed in SQL without a bool type hint

<!-- machine-checked
operation: point_arithmetic, scalar_arithmetic, binning
framework: sqlite
condition: a boolean computed in SQL without a bool type hint looks like an integer, so SQLite computes it as 0/1 instead of raising the non-numeric ValueError
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/arithmetic/sqlite_numeric_source.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_sqlite.py::TestSqlitePointArithmeticComputedInput::test_boolean_source_column_computed_when_undetected
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/tests/test_sqlite.py::TestSqliteScalarArithmeticComputedInput::test_boolean_source_column_computed_when_undetected
- mloda/community/feature_groups/data_operations/row_preserving/binning/tests/test_sqlite.py::TestSqliteBinningComputedInput::test_boolean_source_binned_when_undetected
-->

- **Operations**: `point_arithmetic`, `scalar_arithmetic` and `binning` (all share the same source check; the arithmetic tests pin `add`, the binning test pins `bin`).
- **Reference behavior**: A boolean source column raises `ValueError` naming the column as non-numeric.
- **Native SQLite behavior**: SQLite has no boolean type, so a bool is stored or computed as 1/0. `sqlite_non_numeric_descriptor` rejects a column whose type hint says bool; a bool computed in SQL without a bool hint, including `lag_N` or `first_value` of a bool (hinted int64), looks like an int column and is computed as 0/1.
- **Mitigation kind**: Accepted divergence.
- **How**: The `...ComputedInput` test classes override `detects_non_numeric_source()` to `{"string"}`, so the boolean rejection tests skip and `test_boolean_source_column_computed_when_undetected` pins the 0/1 result (binning: `test_boolean_source_binned_when_undetected`). Not declared in `divergences`: a `value` record would rank SQLite last for all arithmetic and binning, and a `gap` record would name no op condition ([When to add](#when-to-add-to-this-page)); the pinning test guards the 0/1 result.
- **Regression signal**: If SQLite starts rejecting unhinted booleans, the pinning test fails; remove the three `...ComputedInput` overrides and delete this entry.

### SQLite arithmetic loses the sign of a zero result

<!-- machine-checked
operation: point_arithmetic, scalar_arithmetic
framework: sqlite
condition: a REAL-affinity column stores an integral REAL as an integer, so a negative zero comes back as 0.0
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/sqlite_point_arithmetic.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/sqlite_scalar_arithmetic.py
- mloda/testing/feature_groups/data_operations/row_preserving/arithmetic/pinning_mixin.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_sqlite.py::TestSqlitePointArithmetic::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/tests/test_sqlite.py::TestSqliteScalarArithmetic::test_mixin_pinned_row
-->

- **Operations**: `point_arithmetic` and `scalar_arithmetic`.
- **Reference behavior**: The IEEE sign is kept: `0.0 * -1.0` is `-0.0`.
- **Native SQLite behavior**: A REAL-affinity column stores an integral REAL as an integer, so the sign is lost on ingest and on `append_column` and the result is `0.0`. The op itself keeps it (`SELECT 0.0 * -1.0` is `-0.0`).
- **Mitigation kind**: Accepted divergence, not a `divergences` record (storage loses the sign, not the op).
- **Regression signal**: Both SQLite test classes override `keeps_zero_sign()` to False, so `test_mixin_pinned_row` pins `+0.0`. If SQLite starts keeping the sign, the rows fail: remove the overrides and delete this entry.

### SQLite `UPPER`/`LOWER` are ASCII-only; no native `REVERSE`

<!-- machine-checked
operation: string
framework: sqlite
condition: UPPER/LOWER are ASCII-only and REVERSE has no native function
mitigation_location:
- mloda/community/feature_groups/data_operations/string/sqlite_string.py
regression_test:
- mloda/community/feature_groups/data_operations/string/tests/test_sqlite.py::TestSqliteUnsupportedOps::test_unsupported_op_does_not_match
-->

- **Operations**: `string` (`upper`, `lower`, `reverse`).
- **Where it lives**: `mloda/community/feature_groups/data_operations/string/sqlite_string.py`.
- **Reference behavior**: the pure Python reference (simple per-codepoint case mapping) gives `"HÉLLO"` for `"héllo"`.
- **Native SQLite behavior**: `UPPER('héllo')` returns `'HéLLO'`. `REVERSE` is not implemented.
- **Mitigation kind**: Excluded op.
- **How**: `SqliteStringOps.supported` is `frozenset(_SQLITE_STRING_EXPRS)` (trim, length). Requesting `name__upper`, `name__lower`, or `name__reverse` with `compute_frameworks=["SqliteFramework"]` is rejected at match time, so another enabled framework serves them or resolution fails. The suite reads that declaration, so no test-side override exists.
- **Regression signal**: `test_unsupported_op_does_not_match[upper|lower|reverse]` pins the refusal, and `test_sqlite.py` inherits the unicode expected values (row 10 = `"héllo"` / `"HÉLLO"` / `"oll\u00e9h"`) and the suite reads `SqliteStringOps.supported`, which restricts it to `{"trim", "length"}`. Adding an op without also enabling a Unicode-safe expression is caught immediately by cross-framework comparison.

### Polars upper/lower use full case mapping

<!-- machine-checked
operation: string
framework: polars_lazy
condition: upper and lower on characters with a multi-codepoint or context-dependent case mapping
mitigation_location:
- mloda/community/feature_groups/data_operations/string/polars_lazy_string.py
regression_test:
- mloda/community/feature_groups/data_operations/string/tests/test_polars_lazy.py::TestPolarsLazyStringOps::test_mixin_pinned_row
-->

- **Operations**: `string` (`upper` and `lower` ops).
- **Where it lives**: `mloda/community/feature_groups/data_operations/string/polars_lazy_string.py`.
- **Reference behavior**: Simple per-codepoint case mapping: `ß` uppercases to `ẞ`, `İ` lowercases to `i`, and a final sigma lowers to `σ` (no final-sigma rule).
- **Native Polars behavior**: Full case mapping: `ß` uppercases to `SS`, `İ` lowercases to `i` plus U+0307, and a final sigma lowers to `ς`.
- **Mitigation kind**: Accepted divergence, declared as a `value` record on `upper` and `lower`.
- **Regression signal**: `test_mixin_pinned_row` pins Python's full mapping while the record is declared; removing the record fails the case rows.

### Pandas upper/lower cast non-pyarrow string storage to match the reference

<!-- machine-checked
operation: string
framework: pandas
condition: upper and lower on object or python-storage string columns with a multi-codepoint or context-dependent case mapping
mitigation_location:
- mloda/community/feature_groups/data_operations/string/pandas_string.py
regression_test:
- mloda/community/feature_groups/data_operations/string/tests/test_pandas.py::TestPandasStringOpsObjectString::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/string/tests/test_pandas.py::TestPandasStringOpsPythonString::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/string/tests/test_pandas.py::TestPandasStringOpsObjectString::test_upper_lower_raise_without_pyarrow_while_trim_works
-->

- **Operations**: `string` (`upper` and `lower` ops).
- **Where it lives**: `mloda/community/feature_groups/data_operations/string/pandas_string.py`.
- **Reference behavior**: Simple per-codepoint case mapping: `ß` uppercases to `ẞ`, `İ` lowercases to `i`, and a final sigma lowers to `σ` (no final-sigma rule).
- **Native pandas behavior**: On `object` and `string[python]` storage pandas uses Python's full case mapping (`ß` to `SS`, `İ` to `i` plus U+0307, final sigma `ς`); pyarrow-backed storage matches the reference.
- **Mitigation kind**: Implementation fix: non-pyarrow string-valued columns (non-string content is left uncast) are cast to `string[pyarrow]` before `upper`/`lower`, and the ops raise a `ValueError` when pyarrow is not installed.
- **Regression signal**: `test_mixin_pinned_row` on the object and python-storage classes pins the reference values; the without-pyarrow test pins the rejection.

### Float accumulation order across SQL engines vs. columnar reductions

<!-- machine-checked
operation: aggregation, scalar_aggregate, window_aggregation, percentile
framework: duckdb, sqlite
condition: SQL running-sum accumulation differs from PyArrow's reduction tree (~1e-12 to 1e-8)
mitigation_location:
- mloda/community/feature_groups/data_operations/aggregation/tests/test_integration.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_integration.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_integration.py
- mloda/community/feature_groups/data_operations/row_preserving/percentile/tests/test_integration.py
regression_test:
- mloda/community/feature_groups/data_operations/aggregation/tests/test_integration.py::TestAggregationIntegration
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_integration.py::TestScalarAggregateIntegration
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_integration.py::TestWindowAggregationIntegration
- mloda/community/feature_groups/data_operations/row_preserving/percentile/tests/test_integration.py::TestPercentileIntegration
-->

- **Operations**: `aggregation`, `scalar_aggregate`, `window_aggregation`, `percentile` (`avg`, `mean`, `std`, `var`, percentile interpolation).
- **Where it lives**: Integration tests that flip `use_approx=True` on the cross-framework comparison (`aggregation/tests/test_integration.py`, `scalar_aggregate/tests/test_integration.py`, `window_aggregation/tests/test_integration.py`, `percentile/tests/test_integration.py`).
- **Reference behavior**: PyArrow computes a columnar mean in a deterministic reduction tree.
- **Native SQL behavior**: DuckDB and SQLite accumulate with a running sum in query execution order, producing tiny relative-precision differences (~`1e-12` to `1e-8`).
- **Mitigation kind**: Accepted tolerance.
- **How**: The cross-framework assertion uses `pytest.approx(ref_value, rel=1e-6)` when the test's `use_approx` class attribute is `True`. Integer ops and null-equality still require exact match.
- **Regression signal**: If a change makes the relative error exceed `1e-6`, the approx check fails with a loud message pointing at the specific row.

### PyArrow lacks native `frame_aggregate`, `offset`, `percentile`, `rank`

<!-- machine-checked
operation: frame_aggregate, offset, percentile, rank
framework: pyarrow
condition: PyArrow has no native rolling/expanding, LAG/LEAD, percentile, or rank operator
mitigation_location:
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pyarrow.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pyarrow.py
regression_test:
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pyarrow.py::TestPyArrowAggregation
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pyarrow.py::TestPyArrowWindowAggregation
- mloda/community/feature_groups/data_operations/tests/test_framework_support_matrix.py::test_framework_support_matrix_is_in_sync
-->

- **Operations**: `row_preserving/frame_aggregate`, `.../offset`, `.../percentile`, `.../rank`.
- **Reference behavior**: PyArrow does not provide native rolling/expanding, LAG/LEAD, percentile, or rank. Frame aggregate has a pure Python reference. The reference functions for rank, offset and percentile (`reference_rank`, `reference_offset`, `reference_percentile`) live in pure Python over PyArrow arrays, and rank, offset and percentile have no PyArrow Implementation (requesting them on PyArrowTable alone is a resolution error).
- **Mitigation kind**: Excluded op (from the test suite and from routing, since no PyArrow Implementation exists).
- **How**: Frame aggregate, offset, percentile and rank have no PyArrow test class, so the suite never compares against an implementation that does not exist. Aggregation and window aggregation do ship PyArrow Implementations but declare a reduced capability (`PyArrowAggregation.supported`, `PyArrowWindowAggregation.supported`), so `median` and `mode` are not offered there; their PyArrow test classes read it from the Implementation. See `aggregation/tests/test_pyarrow.py` and `row_preserving/window_aggregation/tests/test_pyarrow.py`.
- **Regression signal**: Restoring the op on PyArrow requires both providing a native implementation and re-expanding the supported set; no silent skip is possible.

### Internal helper-column name collisions

<!-- machine-checked
operation: frame_aggregate, offset, rank, window_aggregation, aggregation, scalar_aggregate, binning
framework: pandas, polars_lazy, pyarrow, duckdb, sqlite
condition: a hardcoded helper-column name would overwrite or be shadowed by a same-named user column
mitigation_location:
- mloda/community/feature_groups/data_operations/helper_columns.py
regression_test:
- mloda/community/feature_groups/data_operations/tests/test_helper_columns.py::TestUniqueHelperName::test_returns_base_when_absent
- mloda/community/feature_groups/data_operations/tests/test_helper_columns.py::TestUniqueHelperName::test_first_collision_appends_suffix_1
- mloda/testing/feature_groups/data_operations/mixins/reserved_columns.py::ReservedColumnsTestMixin::test_mixin_reserved_column_collision_accepted
- mloda/testing/feature_groups/data_operations/mixins/reserved_columns.py::ReservedColumnsTestMixin::test_mixin_helper_column_name_collision_survives
-->

- **Operations**: every row-preserving op that tags rows with an internal helper column, for example `frame_aggregate`, `offset`, `rank`, `window_aggregation`, plus the mode helpers shared by `aggregation` / `scalar_aggregate` / `window_aggregation`, and the SQL `binning` paths.
- **Where it lives**: the non-SQL backends use `unique_helper_name(base, taken)` in `mloda/community/feature_groups/data_operations/helper_columns.py`; the SQL backends (DuckDB, SQLite) use `pick_helper_column_name(taken=...)` from `mloda.user.duckdb` / `mloda.user.sqlite`.
- **Reference behavior**: The PyArrow implementation does not need helper columns and is silent about column names starting with `__mloda_`.
- **Native framework behavior**: An implementation that adds an internal helper column (for example to record original row order before a reordering window function) under a hardcoded name would overwrite user data or be dropped silently if the input already carried a column with that name.
- **Mitigation kind**: Collision-free naming.
- **How**: Before adding a helper, each backend requests a name that is provably absent from the current frame. `unique_helper_name(base, taken)` returns `base` if absent, else the lowest `base_N` (N>=1) not in `taken`; `pick_helper_column_name(taken=set(data.columns) | {feature_name})` does the equivalent for the SQL relations. There is no reserved namespace, so user columns of any name (including `__mloda_`-prefixed) are accepted by every backend.
- **Regression signal**: `mloda/community/feature_groups/data_operations/tests/test_helper_columns.py` unit-tests `unique_helper_name`. The shared `ReservedColumnsTestMixin` runs per framework and asserts that a `__mloda_`-prefixed user column is accepted (the call returns a non-null result) on every backend. The mixin also checks that user columns named like the real helpers survive unchanged, and that `reserved_columns_extra_feature_names` features (names or `(name, context)` pairs, e.g. masked; paths with secondary helpers) match the reference.

### SQLite and DuckDB time-frame use correlated subqueries (O(N^2) per partition)

<!-- machine-checked
operation: frame_aggregate
framework: sqlite, duckdb
condition: time-frame windows use a correlated subquery with an explicit same-ts peer tiebreaker
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/sqlite_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/duckdb_frame_aggregate.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_cross_framework_time_window_with_same_ts_peers
-->

- **Operations**: `row_preserving/frame_aggregate` (only the `time` frame type).
- **Mitigation kind**: Accepted complexity (correctness preserved).
- **How**: Both backends issue a correlated subquery `SELECT agg(s.{col}) FROM t s WHERE s.{partition}=t.{partition} AND s.{ts} > t.{ts} - delta AND (s.{ts} < t.{ts} OR (s.{ts}=t.{ts} AND s.{tiebreak}<=t.{tiebreak}))`. SQLite compares precomputed integer-microsecond instants, `s.{ts_us} > t.{ts_us} - span_us` (exact to the microsecond; the span comes from the time rule, and partition keys use core's instant-aware sort key) with a `ROW_NUMBER()` input position as the peer tiebreaker. DuckDB uses `INTERVAL '{N}' {unit}` arithmetic for calendar spans, a microsecond `INTERVAL` for elapsed spans and wall-clock `timezone()` SQL on named zones, with `ROW_NUMBER()` as the tiebreaker. The tiebreaker is required to match the reference's positional `rows[:pos+1]` semantics on same-ts peers; SQL `RANGE` windows and `BETWEEN` predicates without a tiebreaker include all peers (both earlier and later in physical position).

### Polars time-frame adds 1ns-per-row offset to break same-ts peer ties

<!-- machine-checked
operation: frame_aggregate
framework: polars_lazy
condition: rolling_*_by is value-based and includes later same-ts peers unless offset apart
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/polars_lazy_frame_aggregate.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_cross_framework_time_window_with_same_ts_peers
-->

- **Operations**: `row_preserving/frame_aggregate` (only the `time` frame type).
- **Mitigation kind**: Accepted complexity (correctness preserved).
- **How**: Polars `rolling_*_by` with `closed="right"` is value-based and includes every row whose `by` value equals the current row's value, even peers that come later in physical position. The reference uses `rows[:pos+1]` after a stable sort, excluding later peers. `polars_lazy_frame_aggregate.py` casts the `order_by` column to `datetime[ns]` and adds `pl.duration(nanoseconds=row_index)`, with the index taken per partition (global when unpartitioned), into a temporary `__mloda_synth_ts__` column, then runs `rolling_*_by` on the synthetic column; the preceding sort passes `maintain_order=True`, so tied rows keep input order. The window is left-open, so a peer at the exact lower bound is excluded without any window extension; the offset must never move a row across the window start, so the implementation guards it: with N rows in the largest partition and m the smallest power of ten above N - 1, every offset is below m, and every span and zone shift is a whole number of seconds, so on an m-ns stamp grid a row inside a window is at least m ns past its start. If any `order_by` stamp is not a multiple of m (or m exceeds 1e9), Polars raises a `ValueError` naming the column and suggesting DuckDB or PythonDict. The synthetic column is dropped before returning. See `polars_lazy_frame_aggregate.py`.

### Polars rejects time windows outside the int64 nanosecond range

<!-- machine-checked
operation: frame_aggregate
framework: polars_lazy
condition: an order_by value or window start outside int64 nanoseconds (years 1677 to 2262), the stamps the time frame rolls on
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/polars_lazy_frame_aggregate.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_time_window_follows_core_time_rule
-->

- **Operations**: `row_preserving/frame_aggregate` (only the `time` frame type).
- **Mitigation kind**: Explicit runtime error.
- **How**: The time frame rolls on `datetime[ns]` stamps (see the entry above), which hold years 1677 to 2262. Polars raises a `ValueError` naming the column (and zone) when a row or a window start falls outside that range, and suggests DuckDB or PythonDict.

### SQLite + Pandas reject calendar month/year time windows

<!-- machine-checked
operation: frame_aggregate
framework: sqlite, pandas
condition: month/year on the calendar clock diverge from the reference's month-end clamp (SQLite) or are unsupported (Pandas); an elapsed (fixed_length) month/year runs
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/sqlite_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/pandas_frame_aggregate.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_time_frame_match_rejected_when_unsupported
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_time_frame_config_rejected_when_unsupported
-->

- **Operations**: `row_preserving/frame_aggregate` (only `time` frame type with `month`/`year` units on the calendar clock).
- **Mitigation kind**: Excluded unit.
- **How**: SQLite's native `datetime(ts, '-N months')` uses day-of-month rollover (Mar 31 -1mo = Mar 3), diverging from the reference, which clamps to the month end (= Feb 28). Pandas `.rolling(window="...", on=ts)` only accepts fixed-frequency offsets and has no native calendar-anchored option. Rather than fall back to a Python loop (which would defeat the point of running inside the engine), both `SqliteFrameAggregate.SUPPORTED_TIME_UNITS` and `PandasFrameAggregate.SUPPORTED_TIME_UNITS` exclude `month`/`year` and `accepts` reads them, so features like `value__sum_1_month_window` fail resolution on those frameworks. Both support `second`/`minute`/`hour`/`day`/`week`. With `time_rule` `calendar_units="fixed_length"` a month or year is elapsed time (30 and 365 days, like a week is 7 days), so `accepts` takes it when `day` is supported and both compute it as a fixed span of days. Polars and DuckDB express month/year natively and remain ✓ for those units.

### Pandas / Polars-lazy native time-rolling rejects null `order_by`

<!-- machine-checked
operation: frame_aggregate
framework: pandas, polars_lazy
condition: native time-rolling errors on null order_by; both pre-check and raise a clear ValueError
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/pandas_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/polars_lazy_frame_aggregate.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_cross_framework_time_window_with_null_cutoff
-->

- **Operations**: `row_preserving/frame_aggregate` (only the `time` frame type).
- **Mitigation kind**: Excluded test + explicit runtime error.
- **How**: `pandas.DataFrame.groupby(...).rolling(on=ts)` raises `"ts values must not have NaT"`; Polars `rolling_*_by` panics. Both `PandasFrameAggregate._compute_frame` and `PolarsLazyFrameAggregate._compute_frame` pre-check the `order_by` column for nulls when `frame_type == "time"` and raise a `ValueError` naming the framework and column, turning the cryptic native error into an explicit refusal. `FrameAggregateTestBase.supports_null_order_in_time_window()` defaults `True`; pandas + polars-lazy override to `False`, skipping `test_cross_framework_time_window_with_null_cutoff`. DuckDB and SQLite implement the reference behavior (window = `[self]`) and run the test.

### Pandas, SQLite and Polars-lazy reject time windows they cannot place on a zone

<!-- machine-checked
operation: frame_aggregate
framework: pandas, sqlite, polars_lazy
condition: a day, week, month or year window on a zone-aware order_by column follows the zone's wall clock (core's time rule), which fixed-length rolling windows cannot do, and repeated="earlier"/"later" cannot be followed on Pandas or Polars when a calendar bound falls in a repeated hour
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/base.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/pandas_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/sqlite_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/polars_lazy_frame_aggregate.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_time_window_follows_core_time_rule
-->

- **Operations**: `row_preserving/frame_aggregate` (only the `time` frame type on a zone-aware `order_by` column, plus the `repeated` knob).
- **Mitigation kind**: Explicit runtime error.
- **How**: `second`/`minute`/`hour` windows are elapsed time and `day`/`week`/`month`/`year` windows follow the column's wall clock, so a 1-day window over a spring-forward day is 23 hours. The reference, Python dict and DuckDB compute this. Pandas raises a `ValueError` naming the column and zone when a row's UTC offset differs from that one span earlier, or when a non-default `repeated` knob meets a bound in a repeated hour. SQLite has no zone database and rejects day/week on any named zone other than UTC, including zones without DST. Polars raises when the start of any calendar window (day, week, month, year) steps back within a partition; it also refuses a sub-hour fixed offset such as `+05:30` at frame creation (framework level). The error suggests an hour window or converting the column to UTC. The `time_rule` group option (core's `TimeRule` knobs) changes the span: with `calendar_units="fixed_length"` every unit is elapsed, so day and week windows run on pandas, SQLite and Polars even on DST zones. DuckDB follows every knob, and Polars and DuckDB follow `month_end="raise"`, raising exactly where the reference does (a bound in a gap, a repeated hour or a missing day) after a check over the column; Pandas does the same for `repeated="raise"` only. Polars and Pandas still reject `repeated="earlier"`/`"later"` when a calendar bound falls in a repeated hour, and SQLite named zones as above. Python dict follows every knob. A calendar window on a named zone also has a year range: rows must lie within 0001-01-02 to 9999-12-30 and window starts within 0001-01-03 to 9999-12-29, and Pandas, DuckDB and Python dict raise a `ValueError` naming the column and zone otherwise; use an hour window or a UTC column.

### SQLite frame aggregate time windows accept ISO 8601 text

<!-- machine-checked
operation: frame_aggregate
framework: sqlite
condition: a TEXT order_by holding ISO 8601 values is accepted by a time frame, while the reference rejects a string column
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/sqlite_frame_aggregate.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_sqlite.py::TestSqliteFrameAggregate::test_time_window_over_a_text_order_by
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_sqlite.py::TestSqliteFrameAggregate::test_time_frame_unreadable_order_by_names_column_and_value
-->

- **Operations**: `row_preserving/frame_aggregate` (only the `time` frame type).
- **Reference behavior**: A string `order_by` raises `ValueError` as neither a timestamp nor a date.
- **Native SQLite behavior**: SQLite has no timestamp type. A column ingested from Arrow keeps a type hint, but a timestamp in a native table or a computed column is plain TEXT, the same as a string. ISO 8601 text, date-only included, computes; any other value raises a `ValueError` naming the column and the value.
- **Mitigation kind**: Accepted divergence. Rejecting TEXT would reject unhinted timestamps.
- **How**: `SqliteFrameAggregate` treats TEXT semantics as unknown, so the shared `order_by` type check skips it. Not declared in `divergences`, since a `gap` record would flag every SQLite frame aggregate plan ([When to add](#when-to-add-to-this-page)).
- **Regression signal**: The regression test fails if such text stops computing.

### Pandas frame_aggregate rejects min, max and median over a datetime, date or timedelta source, and min and max over a bool column holding a null

<!-- machine-checked
operation: frame_aggregate
framework: pandas
condition: pandas rolling and expanding windows aggregate only numeric columns, so min, max and median over a datetime, date or timedelta source fail with a cryptic DataError, and min and max over a bool column holding a null (or turned object by a mask) come back as 1.0 or 0.0 instead of a bool
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/pandas_frame_aggregate.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_cross_framework_time_window_source_equals_order_with_mask
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_pandas_rejects_datetime_min_max_in_rolling_frame
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_pandas_rejects_temporal_sources_of_any_dtype
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_pandas_rejects_min_max_over_a_bool_source_made_object_by_a_mask
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_mixin_pinned_row
-->

- **Operations**: `row_preserving/frame_aggregate` (every frame type; min, max and median over datetime, date or timedelta sources, other non-count aggregates over datetimes are unsupported everywhere).
- **Mitigation kind**: Explicit runtime error.
- **How**: `PandasFrameAggregate._compute_frame` checks the source's inferred type up front (object columns by their values) and raises a `ValueError` naming the aggregate and the datetime, date or timedelta column, instead of pandas' `DataError`. `count` works and is unaffected. The same check raises for `min` and `max` over a bool column holding a null, or made object by a mask, since pandas windows return floats there. Use Polars or DuckDB for these aggregates. `FrameAggregateTestBase.supports_datetime_min_max_source()` defaults `True`; pandas overrides it to `False`.

### SQLite + Polars reject std/var/median frame aggregates at match time

<!-- machine-checked
operation: frame_aggregate
framework: sqlite, polars_lazy
condition: std/var/median frame aggregates rejected at match time (SQLite: all frame types; Polars: cumulative/expanding only)
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/base.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/sqlite_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/polars_lazy_frame_aggregate.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_sqlite.py::TestSqliteFrameAggregate::test_mixin_capability_hook_rejects
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_polars_lazy.py::TestPolarsLazyFrameAggregate::test_mixin_capability_hook_rejects
-->

- **Operations**: `row_preserving/frame_aggregate` (aggregation-type axis of `supported` / `accepts`).
- **Mitigation kind**: Excluded agg type.
- **How**: SQLite has no native `STD`/`VAR`/`MEDIAN` window functions, so `SqliteFrameAggregate.supported` is `_SQLITE_AGG_FUNCS` (`sum`/`avg`/`count`/`min`/`max`), rejecting `std`/`var`/`median` for every frame type. Polars has no cumulative `cum_std`/`cum_var`/`cum_median`, so `PolarsLazyFrameAggregate.accepts` rejects those agg types for `cumulative`/`expanding` frames and accepts every agg type for `rolling`/`time`. The group checks `supported` and `accepts` when it checks the framework, so unsupported combinations fail resolution rather than failing later inside `_compute_frame`. Pandas and DuckDB declare no restriction and support all eight agg types. Core's `subtype_support_matrix()` reads only `supported`, so it lists every agg type for Polars; `DataOperationsCatalog` probes the real check and is exact.

### PythonDict NaN partition keys merge into one group; min/max/median/percentile skip NaN

<!-- machine-checked
operation: percentile, rank, offset, ffill, ema, sessionization, resample, aggregation, window_aggregation
framework: python_dict
condition: a raw NaN partition-key value splits into its own singleton group, and NaN in a min/max/median/percentile input is not skipped, unlike the reference
mitigation_location:
- mloda/community/feature_groups/data_operations/python_dict_helpers.py
- mloda/community/feature_groups/data_operations/row_preserving/percentile/python_dict_percentile.py
- mloda/community/feature_groups/data_operations/row_preserving/rank/python_dict_rank.py
- mloda/community/feature_groups/data_operations/row_changing/resample/python_dict_resample.py
- mloda/community/feature_groups/data_operations/row_preserving/sessionization/python_dict_sessionization.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/percentile/tests/test_python_dict.py::TestPythonDictNanPartitionKeyGrouping::test_nan_partition_keys_grouped_together_matches_pyarrow_oracle
- mloda/community/feature_groups/data_operations/row_preserving/percentile/tests/test_python_dict.py::TestPythonDictPercentileNanValueSkipped::test_percentile_of_skips_nan_directly
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_python_dict.py::TestPythonDictRankNanPartitionKeyGrouping::test_nan_partition_rows_share_one_group_continues_numbering
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_python_dict.py::TestPythonDictMinMaxSkipsNan::test_min_skips_nan_matches_pyarrow_oracle
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_python_dict.py::TestPythonDictNanPartitionKeyGrouping::test_nan_partition_rows_merge_into_one_bucket_matches_pyarrow_oracle
- mloda/community/feature_groups/data_operations/row_preserving/sessionization/tests/test_python_dict.py::TestPythonDictNanPartitionKeyGrouping::test_nan_partition_rows_share_one_session_matches_pyarrow_group_by
- mloda/community/feature_groups/data_operations/tests/test_python_dict_helpers.py::TestReduceAgg::test_median_skips_nan
- mloda/community/feature_groups/data_operations/tests/test_python_dict_helpers.py::TestReduceAgg::test_min_all_nan_returns_nan
- mloda/community/feature_groups/data_operations/tests/test_python_dict_helpers.py::TestReduceAgg::test_max_all_nan_returns_nan
-->

- **Operations**: `percentile`, `rank`, `offset`, `ffill`, `ema`, `sessionization`, `resample`, `aggregation`, `window_aggregation` (every PythonDict backend that partitions rows or reduces a value list).
- **Where it lives**: `mloda/community/feature_groups/data_operations/python_dict_helpers.py` (`group_key_value`, `is_nan`, `nulls_last_sort_key`, `values_equal`, `reduce_agg`), consumed by every PythonDict backend under `row_preserving/` and `row_changing/resample/`.
- **Reference behavior**: the kit references merge all NaN keys of a column into a single group and keep None distinct, as PyArrow's `Table.group_by()`, Polars and DuckDB do. `pc.min`/`pc.max`/`pc.quantile` skip NaN like a missing value; an all-NaN (non-empty) group still returns NaN, not null.
- **Native PythonDict behavior (unmitigated)**: `float('nan')` never equals another NaN, so a raw `tuple(col[i] for col in partition_cols)` group key splits every NaN-valued row into its own singleton group. Python's builtin `min()`/`max()`, `statistics.median`, and `sorted()`-based percentile interpolation propagate NaN instead of skipping it.
- **Mitigation kind**: Implementation fix.
- **How**: Most PythonDict backends build their group key through `group_key_value`, which substitutes a shared sentinel for any NaN component so NaN-keyed rows land in one group; `reduce_agg`'s `min`/`max`/`median` branches and `_percentile_of` filter NaN out of the reduced value list before reducing, matching PyArrow's skip-NaN semantics, and `min`/`max` return NaN (not null) when every non-null value in the group is NaN. `python_dict_sessionization.py` is the exception: it never calls `group_key_value`. Instead it sorts raw partition-key values through `partition_sort_key` (which gives NaN and None each their own contiguous sort tier) and compares adjacent sorted rows with `values_equal` (NaN-safe equality), so two NaN-keyed rows still land in one contiguous, un-poisoned session without ever building a normalized key.
- **Regression signal**: The percentile/rank/resample tests cited above build a live PyArrow `Table.group_by()` (or a PyArrow comparison) and assert the PythonDict backend groups/reduces identically; removing `group_key_value` or the NaN filter from `reduce_agg`/`_percentile_of` fails those. The cited sessionization test instead exercises `partition_sort_key` and `values_equal`; it does not exercise `group_key_value`, so removing `group_key_value` does not fail it. `test_median_skips_nan` pins `reduce_agg("median", [1.0, float("nan")])` to `1.0`. `test_min_all_nan_returns_nan`/`test_max_all_nan_returns_nan` pin an all-NaN group to NaN, not null.

### Pandas and SQLite cannot tell NaN from null

<!-- machine-checked
operation: aggregation, window_aggregation, resample, scalar_aggregate, frame_aggregate
framework: pandas, sqlite
condition: pandas and SQLite skip NaN in sum/avg/count (pandas also in mode and std/var, drops it in nunique and skips it in first/last), pandas resample skips it in sum/mean
mitigation_location:
- mloda/community/feature_groups/data_operations/pandas_helpers.py
- mloda/community/feature_groups/data_operations/aggregation/pandas_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/pandas_window_aggregation.py
- mloda/community/feature_groups/data_operations/row_changing/resample/pandas_resample.py
- mloda/community/feature_groups/data_operations/aggregation/sqlite_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/sqlite_window_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/pandas_scalar_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/sqlite_scalar_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/pandas_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/sqlite_frame_aggregate.py
regression_test:
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/aggregation/tests/test_sqlite.py::TestSqliteAggregation::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pandas.py::TestPandasWindowAggregation::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_sqlite.py::TestSqliteWindowAggregation::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_pandas.py::TestPandasScalarAggregate::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_sqlite.py::TestSqliteScalarAggregate::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_sqlite.py::TestSqliteFrameAggregate::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_pinned_row[0-nan-v__nunique_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_pinned_row[1-nan-val__first_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_sqlite.py::TestSqliteAggregation::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pandas.py::TestPandasWindowAggregation::test_mixin_pinned_row[3-nan-v__first_window]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[15-nan-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[16-nan-v__resample_1_hour_mean]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[17-nan-v__resample_1_hour_count]
-->

- **Operations**: `aggregation`/`window_aggregation` `sum`/`avg`/`count` (Pandas and SQLite) plus `mode`/`std`/`var`/`std_pop`/`var_pop`/`std_samp`/`var_samp`/`nunique`/`first`/`last` (Pandas only); `resample` `sum`/`mean`/`count` (Pandas only); `scalar_aggregate` `sum`/`avg`/`count` (Pandas and SQLite) plus `std`/`var`/`std_pop`/`var_pop`/`std_samp`/`var_samp` (Pandas only); `frame_aggregate` `sum`/`avg`/`count` (Pandas and SQLite) plus `std`/`var` (Pandas only).
- **Where it lives**: `pandas_helpers.py`'s `compute_mode_winners`, shared by `pandas_aggregation.py` and `pandas_window_aggregation.py`; `pandas_resample.py`; `sqlite_aggregation.py`; `sqlite_window_aggregation.py`; `pandas_scalar_aggregate.py`; `sqlite_scalar_aggregate.py`; `pandas_frame_aggregate.py`; `sqlite_frame_aggregate.py`.
- **Reference behavior**: Under the [reference policy](03-reference-implementation.md#when-pyarrow-has-no-kernel-or-is-the-outlier), `mode` counts NaN as one value like `pc.mode`, and `sum`/`avg`/`mean` propagate NaN and count it toward `count`; `std`/`var` propagate NaN too, like `pc.stddev`/`pc.variance`. `nunique` counts NaN as one value and `first`/`last` skip only None. An all-NaN resample bucket keeps NaN for `sum`/`mean`. DuckDB and Polars now follow this natively for mode/min/max/std/var.
- **Native behavior**: Pandas never calls `Series.mode()`; `compute_mode_winners` drops NaN via `.notna()` before counting. A float64 pandas column cannot distinguish NaN from null, so pandas' `sum`/`mean`/`count`/`std`/`var` skip NaN the same way they skip null. Pandas' `nunique` also drops NaN, `first`/`last` skip it like null, and pandas resample `sum`/`mean` return null for an all-NaN bucket (`count` is 0). The sqlite3 driver coerces NaN to `NULL` on ingest, so SQLite's `SUM`/`AVG`/`COUNT` never see a NaN to propagate or count either; SQLite has no `frame_aggregate` std/var support, and no resample backend yet.
- **Mitigation kind**: Accepted divergence. These are what the operation chooses to do with a missing value, so they stay records; what only follows from the framework holding NaN as null is not a record (see [Pandas and SQLite hold NaN as null](#pandas-and-sqlite-hold-nan-as-null)). The records are `DivergenceKind.VARIANT` records named `nan_as_null`: those Implementations run only for a feature whose group options set `allow_variants: "nan_as_null"`; otherwise another framework serves the step, or resolution fails naming the option.
- **How**: The divergences are declared as `nan_as_null` variant records on the Implementations, listed under [Declared divergence records](#declared-divergence-records). The default `nan_divergent_agg_types()` reads them, and resample also adds `min`/`max` on a framework that holds NaN as null. With several frameworks enabled, the step runs on an Implementation without the record.
- **Regression signal**: The tests run the fixture through the reference and each backend (policy, or the pinned divergence map for Pandas/SQLite); a fix matching the policy on any of these agg types would need the corresponding hook narrowed or removed.

### Pandas classes float64 sources as int keys

<!-- machine-checked
operation: lookup
framework: pandas
condition: a float64 source with only finite integral values within int64 counts as int keys, and an all-null float64 source or an object column with no non-null values is treated as untyped and skips the key-family check, unlike the typed backends
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/lookup/pandas_lookup.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_pandas.py::TestPandasDivergences::test_float64_with_integral_values_accepted_as_int_keys
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_pandas.py::TestPandasDivergences::test_non_integral_float64_rejected_for_int_keys
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_pandas.py::TestPandasDivergences::test_float64_with_inf_not_classed_int
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_pandas.py::TestPandasDivergences::test_all_null_float64_column_skips_key_family_check
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_pandas.py::TestPandasLookup::test_untyped_all_null_source
-->

- **Operations**: `lookup`.
- **Where it lives**: `_source_family` and `PandasLookup._compute_lookup` in `mloda/community/feature_groups/data_operations/row_preserving/lookup/pandas_lookup.py`.
- **Reference behavior**: The reference keys on the column type: a float column is never an int-key source, and an all-null float column with str keys raises `ValueError`.
- **Native pandas behavior**: Pandas stores an int column with nulls as float64, so the type alone cannot tell it from a float column. A nullable `Int64` column keeps its type and maps large ints exactly (`TestPandasLookupNullableInt`).
- **Mitigation kind**: Accepted divergence.
- **How**: Declared as a `gap` record on the Implementation. A float64 source whose non-null values are all finite, integral and within int64 counts as int keys; ints beyond float64 precision are not exact. Fractional values and inf are rejected. An all-null float64 source, or an object column with no non-null values, is untyped: it skips the key-family check and yields all nulls.
- **Regression signal**: The listed tests (four `TestPandasDivergences` plus the inherited `test_untyped_all_null_source` for the object column) pin each branch; widening or narrowing the int classification fails them.

### DuckDB 1.x reads a null-typed lookup source as INTEGER

<!-- machine-checked
operation: lookup
framework: duckdb
condition: on DuckDB < 2 a null-typed arrow column arrives as INTEGER, so str keys raise the key-type ValueError and int keys yield nulls, unlike the reference's all-null output
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/lookup/duckdb_lookup.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_duckdb.py::TestDuckdbLookup::test_untyped_all_null_source
-->

- **Operations**: `lookup`.
- **Reference behavior**: The reference gives a null-typed source no key type and an all-null output under every policy.
- **Native DuckDB behavior**: On DuckDB 1.x a null-typed arrow column arrives as `INTEGER`. DuckDB 2 keeps the `NULL` type and follows the all-null rule.
- **Mitigation kind**: Accepted divergence.
- **How**: Declared as a `gap` record on the Implementation (unconditional, its reason names the version). On DuckDB 1.x, str keys on such a column raise the key-type `ValueError`; int keys yield nulls.
- **Regression signal**: On DuckDB < 2, `test_untyped_all_null_source` pins both branches through `untyped_null_source_becomes_int()`.

### Pandas treats a typed all-null int source as untyped

<!-- machine-checked
operation: lookup
framework: pandas
condition: a typed all-null int64 column arrives as all-NaN float64 and is treated as untyped, so the output is all null instead of the key-type ValueError
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/lookup/pandas_lookup.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_pandas.py::TestPandasLookup::test_typed_all_null_source_checks_key_family
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_python_dict.py::TestPythonDictLookup::test_in_range_uint64_values_serve_int_keys
-->

- **Operations**: `lookup`.
- **Reference behavior**: The reference still checks a typed all-null column, so str keys on an int64 column raise `ValueError`, and it rejects a uint64 column.
- **Native pandas behavior**: A typed all-null int64 column arrives as all-NaN float64. A nullable `Int64` all-null column keeps its type and is checked like the reference (`TestPandasLookupNullableInt`). An all-null string column keeps the string dtype and is checked like the reference.
- **Mitigation kind**: Accepted divergence.
- **How**: Declared as a `gap` record on the Implementation. The column is treated as untyped and yields all nulls.
- **Regression signal**: `test_typed_all_null_source_checks_key_family` pins the all-null output via `typed_null_source_becomes_untyped()`.

### Python dict treats a typed all-null lookup source as untyped

<!-- machine-checked
operation: lookup
framework: python_dict
condition: python dict rows carry no dtype, so a typed all-null column is treated as untyped and yields all nulls instead of the key-type ValueError, and in-range uint64 values serve int keys where the reference rejects a uint64 column
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/lookup/python_dict_lookup.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/lookup/tests/test_python_dict.py::TestPythonDictLookup::test_typed_all_null_source_checks_key_family
-->

- **Operations**: `lookup`.
- **Reference behavior**: The reference still checks a typed all-null column, so str keys on an int64 column raise `ValueError`, and so do int keys on a typed all-null string column.
- **Native python dict behavior**: Rows carry no dtype, so in-range uint64 values serve int keys.
- **Mitigation kind**: Accepted divergence.
- **How**: Declared as a `gap` record on the Implementation. The column is treated as untyped and yields all nulls; in-range uint64 values serve int keys.
- **Regression signal**: `test_typed_all_null_source_checks_key_family` pins the all-null output and `test_in_range_uint64_values_serve_int_keys` the uint64 case.

### PyArrow splits `0.0` and `-0.0`

<!-- machine-checked
operation: aggregation, window_aggregation, resample
framework: pyarrow
condition: PyArrow's Table.group_by() and count_distinct treat 0.0 and -0.0 as distinct, unlike the reference and the other frameworks
mitigation_location:
- mloda/community/feature_groups/data_operations/aggregation/pyarrow_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/pyarrow_window_aggregation.py
- mloda/community/feature_groups/data_operations/row_changing/resample/pyarrow_resample.py
regression_test:
- mloda/testing/feature_groups/data_operations/aggregation/aggregation.py::AggregationTestBase::test_signed_zero_partition_keys
- mloda/testing/feature_groups/data_operations/aggregation/aggregation.py::AggregationTestBase::test_signed_zero_nunique_values
- mloda/testing/feature_groups/data_operations/row_preserving/window_aggregation/window_aggregation.py::WindowAggregationTestBase::test_signed_zero_partition_keys
- mloda/testing/feature_groups/data_operations/row_preserving/window_aggregation/window_aggregation.py::WindowAggregationTestBase::test_signed_zero_nunique_values
- mloda/testing/feature_groups/data_operations/row_changing/resample/resample.py::ResampleTestBase::test_signed_zero_partition_keys
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pyarrow.py::TestPyArrowAggregation::test_mixin_pinned_row[6-signed_zero-v__count_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pyarrow.py::TestPyArrowAggregation::test_mixin_pinned_row[7-signed_zero-v__nunique_agg]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pyarrow.py::TestPyArrowWindowAggregation::test_mixin_pinned_row[4-signed_zero-v__count_window]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pyarrow.py::TestPyArrowWindowAggregation::test_mixin_pinned_row[5-signed_zero-v__nunique_window]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pyarrow.py::TestPyArrowResample::test_mixin_pinned_row[26-partition_keys-v__resample_1_hour_count]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pyarrow.py::TestPyArrowResample::test_mixin_pinned_row[27-partition_keys-v__resample_1_hour_count]
-->

- **Operations**: `aggregation` and `window_aggregation` (partition keys and `nunique` values) and `resample` (partition keys).
- **Native behavior**: PyArrow hashes a float bitwise, so `0.0` and `-0.0` land in two groups and count as two distinct values. The reference, Pandas, Polars, DuckDB, SQLite and PythonDict merge them.
- **Mitigation kind**: Accepted divergence. A branch on the hot grouping path for a sign-of-zero edge case the canonical fixture does not exercise is not worth it. It is not a `divergences` record: a `value` record would penalize every PyArrow aggregation, and this key and value level edge case stays an entry ([When to add](#when-to-add-to-this-page)).
- **Regression signal**: the reference's merge is pinned by rows in `aggregation_pinning_rows.py`; `test_signed_zero_partition_keys` and `test_signed_zero_nunique_values` (in both `AggregationTestBase` and `WindowAggregationTestBase`) and `ResampleTestBase.test_signed_zero_partition_keys` pin each backend through `merges_signed_zero_keys()` (default `True`; `TestPyArrowAggregation`, `TestPyArrowWindowAggregation` and `TestPyArrowResample` override to `False`).

### Pandas and SQLite hold NaN as null

<!-- machine-checked
operation: aggregation, window_aggregation, resample, scalar_aggregate, frame_aggregate, point_arithmetic, scalar_arithmetic, rank, offset, ffill, ema, percentile, sessionization
framework: pandas, sqlite
condition: a float64 pandas column and the sqlite3 driver cannot hold NaN apart from null, so NaN and None tie in order_by, NaN and None partition keys merge, a NaN value or key reads back as null, a NaN operand or result becomes null and an all-NaN min/max returns null; the reference keeps NaN apart and returns NaN
mitigation_location:
- mloda/community/feature_groups/data_operations/pandas_helpers.py
- mloda/community/feature_groups/data_operations/aggregation/pandas_aggregation.py
- mloda/community/feature_groups/data_operations/aggregation/sqlite_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/ema/pandas_ema.py
- mloda/community/feature_groups/data_operations/row_preserving/ffill/pandas_ffill.py
- mloda/community/feature_groups/data_operations/row_preserving/ffill/sqlite_ffill.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/pandas_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/sqlite_frame_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/offset/pandas_offset.py
- mloda/community/feature_groups/data_operations/row_preserving/offset/sqlite_offset.py
- mloda/community/feature_groups/data_operations/row_preserving/percentile/pandas_percentile.py
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/pandas_point_arithmetic.py
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/sqlite_point_arithmetic.py
- mloda/community/feature_groups/data_operations/row_preserving/rank/pandas_rank.py
- mloda/community/feature_groups/data_operations/row_preserving/rank/sqlite_rank.py
- mloda/community/feature_groups/data_operations/row_changing/resample/pandas_resample.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/pandas_scalar_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/sqlite_scalar_aggregate.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/pandas_scalar_arithmetic.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/sqlite_scalar_arithmetic.py
- mloda/community/feature_groups/data_operations/row_preserving/sessionization/pandas_sessionization.py
- mloda/community/feature_groups/data_operations/row_preserving/sessionization/sqlite_sessionization.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/pandas_window_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/sqlite_window_aggregation.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/window_aggregation/window_aggregation.py::WindowAggregationTestBase::test_nan_orders_before_none
- mloda/testing/feature_groups/data_operations/row_preserving/frame_aggregate/frame_aggregate.py::FrameAggregateTestBase::test_nan_orders_before_none
- mloda/testing/feature_groups/data_operations/row_preserving/offset/offset.py::OffsetTestBase::test_nan_orders_before_none
- mloda/testing/feature_groups/data_operations/row_preserving/ffill/ffill.py::FfillTestBase::test_nan_orders_before_none
- mloda/testing/feature_groups/data_operations/row_preserving/ema/ema.py::EmaTestBase::test_nan_orders_before_none
- mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py::RankTestBase::test_nan_and_none_partition_keys
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_pinned_row[8-partition_keys-val__sum_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_pinned_row[11-partition_keys-v__sum_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_pinned_row[12-all_nan-val__min_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_pinned_row[13-all_nan-val__max_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_sqlite.py::TestSqliteAggregation::test_mixin_pinned_row[8-partition_keys-val__sum_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_sqlite.py::TestSqliteAggregation::test_mixin_pinned_row[11-partition_keys-v__sum_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_sqlite.py::TestSqliteAggregation::test_mixin_pinned_row[12-all_nan-val__min_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_sqlite.py::TestSqliteAggregation::test_mixin_pinned_row[13-all_nan-val__max_agg]
- mloda/community/feature_groups/data_operations/row_preserving/ema/tests/test_pandas.py::TestPandasEma::test_mixin_pinned_row[14-partition_keys-v__ema_3]
- mloda/community/feature_groups/data_operations/row_preserving/ema/tests/test_pandas.py::TestPandasEma::test_mixin_pinned_row[8-order_tiers-v__ema_3]
- mloda/community/feature_groups/data_operations/row_preserving/ema/tests/test_pandas.py::TestPandasEma::test_mixin_pinned_row[12-nan-v__ema_2]
- mloda/community/feature_groups/data_operations/row_preserving/ffill/tests/test_pandas.py::TestPandasFfill::test_mixin_pinned_row[10-partition_keys-v__ffill]
- mloda/community/feature_groups/data_operations/row_preserving/ffill/tests/test_pandas.py::TestPandasFfill::test_mixin_pinned_row[3-order_tiers-v__ffill]
- mloda/community/feature_groups/data_operations/row_preserving/ffill/tests/test_pandas.py::TestPandasFfill::test_mixin_pinned_row[7-nan-v__ffill]
- mloda/community/feature_groups/data_operations/row_preserving/ffill/tests/test_pandas.py::TestPandasFfill::test_mixin_pinned_row[8-nan-v__ffill]
- mloda/community/feature_groups/data_operations/row_preserving/ffill/tests/test_sqlite.py::TestSqliteFfill::test_mixin_pinned_row[10-partition_keys-v__ffill]
- mloda/community/feature_groups/data_operations/row_preserving/ffill/tests/test_sqlite.py::TestSqliteFfill::test_mixin_pinned_row[3-order_tiers-v__ffill]
- mloda/community/feature_groups/data_operations/row_preserving/ffill/tests/test_sqlite.py::TestSqliteFfill::test_mixin_pinned_row[7-nan-v__ffill]
- mloda/community/feature_groups/data_operations/row_preserving/ffill/tests/test_sqlite.py::TestSqliteFfill::test_mixin_pinned_row[8-nan-v__ffill]
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_mixin_pinned_row[8-order-v__cumsum]
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_mixin_pinned_row[16-partition_keys-v__cumsum]
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregateNullableInt::test_mixin_pinned_row[16-partition_keys-v__cumsum]
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_sqlite.py::TestSqliteFrameAggregate::test_mixin_pinned_row[8-order-v__cumsum]
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_sqlite.py::TestSqliteFrameAggregate::test_mixin_pinned_row[16-partition_keys-v__cumsum]
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_sqlite.py::TestSqliteFrameAggregateViewInput::test_mixin_pinned_row[16-partition_keys-v__cumsum]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_pinned_row[17-partition_keys-v__lag_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_pinned_row[3-order_tiers-v__lag_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_pinned_row[4-order_tiers-v__lead_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_pinned_row[7-nan-v__lag_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_pinned_row[8-nan-v__diff_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_pinned_row[14-nan-v__first_value_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_pinned_row[15-nan-v__last_value_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_mixin_pinned_row[17-partition_keys-v__lag_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_mixin_pinned_row[3-order_tiers-v__lag_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_mixin_pinned_row[4-order_tiers-v__lead_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_mixin_pinned_row[7-nan-v__lag_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_mixin_pinned_row[8-nan-v__diff_1_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_mixin_pinned_row[14-nan-v__first_value_offset]
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_mixin_pinned_row[15-nan-v__last_value_offset]
- mloda/community/feature_groups/data_operations/row_preserving/percentile/tests/test_pandas.py::TestPandasPercentile::test_mixin_pinned_row[16-partition_keys-v__p50_percentile]
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_pandas.py::TestPandasPointArithmetic::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_sqlite.py::TestSqlitePointArithmetic::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[20-partition_keys-o__row_number_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[3-order_tiers-o__row_number_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[4-order_tiers-o__rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[5-order_tiers-o__dense_rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[17-top_bottom-o__top_2_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[20-partition_keys-o__row_number_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[3-order_tiers-o__row_number_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[4-order_tiers-o__rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[5-order_tiers-o__dense_rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[17-top_bottom-o__top_2_ranked]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[20-nan-v__resample_1_hour_min]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[21-nan-v__resample_1_hour_max]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[24-partition_keys-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[25-partition_keys-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_pandas.py::TestPandasScalarAggregate::test_mixin_pinned_row[1-all_nan-v__min_scalar]
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_pandas.py::TestPandasScalarAggregate::test_mixin_pinned_row[2-all_nan-v__max_scalar]
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_sqlite.py::TestSqliteScalarAggregate::test_mixin_pinned_row[1-all_nan-v__min_scalar]
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_sqlite.py::TestSqliteScalarAggregate::test_mixin_pinned_row[2-all_nan-v__max_scalar]
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/tests/test_pandas.py::TestPandasScalarArithmetic::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/tests/test_sqlite.py::TestSqliteScalarArithmetic::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_preserving/sessionization/tests/test_pandas.py::TestPandasSessionization::test_mixin_pinned_row[8-nan_none_keys-ts__sessionize_30_minute]
- mloda/community/feature_groups/data_operations/row_preserving/sessionization/tests/test_sqlite.py::TestSqliteSessionization::test_mixin_pinned_row[8-nan_none_keys-ts__sessionize_30_minute]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pandas.py::TestPandasWindowAggregation::test_mixin_pinned_row[6-order-v__last_window]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pandas.py::TestPandasWindowAggregation::test_mixin_pinned_row[7-order-v__first_window]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pandas.py::TestPandasWindowAggregation::test_mixin_pinned_row[8-partition_keys-v__max_window]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pandas.py::TestPandasWindowAggregation::test_mixin_pinned_row[9-all_nan-val__min_window]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pandas.py::TestPandasWindowAggregation::test_mixin_pinned_row[10-all_nan-val__max_window]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_sqlite.py::TestSqliteWindowAggregation::test_mixin_pinned_row[8-partition_keys-v__max_window]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_sqlite.py::TestSqliteWindowAggregation::test_mixin_pinned_row[9-all_nan-val__min_window]
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_sqlite.py::TestSqliteWindowAggregation::test_mixin_pinned_row[10-all_nan-val__max_window]
-->

- **Operations**: every operation above on Pandas and SQLite (`ema` and `percentile` on Pandas only; `resample` on Pandas only).
- **Native behavior**: on `order_by = [None, nan, 1.0]` the reference gives window `last` `[10, 10, 10]` and frame `cumsum` `[60, 50, 30]`; Pandas and SQLite tie NaN and None, giving `[20, 20, 20]` and `[40, 60, 30]`. On rank partition keys `[None, NaN, None]` ordered by `[1, 2, 3]`, `row_number`, `rank` and `dense_rank` give `[1, 1, 2]` on the reference and `[1, 2, 3]` merged. A NaN value (offset, ffill, ema) or a NaN partition key (aggregation row 8, resample row 24) reads back as null, a NaN operand or result of point and scalar arithmetic becomes null, and an all-NaN `min`/`max` (aggregation, window aggregation, scalar aggregate, resample) returns null where the reference returns NaN. PythonDict, DuckDB, Polars and the reference keep NaN apart from None.
- **Where it lives**: Pandas (a float64 column cannot tell NaN from null) and SQLite (the driver coerces NaN to NULL on ingest).
- **Mitigation kind**: Accepted divergence, declared on the framework, not per operation: `ComputeFramework.nan_is_null()` is `True` for `PandasDataFrame` and `SqliteFramework`. It replaces the former per-operation records, so explain, the plan lock and lineage no longer list these behaviours per operation; the planner marks `potential_nan_null_loss` on a transfer into such a framework. No `allow_variants` opt-in is needed. What an operation chooses to do with a missing value (skip NaN, not count it) stays a `nan_as_null` record, see [Pandas and SQLite cannot tell NaN from null](#pandas-and-sqlite-cannot-tell-nan-from-null).
- **Regression signal**: `DataOpsTestBase.framework_nan_is_null()` reads the flag, and `orders_nan_before_none()` is its negation. The family bases gate their pins on it, so each twin's `test_mixin_pinned_row` pins the null reading and the reference result is pinned everywhere else. `test_nan_orders_before_none` and `RankTestBase.test_nan_and_none_partition_keys` assert the tie and the merge per family.

### PythonDict, Pandas and SQLite rank tie None and NaN in order-value runs; PyArrow >= 25, DuckDB, and Polars rank them apart

<!-- machine-checked
operation: rank
framework: python_dict, sqlite, duckdb, pandas, polars_lazy
condition: order_values_equal (python_dict) and SQLite's own RANK()/DENSE_RANK() tie None and NaN into one rank run; PyArrow >= 25.0's pc.rank, DuckDB's RANK()/DENSE_RANK(), and Polars' .rank() rank NaN and NULL as distinct tiers
mitigation_location:
- mloda/community/feature_groups/data_operations/python_dict_helpers.py
- mloda/community/feature_groups/data_operations/row_preserving/rank/python_dict_rank.py
- mloda/testing/feature_groups/data_operations/row_preserving/rank/reference.py
regression_test:
- mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py::RankTestBase::test_none_and_nan_order_by_rank
- mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py::RankTestBase::test_none_and_nan_order_by_dense_rank
- mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py::RankTestBase::test_none_and_nan_order_by_percent_rank
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[3-order_tiers-o__row_number_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[4-order_tiers-o__rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[5-order_tiers-o__dense_rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_pandas.py::TestPandasRank::test_mixin_pinned_row[17-top_bottom-o__top_2_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[3-order_tiers-o__row_number_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[4-order_tiers-o__rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[5-order_tiers-o__dense_rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_sqlite.py::TestSqliteRank::test_mixin_pinned_row[17-top_bottom-o__top_2_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_python_dict.py::TestPythonDictRank::test_mixin_pinned_row[3-order_tiers-o__row_number_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_python_dict.py::TestPythonDictRank::test_mixin_pinned_row[4-order_tiers-o__rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_python_dict.py::TestPythonDictRank::test_mixin_pinned_row[5-order_tiers-o__dense_rank_ranked]
- mloda/community/feature_groups/data_operations/row_preserving/rank/tests/test_python_dict.py::TestPythonDictRank::test_mixin_pinned_row[17-top_bottom-o__top_2_ranked]
-->

- **Operations**: `rank` (`rank`, `dense_rank`, `percent_rank`; the same tiering also reaches `row_number`/`ntile_N`/`top_N`/`bottom_N`, but only these three collapse ties into one shared output value).
- **Where it lives**: `mloda/community/feature_groups/data_operations/python_dict_helpers.py` (`is_null_like`, `nulls_last_sort_key`, `order_values_equal`), consumed by `PythonDictRank`. `reference_rank` orders through the kit kernel's `order_key`, not PythonDict's helpers.
- **Reference behavior**: PyArrow >= 25.0's `pc.rank` ranks NaN as a distinct value ahead of null under any `null_placement` (PyArrow < 25.0 tied them); DuckDB's `RANK()` and Polars' `.rank()` do the same. On `order_by = [None, nan, None, 1.0]` all three, and `reference_rank`, give `[3, 2, 3, 1]`.
- **Cross-framework check**: PythonDict, pandas and SQLite give `[2, 2, 2, 1]` (None and NaN tied). Pandas and SQLite tie because they hold NaN as null (see [Pandas and SQLite hold NaN as null](#pandas-and-sqlite-hold-nan-as-null)), a framework flag, not a record. PythonDict is the only backend that can represent both and chooses to tie them, so only `PythonDictRank` declares a `nan_as_null` variant record, see [Declared divergence records](#declared-divergence-records); it runs only for a feature whose group options set `allow_variants: "nan_as_null"`, otherwise another framework serves the step, or resolution fails naming the option.
- **Mitigation kind**: Accepted divergence (no mitigation attempted).
- **How**: `nulls_last_sort_key` and `order_values_equal` fold NaN and `None` into one null-like tier (`is_null_like`) on purpose: this fixes a tie-run-splitting bug where a NaN row could sort between two None rows and break the run. Splitting them would trade agreement with pandas for agreement with PyArrow 25/DuckDB/Polars, a lateral move, and reopen that bug, so the divergence is documented instead of mitigated.
- **Regression signal**: `RankTestBase.ranks_none_and_nan_apart()` is `False` exactly for the three tying implementations: PythonDict (its record) and Pandas and SQLite (`framework_nan_is_null()`). The three shared tests `test_none_and_nan_order_by_rank` / `_dense_rank` / `_percent_rank` in `mloda/testing/feature_groups/data_operations/row_preserving/rank/rank.py` pin `reference_rank` at `[3, 2, 3, 1]` and each backend at its own choice, so a change in any backend's or the reference's tie behavior fails that backend's run.

### Pandas, DuckDB and SQLite return aggregation and resample groups in sorted order

<!-- machine-checked
operation: aggregation, resample
framework: pandas, duckdb, sqlite
condition: Pandas and DuckDB return groups (aggregation) and buckets (resample) sorted by key, and SQLite's GROUP BY (no ORDER BY) returns aggregation groups ascending with a NULL key first, while the reference returns first-occurrence order; DuckDB also places a NaN partition key before None
mitigation_location:
- mloda/community/feature_groups/data_operations/aggregation/pandas_aggregation.py
- mloda/community/feature_groups/data_operations/aggregation/duckdb_aggregation.py
- mloda/community/feature_groups/data_operations/aggregation/sqlite_aggregation.py
- mloda/community/feature_groups/data_operations/row_changing/resample/pandas_resample.py
- mloda/community/feature_groups/data_operations/row_changing/resample/duckdb_resample.py
regression_test:
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_pinned_row[8-partition_keys-val__sum_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_duckdb.py::TestDuckdbAggregation::test_mixin_pinned_row[8-partition_keys-val__sum_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_duckdb.py::TestDuckdbAggregation::test_mixin_pinned_row[11-partition_keys-v__sum_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_sqlite.py::TestSqliteAggregation::test_mixin_pinned_row[8-partition_keys-val__sum_agg]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[1-bucket-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[7-rows-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_pinned_row[24-partition_keys-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_duckdb.py::TestDuckdbResample::test_mixin_pinned_row[1-bucket-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_duckdb.py::TestDuckdbResample::test_mixin_pinned_row[7-rows-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_duckdb.py::TestDuckdbResample::test_mixin_pinned_row[24-partition_keys-v__resample_1_hour_sum]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_duckdb.py::TestDuckdbResample::test_mixin_pinned_row[25-partition_keys-v__resample_1_hour_sum]
-->

- **Operations**: `aggregation` (partition key row 8 and, on DuckDB, 11) and `resample` (rows 1, 7, 24 and, on DuckDB, 25). SQLite has no resample.
- **Native behavior**: Pandas groupby sorts the keys and DuckDB orders by the partition columns (`rel.order(partition_cols)`), so groups come out sorted, with a NaN key after every real key. SQLite's sorter-based `GROUP BY` returns groups ascending with the NULL key (NaN read as NULL) first, since SQLite orders NULL below every value. The reference keeps first-occurrence order.
- **Mitigation kind**: Accepted divergence. Group order is not part of the result contract. Pandas and DuckDB sort natively; SQL does not promise SQLite's order, so its twin pin catches a change.
- **Regression signal**: each twin's `test_mixin_pinned_row` pins the sorted rows. Row 8's keys are unsorted with the NaN group between them, so first-occurrence, null-last and null-first orders all differ.

### SQLite and DuckDB 1.x return a merged signed-zero key as +0.0

<!-- machine-checked
operation: aggregation, resample
framework: sqlite, duckdb
condition: when `0.0` and `-0.0` merge into one partition key, SQLite (aggregation) and DuckDB below 2 (aggregation, resample) return the key as `0.0`; the reference keeps the first-seen sign
mitigation_location:
- mloda/community/feature_groups/data_operations/aggregation/sqlite_aggregation.py
- mloda/community/feature_groups/data_operations/aggregation/duckdb_aggregation.py
- mloda/community/feature_groups/data_operations/row_changing/resample/duckdb_resample.py
regression_test:
- mloda/community/feature_groups/data_operations/aggregation/tests/test_sqlite.py::TestSqliteAggregation::test_mixin_pinned_row[6-signed_zero-v__count_agg]
- mloda/community/feature_groups/data_operations/aggregation/tests/test_duckdb.py::TestDuckdbAggregation::test_mixin_pinned_row[6-signed_zero-v__count_agg]
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_duckdb.py::TestDuckdbResample::test_mixin_pinned_row[27-partition_keys-v__resample_1_hour_count]
-->

- **Operations**: `aggregation` (signed-zero row 6, SQLite and DuckDB) and `resample` (row 27, DuckDB).
- **Native behavior**: the group key is normalised to `0.0`, so the negative sign of a first-seen `-0.0` is lost. The groups themselves merge correctly, unlike [PyArrow](#pyarrow-splits-00-and--00). DuckDB 2 keeps the sign.
- **Mitigation kind**: Accepted divergence. The sign of a zero key does not affect grouped arithmetic.
- **Regression signal**: each twin's `test_mixin_pinned_row` pins the `0.0` key.

### Integer arithmetic does not raise on overflow

<!-- machine-checked
operation: point_arithmetic, scalar_arithmetic
framework: pandas, polars_lazy, python_dict, sqlite
condition: add, subtract and multiply on integers that overflow the result width return a wrapped, widened or unbounded value instead of raising
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/arithmetic/base.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_pandas.py::TestPandasPointArithmetic::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_polars_lazy.py::TestPolarsLazyPointArithmetic::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_python_dict.py::TestPythonDictPointArithmetic::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/point_arithmetic/tests/test_sqlite.py::TestSqlitePointArithmetic::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/tests/test_pandas.py::TestPandasScalarArithmetic::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/tests/test_polars_lazy.py::TestPolarsLazyScalarArithmetic::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/tests/test_python_dict.py::TestPythonDictScalarArithmetic::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/scalar_arithmetic/tests/test_sqlite.py::TestSqliteScalarArithmetic::test_mixin_integer_overflow
-->

- **Operations**: `point_arithmetic` and `scalar_arithmetic` `add`/`subtract`/`multiply`.
- **Where it lives**: the overflow records in `arithmetic/base.py`.
- **Reference behavior**: Integer overflow is an error, as on DuckDB and PyArrow.
- **Native behavior**: Pandas and Polars lazy wrap at the operand width; PythonDict returns the unbounded result; SQLite turns an int64 overflow into REAL.
- **Mitigation kind**: Accepted divergence, declared as `GAP` records so DuckDB is not preferred for every arithmetic step.
- **Regression signal**: `test_mixin_integer_overflow` fails if a backend starts raising.

### Offset diff does not raise on int64 overflow

<!-- machine-checked
operation: offset
framework: pandas, sqlite
condition: diff_N on an integer source whose difference is outside the int64 range returns a wrapped or REAL value instead of raising
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/offset/base.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_mixin_integer_overflow
-->

- **Operations**: `offset` `diff_N` on an integer source.
- **Where it lives**: the diff overflow records in `offset/base.py`.
- **Reference behavior**: An int64 overflow is an error, as on DuckDB, Polars and PythonDict.
- **Native behavior**: Pandas wraps the overflow; SQLite turns it into REAL. Pandas rejects uint64 values of 2**63 or more up front and SQLite cannot ingest them.
- **Mitigation kind**: Accepted divergence, declared as `gap` records rather than `value` because a ranking penalty would move every diff off pandas and SQLite.
- **Regression signal**: `test_mixin_integer_overflow` fails if a backend starts raising.

### Integer sums do not raise outside int64 or uint64

<!-- machine-checked
operation: aggregation, scalar_aggregate, window_aggregation, frame_aggregate, resample
framework: pandas, polars_lazy, pyarrow, python_dict
condition: a sum of an integer column outside the int64 or uint64 range returns a wrapped, unbounded or float64 value instead of raising
mitigation_location:
- mloda/community/feature_groups/data_operations/base.py
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/pandas_frame_aggregate.py
regression_test:
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pandas.py::TestPandasAggregation::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/aggregation/tests/test_polars_lazy.py::TestPolarsLazyAggregation::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pyarrow.py::TestPyArrowAggregation::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/aggregation/tests/test_python_dict.py::TestPythonDictAggregation::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_pandas.py::TestPandasScalarAggregate::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_polars_lazy.py::TestPolarsLazyScalarAggregate::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_pyarrow.py::TestPyArrowScalarAggregate::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_python_dict.py::TestPythonDictScalarAggregate::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pandas.py::TestPandasWindowAggregation::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_polars_lazy.py::TestPolarsLazyWindowAggregation::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pyarrow.py::TestPyArrowWindowAggregation::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_python_dict.py::TestPythonDictWindowAggregation::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_polars_lazy.py::TestPolarsLazyFrameAggregate::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_python_dict.py::TestPythonDictFrameAggregate::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pandas.py::TestPandasResample::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_polars_lazy.py::TestPolarsLazyResample::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pyarrow.py::TestPyArrowResample::test_mixin_integer_overflow
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_python_dict.py::TestPythonDictResample::test_mixin_integer_overflow
-->

- **Operations**: `sum` of `aggregation`, `scalar_aggregate`, `window_aggregation`, `frame_aggregate` and `resample`.
- **Where it lives**: the sum overflow records in `data_operations/base.py`, and the pandas frame sum `gap` record on `PandasFrameAggregate`.
- **Reference behavior**: An out-of-range integer sum is an error, as on DuckDB and SQLite.
- **Native behavior**: Pandas, Polars lazy and PyArrow wrap; PythonDict returns the unbounded sum; pandas frame sums are float64 and return a float instead of raising.
- **Mitigation kind**: Accepted divergence, declared as `gap` records so the sum steps do not move to DuckDB or SQLite.
- **Regression signal**: `test_mixin_integer_overflow` fails if a backend starts raising.

### PyArrow `round_temporal` shifts the month and year midpoint by the UTC offset

<!-- machine-checked
operation: time_bucketization
framework: pyarrow
condition: round_temporal to month or year on a non-UTC zone moves the midpoint by the column's UTC offset
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/pyarrow_time_bucketization.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/tests/test_pyarrow.py::TestPyArrowTimeBucketization::test_mixin_pinned_row
-->

- **Operations**: `time_bucketization` (`round` to `month` or `year`).
- **Reference behavior**: The midpoint lies on the column's own wall clock: January rounds up from the 16th at 12:00 on every fixed offset.
- **Native PyArrow behavior**: `pc.round_temporal` moves that midpoint by the UTC offset: at `+05:00` it rounds up from 07:00, at `-05:00` 12:00 still rounds down.
- **Mitigation kind**: Implementation fix.
- **How**: For month and year the implementation composes the result from the floor, the next boundary and a native comparison instead of calling `round_temporal`.
- **Regression signal**: The fixed-offset `wall_clock` rows of `round_1_month` and `round_1_year` in `test_mixin_pinned_row` fail if `round_temporal` comes back.

### Older PyArrow grouped extrema return infinities for all-NaN buckets

<!-- machine-checked
operation: resample, aggregation, window_aggregation, scalar_aggregate
framework: pyarrow
condition: PyArrow releases before 26 (14.0.1, 21.0.0 and 22.0.0 verified; 26.0.0 returns NaN) min and max, grouped or over the whole column, return positive and negative infinity when every non-null value in a bucket, group, partition or column is NaN
mitigation_location:
- mloda/community/feature_groups/data_operations/pyarrow_helpers.py
- mloda/community/feature_groups/data_operations/row_changing/resample/pyarrow_resample.py
- mloda/community/feature_groups/data_operations/aggregation/pyarrow_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/pyarrow_window_aggregation.py
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/pyarrow_scalar_aggregate.py
regression_test:
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pyarrow.py::TestPyArrowResample::test_min_max_nan_and_infinity_multi_aggregation
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pyarrow.py::TestPyArrowResample::test_mixin_nan_policy
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pyarrow.py::TestPyArrowAggregation::test_min_max_all_nan_group
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pyarrow.py::TestPyArrowAggregation::test_min_max_all_nan_under_mask
- mloda/community/feature_groups/data_operations/aggregation/tests/test_pyarrow.py::TestPyArrowAggregation::test_min_max_repair_survives_helper_name_collision_across_sources
- mloda/community/feature_groups/data_operations/row_preserving/window_aggregation/tests/test_pyarrow.py::TestPyArrowWindowAggregation::test_min_max_all_nan_partition
- mloda/community/feature_groups/data_operations/row_preserving/scalar_aggregate/tests/test_pyarrow.py::TestPyArrowScalarAggregate::test_min_max_all_nan_column
-->

- **Operations**: `resample`, `aggregation` and `window_aggregation` (`min`/`max` per bucket, group or partition); `scalar_aggregate` (`min`/`max` over the column).
- **Reference behavior**: Mixed inputs ignore NaN; an all-NaN one keeps NaN, an all-null one stays null. Real infinities remain valid extrema.
- **Native PyArrow behavior**: All-NaN `min` returns `+inf` and all-NaN `max` returns `-inf`.
- **Mitigation kind**: Implementation fix. A native `all(is_nan(value))` flag finds the all-NaN cases and `restore_all_nan_extrema` (`pyarrow_helpers.py`) restores NaN there only.
- **Regression signal**: The listed tests cover float32 and float64 with NaN, null and infinity mixtures; only `tox -e pyarrow14` proves the repair, since PyArrow 26 already returns NaN.

### PyArrow before 22 cannot run temporal kernels on numeric fixed-offset zones

<!-- machine-checked
operation: time_bucketization, datetime, resample
framework: pyarrow
condition: on PyArrow 14.0.1 through 21.x temporal kernels cannot resolve numeric timezone strings such as +05:00, -03:30 and +00:00
mitigation_location:
- mloda/community/feature_groups/data_operations/pyarrow_helpers.py
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/pyarrow_time_bucketization.py
- mloda/community/feature_groups/data_operations/row_preserving/datetime/pyarrow_datetime.py
- mloda/community/feature_groups/data_operations/row_changing/resample/pyarrow_resample.py
regression_test:
- mloda/community/feature_groups/data_operations/tests/test_pyarrow_temporal_zones.py::test_temporal_timezone_support
- mloda/community/feature_groups/data_operations/tests/test_pyarrow_temporal_zones.py::test_resample_timezone_support
- mloda/community/feature_groups/data_operations/tests/test_pyarrow_helpers.py::test_fixed_offset_unsupported_by_zone
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/tests/test_pyarrow.py::TestPyArrowTimeBucketization::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_preserving/datetime/tests/test_pyarrow.py::TestPyArrowDateTimeExtraction::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_changing/resample/tests/test_pyarrow.py::TestPyArrowResample::test_mixin_pinned_row
-->

- **Operations**: `time_bucketization`, `datetime` extraction and `resample`.
- **Reference behavior**: Numeric fixed offsets use their own wall clock.
- **Native PyArrow behavior**: Releases before 22 raise a timezone-database error for numeric-zone columns (empty ones pass). Naive, UTC and named zones such as `Etc/GMT-5` work. [Arrow 22.0.0](https://arrow.apache.org/release/22.0.0.html) first includes numeric timezone support.
- **Mitigation kind**: Up-front `ValueError` (for `resample`, on the time column) naming the offset and required PyArrow version, decided from the column type so empty and all-null inputs behave alike.
- **Regression signal**: `tox -e pyarrow14` runs the PyArrow suites at 14.0.1; older releases must reject only numeric-zone inputs.

### Polars lazy cannot hold a sub-hour fixed offset

<!-- machine-checked
operation: time_bucketization
framework: polars_lazy
condition: a tz-aware source with a sub-hour fixed offset (for example +05:30) fails in the framework transfer before the group runs
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/polars_lazy_time_bucketization.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/tests/test_polars_lazy.py::TestPolarsLazyTimeBucketization::test_sub_hour_offset_still_unsupported
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/tests/test_polars_lazy.py::TestPolarsLazyTimeBucketization::test_mixin_pinned_row
-->

- **Operations**: `time_bucketization`.
- **Reference behavior**: A half-hour offset is bucketed on its own wall clock.
- **Native Polars behavior**: `pl.from_arrow` is not reached: the framework transfer raises `ValueError` naming the column and the zone, before the group runs.
- **Mitigation kind**: Accepted limitation. Not declared in `divergences`: the failure comes from ingest, not from the op.
- **Regression signal**: `test_mixin_pinned_row` skips the sub-hour rows via `holds_sub_hour_offset()`; the sentinel test fails if Polars starts accepting them.

### SQLite time bucketization rejects a non-UTC offset

<!-- machine-checked
operation: time_bucketization
framework: sqlite
condition: a tz-aware source with a non-UTC offset is rejected, because TEXT storage keeps the offset but not the IANA zone
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/sqlite_time_bucketization.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/tests/test_sqlite_result_type.py::TestSqliteResultTypeContract::test_non_utc_tz_aware_rejected
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/tests/test_sqlite.py::TestSqliteTimeBucketization::test_mixin_pinned_row
-->

- **Operations**: `time_bucketization`.
- **Reference behavior**: A non-UTC zone is bucketed on its own wall clock and keeps its zone.
- **Native SQLite behavior**: Only the numeric offset survives in TEXT, which is not enough for DST-correct bucket math.
- **Mitigation kind**: Rejection with a `ValueError` that suggests converting to UTC or using another backend.
- **How**: The SQLite test class overrides `rejects_non_utc_source()`, so `test_mixin_pinned_row` asserts the up-front `ValueError` for non-UTC rows.
- **Regression signal**: The rejection test fails if SQLite starts accepting such a column.

### SQLite time bucketization accepts ISO 8601 text with a time of day

<!-- machine-checked
operation: time_bucketization
framework: sqlite
condition: a TEXT source holding ISO 8601 date-and-time values is accepted as a timestamp, while the reference rejects a string source
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/sqlite_time_bucketization.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/tests/test_sqlite.py::TestSqliteSourceShapes::test_accepted_value_bucketed
- mloda/community/feature_groups/data_operations/row_preserving/time_bucketization/tests/test_sqlite.py::TestSqliteSourceShapes::test_non_timestamp_value_rejected
-->

- **Operations**: `time_bucketization`.
- **Reference behavior**: A string source raises `ValueError` as a non-timestamp column.
- **Native SQLite behavior**: SQLite has no timestamp type, so after ingest every timestamp column is TEXT and a string column cannot be told apart from it. A TEXT value in ISO 8601 form with a time of day is bucketed; non-text, date-only, time-only and padded values are rejected.
- **Mitigation kind**: Accepted divergence. The column type is lost on ingest.
- **How**: The SQLite source check inspects the values instead of the type. Not declared in `divergences`, since a `gap` record would flag every SQLite time bucketization plan ([When to add](#when-to-add-to-this-page)).
- **Regression signal**: `test_accepted_value_bucketed` fails if such text stops being bucketed, and `test_non_timestamp_value_rejected` fails if date-only or time-only text starts being accepted.

### SQLite datetime extraction judges a hint-less or text source by its values

<!-- machine-checked
operation: datetime
framework: sqlite
condition: a source without a date or timestamp type hint is judged by its values, so ISO 8601 date-and-time text is accepted while the reference rejects a string source, and an all-null hint-less column yields nulls for hour, minute and second where the reference rejects a DATE
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/datetime/sqlite_datetime.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/datetime/tests/test_sqlite.py::TestSqliteSourceShapes::test_string_timestamp_accepted
- mloda/community/feature_groups/data_operations/row_preserving/datetime/tests/test_sqlite.py::TestSqliteSourceShapes::test_source_without_time_of_day_rejected
- mloda/community/feature_groups/data_operations/row_preserving/datetime/tests/test_sqlite.py::TestSqliteDateTimeExtractionComputedInput::test_all_null_timestamp_column
-->

- **Operations**: `datetime` field extraction.
- **Reference behavior**: A string source raises `ValueError`, and `hour`, `minute` and `second` raise on a DATE source.
- **Native SQLite behavior**: A computed or plain-table column carries no type hint, and text cannot tell a DATE from a timestamp.
- **Mitigation kind**: Rejection where the values show it, accepted divergence otherwise.
- **How**: A date hint rejects and a timestamp hint accepts. Any other column (no hint, a string hint) is rejected for `hour`, `minute` and `second` when a non-null value lacks an `HH:` time of day after the date, the same check time bucketization uses; a null type hint is rejected. An all-null hint-less column has no value to judge and yields nulls. Not declared in `divergences`, since a `gap` record would flag every SQLite datetime plan ([When to add](#when-to-add-to-this-page)).
- **Regression signal**: `test_string_timestamp_accepted` fails if such text stops being extracted, `test_source_without_time_of_day_rejected` fails if date-only or non-text values start being accepted, and the computed-input `test_all_null_timestamp_column` fails if an all-null hint-less column starts being rejected.

### Python dict datetime extraction cannot judge an all-null or empty source

<!-- machine-checked
operation: datetime
framework: python_dict
condition: rows carry no dtype, so an all-null or empty column of any type yields nulls or no rows where the reference rejects a DATE source for hour, minute and second and a non-temporal source for every op
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/datetime/python_dict_datetime.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/datetime/tests/test_python_dict.py::TestPythonDictDateTimeExtraction::test_all_null_or_empty_source_yields_nulls
- mloda/community/feature_groups/data_operations/row_preserving/datetime/tests/test_python_dict.py::TestPythonDictDateTimeExtraction::test_time_of_day_op_on_date_source_raises_value_error
- mloda/community/feature_groups/data_operations/row_preserving/datetime/tests/test_python_dict.py::TestPythonDictDateTimeExtraction::test_non_datetime_source_year_raises_value_error
-->

- **Operations**: `datetime` field extraction.
- **Reference behavior**: `hour`, `minute` and `second` raise on a DATE source, and every op raises on a non-temporal source.
- **Native Python dict behavior**: Rows carry no dtype, so an all-null DATE column, or one of any other type, looks like an all-null timestamp column, for which nulls are correct.
- **Mitigation kind**: Rejection where the values show it, accepted divergence otherwise.
- **How**: A non-null non-date value is rejected for every op, and a non-null bare date for `hour`, `minute` and `second`; an all-null or empty column yields nulls. Not declared in `divergences`, since a `gap` record would flag every Python dict datetime plan ([When to add](#when-to-add-to-this-page)).
- **Regression signal**: `test_all_null_or_empty_source_yields_nulls` fails if such a column starts being rejected, and `test_time_of_day_op_on_date_source_raises_value_error` and `test_non_datetime_source_year_raises_value_error` fail if a non-null bare date or non-date value stops being rejected.

### Pandas offset rejects a uint64 diff or pct_change source of 2**63 or more

<!-- machine-checked
operation: offset
framework: pandas
condition: a uint64 source with a non-null value of 2**63 or more is rejected for diff and pct_change, because the value does not fit int64
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/offset/pandas_offset.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_pandas.py::TestPandasOffset::test_mixin_pinned_row
-->

- **Operations**: `offset` (`diff_N`, `pct_change_N`).
- **Reference behavior**: The uint64 difference is exact.
- **Native pandas behavior**: There is no 128-bit integer, so a uint64 subtraction wraps; smaller values are cast to `Int64` and subtracted exactly. A uint64 column with nulls reaches production pandas as float64, is not rejected, and loses precision above 2**53.
- **Mitigation kind**: Rejection with a `ValueError` that suggests Polars or DuckDB.
- **How**: The pandas test class overrides `rejects_uint64_above_int64()`, so `test_mixin_pinned_row` asserts the `ValueError` for such rows.
- **Regression signal**: The pinned-row test fails if pandas stops raising.

### SQLite offset rejects a timestamp diff source

<!-- machine-checked
operation: offset
framework: sqlite
condition: a timestamp source is rejected for diff, because SQLite holds timestamps as text and has no duration type for the result
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/offset/sqlite_offset.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_non_numeric_source_rejected_for_diff_and_pct_change
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_sqlite.py::TestSqliteOffset::test_diff_over_timestamp_source_is_elapsed_time
-->

- **Operations**: `offset` (`diff_N`).
- **Reference behavior**: A timestamp diff is a duration in the source's unit.
- **Native SQLite behavior**: Timestamps are ISO text, and text subtraction reads the leading year, so the diff is 0.
- **Mitigation kind**: Rejection with a `ValueError` naming the column. A non-numeric source is rejected for diff and pct_change; the reference also raises for date and string sources. A typed column is judged by its declared type, so an all-null timestamp column is rejected too; a computed column is judged by its values, so an all-null one yields nulls. A bool source raises for diff and pct_change on the reference and every backend; SQLite reads it from the relation's type hint, so a bool computed in SQL without one is missed and still computed as 0/1, including `lag_N` or `first_value` of a bool (hinted int64).
- **How**: The check runs before the window. The SQLite test class overrides `rejects_timestamp_diff()`. Not declared in `divergences`, since a `gap` record would flag every SQLite diff plan ([When to add](#when-to-add-to-this-page)).
- **Regression signal**: The regression tests fail if SQLite stops raising for a timestamp source.

### DuckDB offset returns a timestamp diff as an INTERVAL

<!-- machine-checked
operation: offset
framework: duckdb
condition: a timestamp diff is an INTERVAL with microsecond resolution instead of a duration in the source's unit
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/offset/duckdb_offset.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_duckdb.py::TestDuckdbOffset::test_diff_over_timestamp_source_is_elapsed_time
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_duckdb.py::TestDuckdbOffset::test_diff_over_nanosecond_source_rejected
- mloda/community/feature_groups/data_operations/row_preserving/offset/tests/test_duckdb.py::TestDuckdbOffset::test_diff_over_nanosecond_source_matches_reference
-->

- **Operations**: `offset` (`diff_N`).
- **Reference behavior**: A duration in the source's unit.
- **Native DuckDB behavior**: DuckDB has no duration type. An INTERVAL reads back from Arrow as `month_day_nano_interval` with 24-hour days, so 25 hours is one day and one hour. DuckDB would round a `TIMESTAMP_NS` difference to microseconds and cannot subtract `TIMESTAMPTZ_NS`, so a `TIMESTAMP_NS` source with sub-microsecond digits and any `TIMESTAMPTZ_NS` source are rejected with a `ValueError`.
- **Mitigation kind**: Accepted divergence. The elapsed time is the same at microsecond resolution.
- **How**: The shared test converts the INTERVAL to a `timedelta` before comparing.
- **Regression signal**: The regression test fails if the elapsed time across a DST change differs from the reference.

### Pandas rolling and expanding sums of an integer or bool column are float64

<!-- machine-checked
operation: frame_aggregate
framework: pandas
condition: a rolling, expanding or time-window sum of an integer or bool column returns float64 instead of the pinned INT64 or UINT64, and the float64 sum loses precision above 2**53
mitigation_location:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/pandas_frame_aggregate.py
regression_test:
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_mixin_pinned_row
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_mixin_pinned_row[25-precision-v__cumsum]
- mloda/community/feature_groups/data_operations/row_preserving/frame_aggregate/tests/test_pandas.py::TestPandasFrameAggregate::test_mixin_pinned_type_divergences_excuse_a_column
-->

- **Operations**: `frame_aggregate` (`sum`, including `cumsum`).
- **Reference behavior**: The sum of a signed integer column is INT64 and of an unsigned or bool one UINT64.
- **Native pandas behavior**: Rolling and expanding windows compute in float64, so the sum is float64 whatever the source type and loses precision above 2**53.
- **Mitigation kind**: Declared `TYPE` record on `PandasFrameAggregate`; no lossless native fix exists. The precision loss is a `value` record on `sum`, pinned by the `precision` row in `test_mixin_pinned_row`.
- **How**: The record excuses the `sum` output columns of the pinned type check only.
- **Regression signal**: `test_mixin_pinned_row` fails if another output column changes type, and `test_mixin_pinned_type_divergences_excuse_a_column` fails once pandas keeps the type and the record excuses nothing.

---

## Declared divergence records

The divergences that stay in a result are declared on the Implementation as `Divergence` records, which the planner, `explain`, the plan lock and lineage read. The table below is generated from them, so do not edit it by hand; a drift check in `mloda/community/feature_groups/data_operations/tests/test_known_divergences.py` fails when it is stale.

<!-- BEGIN GENERATED: declared-divergences -->

Rendered from each Implementation's `divergences`, queryable through `DataOperationsCatalog` (`OperationInfo.divergences`). `(all)` means the record covers every subtype of the operation. A `variant` record runs only for a feature whose group options set `allow_variants` to that name.

### aggregation

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| PyArrow | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Pandas | variant | `nan_as_null` | backend | `avg`, `first`, `last`, `mean`, `std`, `std_pop`, `std_samp`, `sum`, `var`, `var_pop`, `var_samp` | skips NaN |
| Pandas | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Pandas | variant | `nan_as_null` | backend | `mode`, `nunique` | does not count NaN as a value |
| Pandas | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Polars lazy | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| SQLite | variant | `nan_as_null` | backend | `avg`, `mean`, `sum` | skips NaN |
| SQLite | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Python dict | gap |  | backend | `sum` | returns the unbounded integer sum because rows carry no integer width instead of raising |

### frame_aggregate

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| Pandas | variant | `nan_as_null` | backend | `avg`, `std`, `sum`, `var` | skips NaN |
| Pandas | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Pandas | type |  | backend | `sum` | rolling and expanding sums of an integer or bool column come back as float64 |
| Pandas | value |  | backend | `sum` | frame sums compute in float64, so an integer sum loses precision above 2**53 |
| Pandas | gap |  | backend | `sum` | frame sums compute in float64, so an integer sum outside int64 or uint64 returns a float instead of raising |
| Polars lazy | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| SQLite | variant | `nan_as_null` | backend | `avg`, `sum` | skips NaN |
| SQLite | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Python dict | gap |  | backend | `sum` | returns the unbounded integer sum because rows carry no integer width instead of raising |

### offset

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| Pandas | gap |  | backend | `diff` | wraps an int64 diff overflow instead of raising |
| SQLite | gap |  | backend | `diff` | turns an int64 diff overflow into REAL instead of raising |

### rank

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| Python dict | variant | `nan_as_null` | other | `dense_rank`, `percent_rank`, `rank` | ties NaN with null in order_by ([details](https://github.com/mloda-ai/mloda-registry/blob/main/docs/guides/data-operation-patterns/known-divergences.md#pythondict-pandas-and-sqlite-rank-tie-none-and-nan-in-order-value-runs-pyarrow--25-duckdb-and-polars-rank-them-apart)) |

### scalar_aggregate

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| PyArrow | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Pandas | variant | `nan_as_null` | backend | `avg`, `mean`, `std`, `std_pop`, `std_samp`, `sum`, `var`, `var_pop`, `var_samp` | skips NaN |
| Pandas | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Pandas | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Polars lazy | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| SQLite | variant | `nan_as_null` | backend | `avg`, `mean`, `sum` | skips NaN |
| SQLite | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Python dict | gap |  | backend | `sum` | returns the unbounded integer sum because rows carry no integer width instead of raising |

### scalar_arithmetic

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| Pandas | gap |  | backend | `add`, `multiply`, `subtract` | wraps an integer overflow at the operand width instead of raising |
| Polars lazy | gap |  | backend | `add`, `multiply`, `subtract` | wraps an integer overflow at the operand width instead of raising |
| SQLite | gap |  | backend | `add`, `multiply`, `subtract` | keeps 64-bit integers and turns an int64 overflow into REAL instead of raising |
| Python dict | gap |  | backend | `add`, `multiply`, `subtract` | returns the unbounded integer result because rows carry no integer width instead of raising |

### point_arithmetic

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| Pandas | gap |  | backend | `add`, `multiply`, `subtract` | wraps an integer overflow at the operand width instead of raising |
| Polars lazy | gap |  | backend | `add`, `multiply`, `subtract` | wraps an integer overflow at the operand width instead of raising |
| SQLite | gap |  | backend | `add`, `multiply`, `subtract` | keeps 64-bit integers and turns an int64 overflow into REAL instead of raising |
| SQLite | value |  | backend | `divide` | returns NULL on divide by zero |
| Python dict | gap |  | backend | `add`, `multiply`, `subtract` | returns the unbounded integer result because rows carry no integer width instead of raising |

### lookup

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| Pandas | gap |  | backend | (all) | float64 with only finite integral values serves int keys ([details](https://github.com/mloda-ai/mloda-registry/blob/main/docs/guides/data-operation-patterns/known-divergences.md#pandas-classes-float64-sources-as-int-keys)) |
| Pandas | gap |  | backend | (all) | an all-null float64 or object column is untyped and skips the key check ([details](https://github.com/mloda-ai/mloda-registry/blob/main/docs/guides/data-operation-patterns/known-divergences.md#pandas-treats-a-typed-all-null-int-source-as-untyped)) |
| DuckDB | gap |  | backend | (all) | on DuckDB < 2 a null-typed source arrives as INTEGER ([details](https://github.com/mloda-ai/mloda-registry/blob/main/docs/guides/data-operation-patterns/known-divergences.md#duckdb-1x-reads-a-null-typed-lookup-source-as-integer)) |
| Python dict | gap |  | backend | (all) | rows carry no dtype: a typed all-null column is untyped and skips the key check, in-range uint64 values serve int keys ([details](https://github.com/mloda-ai/mloda-registry/blob/main/docs/guides/data-operation-patterns/known-divergences.md#python-dict-treats-a-typed-all-null-lookup-source-as-untyped)) |

### window_aggregation

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| PyArrow | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Pandas | variant | `nan_as_null` | backend | `avg`, `first`, `last`, `mean`, `std`, `std_pop`, `std_samp`, `sum`, `var`, `var_pop`, `var_samp` | skips NaN |
| Pandas | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Pandas | variant | `nan_as_null` | backend | `mode`, `nunique` | does not count NaN as a value |
| Pandas | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Polars lazy | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| SQLite | variant | `nan_as_null` | backend | `avg`, `mean`, `sum` | skips NaN |
| SQLite | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Python dict | gap |  | backend | `sum` | returns the unbounded integer sum because rows carry no integer width instead of raising |

### string

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| Polars lazy | value |  | backend | `lower`, `upper` | full case mapping: ß upper is SS, İ lower keeps a combining dot, a final sigma lowers to ς ([details](https://github.com/mloda-ai/mloda-registry/blob/main/docs/guides/data-operation-patterns/known-divergences.md#polars-upperlower-use-full-case-mapping)) |

### resample

| Framework | Kind | Variant | Cause | Applies to | Reason |
|---|---|---|---|---|---|
| PyArrow | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Pandas | variant | `nan_as_null` | backend | `mean`, `sum` | skips NaN |
| Pandas | variant | `nan_as_null` | backend | `count` | does not count NaN |
| Pandas | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Polars lazy | gap |  | backend | `sum` | wraps an integer sum outside int64 or uint64 instead of raising |
| Python dict | gap |  | backend | `sum` | returns the unbounded integer sum because rows carry no integer width instead of raising |

<!-- END GENERATED: declared-divergences -->

---

## When to add to this page

Add a new entry here if and only if all three hold:

1. A framework operator produces a measurably different result from the reference on a realistic input.
2. That difference cannot be hidden by the cross-framework comparison (i.e. it would require an `expected_*()` override, a `use_approx=True` bump, a `pytest.skip`, or a `supported` exclusion on the Implementation).
3. The decision (fix vs. document vs. exclude) has been made and landed in code.

A divergence the planner, `explain`, the plan lock and lineage should see is declared as a `Divergence` record on the Implementation, and the generated "Declared divergence records" section is then regenerated (the drift check fails until it is). Divergences deliberately not records (signed zero, float tolerance) stay entries only. An edge case that is not an opt-in `variant` is a `value` record while its ranking penalty stays proportionate (SQLite `divide`, scoped to one subtype). When the penalty would move features that never hit the condition off the backend wholesale (an operation without subtypes, or a condition every subtype shares), it is a `gap` record: shown in explain, the plan lock and lineage, not in ranking. Its reason names the input condition, since records carry no input scope. In the shape check a `gap` record excuses only an unresolved type on an adapter with exact type readback and, unlike a `type` record, is never reported stale. The lookup and integer-overflow records are examples.

A difference that exists only because the framework holds NaN as null (an order_by tie, a merged partition key, a NaN value or result read as null, an all-NaN min/max returning null) is not a record: `ComputeFramework.nan_is_null()` declares it for the whole framework. Only what an operation chooses to do with a missing value (skip NaN, not count it) is a `nan_as_null` record.

A `pinned_divergences()` pin on a test twin needs an entry whose `regression_test` names `::test_mixin_pinned_row[<row id>]`; `test_every_pinned_row_is_declared` enforces it. The reverse is checked by `test_every_pinned_row_ref_names_a_pinned_row`: a removed pin fails until its row ref goes, and a row pinned only on DuckDB 1.x is listed in `DUCKDB1_ONLY_ROW_REFS`. An identical-pin subclass row (nullable-int, view-input) is covered by its parent `Test*` class's row ref; name the subclass row only when its pin differs.

Do not add speculative entries. If an audit only uncovered a hypothetical divergence, add a failing regression test first so the entry corresponds to something the test suite measures.

Every entry above carries a `<!-- machine-checked ... -->` block right under its heading, with `operation`, `framework`, `condition`, `mitigation_location`, and `regression_test` fields. This block is the authoritative, machine-checked record of each entry; the surrounding prose is explanatory and is not itself verified, so when the two could disagree, trust the block. `mloda/community/feature_groups/data_operations/tests/test_known_divergences.py` runs in `tox` and asserts (a) every entry has such a block with all fields populated, (b) every `regression_test` reference resolves to a real, importable test, (c) every `mitigation_location` path exists, and (d) every `operation` / `framework` token is a name the framework-support-matrix check recognizes. A new entry without a resolvable guard fails the build, so the doc cannot rot silently.

Format rules for the block: `operation`, `framework`, and `condition` are single-line values; `mitigation_location` and `regression_test` are `- ` lists, one item per line. Use repo-relative paths and `path.py::Class[::method]` (or `path.py::test_function`) for the test reference. To reference a guard that lives on a `*TestBase` class, name a specific `::method` (pytest collects base classes only through their per-framework subclasses, so a bare base-class reference is rejected).

---

## Related

- [Framework support matrix](framework-support-matrix.md) - The full operation x framework capability table; every divergence-driven exclusion on this page corresponds to one or more matrix cells.
- [Reference implementation pattern](03-reference-implementation.md) - Which framework is the reference, and why.
- [Supported ops per framework](04-supported-ops.md) - The exclusion mechanism used when a framework cannot match the reference.
- [Row-preserving contract](02-row-preserving-contract.md) - The invariant every row-preserving op must honor.
