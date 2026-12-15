"""Tests for DuckdbResample compute implementation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

duckdb = pytest.importorskip("duckdb")

from mloda.user.duckdb import DuckdbRelation

from mloda.community.feature_groups.data_operations.row_changing.resample.duckdb_resample import (
    DuckdbResample,
)
from mloda.testing.feature_groups.data_operations.helpers import arrow_table_of, calculate_with, make_feature_set
from mloda.testing.feature_groups.data_operations.mixins.frameworks import DuckdbTestMixin, duckdb_below_2
from mloda.testing.feature_groups.data_operations.row_changing.resample.resample import (
    RESAMPLE_SORTED_BUCKET_DIVERGENCES,
    ResampleTestBase,
    _create_resample_data,
)


class TestDuckdbResample(DuckdbTestMixin, ResampleTestBase):
    """All tests inherited from the base class."""

    @classmethod
    def implementation_class(cls) -> Any:
        return DuckdbResample

    @classmethod
    def rejects_duration_extrema(cls) -> bool:
        return True

    @classmethod
    def rejects_nanosecond_time_column(cls, tz: str | None) -> bool:
        # DuckDB 1.x stores an aware ns column as microseconds.
        return not (tz is not None and duckdb_below_2())

    @classmethod
    def holds_nanosecond_timestamps(cls, tz: str | None) -> bool:
        # DuckDB 1.x stores an aware ns column as microseconds.
        return not (tz is not None and duckdb_below_2())

    @classmethod
    def pinned_divergences(cls) -> Mapping[str, Mapping[str, list[Any]]]:
        divergences: dict[str, Mapping[str, list[Any]]] = dict(RESAMPLE_SORTED_BUCKET_DIVERGENCES)
        # The NaN partition is emitted before the first-seen None partition.
        divergences["25-partition_keys-v__resample_1_hour_sum"] = {
            "p": [math.nan, None],
            "v__resample_1_hour_sum": [10, 5],
        }
        if duckdb_below_2():
            # DuckDB 1.x loses the negative sign of the first-seen zero partition key.
            divergences["27-partition_keys-v__resample_1_hour_count"] = {"p": [0.0]}
        return divergences


class TestDuckdbResampleNonUtcSession:
    """Resample stays UTC-anchored on a non-UTC session, via the core chokepoint.

    Presets a non-UTC session, then relies on the core UTC guarantee (not a
    per-FG pin) to anchor the bucket labels.
    """

    def test_resample_1_day_utc_anchored_on_non_utc_session(self) -> None:
        from mloda.testing.feature_groups.data_operations.mixins.frameworks import pin_connection_utc_via_core

        con = duckdb.connect()
        con.execute("SET TimeZone='America/New_York'")
        pin_connection_utc_via_core(con)

        rel = DuckdbRelation.from_arrow(con, arrow_table_of(_create_resample_data()))
        feature_name = "value__resample_1_day_mean"
        fs = make_feature_set(feature_name, partition_by=[], time_column="ts")
        result = calculate_with(DuckdbResample, rel, fs)

        bucket_col = list(result.to_arrow_table().column("ts").to_pylist())
        value_col = list(result.to_arrow_table().column(feature_name).to_pylist())

        # All 12 rows fall into the single UTC day bucket 2023-01-01 00:00 UTC.
        assert len(bucket_col) == 1, f"expected exactly 1 bucket, got {len(bucket_col)}: {bucket_col!r}"

        actual = bucket_col[0]
        if isinstance(actual, str):
            actual = datetime.fromisoformat(actual)
        expected = datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc)
        assert actual == expected, f"bucket label {actual!r} != UTC-midnight {expected!r}"

        # Mean of all NON-NULL values [10, 2, 6, 20, 30, 100, 50, 4, 8] -> 230 / 9.
        assert value_col[0] == pytest.approx(230.0 / 9.0)

    def test_resample_15_minute_utc_anchored_on_non_utc_session(self) -> None:
        # n>1 sub-hour bucket exercises the time_bucket floor branch.
        from mloda.community.feature_groups.data_operations.row_changing.resample.pyarrow_resample import (
            PyArrowResample,
        )
        from mloda.testing.feature_groups.data_operations.helpers import extract_column
        from mloda.testing.feature_groups.data_operations.mixins.frameworks import pin_connection_utc_via_core

        con = duckdb.connect()
        con.execute("SET TimeZone='Asia/Kolkata'")  # UTC+5:30, non-UTC session
        pin_connection_utc_via_core(con)

        arrow_table = arrow_table_of(_create_resample_data())
        rel = DuckdbRelation.from_arrow(con, arrow_table)
        feature_name = "value__resample_15_minute_mean"
        fs = make_feature_set(feature_name, partition_by=[], time_column="ts")

        result = calculate_with(DuckdbResample, rel, fs)
        oracle = calculate_with(PyArrowResample, arrow_table, fs)

        def _to_map(buckets: list[Any], vals: list[Any]) -> dict[str, Any]:
            # Key by the ISO string so the bucket-label timezone offset (UTC vs the
            # session zone) participates in the comparison, not just the instant.
            out: dict[str, Any] = {}
            for b, v in zip(buckets, vals):
                key = b if isinstance(b, str) else b.isoformat()
                out[key] = v
            return out

        actual = _to_map(
            list(result.to_arrow_table().column("ts").to_pylist()),
            list(result.to_arrow_table().column(feature_name).to_pylist()),
        )
        expected = _to_map(extract_column(oracle, "ts"), extract_column(oracle, feature_name))

        assert set(actual.keys()) == set(expected.keys()), (
            f"bucket keys diverge: {sorted(actual)} vs {sorted(expected)}"
        )
        for k, exp in expected.items():
            got = actual[k]
            if exp is None:
                assert got is None, f"bucket {k!r}: expected None got {got!r}"
            else:
                assert got == pytest.approx(exp, rel=1e-6), f"bucket {k!r}: {got!r} != {exp!r}"


class TestDuckdbResampleDstZone:
    """A 1_day bucket on a DST zone starts at local midnight and is labelled in the zone."""

    def test_resample_1_day_keys_on_local_midnight(self) -> None:
        import pyarrow as pa

        from mloda.testing.feature_groups.data_operations.mixins.frameworks import pin_connection_utc_via_core

        con = duckdb.connect()
        pin_connection_utc_via_core(con)
        # 23:30 EST on 03-11, 00:30 EST and 12:00 EDT on 03-12 (the spring-forward day)
        instants = [
            datetime(2023, 3, 12, 4, 30, tzinfo=timezone.utc),
            datetime(2023, 3, 12, 5, 30, tzinfo=timezone.utc),
            datetime(2023, 3, 12, 16, 0, tzinfo=timezone.utc),
        ]
        table = pa.table(
            {
                "ts": pa.array(instants, type=pa.timestamp("us", tz="America/New_York")),
                "value": pa.array([1, 2, 4], type=pa.int64()),
            }
        )
        rel = DuckdbRelation.from_arrow(con, table)
        feature_name = "value__resample_1_day_sum"
        fs = make_feature_set(feature_name, partition_by=[], time_column="ts")
        result = calculate_with(DuckdbResample, rel, fs).to_arrow_table()

        buckets = [datetime.fromisoformat(b) if isinstance(b, str) else b for b in result.column("ts").to_pylist()]
        sums = result.column(feature_name).to_pylist()
        by_instant = {b.astimezone(timezone.utc): (s, b.utcoffset()) for b, s in zip(buckets, sums)}

        assert by_instant == {
            datetime(2023, 3, 11, 5, 0, tzinfo=timezone.utc): (1, timedelta(hours=-5)),
            datetime(2023, 3, 12, 5, 0, tzinfo=timezone.utc): (6, timedelta(hours=-5)),
        }
