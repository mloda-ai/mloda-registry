"""A merged Polars group key keeps its first-seen zero sign regardless of Polars' thread count.

Polars merges ``0.0`` and ``-0.0`` into one group, but which sign the output key carries
depends on its thread pool size, which is fixed at import. The check therefore runs the
grouping in a child interpreter with ``POLARS_MAX_THREADS`` set, one child per thread count.
The kit contract is the first-seen sign (aggregation pin ``signed_zero``, resample pins in
``pinning_rows.py``).
"""

from __future__ import annotations

import math
import os

import pytest

pytest.importorskip("polars")

from mloda.testing.import_isolation import _run_probe

_SCRIPT = """
import json
import sys
from datetime import datetime

import polars as pl

from mloda.community.feature_groups.data_operations.aggregation.base import AggregationSpec
from mloda.community.feature_groups.data_operations.aggregation.polars_lazy_aggregation import PolarsLazyAggregation
from mloda.community.feature_groups.data_operations.row_changing.resample.base import ResampleAgg
from mloda.community.feature_groups.data_operations.row_changing.resample.polars_lazy_resample import PolarsLazyResample


dtype = getattr(pl, sys.argv[1])


def keys_of(kind, first):
    keys = pl.Series([first, -first, -first], dtype=dtype)
    if kind == "aggregation":
        lf = pl.LazyFrame({"k": keys, "v": [1, 2, 3]})
        out = PolarsLazyAggregation._compute_group(lf, [AggregationSpec("n", "v", "count", None)], ["k"])
    else:
        lf = pl.LazyFrame({"k": keys, "t": [datetime(2024, 1, 1, 0, 1)] * 3, "v": [1, 2, 3]})
        out = PolarsLazyResample._compute_resample(lf, [ResampleAgg("n", "v", "count")], "t", ["k"], 1, "hour")
    return [str(r) for r in out.collect()["k"].to_list()]


result = {}
for kind in ("aggregation", "resample"):
    for order, first in (("neg_zero_first", -0.0), ("pos_zero_first", 0.0)):
        result[f"{kind}/{order}"] = keys_of(kind, first)
print(json.dumps(result))
"""


@pytest.mark.parametrize("dtype", ["Float64", "Float16"])
@pytest.mark.parametrize("threads", ["1", "2", "3", "4"])
def test_merged_zero_key_keeps_first_seen_sign(dtype: str, threads: str) -> None:
    _, observed = _run_probe(_SCRIPT, [dtype], {**os.environ, "POLARS_MAX_THREADS": threads}, timeout=120)
    assert len(observed) == 2 * 2
    for case, keys in observed.items():
        first = -0.0 if case.endswith("neg_zero_first") else 0.0
        assert len(keys) == 1, f"{case}: 0.0 and -0.0 must merge into one group, got {keys}"
        assert float(keys[0]) == 0.0
        assert math.copysign(1.0, float(keys[0])) == math.copysign(1.0, first), (
            f"{case}: {dtype} key {keys[0]} with POLARS_MAX_THREADS={threads}, first seen {first!r}"
        )
