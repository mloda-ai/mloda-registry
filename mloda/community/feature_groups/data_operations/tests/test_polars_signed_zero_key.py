"""A merged Polars group key keeps its first-seen zero sign regardless of Polars' thread count.

Polars merges ``0.0`` and ``-0.0`` into one group, but which sign the output key carries
depends on its thread pool size, which is fixed at import. The check therefore runs the
grouping in a child interpreter with ``POLARS_MAX_THREADS`` set. The kit contract is the
first-seen sign (aggregation pin ``signed_zero``, resample pins in ``pinning_rows.py``).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest

pytest.importorskip("polars")

_SCRIPT = """
import json, sys
import polars as pl

kind, first = sys.argv[1], float(sys.argv[2])
keys = [first, -first, -first]
if kind == "aggregation":
    from mloda.community.feature_groups.data_operations.aggregation.base import AggregationSpec
    from mloda.community.feature_groups.data_operations.aggregation.polars_lazy_aggregation import PolarsLazyAggregation

    lf = pl.LazyFrame({"k": keys, "v": [1, 2, 3]})
    out = PolarsLazyAggregation._compute_group(lf, [AggregationSpec("n", "v", "count", None)], ["k"])
else:
    from datetime import datetime
    from mloda.community.feature_groups.data_operations.row_changing.resample.base import ResampleAgg
    from mloda.community.feature_groups.data_operations.row_changing.resample.polars_lazy_resample import PolarsLazyResample

    lf = pl.LazyFrame({"k": keys, "t": [datetime(2024, 1, 1, 0, 1)] * 3, "v": [1, 2, 3]})
    out = PolarsLazyResample._compute_resample(lf, [ResampleAgg("n", "v", "count")], "t", ["k"], 1, "hour")
rows = out.collect()["k"].to_list()
print(json.dumps([[r, str(r)] for r in rows]))
"""


@pytest.mark.parametrize("threads", ["2", "3"])
@pytest.mark.parametrize("first", [-0.0, 0.0], ids=["neg_zero_first", "pos_zero_first"])
@pytest.mark.parametrize("kind", ["aggregation", "resample"])
def test_merged_zero_key_keeps_first_seen_sign(kind: str, first: float, threads: str) -> None:
    env = {**os.environ, "POLARS_MAX_THREADS": threads}
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, kind, repr(first)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    keys = json.loads(proc.stdout)
    assert len(keys) == 1, "0.0 and -0.0 must merge into one group"
    assert keys[0][0] == 0.0
    assert math.copysign(1.0, keys[0][0]) == math.copysign(1.0, first), (
        f"{kind} key sign {keys[0][1]} with POLARS_MAX_THREADS={threads}, first seen {first!r}"
    )
