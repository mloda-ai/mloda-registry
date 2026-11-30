"""Repo-wide pytest fixtures. Lives at the repo root (not under mloda/) so it can freely import
mloda.core internals without tripping tests/test_end2end/test_no_internal_core_imports.py, which
only scans the mloda/ tree.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Mapping

import pytest
from mloda.core.runtime.flight.runner_flight_server import ParallelRunnerFlightServer

# Test child processes, and xdist workers, run in UTF-8.
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"


def point_pyarrow_at_tzdb(platform: str, environ: Mapping[str, str]) -> None:
    """On Windows, point pyarrow at the text timezone database named by MLODA_PYARROW_TZDB (pyarrow 14 needs it)."""
    if platform == "win32" and environ.get("MLODA_PYARROW_TZDB"):
        import pyarrow

        pyarrow.set_timezone_db_path(environ["MLODA_PYARROW_TZDB"])


point_pyarrow_at_tzdb(sys.platform, os.environ)


@pytest.fixture(scope="module")
def flight_server() -> Iterator[ParallelRunnerFlightServer]:
    """Required by ParallelizationMode.MULTIPROCESSING; shared across every test module that needs it."""
    server = ParallelRunnerFlightServer()
    yield server
    server.end_flight_server_process()
