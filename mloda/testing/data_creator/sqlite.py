"""SQLite test data creator for data operations plugins."""

from __future__ import annotations

import sqlite3
from typing import Any

from mloda.user.sqlite import SqliteFramework

from mloda.testing.data_creator.base import DataOperationsTestDataCreator
from mloda.testing.data_creator.pyarrow import PyArrowDataOpsTestDataCreator


class SqliteDataOpsTestDataCreator(DataOperationsTestDataCreator):
    """Data hosted on SQLite; ``run_all`` needs a sqlite3 connection in the DataAccessCollection, ``explain`` not."""

    compute_framework = SqliteFramework

    @classmethod
    def create(cls, connection: sqlite3.Connection | None = None) -> Any:
        """The dataset as a SqliteRelation; the caller closes the connection (``relation.connection``)."""
        from mloda.user.sqlite import SqliteRelation

        table = PyArrowDataOpsTestDataCreator.create()
        return SqliteRelation.from_arrow(connection or sqlite3.connect(":memory:"), table)
