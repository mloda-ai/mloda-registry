"""SQLite "what counts as numeric" source-column check for arithmetic.

Shared by the point-arithmetic, scalar-arithmetic, binning and offset (diff and pct_change) families
so all reject the same set of non-numeric SQLite source columns up-front.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from mloda.community.feature_groups.data_operations.sqlite_helpers import (
    column_affinities,
    first_storage_class_outside,
    hinted_types,
)

_NUMERIC_STORAGE_CLASSES: frozenset[str] = frozenset({"integer", "real"})


def sqlite_non_numeric_descriptor(data: Any, source_col: str) -> str | None:
    """Return a descriptor (type hint, declared affinity or storage class) when NON-numeric, else ``None``.

    Uses ``PRAGMA table_info`` declared affinity. Returns ``None`` when the
    column is absent (presence is validated separately by the caller).
    A computed column (empty declared type) is probed by storage class instead.

    Boolean, date and timestamp hints take precedence even when SQLite stores numbers.
    A bool computed in SQL without a hint still passes as an integer.
    """
    affinity = column_affinities(data).get(source_col)
    if affinity is None:
        return None
    hint = hinted_types(data).get(source_col)
    if hint is not None and (pa.types.is_boolean(hint) or pa.types.is_date(hint) or pa.types.is_timestamp(hint)):
        return f"SQLite type hint '{hint}'"
    if affinity == "":
        offender = first_storage_class_outside(data, source_col, _NUMERIC_STORAGE_CLASSES)
        return None if offender is None else f"SQLite storage class {offender!r}"
    if "INT" in affinity or "REAL" in affinity or "FLOA" in affinity or "DOUB" in affinity or "NUMERIC" in affinity:
        return None
    return f"SQLite affinity {affinity!r}"
