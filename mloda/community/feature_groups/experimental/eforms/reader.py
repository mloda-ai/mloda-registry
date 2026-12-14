"""`tender_lots`: one row per lot of the eForms notices in a folder, corrections applied, every value cited."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pyarrow as pa
from mloda.provider import (
    INPUT_DATA_STAGE,
    ClaimRoute,
    CoreDeclineCode,
    FeatureSet,
    NamePolicy,
    SourceFeatureGroup,
    SourceMatch,
    record_match_rejection,
)
from mloda.user import DataAccessCollection, Options
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.experimental.eforms.notices import (
    COLUMNS,
    manifest_gaps,
    read_folder,
    snapshot_fingerprint,
)

# Money as written: a decimal with cents, never a binary float.
VALUE_TYPE = pa.decimal128(38, 2)
# Fixed types, so a folder where no lot states a value still gives a decimal column, not a null one.
SCHEMA = pa.schema(
    [(c, VALUE_TYPE if c == "value" else pa.bool_() if c == "is_change_notice" else pa.string()) for c in COLUMNS]
)

TENDER_LOTS = "tender_lots"
NOTICES_DIR = "xml"


class IncompleteDownload(ValueError):
    """The folder's manifest names notices that are missing, or holds notices it does not name."""


class RefusedNotices(ValueError):
    """At least one file is not a trustworthy notice, or two files claim the same notice version."""


def column(name: str) -> str:
    """The subcolumn `tender_lots~<name>`."""
    return f"{TENDER_LOTS}~{name}"


class EformsReader(SourceFeatureGroup):
    """Claims a folder holding eForms notices in `xml/` (and the originals they replace in `originals/`).

    The whole folder answers or nothing does: a partial download or one untrustworthy file refuses the run.
    """

    CLAIM_ROUTES = (ClaimRoute("folder", NamePolicy.DECLARED, True),)

    @classmethod
    def declared_names(cls) -> frozenset[str]:
        return frozenset({TENDER_LOTS})

    @classmethod
    def compute_framework_rule(cls) -> Any:
        return {PyArrowTable}

    @staticmethod
    def is_notice_folder(path: str) -> bool:
        return os.path.isdir(os.path.join(path, NOTICES_DIR))

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        pointer = next((k for k in cls.pointer_keys() if k in options), None)
        candidates: list[Any]
        if pointer is not None:
            candidates = [options.get(pointer)]
            if not isinstance(candidates[0], (str, os.PathLike)):
                record_match_rejection(
                    cls.get_class_name(),
                    f"the pointer value must be a path, got {type(candidates[0]).__name__}",
                    stage=INPUT_DATA_STAGE,
                    code=CoreDeclineCode.POINTER_INVALID,
                )
                return []
        elif data_access_collection is not None:
            candidates = list(data_access_collection.folders.values())
        else:
            candidates = []
        found: dict[str, SourceMatch] = {}
        for candidate in candidates:
            folder = os.fspath(candidate)
            if cls.is_notice_folder(folder):
                found.setdefault(os.path.abspath(folder), SourceMatch(source=os.path.abspath(folder), access=folder))
        if not found:
            record_match_rejection(
                cls.get_class_name(),
                f"no folder with an {NOTICES_DIR}/ of eForms notices in the data access collection "
                f"or the {cls.get_class_name()} option",
                stage=INPUT_DATA_STAGE,
                code=CoreDeclineCode.SOURCE_NOT_FOUND,
            )
        return list(found.values())

    @classmethod
    def ambiguity_fix(
        cls, feature_name: str, matches: list[SourceMatch], data_access_collection: DataAccessCollection | None
    ) -> str:
        return f'point at one with options={{"{cls.get_class_name()}": <folder>}}.'

    @classmethod
    def columns(cls, match: SourceMatch) -> list[str]:
        return list(COLUMNS)

    @classmethod
    def data_access_identity(cls, match: SourceMatch) -> str:
        """`eforms:<folder name>@<fingerprint>`: what core hands every extender.

        The folder name, not the host's directory layout, plus a fingerprint of every notice file's path and
        bytes, so an extender's record names the exact snapshot the rows were read from. A folder that cannot
        be read still gets its name; the load that follows reports the error.
        """
        folder = Path(str(match.access))
        try:
            fingerprint = snapshot_fingerprint(folder)
        except OSError:
            return f"eforms:{folder.name}"
        return f"eforms:{folder.name}@{fingerprint}"

    @classmethod
    def load_data(cls, data_access: Any, features: FeatureSet) -> Any:
        folder = Path(str(data_access))
        gaps = manifest_gaps(folder)
        if gaps:
            raise IncompleteDownload(f"refused: {len(gaps)} file(s) missing or unlisted, e.g. {gaps[0]}")
        rows, refused = read_folder(folder)
        if refused:
            raise RefusedNotices(f"refused: {len(refused)} file(s), e.g. {refused[0]}")
        if not rows:
            raise RefusedNotices(f"refused: {folder.name}/{NOTICES_DIR} holds no notices")
        table = pa.Table.from_pylist([{c: r[c] for c in COLUMNS} for r in rows], schema=SCHEMA)
        return pa.table({column(c): table.column(c) for c in COLUMNS})

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        return cls.load_data(match.access, features)
