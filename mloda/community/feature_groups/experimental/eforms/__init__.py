"""mloda-community-eforms: EU public tenders (TED eForms notices), traced to the field.

`tender_lots` gives one row per procurement lot, with corrections applied through the exact
BT-758 link and every value cited to the element it was read from; bad input is refused, not guessed.

``PluginLoader.all()`` registers the feature groups through the entry point; importing the package registers them too.
"""

from __future__ import annotations

from mloda.community.feature_groups.experimental.eforms.notices import NotANotice, latest, located_in
from mloda.community.feature_groups.experimental.eforms.reader import (
    TENDER_LOTS,
    EformsReader,
    IncompleteDownload,
    RefusedNotices,
    column,
)
from mloda.community.feature_groups.experimental.eforms.sdk import SDK_VERSION

__all__ = [
    "SDK_VERSION",
    "TENDER_LOTS",
    "EformsReader",
    "IncompleteDownload",
    "NotANotice",
    "RefusedNotices",
    "column",
    "latest",
    "located_in",
]
