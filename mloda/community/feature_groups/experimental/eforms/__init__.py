"""mloda-community-eforms: EU public tenders (TED eForms notices), traced to the field.

- `tender_lots`: one row per procurement lot, corrections applied through the exact BT-758 link,
  every value cited to the element it was read from; bad input refuses the whole folder.
- `open_lots`: the lots a supplier can still act on at one exact instant (`at`, with a time zone).
- `stated_total`: the values the open lots state, summed, with the lots that state none counted and named.
- `resolve_chains`: fetch the correction history of a snapshot before reading it.

``PluginLoader.all()`` registers the feature groups through the entry point; importing the package registers them too.
"""

from __future__ import annotations

from mloda.community.feature_groups.experimental.eforms.answers import (
    OPEN_LOTS,
    STATED_TOTAL,
    OpenLotsFeatureGroup,
    QueryRefused,
    StatedTotalFeatureGroup,
    StatedTotalRefused,
)
from mloda.community.feature_groups.experimental.eforms.citation import Citation, parse_citation
from mloda.community.feature_groups.experimental.eforms.history import (
    ChainRefused,
    archive_lookup,
    resolve_chains,
    ted_lookup,
)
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
    "OPEN_LOTS",
    "SDK_VERSION",
    "STATED_TOTAL",
    "TENDER_LOTS",
    "ChainRefused",
    "Citation",
    "EformsReader",
    "IncompleteDownload",
    "NotANotice",
    "OpenLotsFeatureGroup",
    "QueryRefused",
    "RefusedNotices",
    "StatedTotalFeatureGroup",
    "StatedTotalRefused",
    "archive_lookup",
    "column",
    "latest",
    "located_in",
    "parse_citation",
    "resolve_chains",
    "ted_lookup",
]
