"""mloda's SourceFeatureGroup conformance suite, run against EformsReader."""

from __future__ import annotations

import os
from typing import Any

from mloda.user import DataAccessCollection

from mloda.community.feature_groups.experimental.eforms.reader import TENDER_LOTS, EformsReader
from mloda.community.feature_groups.experimental.eforms.tests._host import FIXTURES
from mloda.testing.source.source_suite import SourceFeatureGroupTestMixin

OWN = FIXTURES / "correction"
OWN_KIND_OTHER = FIXTURES / "chain" / "fetch"
FOREIGN = FIXTURES / "chain" / "archive"  # notices, but no xml/ folder: not a notice snapshot


# The identity is pinned on purpose: every extender receives it, so a fixture byte change must show here.
class TestEformsReaderSourceSuite(SourceFeatureGroupTestMixin):
    feature_group_class = EformsReader
    present_column = TENDER_LOTS
    missing_column = "tender_lots_missing"
    expected_source = "eforms:correction@299b532a2e04"

    def undeclared_names(self) -> list[str]:
        name = self.feature_group_class.get_class_name()
        return [*super().undeclared_names(), name, f"{name}_x"]

    def own_dac(self) -> DataAccessCollection:
        return DataAccessCollection(folders={str(OWN)})

    def foreign_dac(self) -> DataAccessCollection:
        return DataAccessCollection(folders={str(FOREIGN)})

    def own_pointer(self) -> Any:
        return str(OWN)

    def other_pointer(self) -> tuple[Any, str]:
        return str(OWN_KIND_OTHER), os.path.abspath(OWN_KIND_OTHER)
