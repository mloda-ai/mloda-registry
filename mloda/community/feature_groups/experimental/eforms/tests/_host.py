"""Every in-process run in these tests resolves against exactly this package's groups.

The registry runs all packages' tests in shared processes; an unscoped run would also see every other
package's groups.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
from mloda.user import DataAccessCollection, Feature, PluginCollector, mloda
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.experimental.eforms.reader import TENDER_LOTS, EformsReader

PLUGINS = PluginCollector.enabled_feature_groups({EformsReader})
FIXTURES = Path(__file__).parent / "fixtures"


def tender_lots(folder: Path) -> pa.Table:
    """`tender_lots` over `folder`, resolved with only this package's groups."""
    [table] = mloda.run_all(
        features=[Feature(TENDER_LOTS)],
        compute_frameworks=[PyArrowTable],
        data_access_collection=DataAccessCollection(folders={str(folder)}),
        plugin_collector=PLUGINS,
    )
    return table
