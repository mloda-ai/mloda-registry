"""Every in-process run in these tests resolves against exactly this package's groups.

The registry runs all packages' tests in shared processes; an unscoped run would also see every other
package's groups.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
from mloda.user import DataAccessCollection, Feature, PluginCollector, mloda
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.experimental.eforms.citation import parse_citation
from mloda.community.feature_groups.experimental.eforms.reader import TENDER_LOTS, EformsReader
from mloda.community.feature_groups.experimental.eforms.sdk import NS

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


def rows(table: pa.Table) -> list[dict[str, Any]]:
    """The table's rows with the `tender_lots~` prefix dropped."""
    prefix = f"{TENDER_LOTS}~"
    return [{k.removeprefix(prefix): v for k, v in r.items()} for r in table.to_pylist()]


def _countries(row: dict[str, Any]) -> str:
    return ";".join(c for pair in (row["locations"] or "").split(";") for c in [pair.partition(":")[2]] if c)


# field -> (its citation column, how the cited text must relate to the row). Single-valued fields must
# select exactly one element; list fields (CPV, region, country) must select exactly the listed values.
_LISTS = {"cpv", "nuts", "country"}
_CHECKS: dict[str, tuple[str, Callable[[dict[str, Any], str], bool]]] = {
    "title": ("cite_title", lambda r, v: v == r["title"]),
    "cpv": ("cite_cpv", lambda r, v: v == r["cpv"]),
    "nuts": ("cite_nuts", lambda r, v: v == r["nuts"]),
    "country": ("cite_country", lambda r, v: v == _countries(r)),
    "deadline": ("cite_deadline", lambda r, v: v[:10] == r["deadline"]),
    "deadline_time": ("cite_deadline_time", lambda r, v: v == r["deadline_time"]),
    "request_deadline": ("cite_request_deadline", lambda r, v: v[:10] == r["request_deadline"]),
    "request_deadline_time": ("cite_request_deadline_time", lambda r, v: v == r["request_deadline_time"]),
    "value": ("cite_value", lambda r, v: Decimal(v) == r["value"]),
}


def check_citations(folder: Path, lot_rows: list[dict[str, Any]]) -> tuple[int, list[str]]:
    """Re-resolve every citation with lxml, a second XPath engine; return (citations ok, problems).

    A populated field must have a citation, the citation must parse, name the notice's own file, and select
    exactly the value in the row.
    """
    from lxml import etree  # test-only dependency

    safe = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)
    ok, problems = 0, []
    for r in lot_rows:
        path = next(
            p
            for p in (folder / "xml" / f"{r['notice']}.xml", folder / "originals" / f"{r['notice']}.xml")
            if p.exists()
        )
        doc = etree.parse(str(path), safe)
        for field, (col, same) in _CHECKS.items():
            present = _countries(r) if field == "country" else r[field]
            if not present:
                continue
            if not r[col]:
                problems.append(f"MISSING CITATION {r['notice']} {r['lot']} {field}")
                continue
            cited = parse_citation(r[col])
            if cited.notice != r["notice"] or (cited.lot is not None and cited.lot != r["lot"]):
                problems.append(f"WRONG NOTICE OR LOT {r[col]}")
                continue
            got = doc.xpath(cited.xpath, namespaces=NS)
            if field in _LISTS:
                val = ";".join(x.text.strip() for x in got if x.text and x.text.strip()) or None
            else:
                val = got[0].text.strip() if len(got) == 1 else None
            if val is not None and same(r, val):
                ok += 1
            else:
                problems.append(f"MISMATCH {r[col]} -> {val!r}")
    return ok, problems
