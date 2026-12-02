"""open_lots and stated_total over synthetic notices built from the correction fixture (no personal data)."""

from __future__ import annotations

import shutil
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from mloda.user import DataAccessCollection, Feature, Options, PluginCollector, mloda
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.experimental.eforms.answers import (
    OpenLotsFeatureGroup,
    StatedTotalFeatureGroup,
)
from mloda.community.feature_groups.experimental.eforms.reader import EformsReader
from mloda.community.feature_groups.experimental.eforms.tests._host import FIXTURES

PLUGINS = PluginCollector.enabled_feature_groups({EformsReader, OpenLotsFeatureGroup, StatedTotalFeatureGroup})
CORRECTION = FIXTURES / "correction"
TEMPLATE = (CORRECTION / "xml" / "S-CORRECTION.xml").read_bytes()
NOW = "2026-11-25T11:01:00+01:00"  # the correction's deadline is 27 Nov 11:00 +01:00


def _run(folder: Path, name: str, **context: Any) -> pa.Table:
    [table] = mloda.run_all(
        features=[Feature(name, Options(context=context))],
        compute_frameworks=[PyArrowTable],
        data_access_collection=DataAccessCollection(folders={str(folder)}),
        plugin_collector=PLUGINS,
    )
    return table


def _lots(folder: Path, **context: Any) -> list[dict[str, Any]]:
    return [
        {k.removeprefix("open_lots~"): v for k, v in r.items()}
        for r in _run(folder, "open_lots", **context).to_pylist()
    ]


def _total(folder: Path, **context: Any) -> dict[str, Any]:
    [row] = _run(folder, "stated_total", **context).to_pylist()
    return {k.removeprefix("stated_total~"): v for k, v in row.items()}


def _folder(tmp_path: Path, **notices: bytes) -> Path:
    """A snapshot of standalone notices: each is the template with its own notice id and no BT-758 link."""
    folder = tmp_path / "snapshot"
    (folder / "xml").mkdir(parents=True)
    for i, (name, raw) in enumerate(notices.items()):
        own = raw.replace(b"22222222-2222-4222-8222-222222222222", f"{i:08d}-0000-4000-8000-000000000000".encode())
        own = own.replace(
            b"<efbc:ChangedNoticeIdentifier>11111111-1111-4111-8111-111111111111-01</efbc:ChangedNoticeIdentifier>", b""
        )
        (folder / "xml" / f"{name}.xml").write_bytes(own)
    return folder


def _swap(*pairs: tuple[bytes, bytes]) -> bytes:
    raw = TEMPLATE
    for old, new in pairs:
        assert old in raw, old
        raw = raw.replace(old, new)
    return raw


TENDER_PERIOD = (
    b"<cac:TenderSubmissionDeadlinePeriod><cbc:EndDate>2026-11-27+01:00</cbc:EndDate>"
    b"<cbc:EndTime>11:00:00+01:00</cbc:EndTime></cac:TenderSubmissionDeadlinePeriod>"
)


# --- open_lots -----------------------------------------------------------------------------------


def test_the_correction_not_the_original_answers() -> None:
    [lot] = _lots(CORRECTION, at=NOW, cpv_prefix="45", nuts_prefix="DE")
    assert lot["notice"] == "S-CORRECTION"
    assert (lot["action"], lot["until"], lot["until_precision"]) == (
        "submit tender",
        "2026-11-27T11:00:00+01:00",
        "exact",
    )


def test_the_original_alone_looks_closed(tmp_path: Path) -> None:
    folder = tmp_path / "original-only"
    (folder / "xml").mkdir(parents=True)
    shutil.copy(CORRECTION / "originals" / "S-ORIGINAL.xml", folder / "xml")
    assert _lots(folder, at=NOW) == []


@pytest.mark.parametrize(("at", "open_"), [("2026-11-27T10:59:00+01:00", True), ("2026-11-27T11:01:00+01:00", False)])
def test_a_lot_is_open_until_the_exact_minute(at: str, open_: bool) -> None:
    assert bool(_lots(CORRECTION, at=at)) is open_


def test_the_same_instant_in_another_zone_gives_the_same_answer() -> None:
    assert len(_lots(CORRECTION, at="2026-11-27T09:59:00+00:00")) == 1
    assert _lots(CORRECTION, at="2026-11-27T10:01:00+00:00") == []


def test_a_request_to_participate_is_found_and_labelled(tmp_path: Path) -> None:
    request = TENDER_PERIOD.replace(b"TenderSubmissionDeadlinePeriod", b"ParticipationRequestReceptionPeriod")
    folder = _folder(tmp_path, REQ=_swap((TENDER_PERIOD, request)))
    [lot] = _lots(folder, at=NOW)
    assert lot["action"] == "request to participate" and lot["cite_request_deadline_time"]
    assert _lots(folder, at=NOW, action="submit tender") == []


def test_a_date_only_deadline_says_so(tmp_path: Path) -> None:
    folder = _folder(tmp_path, DAY=_swap((b"<cbc:EndTime>11:00:00+01:00</cbc:EndTime>", b"")))
    [lot] = _lots(folder, at=NOW)
    assert (lot["until"], lot["until_precision"]) == ("2026-11-27 (date only, no time given)", "date only")


def test_a_lot_outside_the_window_is_not_open() -> None:
    assert _lots(CORRECTION, at=NOW, within_days=1) == []
    assert len(_lots(CORRECTION, at=NOW, within_days=2)) == 1


def test_trade_and_place_filters(tmp_path: Path) -> None:
    assert _lots(CORRECTION, at=NOW, cpv_prefix="72") == []
    assert _lots(CORRECTION, at=NOW, nuts_prefix="DE3") == []
    assert len(_lots(CORRECTION, at=NOW, cpv_prefix="4526", nuts_prefix="DE21")) == 1


def test_a_country_that_contradicts_the_region_is_flagged_and_does_not_qualify(tmp_path: Path) -> None:
    folder = _folder(tmp_path, ESP=_swap((b'listName="country">DEU', b'listName="country">ESP')))
    [lot] = _lots(folder, at=NOW)  # still open, without a place filter
    assert lot["location_conflict"] == "DE212 vs ESP"
    assert _lots(folder, at=NOW, nuts_prefix="DE") == []


def test_conflicting_versions_never_answer(tmp_path: Path) -> None:
    folder = tmp_path / "fork"
    shutil.copytree(CORRECTION, folder)
    rival = TEMPLATE.replace(b"22222222-2222-4222-8222-222222222222", b"99999999-9999-4999-8999-999999999999")
    (folder / "xml" / "S-RIVAL.xml").write_bytes(rival)
    assert _lots(folder, at=NOW) == []


def test_an_empty_answer_keeps_every_column_and_type() -> None:
    empty = _run(CORRECTION, "open_lots", at="2027-06-01T00:00:00+02:00")
    full = _run(CORRECTION, "open_lots", at=NOW)
    assert empty.num_rows == 0 and empty.schema == full.schema


@pytest.mark.parametrize(
    ("context", "message"),
    [
        ({}, "needs the option 'at'"),
        ({"at": "2026-11-25T11:01:00"}, "has no time zone"),
        ({"at": "tomorrow"}, "not an ISO 8601 instant"),
        ({"at": NOW, "within_days": -1}, "whole number of days"),
        ({"at": NOW, "action": "bid"}, "use 'submit tender'"),
    ],
)
def test_a_question_that_cannot_be_answered_is_refused(context: dict[str, Any], message: str) -> None:
    with pytest.raises(Exception, match=message):
        _run(CORRECTION, "open_lots", **context)


# --- stated_total --------------------------------------------------------------------------------


def test_the_total_counts_stated_values_and_names_their_citations() -> None:
    total = _total(CORRECTION, at=NOW)
    assert total["amount"] == Decimal("120000.00") and total["currency"] == "EUR"
    assert (total["lots"], total["stated"], total["not_stated"]) == (1, 1, 0)
    assert total["citations"] == [
        "S-CORRECTION LOT-0001 BT-27-Lot @ /*/cac:ProcurementProjectLot[cbc:ID/@schemeName='Lot'][1]"
        "/cac:ProcurementProject/cac:RequestedTenderTotal/cbc:EstimatedOverallContractAmount"
    ]


def test_a_missing_value_is_never_counted_as_zero(tmp_path: Path) -> None:
    unpriced = _swap((b"EstimatedOverallContractAmount", b"Other"))
    folder = _folder(tmp_path, PRICED=TEMPLATE, UNPRICED=unpriced)
    total = _total(folder, at=NOW)
    assert total["amount"] == Decimal("120000.00") and (total["stated"], total["not_stated"]) == (1, 1)
    assert total["statement"] == "120,000.00 EUR over 1 of 2 lots (the other 1 state no value and are not counted as 0)"
    only_unpriced = _folder(tmp_path / "b", UNPRICED=unpriced)
    assert _total(only_unpriced, at=NOW)["amount"] is None


def test_cents_are_kept(tmp_path: Path) -> None:
    folder = _folder(tmp_path, A=_swap((b"120000.00", b"0.10")), B=_swap((b"120000.00", b"0.20")))
    assert _total(folder, at=NOW)["amount"] == Decimal("0.30")


def test_mixed_currencies_are_refused(tmp_path: Path) -> None:
    folder = _folder(tmp_path, EUR=TEMPLATE, PLN=_swap((b'currencyID="EUR"', b'currencyID="PLN"')))
    with pytest.raises(Exception, match=r"mixed currencies \['EUR', 'PLN'\]"):
        _total(folder, at=NOW)


def test_a_value_without_a_currency_is_refused(tmp_path: Path) -> None:
    folder = _folder(tmp_path, BARE=_swap((b' currencyID="EUR"', b"")))
    with pytest.raises(Exception, match="has no currency"):
        _total(folder, at=NOW)


def test_an_amount_with_more_than_cents_is_refused_not_rounded(tmp_path: Path) -> None:
    folder = _folder(tmp_path, FINE=_swap((b"120000.00", b"120000.005")))
    with pytest.raises(Exception, match="more than two decimal places"):
        _total(folder, at=NOW)


def test_no_open_lots_gives_no_total() -> None:
    total = _total(CORRECTION, at="2027-06-01T00:00:00+02:00")
    assert total["amount"] is None and total["statement"] == "no total: no open lots"
