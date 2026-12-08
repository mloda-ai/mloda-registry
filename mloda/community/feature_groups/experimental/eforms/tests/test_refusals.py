"""Bad or partial input refuses the whole folder; nothing is guessed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from mloda.community.feature_groups.experimental.eforms.tests._host import FIXTURES, rows, tender_lots

CORRECTION = FIXTURES / "correction"
ORIGINAL_KEY = b"11111111-1111-4111-8111-111111111111"
CORRECTION_ID = b"22222222-2222-4222-8222-222222222222"


def _copy(tmp_path: Path) -> Path:
    folder = tmp_path / "notices"
    shutil.copytree(CORRECTION, folder)
    return folder


def test_an_http_error_page_saved_as_xml_is_refused(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    (folder / "xml" / "429.xml").write_text("<html><title>429 Too Many Requests</title></html>", encoding="utf-8")
    with pytest.raises(Exception, match="not a UBL/eForms notice"):
        tender_lots(folder)


def test_an_entity_bomb_is_refused_not_expanded(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    (folder / "xml" / "BOMB.xml").write_text(
        '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;">]>'
        '<ContractNotice xmlns="urn:oasis:names:specification:ubl:schema:xsd:ContractNotice-2">&b;</ContractNotice>',
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="BOMB.xml: declares XML entities"):
        tender_lots(folder)


def test_a_notice_without_lots_is_refused(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    p = folder / "xml" / "S-CORRECTION.xml"
    p.write_bytes(p.read_bytes().replace(b'schemeName="Lot"', b'schemeName="Part"'))
    with pytest.raises(Exception, match="has no procurement lots"):
        tender_lots(folder)


def test_the_same_notice_twice_is_counted_once(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    shutil.copy(folder / "xml" / "S-CORRECTION.xml", folder / "originals" / "S-CORRECTION-COPY.xml")
    assert len(rows(tender_lots(folder))) == 2


def test_the_same_identity_with_different_content_is_refused(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    changed = (folder / "xml" / "S-CORRECTION.xml").read_bytes().replace(b"120000.00", b"999999.00")
    (folder / "originals" / "S-OTHER.xml").write_bytes(changed)
    with pytest.raises(Exception, match="conflict, notice .* different content"):
        tender_lots(folder)


def test_two_corrections_of_one_original_are_a_conflict(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    rival = (
        (folder / "xml" / "S-CORRECTION.xml")
        .read_bytes()
        .replace(CORRECTION_ID, b"99999999-9999-4999-8999-999999999999")
    )
    (folder / "xml" / "S-RIVAL.xml").write_bytes(rival)
    status = {r["notice"]: r["version_status"] for r in rows(tender_lots(folder))}
    assert status == {"S-ORIGINAL": "conflict", "S-CORRECTION": "conflict", "S-RIVAL": "conflict"}


def test_a_manifest_naming_a_missing_download_is_refused(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    (folder / "ids.txt").write_text("S-CORRECTION\nS-NEVER-DOWNLOADED\n", encoding="utf-8")
    with pytest.raises(Exception, match="xml/S-NEVER-DOWNLOADED.xml"):
        tender_lots(folder)


def test_an_original_not_in_changes_json_is_refused(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    (folder / "changes.json").write_text(
        json.dumps([{"change_notice": "S-CORRECTION", "replaces": None}]), encoding="utf-8"
    )
    with pytest.raises(Exception, match="S-ORIGINAL.xml: not in changes.json"):
        tender_lots(folder)


def test_an_empty_folder_is_refused(tmp_path: Path) -> None:
    (tmp_path / "empty" / "xml").mkdir(parents=True)
    with pytest.raises(Exception, match="holds no notices"):
        tender_lots(tmp_path / "empty")


def test_a_lot_with_no_stated_value_keeps_a_decimal_column(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    for p in (folder / "xml").glob("*.xml"):
        p.write_bytes(p.read_bytes().replace(b"EstimatedOverallContractAmount", b"Other"))
    (folder / "originals" / "S-ORIGINAL.xml").unlink()
    table = tender_lots(folder)
    assert str(table.schema.field("tender_lots~value").type) == "decimal128(38, 2)"
    assert rows(table)[0]["value_scope"] == "not stated"


def test_an_award_notice_is_refused_not_read_as_an_open_call(tmp_path: Path) -> None:
    folder = _copy(tmp_path)
    p = folder / "xml" / "S-CORRECTION.xml"
    p.write_bytes(p.read_bytes().replace(b"ContractNotice", b"ContractAwardNotice"))
    with pytest.raises(Exception, match="ContractAwardNotice is not a contract notice"):
        tender_lots(folder)


_DEADLINE_TIME = b"<cbc:EndTime>11:00:00+01:00</cbc:EndTime>"
_REQUEST_PERIOD = b"ParticipationRequestReceptionPeriod"


@pytest.mark.parametrize(
    ("period", "time", "match"),
    [
        (b"TenderSubmissionDeadlinePeriod", b"11:00:00", r"S-CORRECTION\.xml.*BT-131\(t\).*no UTC offset"),
        (b"TenderSubmissionDeadlinePeriod", b"11h00", r"S-CORRECTION\.xml.*BT-131\(t\).*not a time"),
        (_REQUEST_PERIOD, b"11:00:00", r"S-CORRECTION\.xml.*BT-1311\(t\).*no UTC offset"),
    ],
)
def test_a_deadline_time_without_an_offset_or_not_a_time_is_refused(
    tmp_path: Path, period: bytes, time: bytes, match: str
) -> None:
    folder = _copy(tmp_path)
    p = folder / "xml" / "S-CORRECTION.xml"
    raw = p.read_bytes()
    assert _DEADLINE_TIME in raw
    raw = raw.replace(_DEADLINE_TIME, b"<cbc:EndTime>" + time + b"</cbc:EndTime>")
    raw = raw.replace(b"TenderSubmissionDeadlinePeriod", period)
    p.write_bytes(raw)
    with pytest.raises(Exception, match=match):
        tender_lots(folder)
