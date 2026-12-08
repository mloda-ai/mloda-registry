"""tender_lots over the synthetic correction fixture: an invented original and its correction, no personal data."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mloda.community.feature_groups.experimental.eforms.notices import NotANotice, read_notice
from mloda.community.feature_groups.experimental.eforms.reader import column
from mloda.community.feature_groups.experimental.eforms.tests._host import FIXTURES, tender_lots

CORRECTION = FIXTURES / "correction"


def _rows(folder: Path) -> dict[str, dict[str, object]]:
    return {r[column("notice")]: r for r in tender_lots(folder).to_pylist()}


def test_the_correction_supersedes_the_original() -> None:
    rows = _rows(CORRECTION)
    assert rows["S-ORIGINAL"][column("version_status")] == "superseded"
    assert rows["S-ORIGINAL"][column("superseded_by")] == "S-CORRECTION"
    assert rows["S-CORRECTION"][column("version_status")] == "current_in_snapshot"
    assert rows["S-ORIGINAL"][column("deadline")] == "2026-10-20"
    assert rows["S-CORRECTION"][column("deadline")] == "2026-11-27"


def test_every_populated_value_names_the_element_it_came_from() -> None:
    row = _rows(CORRECTION)["S-CORRECTION"]
    assert row[column("cite_deadline")] == (
        "S-CORRECTION LOT-0001 BT-131(d)-Lot @ /*/cac:ProcurementProjectLot[cbc:ID/@schemeName='Lot'][1]"
        "/cac:TenderingProcess/cac:TenderSubmissionDeadlinePeriod/cbc:EndDate"
    )
    for name in ("title", "deadline", "deadline_time", "value"):
        assert (row[column(name)] is None) == (row[column(f"cite_{name}")] is None), name


def test_a_declared_entity_is_refused(tmp_path: Path) -> None:
    bomb = tmp_path / "bomb.xml"
    bomb.write_text('<?xml version="1.0"?><!DOCTYPE a [<!ENTITY x "xx">]><a>&x;</a>', encoding="utf-8")
    with pytest.raises(NotANotice, match="entities"):
        read_notice(bomb)


def test_one_bad_file_refuses_the_whole_folder(tmp_path: Path) -> None:
    folder = tmp_path / "notices"
    shutil.copytree(CORRECTION, folder)
    (folder / "xml" / "error-page.xml").write_text("<html><body>502</body></html>", encoding="utf-8")
    with pytest.raises(Exception, match="refused: 1 file"):
        tender_lots(folder)
