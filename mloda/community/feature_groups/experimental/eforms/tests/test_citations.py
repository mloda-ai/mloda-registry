"""Every citation the reader writes parses, names its own notice and lot, and re-resolves with lxml to the row's value."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from mloda.community.feature_groups.experimental.eforms.citation import Citation, parse_citation
from mloda.community.feature_groups.experimental.eforms.history import archive_lookup, resolve_chains
from mloda.community.feature_groups.experimental.eforms.tests._host import FIXTURES, check_citations, rows, tender_lots

CORRECTION = FIXTURES / "correction"
CHAIN = FIXTURES / "chain"


def test_every_citation_in_the_correction_fixture_re_resolves() -> None:
    lot_rows = rows(tender_lots(CORRECTION))
    ok, problems = check_citations(CORRECTION, lot_rows)
    assert problems == []
    assert ok == 14  # 7 populated fields on each of the 2 lots


def test_every_citation_in_a_resolved_chain_re_resolves(tmp_path: Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(CHAIN / "fetch", data)
    resolve_chains(data, archive_lookup(CHAIN / "archive"))
    lot_rows = rows(tender_lots(data))
    ok, problems = check_citations(data, lot_rows)
    assert problems == [] and ok == 21  # A, B and C


def test_the_checker_catches_a_missing_and_a_wrong_citation() -> None:
    lot_rows = rows(tender_lots(CORRECTION))
    lot_rows[0]["cite_value"] = None
    lot_rows[1]["cite_deadline"] = lot_rows[1]["cite_deadline"].replace("EndDate", "EndTime")
    _, problems = check_citations(CORRECTION, lot_rows)
    assert len(problems) == 2
    assert problems[0].startswith("MISSING CITATION") and problems[1].startswith("MISMATCH")


@pytest.mark.parametrize(
    "citation",
    [
        Citation("S-1", "LOT-0001", "BT-131(d)-Lot", "/*/cac:ProcurementProjectLot[1]/cbc:EndDate"),
        Citation("S-1", None, "BT-27-Procedure", "/*/cac:ProcurementProject/cbc:Amount"),
    ],
)
def test_text_and_citation_round_trip(citation: Citation) -> None:
    assert parse_citation(str(citation)) == citation


@pytest.mark.parametrize(
    "text", ["", "S-1 LOT-1 BT-1", "S-1 @ /x", "S-1 LOT-1 BT-1 @ x", "a b c d @ /x", "S-1  BT-1 @ /x"]
)
def test_text_outside_the_grammar_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="not an eForms citation"):
        parse_citation(text)
