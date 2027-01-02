"""BT-758 may name the changed notice by its TED publication number instead of identifier + version.

Notices from Polish, Czech and Hungarian buyers mostly do. TED pads the number a notice carries
(`00100001-2026`, OPP-010) but not the one a later notice refers to (`100001-2026`).
"""

from __future__ import annotations

import io
import shutil
from pathlib import Path
from typing import Any

import pytest

from mloda.community.feature_groups.experimental.eforms import history
from mloda.community.feature_groups.experimental.eforms.history import ChainRefused, archive_lookup, resolve_chains
from mloda.community.feature_groups.experimental.eforms.tests._host import FIXTURES, rows, tender_lots

ORIGINAL_KEY = "11111111-1111-4111-8111-111111111111-01"
A_KEY = "33333333-3333-4333-8333-333333333333-01"
B_KEY = "44444444-4444-4444-8444-444444444444-01"


def _edit(path: Path, *, number: str | None = None, names: tuple[str, str] | None = None) -> None:
    """Give the notice a publication number, and/or swap the BT-758 reference `names[0]` for `names[1]`."""
    text = path.read_text(encoding="utf-8")
    if names:
        assert f">{names[0]}</efbc:ChangedNoticeIdentifier>" in text
        text = text.replace(f">{names[0]}</efbc:Changed", f">{names[1]}</efbc:Changed")
    if number:
        end = "</efext:EformsExtension>"
        assert text.count(end) == 1
        published = f'<efbc:NoticePublicationID schemeName="ojs-notice-id">{number}</efbc:NoticePublicationID>'
        text = text.replace(end, f"<efac:Publication>{published}</efac:Publication>{end}")
    path.write_text(text, encoding="utf-8")


def _correction(tmp_path: Path, reference: str = "100001-2026") -> Path:
    folder = tmp_path / "notices"
    shutil.copytree(FIXTURES / "correction", folder)
    _edit(folder / "originals" / "S-ORIGINAL.xml", number="00100001-2026")
    _edit(folder / "xml" / "S-CORRECTION.xml", number="00100002-2026", names=(ORIGINAL_KEY, reference))
    return folder


def _chain(tmp_path: Path) -> tuple[Path, Path]:
    """C names B, and B names A, each by publication number; only C is fetched."""
    data, archive = tmp_path / "data", tmp_path / "archive"
    shutil.copytree(FIXTURES / "chain" / "fetch", data)
    shutil.copytree(FIXTURES / "chain" / "archive", archive)
    _edit(archive / "A.xml", number="00100001-2026")
    _edit(archive / "B.xml", number="00100002-2026", names=(A_KEY, "100001-2026"))
    _edit(data / "xml" / "C.xml", number="00100003-2026", names=(B_KEY, "100002-2026"))
    return data, archive


def _status(folder: Path) -> dict[str, str]:
    return {r["notice"]: r["version_status"] for r in rows(tender_lots(folder))}


@pytest.mark.parametrize("reference", ["100001-2026", "00100001-2026"])
def test_a_correction_naming_the_publication_number_supersedes_the_original(tmp_path: Path, reference: str) -> None:
    found = {r["notice"]: r for r in rows(tender_lots(_correction(tmp_path, reference)))}
    assert found["S-ORIGINAL"]["version_status"] == "superseded"
    assert found["S-ORIGINAL"]["superseded_by"] == "S-CORRECTION"
    assert found["S-CORRECTION"]["version_status"] == "current_in_snapshot"


def test_two_corrections_naming_one_original_in_different_forms_are_a_conflict(tmp_path: Path) -> None:
    folder = _correction(tmp_path)
    rival = (FIXTURES / "correction" / "xml" / "S-CORRECTION.xml").read_text(encoding="utf-8")
    rival = rival.replace("22222222-2222-4222-8222-222222222222", "99999999-9999-4999-8999-999999999999")
    (folder / "xml" / "S-RIVAL.xml").write_text(rival, encoding="utf-8")
    assert _status(folder) == {"S-ORIGINAL": "conflict", "S-CORRECTION": "conflict", "S-RIVAL": "conflict"}


def test_two_notices_claiming_one_publication_number_are_refused(tmp_path: Path) -> None:
    folder = tmp_path / "notices"
    shutil.copytree(FIXTURES / "correction", folder)
    _edit(folder / "originals" / "S-ORIGINAL.xml", number="00100001-2026")
    _edit(folder / "xml" / "S-CORRECTION.xml", number="00100001-2026")
    with pytest.raises(Exception, match="conflict, publication number 100001-2026 also in"):
        tender_lots(folder)


def test_history_named_by_publication_number_is_found(tmp_path: Path) -> None:
    data, archive = _chain(tmp_path)
    links = resolve_chains(data, archive_lookup(archive))
    assert [(r["change_notice"], r["bt_758"], r["replaces"], r["status"]) for r in links] == [
        ("B", "100001-2026", "A", "resolved"),
        ("C", "100002-2026", "B", "resolved"),
    ]
    assert _status(data) == {"A": "superseded", "B": "superseded", "C": "current_in_snapshot"}


def test_a_predecessor_already_in_the_folder_is_not_looked_up(tmp_path: Path) -> None:
    folder = _correction(tmp_path)
    [link] = resolve_chains(folder, lambda procedure_id, key: pytest.fail(f"looked up {key}"))
    assert (link["replaces"], link["status"]) == ("S-ORIGINAL", "resolved")


def test_a_notice_naming_its_own_publication_number_is_refused(tmp_path: Path) -> None:
    folder = _correction(tmp_path, reference="100002-2026")
    with pytest.raises(ChainRefused, match="names itself"):
        resolve_chains(folder, lambda procedure_id, key: None)


def test_a_lookup_returning_another_publication_number_is_refused(tmp_path: Path) -> None:
    data, archive = _chain(tmp_path)
    a = (archive / "A.xml").read_bytes()
    with pytest.raises(ChainRefused, match="returned notice"):
        resolve_chains(data, lambda procedure_id, key: ("A", a))


@pytest.mark.parametrize("key", ["100001-2026", "00100001-2026"])
def test_ted_lookup_finds_a_notice_by_publication_number(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    hits = [
        {"publication-number": f"10000{n}-2026", "notice-identifier": str(n) * 8, "notice-version": "01"}
        for n in (1, 2)
    ]
    fetched: list[str] = []

    def fake_urlopen(url: str, timeout: float) -> Any:
        fetched.append(url)
        return io.BytesIO(b"<notice/>")

    monkeypatch.setattr(history, "ted_search", lambda procedure_id, timeout: hits)
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    assert history.ted_lookup()("proc", key) == ("100001-2026", b"<notice/>")
    assert fetched == ["https://ted.europa.eu/en/notice/100001-2026/xml"]
