"""Correction history: only the newest notice is fetched, its predecessors are found, never assumed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from mloda.community.feature_groups.experimental.eforms import history
from mloda.community.feature_groups.experimental.eforms.history import ChainRefused, archive_lookup, resolve_chains
from mloda.community.feature_groups.experimental.eforms.tests._host import FIXTURES, rows, tender_lots

CHAIN = FIXTURES / "chain"
B_KEY = "44444444-4444-4444-8444-444444444444-01"


def _fetch(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    shutil.copytree(CHAIN / "fetch", data)  # only C: B and A are outside this fetch
    return data


def test_history_outside_the_fetch_is_found_and_only_the_newest_version_is_current(tmp_path: Path) -> None:
    data = _fetch(tmp_path)
    links = resolve_chains(data, archive_lookup(CHAIN / "archive"))
    assert [(r["change_notice"], r["replaces"], r["status"]) for r in links] == [
        ("B", "A", "resolved"),
        ("C", "B", "resolved"),
    ]
    assert sorted(p.stem for p in (data / "originals").glob("*.xml")) == ["A", "B"]
    status = {r["notice"]: r["version_status"] for r in rows(tender_lots(data))}
    assert status == {"A": "superseded", "B": "superseded", "C": "current_in_snapshot"}


def test_resolving_again_gives_the_same_links_and_rows(tmp_path: Path) -> None:
    data = _fetch(tmp_path)
    lookup = archive_lookup(CHAIN / "archive")
    first = resolve_chains(data, lookup)
    table = tender_lots(data)
    assert resolve_chains(data, lookup) == first
    assert tender_lots(data).equals(table)


def test_a_missing_predecessor_is_reported_not_guessed(tmp_path: Path) -> None:
    data = _fetch(tmp_path)
    links = resolve_chains(data, lambda procedure_id, key: None)
    assert links == [{"change_notice": "C", "bt_758": B_KEY, "replaces": None, "status": "not_found"}]
    assert [r["version_status"] for r in rows(tender_lots(data))] == ["unresolved"]


def test_a_lookup_returning_another_notice_is_refused(tmp_path: Path) -> None:
    data = _fetch(tmp_path)
    a = (CHAIN / "archive" / "A.xml").read_bytes()
    with pytest.raises(ChainRefused, match="returned notice"):
        resolve_chains(data, lambda procedure_id, key: ("A", a))


def test_a_notice_naming_itself_is_refused(tmp_path: Path) -> None:
    data = _fetch(tmp_path)
    c = data / "xml" / "C.xml"
    own = "55555555-5555-4555-8555-555555555555-01"
    c.write_bytes(c.read_bytes().replace(B_KEY.encode(), own.encode()))
    with pytest.raises(ChainRefused, match="names itself"):
        resolve_chains(data, lambda procedure_id, key: None)


def test_a_replaced_notice_fetched_into_xml_satisfies_the_manifest(tmp_path: Path) -> None:
    data = _fetch(tmp_path)
    shutil.copy(CHAIN / "archive" / "B.xml", data / "xml" / "B.xml")
    resolve_chains(data, archive_lookup(CHAIN / "archive"))
    assert json.loads((data / "changes.json").read_text(encoding="utf-8"))[1]["replaces"] == "B"
    assert {r["notice"] for r in rows(tender_lots(data))} == {"A", "B", "C"}


def test_ted_search_reads_every_page(monkeypatch: pytest.MonkeyPatch) -> None:
    pages: list[int] = []

    def fake_post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        pages.append(body["page"])
        batch = [{"publication-number": f"{body['page']}-{i}"} for i in range(2 if body["page"] < 3 else 1)]
        return {"notices": batch, "totalNoticeCount": 5, "timedOut": False}

    monkeypatch.setattr(history, "_post_json", fake_post)
    found = history.ted_search("proc", page_size=2)
    assert pages == [1, 2, 3] and len(found) == 5


def test_a_timed_out_ted_search_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(history, "_post_json", lambda url, body, timeout: {"notices": [], "timedOut": True})
    with pytest.raises(ChainRefused, match="timed out"):
        history.ted_search("proc")


@pytest.mark.parametrize("procedure_id", ['a" OR x = "b', "a\\", "a\n"])
def test_a_procedure_id_that_could_alter_the_query_is_refused(
    monkeypatch: pytest.MonkeyPatch, procedure_id: str
) -> None:
    calls: list[str] = []

    def fake_post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        calls.append(url)
        return {}

    monkeypatch.setattr(history, "_post_json", fake_post)
    with pytest.raises(ChainRefused, match="procedure id"):
        history.ted_search(procedure_id)
    assert calls == []


def test_ted_lookup_returns_none_when_the_version_is_ambiguous(monkeypatch: pytest.MonkeyPatch) -> None:
    two = [
        {"publication-number": n, "notice-identifier": "44444444-4444-4444-8444-444444444444", "notice-version": "01"}
        for n in ("1", "2")
    ]
    monkeypatch.setattr(history, "ted_search", lambda procedure_id, timeout: two)
    assert history.ted_lookup()("proc", B_KEY) is None
