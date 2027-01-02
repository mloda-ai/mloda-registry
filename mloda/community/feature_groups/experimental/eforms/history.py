"""Correction history: follow BT-758 from every notice in a folder back through all its predecessors.

`resolve_chains(folder, lookup)` saves each predecessor it finds to `folder/originals/` and writes
`folder/changes.json`, the manifest the reader checks. `lookup(procedure_id, key)` returns
`(name, xml bytes)` or None. `archive_lookup` answers from a local folder (tests, a mirror of earlier
fetches); `ted_lookup` asks the TED search API and downloads the notice. Nothing here runs during a
mloda run: the reader only reads what is on disk.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

# Entity declarations are refused (refuse_entities) before ElementTree parses a notice.
import xml.etree.ElementTree as ET  # nosec B405
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mloda.community.feature_groups.experimental.eforms.notices import NotANotice, reference_key, refuse_entities
from mloda.community.feature_groups.experimental.eforms.sdk import NS, XPATHS

Lookup = Callable[[str | None, str], "tuple[str, bytes] | None"]

TED_SEARCH = "https://api.ted.europa.eu/v3/notices/search"
TED_NOTICE_XML = "https://ted.europa.eu/en/notice/{}/xml"
_FIELDS = ["publication-number", "notice-identifier", "notice-version"]


class ChainRefused(ValueError):
    """A correction chain names itself, loops, or is longer than the depth limit."""


def notice_identity(raw: bytes, name: str = "notice") -> tuple[set[str], str | None, str | None]:
    """(own keys, the BT-758 reference it replaces, procedure id BT-04) of one notice.

    The own keys are the two forms a later BT-758 may name it by: BT-701 + "-" + version, and the TED
    publication number (OPP-010) once it is published.
    """
    refuse_entities(raw, name)
    try:
        root = ET.fromstring(raw)  # nosec B314
    except ET.ParseError as exc:
        raise NotANotice(f"{name}: not XML ({exc})") from exc

    def text(path: str) -> str:
        return (root.findtext(path, default="", namespaces=NS) or "").strip()

    nid, ver = text("cbc:ID[@schemeName='notice-id']"), text("cbc:VersionID")
    replaces = text(".//efac:Changes/efbc:ChangedNoticeIdentifier")
    number = text("./" + XPATHS["OPP-010-notice"].removeprefix("/*/"))
    keys = ({f"{nid}-{ver}"} if nid and ver else set()) | ({reference_key(number)} if number else set())
    return keys, (replaces or None), (text("cbc:ContractFolderID") or None)


def archive_lookup(archive: Path) -> Lookup:
    """A lookup over a local folder of notices, indexed by notice key and publication number."""
    index: dict[str, tuple[str, bytes]] = {}
    for p in sorted(archive.glob("*.xml")):
        raw = p.read_bytes()
        keys, _, _ = notice_identity(raw, p.name)
        index.update(dict.fromkeys(keys, (p.stem, raw)))
    return lambda procedure_id, key: index.get(reference_key(key))


def _post_json(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})  # noqa: S310
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 # noqa: S310 -- fixed https URL
                result: dict[str, Any] = json.load(resp)
                return result
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            time.sleep(2 ** (attempt + 1))
    raise ChainRefused(f"TED kept rate-limiting {url}")


def ted_search(procedure_id: str, page_size: int = 100, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Every notice of one procedure, across as many result pages as TED reports."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", procedure_id):
        raise ChainRefused(f"refused: procedure id {procedure_id!r} could alter the TED query")
    notices: list[dict[str, Any]] = []
    page = 1
    while True:
        body = {
            "query": f'procedure-identifier = "{procedure_id}"',
            "fields": _FIELDS,
            "limit": page_size,
            "page": page,
        }
        result = _post_json(TED_SEARCH, body, timeout)
        if result.get("timedOut"):
            raise ChainRefused(f"TED search timed out for procedure {procedure_id}; refused, the list may be partial")
        batch = result.get("notices") or []
        notices += batch
        if not batch or len(notices) >= int(result.get("totalNoticeCount") or 0):
            return notices
        page += 1


def ted_lookup(timeout: float = 30.0) -> Lookup:
    """A lookup that asks TED which notice of the procedure has the key, then downloads that notice's XML."""

    def lookup(procedure_id: str | None, key: str) -> tuple[str, bytes] | None:
        if not procedure_id:
            return None
        nid, _, ver = key.rpartition("-")
        hits = [
            n
            for n in ted_search(procedure_id, timeout=timeout)
            if n.get("publication-number") == reference_key(key)
            or (n.get("notice-identifier") == nid and str(n.get("notice-version", "")).lstrip("0") == ver.lstrip("0"))
        ]
        if len(hits) != 1:
            return None  # not found, or ambiguous: reported as not_found, never guessed
        name = str(hits[0]["publication-number"])
        url = TED_NOTICE_XML.format(name)
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # nosec B310 # noqa: S310 -- fixed https URL
            raw: bytes = resp.read()
        return name, raw

    return lookup


def resolve_chains(folder: Path, lookup: Lookup, max_depth: int = 50) -> list[dict[str, Any]]:
    """Follow BT-758 from every notice in `folder/xml` and `folder/originals` back to the first version.

    Found predecessors are saved to `folder/originals/`; each link becomes a row of `folder/changes.json`.
    A missing predecessor is reported as `not_found`, never guessed. Running it again gives the same result.
    """
    originals = folder / "originals"
    originals.mkdir(exist_ok=True)
    known: dict[str, str] = {}
    todo: list[tuple[str, str, str | None, int]] = []
    for sub in (folder / "xml", originals):
        for p in sorted(sub.glob("*.xml")):
            keys, rep, proc = notice_identity(p.read_bytes(), p.name)
            known.update(dict.fromkeys(keys, p.stem))
            if rep:
                todo.append((p.stem, rep, proc, 0))
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    while todo:
        name, rep, proc, depth = todo.pop(0)
        if (name, rep) in seen:
            continue
        seen.add((name, rep))
        if depth > max_depth:
            raise ChainRefused(f"refused: the correction chain from {name} is longer than {max_depth} (a loop?)")
        target = known.get(reference_key(rep))
        if target is None:
            hit = lookup(proc, rep)
            if hit is None:
                rows.append({"change_notice": name, "bt_758": rep, "replaces": None, "status": "not_found"})
                continue
            target, raw = hit
            got_keys, nxt, nproc = notice_identity(raw, f"{target}.xml")
            if reference_key(rep) not in got_keys:
                raise ChainRefused(f"refused: the lookup for {rep} returned notice {' / '.join(sorted(got_keys))}")
            (originals / f"{target}.xml").write_bytes(raw)
            known.update(dict.fromkeys(got_keys, target))
            if nxt:
                todo.append((target, nxt, nproc, depth + 1))
        if target == name:
            raise ChainRefused(f"refused: {name} names itself in BT-758")
        rows.append({"change_notice": name, "bt_758": rep, "replaces": target, "status": "resolved"})
    rows.sort(key=lambda r: (r["change_notice"], r["bt_758"]))
    (folder / "changes.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return rows
