"""eForms notices to lot rows, where every value keeps a citation to the element it was read from.

Version status comes from exact BT-758 links only (a change notice names the notice it changes by
identifier and version, or by TED publication number), never from dates or procedure ids.
"""

from __future__ import annotations

import hashlib
import json
import re

# Entity declarations are refused (refuse_entities) before ElementTree parses a notice.
import xml.etree.ElementTree as ET  # nosec B405
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from xml.parsers import expat

from mloda.community.feature_groups.experimental.eforms.citation import Citation
from mloda.community.feature_groups.experimental.eforms.sdk import (
    LOT_FIELDS,
    LOT_PREFIX,
    NOTICE_FIELDS,
    NS,
    NUTS_PREFIX,
    XPATHS,
)

COLUMNS = [
    "notice",
    "lot",
    "title",
    "deadline",
    "deadline_time",
    "request_deadline",
    "request_deadline_time",
    "cpv",
    "nuts",
    "locations",
    "location_conflict",
    "value",
    "currency",
    "value_scope",
    "procedure_id",
    "issue_date",
    "is_change_notice",
    "superseded_by",
    "version_status",
    "cite_title",
    "cite_cpv",
    "cite_nuts",
    "cite_country",
    "cite_deadline",
    "cite_deadline_time",
    "cite_request_deadline",
    "cite_request_deadline_time",
    "cite_value",
    "sdk_version",
    "file_sha256",
]

CONTRACT_NOTICE = "{urn:oasis:names:specification:ubl:schema:xsd:ContractNotice-2}ContractNotice"

SUPERSEDED, CONFLICT, UNRESOLVED, CURRENT = "superseded", "conflict", "unresolved", "current_in_snapshot"


class NotANotice(ValueError):
    """The file is not an eForms notice this reader can trust (not XML, not UBL, entities, no lots)."""


class _EntityRefusal(NotANotice):
    pass


def refuse_entities(raw: bytes, name: str) -> None:
    """Refuse a declared XML entity before ElementTree sees the bytes: an eForms notice needs none."""

    def _refuse(*_: object) -> None:
        raise _EntityRefusal(f"{name}: declares XML entities; refused, an eForms notice needs none")

    parser = expat.ParserCreate()
    parser.EntityDeclHandler = _refuse
    try:
        parser.Parse(raw, True)
    except expat.ExpatError:
        return  # malformed XML is reported by the main parse
    except (LookupError, ValueError) as exc:
        if isinstance(exc, _EntityRefusal):
            raise
        raise NotANotice(f"{name}: undecodable encoding ({exc})") from exc


def location_conflicts(locations: str | None) -> list[str]:
    """Addresses whose country (BT-5141) and NUTS region (BT-5071) name different countries."""
    out = []
    for pair in (locations or "").split(";"):
        nuts, _, country = pair.partition(":")
        if nuts and country and NUTS_PREFIX.get(country, nuts[:2]) != nuts[:2]:
            out.append(f"{nuts} vs {country}")
    return out


def located_in(locations: str | None, prefix: str) -> bool:
    """True when one address has a region under `prefix` and no country that contradicts it."""
    for pair in (locations or "").split(";"):
        nuts, _, country = pair.partition(":")
        if nuts.startswith(prefix) and (not country or NUTS_PREFIX.get(country, nuts[:2]) == nuts[:2]):
            return True
    return False


def _find(node: ET.Element, xpath: str, prefix: str) -> list[ET.Element]:
    rel = "./" + xpath.removeprefix(prefix)
    return [e for e in node.findall(rel, NS) if e.text and e.text.strip()]


def _text(found: list[ET.Element]) -> str | None:
    return (found[0].text or "").strip() if found else None


def _amount(element: ET.Element, name: str) -> Decimal:
    """An amount exactly as written, at most two decimal places (cents); anything else is refused, not rounded."""
    text = (element.text or "").strip()
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise NotANotice(f"{name}: amount {text!r} is not a number") from exc
    exponent = amount.as_tuple().exponent
    if not amount.is_finite() or not isinstance(exponent, int) or exponent < -2:
        raise NotANotice(f"{name}: amount {text!r} has more than two decimal places; refused, not rounded")
    return amount


def _check_time(name: str, field: str, day: str | None, time_: str | None) -> None:
    """Refuse a deadline time that is not a time or has no UTC offset (the zone would be a guess)."""
    if not time_:
        return
    try:
        when = datetime.fromisoformat(f"{day[:10] if day else '2000-01-01'}T{time_}")
    except ValueError as exc:
        raise NotANotice(f"{name}: {field} time {time_!r} is not a time") from exc
    if when.tzinfo is None:
        raise NotANotice(f"{name}: {field} time {time_!r} has no UTC offset; refused, the zone would be a guess")


def reference_key(reference: str) -> str:
    """A BT-758 reference in the form it is compared in.

    TED pads the publication number a notice carries (00686722-2026) but not the one a later notice names
    (686722-2026), so leading zeros are dropped; identifier + version is returned unchanged.
    """
    number = re.fullmatch(r"0*([0-9]+)-([0-9]{4})", reference)
    return f"{number[1]}-{number[2]}" if number else reference


def read_notice(path: Path) -> list[dict[str, Any]]:
    """One row per procurement lot of the notice at `path`; raises NotANotice instead of guessing."""
    raw = path.read_bytes()
    refuse_entities(raw, path.name)
    try:
        root = ET.fromstring(raw)  # nosec B314
    except ET.ParseError as exc:
        raise NotANotice(f"{path.name}: not XML ({exc})") from exc
    if not root.tag.startswith("{urn:oasis:names:specification:ubl:schema:xsd:"):
        raise NotANotice(f"{path.name}: root {root.tag} is not a UBL/eForms notice")
    if root.tag != CONTRACT_NOTICE:
        # award and prior-information notices also carry lots, but no open call: never read them as one
        raise NotANotice(f"{path.name}: root {root.tag.rpartition('}')[2]} is not a contract notice; refused")
    sha_full = hashlib.sha256(raw).hexdigest()
    notice = path.stem
    if not notice or any(ch.isspace() for ch in notice):
        raise NotANotice(f"{path.name}: a notice file name must not contain whitespace (citations name the file)")
    meta = {fid: _find(root, XPATHS[fid], "/*/") for fid in NOTICE_FIELDS}
    sdk = (root.findtext("cbc:CustomizationID", default="", namespaces=NS) or "").strip()
    # BT-701 notice identifier + version: what a later change notice names in its BT-758.
    nid = (root.findtext("cbc:ID[@schemeName='notice-id']", default="", namespaces=NS) or "").strip()
    ver = (root.findtext("cbc:VersionID", default="", namespaces=NS) or "").strip()
    if not nid or not ver:
        raise NotANotice(f"{path.name}: no notice identifier (BT-701) or version")
    lot_els = [
        lot
        for lot in root.findall("cac:ProcurementProjectLot", NS)
        if (i := lot.find("cbc:ID", NS)) is not None and i.get("schemeName") == "Lot"
    ]
    if not lot_els:
        raise NotANotice(f"{path.name}: notice {nid} has no procurement lots")

    proc_value = meta["BT-27-Procedure"][0] if meta["BT-27-Procedure"] else None
    replaces = _text(meta["BT-758-notice"])
    published = _text(meta["OPP-010-notice"])
    rows = []
    for idx, lot in enumerate(lot_els, start=1):
        lot_id = (lot.findtext("cbc:ID", default="", namespaces=NS) or "").strip()
        if not lot_id or any(ch.isspace() for ch in lot_id):
            raise NotANotice(f"{path.name}: lot {idx} has an empty identifier or one with whitespace")
        got = {fid: _find(lot, XPATHS[fid], LOT_PREFIX) for fid in LOT_FIELDS}
        lot_path = f"{LOT_PREFIX.rstrip('/')}[{idx}]/"

        def cite(fid: str, present: object, suffix: str = "") -> str | None:
            xpath = lot_path + XPATHS[fid].removeprefix(LOT_PREFIX) + suffix
            return str(Citation(notice, lot_id, fid, xpath)) if present else None

        # Value rule: a lot's own BT-27; else the procedure BT-27 only when the notice has one lot;
        # else no value. A multi-lot procedure total is never split across lots.
        value_el: ET.Element | None
        if got["BT-27-Lot"]:
            value_el, scope, cite_value = got["BT-27-Lot"][0], "lot", cite("BT-27-Lot", True)
        elif proc_value is not None and len(lot_els) == 1:
            value_el, scope = proc_value, "procedure (single lot)"
            cite_value = str(Citation(notice, None, "BT-27-Procedure", XPATHS["BT-27-Procedure"]))
        else:
            value_el, scope, cite_value = None, "not stated", None

        title = _text(got["BT-21-Lot"])
        dl, dl_t = _text(got["BT-131(d)-Lot"]), _text(got["BT-131(t)-Lot"])
        rq, rq_t = _text(got["BT-1311(d)-Lot"]), _text(got["BT-1311(t)-Lot"])
        _check_time(path.name, "BT-131(t)", dl, dl_t)
        _check_time(path.name, "BT-1311(t)", rq, rq_t)
        # pair country and region per address (the address path is the SDK's, minus the field)
        addr_rel = XPATHS["BT-5071-Lot"].removeprefix(LOT_PREFIX).rsplit("/", 1)[0]
        locs = []
        for a in lot.findall("./" + addr_rel, NS):
            n = (a.findtext("cbc:CountrySubentityCode", default="", namespaces=NS) or "").strip()
            c = (a.findtext("cac:Country/cbc:IdentificationCode", default="", namespaces=NS) or "").strip()
            if n or c:
                locs.append(f"{n}:{c}")
        locations = ";".join(locs)
        rows.append(
            {
                "notice": notice,
                "lot": lot_id,
                "title": title,
                "deadline": dl[:10] if dl else None,
                "deadline_time": dl_t,
                "request_deadline": rq[:10] if rq else None,
                "request_deadline_time": rq_t,
                "cpv": ";".join((e.text or "").strip() for e in got["BT-262-Lot"]),
                "nuts": ";".join((e.text or "").strip() for e in got["BT-5071-Lot"]),
                "locations": locations,
                "location_conflict": "; ".join(location_conflicts(locations)) or None,
                "value": _amount(value_el, path.name) if value_el is not None else None,
                "currency": value_el.get("currencyID") if value_el is not None else None,
                "value_scope": scope,
                "procedure_id": _text(meta["BT-04-notice"]),
                "issue_date": (_text(meta["BT-05(a)-notice"]) or "")[:10] or None,
                "is_change_notice": replaces is not None,
                "superseded_by": None,
                "version_status": None,
                # a title can be given in several languages; the row uses the first, so the citation names it
                "cite_title": cite("BT-21-Lot", title, "[1]"),
                "cite_cpv": cite("BT-262-Lot", got["BT-262-Lot"]),
                "cite_nuts": cite("BT-5071-Lot", got["BT-5071-Lot"]),
                "cite_country": cite("BT-5141-Lot", got["BT-5141-Lot"]),
                "cite_deadline": cite("BT-131(d)-Lot", dl),
                "cite_deadline_time": cite("BT-131(t)-Lot", dl_t),
                "cite_request_deadline": cite("BT-1311(d)-Lot", rq),
                "cite_request_deadline_time": cite("BT-1311(t)-Lot", rq_t),
                "cite_value": cite_value,
                "sdk_version": sdk,
                "file_sha256": sha_full[:16],
                "_key": f"{nid}-{ver}",
                "_sha_full": sha_full,
                "_published": reference_key(published) if published else None,
                "_replaces": reference_key(replaces) if replaces else None,
            }
        )
    return rows


def mark_superseded(rows: list[dict[str, Any]]) -> None:
    """Set version_status (and superseded_by) from exact BT-758 links among the loaded rows.

    - superseded: another loaded notice names this one in BT-758
    - conflict: two different loaded notices both claim to replace this one (carried down later corrections)
    - unresolved: a change notice whose original is not loaded
    - current_in_snapshot: nothing loaded replaces it (that is all a snapshot can say)

    A link by publication number is first turned into the identifier + version of the loaded notice it names.
    """
    key_of = {r["_published"]: r["_key"] for r in rows if r["_published"]}
    for r in rows:
        r["_replaces"] = key_of.get(r["_replaces"], r["_replaces"])
    claims: dict[str, set[str]] = {}
    for r in rows:
        if r["_replaces"]:
            claims.setdefault(r["_replaces"], set()).add(r["notice"])
    loaded = {r["_key"] for r in rows}
    in_conflict = {n for by in claims.values() if len(by) > 1 for n in by}
    for r in rows:
        by = claims.get(r["_key"], set())
        if len(by) > 1 or r["notice"] in in_conflict:
            r["version_status"] = CONFLICT
        elif by:
            r["superseded_by"] = next(iter(by))
            r["version_status"] = SUPERSEDED
        elif r["_replaces"] and r["_replaces"] not in loaded:
            r["version_status"] = UNRESOLVED
        else:
            r["version_status"] = CURRENT
    changed = True
    while changed:
        changed = False
        status = {r["_key"]: r["version_status"] for r in rows}
        for r in rows:
            if r["_replaces"] and status.get(r["_replaces"]) == CONFLICT and r["version_status"] != CONFLICT:
                r["version_status"], changed = CONFLICT, True


def latest(rows: list[dict[str, Any]], row: dict[str, Any]) -> dict[str, Any]:
    """Follow superseded_by to the end of the chain (A -> B -> C gives C) for the same lot."""
    index = {(r["notice"], r["lot"]): r for r in rows}
    seen = set()
    while row["superseded_by"] and (row["notice"], row["lot"]) not in seen:
        seen.add((row["notice"], row["lot"]))
        nxt = index.get((row["superseded_by"], row["lot"]))
        if nxt is None:
            break
        row = nxt
    return row


def manifest_gaps(folder: Path) -> list[str]:
    """Files that break the folder's manifests (ids.txt, changes.json): listed but absent, or present but unlisted."""
    gaps: list[str] = []
    if (folder / "ids.txt").exists():
        ids = [i for i in (folder / "ids.txt").read_text(encoding="utf-8").split() if i.strip()]
        gaps += [f"xml/{i}.xml" for i in ids if not (folder / "xml" / f"{i}.xml").exists()]
        gaps += [f"xml/{p.name}: not in ids.txt" for p in (folder / "xml").glob("*.xml") if p.stem not in ids]
    if (folder / "changes.json").exists():
        changes = json.loads((folder / "changes.json").read_text(encoding="utf-8"))
        reps = [c["replaces"] for c in changes if c.get("replaces")]
        # a replaced notice may sit in xml/ itself (both versions fetched) or in originals/
        gaps += [
            f"originals/{i}.xml"
            for i in reps
            if not (folder / "originals" / f"{i}.xml").exists() and not (folder / "xml" / f"{i}.xml").exists()
        ]
        if (folder / "originals").is_dir():
            gaps += [
                f"originals/{p.name}: not in changes.json"
                for p in (folder / "originals").glob("*.xml")
                if p.stem not in reps
            ]
    return gaps


def snapshot_fingerprint(folder: Path) -> str:
    """12 hex digits over the relative path and sha256 of every notice in xml/ and originals/."""
    digest = hashlib.sha256()
    for sub in ("xml", "originals"):
        for p in sorted((folder / sub).glob("*.xml")):
            digest.update(f"{sub}/{p.name}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()[:12]


def read_folder(folder: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read `folder/xml/*.xml` plus the replaced originals in `folder/originals/`; return rows and refusals.

    Each notice identity (BT-701 + version) is read once: an identical copy is skipped, and a different
    file with the same identity is refused as a conflict, as are two notices with one publication number.
    """
    files = sorted((folder / "xml").glob("*.xml"))
    if (folder / "originals").is_dir():
        files += sorted((folder / "originals").glob("*.xml"))
    rows: list[dict[str, Any]] = []
    refused: list[str] = []
    seen: dict[str, tuple[str, str]] = {}
    published: dict[str, str] = {}
    for p in files:
        try:
            got = read_notice(p)
        except NotANotice as exc:
            refused.append(str(exc))
            continue
        key, sha = got[0]["_key"], got[0]["_sha_full"]
        if key in seen:
            if seen[key][0] != sha:
                refused.append(f"{p.name}: conflict, notice {key} also in {seen[key][1]} with different content")
            continue
        number = got[0]["_published"]
        if number in published:
            refused.append(f"{p.name}: conflict, publication number {number} also in {published[number]}")
            continue
        if number:
            published[number] = p.name
        seen[key] = (sha, p.name)
        rows += got
    mark_superseded(rows)
    return rows, refused
