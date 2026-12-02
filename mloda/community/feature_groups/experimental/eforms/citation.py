"""Where a value came from: notice, lot, eForms field and the absolute XPath of the element in that notice.

The `cite_*` columns hold the text form, `<notice> [<lot>] <field> @ <xpath>`, so a table stays plain Arrow
strings; `parse_citation` turns it back into a `Citation` and `str(citation)` gives the text again.
A lot-level XPath carries the lot's position (`...ProcurementProjectLot[...][2]/...`), so it selects exactly
the element the row was read from, in the file `<notice>.xml` whose sha256 the row records.
"""

from __future__ import annotations

from dataclasses import dataclass

_SEPARATOR = " @ "


@dataclass(frozen=True)
class Citation:
    notice: str
    lot: str | None
    field: str
    xpath: str

    def __str__(self) -> str:
        head = " ".join(p for p in (self.notice, self.lot, self.field) if p)
        return f"{head}{_SEPARATOR}{self.xpath}"


def parse_citation(text: str) -> Citation:
    """The `Citation` a `cite_*` cell names; raises ValueError on text not in the citation grammar."""
    head, sep, xpath = text.partition(_SEPARATOR)
    parts = head.split(" ")
    if not sep or not xpath.startswith("/") or len(parts) not in (2, 3) or not all(parts):
        raise ValueError(f"not an eForms citation: {text!r}")
    if len(parts) == 2:
        return Citation(notice=parts[0], lot=None, field=parts[1], xpath=xpath)
    return Citation(notice=parts[0], lot=parts[1], field=parts[2], xpath=xpath)
