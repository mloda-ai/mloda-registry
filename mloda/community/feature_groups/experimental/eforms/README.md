# mloda-community-eforms

EU public tenders from TED eForms notices, traced to the field: which lots a supplier can still
bid on at an exact moment, what they are stated to be worth, and for every value the XML element
it was read from, or a refusal that names the reason.

**Status: experimental**, see [Experimental packages](https://github.com/mloda-ai/mloda-registry/blob/main/docs/packaging.md#experimental-packages)
for what that guarantees. Install with `pip install "mloda-community[eforms]"`.

- **Reads:** a folder of eForms notices (the XML TED publishes, eForms SDK 1.13 fields), the
  notices of interest in `xml/` and the versions they replace in `originals/`.
- **Answers:** `tender_lots` (one row per lot, corrections applied), `open_lots` (what a supplier
  can still do at one instant, until when) and `stated_total` (the values those lots state).
- **Cites:** every populated value carries `<notice> <lot> <field> @ <xpath>`, the absolute XPath
  of the element in that notice; the tests re-resolve each one with a second XPath engine.
- **Refuses by name** instead of guessing: a file that is not an eForms notice, a declared XML
  entity, a partial download, two different files claiming one notice version, an amount with
  more than cents, a question without a time zone, a deadline time without a UTC offset, mixed
  currencies.

## Why corrections matter

Buyers correct notices: a later notice names the one it changes in BT-758, by identifier and
version or by TED publication number (common in Poland and Czechia). A reader that takes each
notice on its own answers from stale versions. One real case, on TED: Hessischer Rundfunk asked
for tax-advisory and payroll services in notice 686722-2026, deadline 20 Oct 2026 23:59 (+02:00).
Notice 801029-2026 corrected it to 27 Nov 2026 11:00 (+01:00). On 25 Nov the original alone says
the tender closed five weeks ago; the corrected version says a supplier still has two days. This
package links the two through BT-758, marks the original `superseded`, and answers from the
correction.

## Quickstart

```python
from pathlib import Path

from mloda.user import DataAccessCollection, Feature, Options, mloda
from mloda.user.pyarrow import PyArrowTable

from mloda.community.feature_groups.experimental import eforms

# A synthetic original and its correction (invented ids, no real buyer); it exists only in a source
# checkout (a pip install has no tests/): point at your own folder of notices.
NOTICES = Path(eforms.__file__).parent / "tests" / "fixtures" / "correction"

question = Options(context={"at": "2026-11-25T11:01:00+01:00", "cpv_prefix": "45", "nuts_prefix": "DE"})
open_lots, total = mloda.run_all(
    features=[Feature("open_lots", question), Feature("stated_total", question)],
    compute_frameworks=[PyArrowTable],
    data_access_collection=DataAccessCollection(folders={str(NOTICES)}),
)
for lot in open_lots.to_pylist():
    print(lot["open_lots~notice"], lot["open_lots~action"], "until", lot["open_lots~until"])
    print("  deadline from", lot["open_lots~cite_deadline_time"])
print(total.column("stated_total~statement")[0])
```

prints

```
S-CORRECTION submit tender until 2026-11-27T11:00:00+01:00
  deadline from S-CORRECTION LOT-0001 BT-131(t)-Lot @ /*/cac:ProcurementProjectLot[cbc:ID/@schemeName='Lot'][1]/cac:TenderingProcess/cac:TenderSubmissionDeadlinePeriod/cbc:EndTime
120,000.00 EUR over 1 of 1 lots (the other 0 state no value and are not counted as 0)
```

The original, `S-ORIGINAL`, has a deadline of 20 Oct and is `superseded`, so it never answers.

## Getting the notices

TED publishes each notice's XML at `https://ted.europa.eu/en/notice/<publication-number>/xml`.
Put the notices you want in `<folder>/xml/`, then fetch their history before reading:

```
from mloda.community.feature_groups.experimental.eforms import resolve_chains, ted_lookup

resolve_chains(folder, ted_lookup())   # saves predecessors to originals/, writes changes.json
```

`resolve_chains` follows BT-758 back through every predecessor (A → B → C), asking the TED search
API by procedure, and records each link in `changes.json`. A predecessor it cannot find is listed
as `not_found`, and the notice that names it reads as `unresolved`: the newest known version, not
a guess. `archive_lookup(folder)` does the same from a local folder of earlier fetches. The mloda
run itself never goes online: it reads only what is on disk.

Two optional manifests guard against partial downloads: `ids.txt` (the notice names expected in
`xml/`) and `changes.json`. A file listed but missing, or present but not listed, refuses the run.

## The chain

```
tender_lots    EformsReader              one row per lot and notice version, version_status, citations
open_lots      OpenLotsFeatureGroup      the lots still open at `at`, with action and deadline
stated_total   StatedTotalFeatureGroup   one row: summed stated values, citations, lots without one
```

`version_status` is `current_in_snapshot` (nothing loaded replaces it), `superseded`, `unresolved`
(a correction whose original is not loaded) or `conflict` (two notices claim to replace the same
version; neither side answers until the fork is resolved). It comes from exact BT-758 links only,
never from dates or procedure ids.

`open_lots` options (context options; `stated_total` takes the same and passes them on):

| Option | Default | Meaning |
|---|---|---|
| `at` | required | the instant to answer at, ISO 8601 with a time zone; a naive time is refused |
| `within_days` | 30 | deadlines in `(at, at + within_days]` count |
| `cpv_prefix` | none | keep lots with a CPV code starting with it, e.g. `45` (construction) |
| `nuts_prefix` | none | keep lots with an address in this NUTS region, e.g. `DE2` (Bavaria) |
| `action` | both | `submit tender` or `request to participate` |

A deadline with a time is exact, and a lot closes at that minute. A deadline with only a date
counts until the end of that day and says so in `~until_precision`. An address whose country
(BT-5141) contradicts its region (BT-5071) is flagged in `~location_conflict` and never qualifies
a place filter.

`stated_total` counts only values a lot states itself (BT-27-Lot), or the procedure's value when
the notice has a single lot; a multi-lot procedure total is never split. A lot without a value is
counted in `~not_stated`, never as 0. Amounts are `decimal128(38, 2)`, read exactly.

## Limits

- One field set, eForms SDK 1.13: title, deadlines (tender and participation request), CPV, place
  of performance, estimated value, identifiers and the BT-758 link. Other fields are not read.
- Contract notices only (root `ContractNotice`, with procurement lots). Award and prior-information
  notices are refused, not partially read: they carry lots but no open call.
- No currency conversion: a total over several currencies is refused.
- `ted_lookup` depends on the TED search API being reachable; it pages through every result and
  refuses a timed-out search rather than treating a partial list as complete. A procedure id with
  characters other than letters, digits, `.`, `_` and `-` is refused before any request.

The XPaths come from the eForms SDK 1.13.0 (Publications Office of the European Union,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); attribution is in `sdk.py`.
