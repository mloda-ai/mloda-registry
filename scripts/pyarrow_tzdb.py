#!/usr/bin/env python3
"""Install the text timezone database pyarrow 14 needs on Windows (run by tox -e pyarrow14)."""

from __future__ import annotations

import argparse
import functools
import hashlib
import io
import shutil
import sys
import tarfile
import urllib.request
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import IO

IANA_VERSION = "2026b"
IANA_URL = "https://data.iana.org/time-zones/releases/tzdata2026b.tar.gz"
IANA_SHA256 = "114543d9f19a6bfeb5bca43686aea173d38755a3db1f2eec112647ae92c6f544"
WINDOWS_ZONES_URL = "https://raw.githubusercontent.com/unicode-org/cldr/release-49/common/supplemental/windowsZones.xml"
WINDOWS_ZONES_SHA256 = "5f902f94106a396cb7774f0b0e1ca4dfecb686494045350c0b4935d378e3913b"


def fetch_verified(
    url: str,
    sha256: str,
    opener: Callable[[str], AbstractContextManager[IO[bytes]]] = functools.partial(urllib.request.urlopen, timeout=60),
) -> bytes:
    """Download ``url`` over https and return the body, or raise ValueError on a sha256 mismatch."""
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https URL: {url}")
    with opener(url) as response:
        body: bytes = response.read()
    if hashlib.sha256(body).hexdigest() != sha256:
        raise ValueError(f"sha256 mismatch for {url}")
    return body


def install(dest: Path, platform: str = sys.platform, fetch: Callable[[str, str], bytes] = fetch_verified) -> bool:
    """Install the pinned database into ``dest`` on Windows; return whether anything was downloaded."""
    if platform != "win32":
        return False
    version_file = dest / "version"
    if (
        version_file.is_file()
        and version_file.read_text(encoding="utf-8").strip() == IANA_VERSION
        and (dest / "windowsZones.xml").is_file()
    ):
        return False
    tarball = fetch(IANA_URL, IANA_SHA256)
    windows_zones = fetch(WINDOWS_ZONES_URL, WINDOWS_ZONES_SHA256)
    if dest.exists():
        (dest / "windowsZones.xml").unlink(missing_ok=True)  # marker first: an interrupted rmtree never looks complete
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(tarball), mode="r:gz") as archive:
        archive.extractall(dest, filter="data")
    (dest / "windowsZones.xml").write_bytes(windows_zones)  # last: its presence marks a complete install
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest")
    args = parser.parse_args(argv)
    try:
        install(Path(args.dest))
    except Exception as error:
        print(f"pyarrow_tzdb: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
