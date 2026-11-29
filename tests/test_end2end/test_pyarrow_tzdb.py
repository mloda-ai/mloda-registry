"""Guard for scripts/pyarrow_tzdb.py (the text timezone database pyarrow 14 needs on Windows) and the root
conftest hook that points pyarrow at it. Every test injects the platform and the fetcher: none touches the network."""

from __future__ import annotations

import hashlib
import io
import re
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from tests.script_loader import load_script
from tests.test_end2end.test_gate_split import _locked_version

_REPO_ROOT = Path(__file__).resolve().parents[2]

tz = load_script("pyarrow_tzdb", _REPO_ROOT / "scripts" / "pyarrow_tzdb.py")
root_conftest = load_script("root_conftest", _REPO_ROOT / "conftest.py")

_XML = b"<supplementalData><windowsZones/></supplementalData>"


def _tarball(version: str) -> bytes:
    """An in-memory tar.gz shaped like an IANA release: a ``version`` file and two zone text files."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, body in (("version", f"{version}\n"), ("europe", "Zone Europe/Berlin 1:00 - CET\n"), ("asia", "x\n")):
            data = body.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class _Fetcher:
    """Stands in for ``fetch_verified``: serves the fake tarball and xml by URL and records the URLs asked for."""

    def __init__(self, version: str) -> None:
        self.tarball = _tarball(version)
        self.urls: list[str] = []

    def __call__(self, url: str, sha256: str) -> bytes:
        self.urls.append(url)
        return self.tarball if url == tz.IANA_URL else _XML


@pytest.fixture
def fetcher() -> _Fetcher:
    return _Fetcher(tz.IANA_VERSION)


@pytest.fixture
def fake_hashes(monkeypatch: pytest.MonkeyPatch) -> _Fetcher:
    """Pins the module's sha256 constants to the fake bytes so ``fetch_verified`` accepts them."""
    fake = _Fetcher(tz.IANA_VERSION)
    monkeypatch.setattr(tz, "IANA_SHA256", hashlib.sha256(fake.tarball).hexdigest())
    monkeypatch.setattr(tz, "WINDOWS_ZONES_SHA256", hashlib.sha256(_XML).hexdigest())
    return fake


def _opener(fake: _Fetcher) -> Callable[[str], io.BytesIO]:
    """An ``opener`` for ``fetch_verified``: called with the URL, returns a readable context manager."""

    def opener(url: str) -> io.BytesIO:
        fake.urls.append(url)
        return io.BytesIO(fake.tarball if url == tz.IANA_URL else _XML)

    return opener


def test_install_off_windows_fetches_nothing_and_creates_no_directory(tmp_path: Path, fetcher: _Fetcher) -> None:
    dest = tmp_path / "tzdb"
    assert tz.install(dest, platform="linux", fetch=fetcher) is False
    assert fetcher.urls == []
    assert not dest.exists()


def test_install_on_windows_writes_the_text_files_and_windows_zones(tmp_path: Path, fetcher: _Fetcher) -> None:
    dest = tmp_path / "tzdb"
    assert tz.install(dest, platform="win32", fetch=fetcher) is True
    assert sorted(fetcher.urls) == sorted([tz.IANA_URL, tz.WINDOWS_ZONES_URL])
    assert (dest / "version").read_text(encoding="utf-8").strip() == tz.IANA_VERSION
    assert "Europe/Berlin" in (dest / "europe").read_text(encoding="utf-8")
    assert (dest / "windowsZones.xml").read_bytes() == _XML


def test_hash_mismatch_on_windows_zones_raises_and_leaves_dest_empty(
    tmp_path: Path, fake_hashes: _Fetcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tz, "WINDOWS_ZONES_SHA256", "0" * 64)
    dest = tmp_path / "tzdb"
    with pytest.raises(ValueError, match=re.escape(tz.WINDOWS_ZONES_URL)):
        tz.install(
            dest,
            platform="win32",
            fetch=lambda url, sha256: tz.fetch_verified(url, sha256, opener=_opener(fake_hashes)),
        )
    assert not dest.exists() or list(dest.iterdir()) == []


def test_fetch_verified_returns_the_bytes_when_the_hash_matches(fake_hashes: _Fetcher) -> None:
    body = tz.fetch_verified(tz.WINDOWS_ZONES_URL, tz.WINDOWS_ZONES_SHA256, opener=_opener(fake_hashes))
    assert body == _XML


@pytest.mark.parametrize("url", ["http://data.iana.org/x.tar.gz", "file:///etc/passwd", "ftp://host/x"])
def test_fetch_verified_rejects_a_non_https_url(url: str, fake_hashes: _Fetcher) -> None:
    with pytest.raises(ValueError, match="https"):
        tz.fetch_verified(url, "0" * 64, opener=_opener(fake_hashes))
    assert fake_hashes.urls == []


@pytest.mark.parametrize(("installed_version", "refetched"), [(tz.IANA_VERSION, False), ("1999a", True)])
def test_install_refetches_only_when_the_installed_version_is_not_the_pinned_one(
    tmp_path: Path, fetcher: _Fetcher, installed_version: str, refetched: bool
) -> None:
    dest = tmp_path / "tzdb"
    dest.mkdir()
    (dest / "version").write_text(f"{installed_version}\n", encoding="utf-8")
    (dest / "windowsZones.xml").write_bytes(b"old")
    assert tz.install(dest, platform="win32", fetch=fetcher) is refetched
    assert bool(fetcher.urls) is refetched
    assert (dest / "version").read_text(encoding="utf-8").strip() == (
        tz.IANA_VERSION if refetched else installed_version
    )
    assert (dest / "windowsZones.xml").read_bytes() == (_XML if refetched else b"old")


def test_main_returns_one_with_a_one_line_stderr_message_when_the_fetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(dest: Path, platform: str = sys.platform, fetch: object = None) -> bool:
        raise ValueError("hash mismatch for https://example.invalid/x")

    monkeypatch.setattr(tz, "install", failing)
    assert tz.main([str(tmp_path / "tzdb")]) == 1
    captured = capsys.readouterr()
    assert "hash mismatch" in captured.err
    assert len(captured.err.strip().splitlines()) == 1


def test_main_passes_the_destination_to_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Path] = []

    def recording(dest: Path, platform: str = sys.platform, fetch: object = None) -> bool:
        seen.append(Path(dest))
        return False

    monkeypatch.setattr(tz, "install", recording)
    assert tz.main([str(tmp_path / "tzdb")]) == 0
    assert seen == [tmp_path / "tzdb"]


def test_pinned_iana_version_matches_the_tzdata_version_locked_in_uv_lock() -> None:
    """tzdata 2026.2 carries IANA 2026b: the year, then the release letter by its number."""
    year, _, release = _locked_version("tzdata").partition(".")
    assert tz.IANA_VERSION == f"{year}{chr(ord('a') + int(release) - 1)}"


def test_pinned_urls_name_the_pinned_version_and_every_sha256_is_a_hex_digest() -> None:
    assert tz.IANA_URL.startswith("https://") and tz.IANA_URL.endswith(f"tzdata{tz.IANA_VERSION}.tar.gz")
    assert tz.WINDOWS_ZONES_URL.startswith("https://") and tz.WINDOWS_ZONES_URL.endswith("windowsZones.xml")
    for digest in (tz.IANA_SHA256, tz.WINDOWS_ZONES_SHA256):
        assert re.fullmatch(r"[0-9a-f]{64}", digest)


@pytest.mark.parametrize(
    ("platform", "environ", "expected"),
    [
        ("win32", {"MLODA_PYARROW_TZDB": "C:/tzdb"}, ["C:/tzdb"]),
        ("win32", {}, []),
        ("linux", {"MLODA_PYARROW_TZDB": "/tzdb"}, []),
        ("darwin", {"MLODA_PYARROW_TZDB": "/tzdb"}, []),
    ],
)
def test_conftest_points_pyarrow_at_the_tzdb_only_on_windows_with_the_variable_set(
    monkeypatch: pytest.MonkeyPatch, platform: str, environ: dict[str, str], expected: list[str]
) -> None:
    calls: list[str] = []
    if expected:
        fake = ModuleType("pyarrow")
        fake.set_timezone_db_path = calls.append  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pyarrow", fake)
    else:
        monkeypatch.setitem(sys.modules, "pyarrow", None)  # an import would raise: the no-pyarrow env must not import
    root_conftest.point_pyarrow_at_tzdb(platform, environ)
    assert calls == expected
