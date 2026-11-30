"""Record helpers shared by the audit sink, the OTel log sink and the run manifest modules."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _is_blank(value: str | None) -> bool:
    """True when the value is None or blank."""
    return value is None or not value.strip()


def _parse_event_time(event_time: object) -> datetime:
    """A record's event_time as an aware UTC datetime; ValueError if unparseable."""
    if not isinstance(event_time, str):
        raise ValueError(f"event_time {event_time!r} is not a string")
    parsed = datetime.fromisoformat(event_time)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _canonical_json(record: Mapping[str, Any]) -> bytes:
    """The bytes NdjsonAuditSink writes for a record, without the newline."""
    return json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")


def _utc_now() -> str:
    # Audit records require the explicit Z, unlike OpenLineage's +00:00 offset.
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _create_unlocked(path: str | Path, flags: int, exclusive: bool) -> None:
    """Create the file the lock would have created."""
    if exclusive and flags & os.O_CREAT:
        os.close(os.open(path, flags, 0o600))


def _open_locked(path: str | Path, flags: int, *, exclusive: bool) -> int | None:
    """Open and flock `path`, reopening if it was replaced meanwhile. A shared lock is best effort, an exclusive one
    raises. None without fcntl, but an exclusive create still creates the file."""
    if sys.platform == "win32":
        _create_unlocked(path, flags, exclusive)
        return None
    try:
        import fcntl
    except ImportError:
        _create_unlocked(path, flags, exclusive)
        return None
    while True:
        fd = os.open(path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        except OSError:
            if exclusive:
                os.close(fd)
                raise
            return fd
        try:
            held, named = os.fstat(fd), os.stat(path)
            if (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino):
                return fd
        except FileNotFoundError:
            pass
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)


def _append_records(path: str | Path, records: Sequence[Mapping[str, Any]], *, shared_lock: bool = False) -> None:
    """Append one canonical line per record through one O_APPEND descriptor. One write per call, so a very large
    batch can exceed what a single write accepts and then fail every retry; seal one run_id at a time to bound it.
    `shared_lock` takes a best-effort shared flock first (what a segment rotation waits on)."""
    data = b"".join(_canonical_json(record) + b"\n" for record in records)
    if not data:
        return
    # O_BINARY: the Windows CRT would otherwise turn each newline into CRLF.
    binary = getattr(os, "O_BINARY", 0)
    fd = None
    if shared_lock:
        fd = _open_locked(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | binary, exclusive=False)
    if fd is None:
        fd = os.open(path, (os.O_RDWR if shared_lock else os.O_WRONLY) | os.O_APPEND | os.O_CREAT | binary, 0o600)
    try:
        written = os.write(fd, data)
        if written <= 0 or written < len(data):
            raise OSError(f"os.write wrote {written} of {len(data)} bytes to {path}")
    finally:
        os.close(fd)
