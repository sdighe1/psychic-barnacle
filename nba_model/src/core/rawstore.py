"""Disk cache for raw downloads, with a provenance manifest.

Raw files live under ``data/raw/<source>/`` exactly as downloaded and are made
read-only. Every download appends a record (url, path, sha256, bytes, time) to
``data/raw/manifest.jsonl`` so any processed table can be traced to its inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .http import PoliteSession


class OfflineCacheMiss(FileNotFoundError):
    """Raised in offline mode when a needed raw file is not cached."""


@dataclass(frozen=True)
class ManifestRecord:
    """One download event."""

    source: str
    name: str
    url: str
    path: str
    sha256: str
    bytes: int
    fetched_utc: str


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class RawStore:
    """Read-through cache of raw source files.

    Args:
        root: The ``data/raw`` directory.
        now: Clock returning an aware UTC datetime (injected in tests).
    """

    def __init__(self, root: Path, now: Callable[[], datetime] | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.jsonl"
        self._now = now or (lambda: datetime.now(timezone.utc))

    def path_for(self, source: str, name: str) -> Path:
        """Location of a cached raw file."""
        return self.root / source / name

    def last_fetched(self, source: str, name: str) -> datetime | None:
        """UTC time of the most recent manifest record for this file, if any."""
        if not self.manifest_path.exists():
            return None
        rel = str(self.path_for(source, name).relative_to(self.root))
        latest: datetime | None = None
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("path") == rel:
                    ts = datetime.fromisoformat(rec["fetched_utc"])
                    if latest is None or ts > latest:
                        latest = ts
        return latest

    def is_fresh(self, source: str, name: str, max_age: timedelta | None) -> bool:
        """True if the file is cached and (when ``max_age`` is set) young enough."""
        p = self.path_for(source, name)
        if not p.exists():
            return False
        if max_age is None:
            return True
        fetched = self.last_fetched(source, name)
        if fetched is None:
            fetched = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        return self._now() - fetched < max_age

    def write(self, source: str, name: str, url: str, data: bytes) -> Path:
        """Atomically store ``data`` as a read-only raw file and log it in the manifest."""
        p = self.path_for(source, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_bytes(data)
        os.chmod(tmp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.replace(tmp, p)
        rec = ManifestRecord(
            source=source,
            name=name,
            url=url,
            path=str(p.relative_to(self.root)),
            sha256=_sha256(data),
            bytes=len(data),
            fetched_utc=self._now().isoformat(),
        )
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec.__dict__) + "\n")
        return p

    def fetch(
        self,
        source: str,
        name: str,
        url: str,
        http: PoliteSession | None,
        max_age: timedelta | None = None,
        offline: bool = False,
        refresh: bool = False,
    ) -> Path:
        """Return the cached file, downloading it first if missing or stale.

        Args:
            source: Source sub-directory (e.g. ``"sdv"``).
            name: File name within the source directory.
            url: Where to download from.
            http: Client used for downloads (may be ``None`` when offline).
            max_age: Re-download if the cached copy is older than this
                (``None`` = cached copies never expire).
            offline: Never touch the network; raise if not cached.
            refresh: Force a re-download (ignored when offline).

        Raises:
            OfflineCacheMiss: Offline and the file is not cached.
        """
        p = self.path_for(source, name)
        if offline:
            if not p.exists():
                raise OfflineCacheMiss(f"{p} is not cached and offline mode is on")
            return p
        if not refresh and self.is_fresh(source, name, max_age):
            return p
        if http is None:
            raise ValueError("an HTTP client is required to download")
        resp = http.get(url)
        return self.write(source, name, url, resp.content)
