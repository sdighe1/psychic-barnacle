"""Polite HTTP client (rate limiting, retries) and the raw-file cache."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest
import requests

from src.core.http import HttpError, PoliteSession
from src.core.rawstore import OfflineCacheMiss, RawStore


class FakeResponse:
    def __init__(self, status: int, content: bytes = b"ok", headers: dict | None = None):
        self.status_code = status
        self.content = content
        self.headers = headers or {}


class FakeSession:
    """Returns scripted responses / raises scripted exceptions in order."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[str] = []
        self.headers: dict[str, str] = {}

    def get(self, url, **kwargs):
        self.calls.append(url)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps: list[float] = []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def make(script, **kw):
    clk = FakeClock()
    sess = FakeSession(script)
    http = PoliteSession(session=sess, sleep=clk.sleep, clock=clk.clock, **kw)
    return http, sess, clk


def test_rate_limit_per_host():
    http, sess, clk = make([FakeResponse(200)] * 3, min_interval=1.0)
    http.get("https://a.example/x")
    http.get("https://a.example/y")           # same host -> must wait
    http.get("https://b.example/z")           # other host -> no wait
    assert clk.sleeps == [pytest.approx(1.0)]
    assert sess.headers["User-Agent"]


def test_retries_transient_then_succeeds():
    http, sess, clk = make([FakeResponse(503), FakeResponse(429, headers={"Retry-After": "7"}),
                            FakeResponse(200, b"data")], min_interval=0.0, backoff_base=2.0)
    resp = http.get("https://a.example/x")
    assert resp.content == b"data"
    assert len(sess.calls) == 3
    assert 2.0 <= clk.sleeps[0] <= 2.5       # exponential backoff with jitter
    assert clk.sleeps[1] == 7.0              # Retry-After honoured


def test_non_retryable_status_fails_fast():
    http, sess, _ = make([FakeResponse(404)], min_interval=0.0)
    with pytest.raises(HttpError) as ei:
        http.get("https://a.example/missing")
    assert ei.value.status == 404 and len(sess.calls) == 1


def test_gives_up_after_max_retries():
    http, sess, _ = make([requests.ConnectionError("boom")] * 3, min_interval=0.0, max_retries=2)
    with pytest.raises(HttpError):
        http.get("https://a.example/x")
    assert len(sess.calls) == 3


class CountingHttp:
    def __init__(self, payload=b"PAYLOAD"):
        self.n = 0
        self.payload = payload

    def get(self, url):
        self.n += 1
        return FakeResponse(200, self.payload + str(self.n).encode())


def test_rawstore_caches_and_logs(tmp_path):
    store = RawStore(tmp_path)
    http = CountingHttp()
    p1 = store.fetch("src", "f.bin", "https://x/f.bin", http)
    p2 = store.fetch("src", "f.bin", "https://x/f.bin", http)
    assert p1 == p2 and http.n == 1
    assert not os.access(p1, os.W_OK) or os.geteuid() == 0   # read-only (root ignores modes)
    assert oct(p1.stat().st_mode & 0o777) == oct(0o444)
    rec = json.loads(store.manifest_path.read_text().strip().splitlines()[-1])
    assert rec["url"] == "https://x/f.bin" and rec["bytes"] == len(p1.read_bytes()) and len(rec["sha256"]) == 64


def test_rawstore_expiry_refresh_and_offline(tmp_path):
    now = [datetime(2026, 12, 1, tzinfo=timezone.utc)]
    store = RawStore(tmp_path, now=lambda: now[0])
    http = CountingHttp()
    store.fetch("src", "f.bin", "u", http, max_age=timedelta(hours=12))
    now[0] += timedelta(hours=11)
    store.fetch("src", "f.bin", "u", http, max_age=timedelta(hours=12))
    assert http.n == 1
    now[0] += timedelta(hours=2)
    store.fetch("src", "f.bin", "u", http, max_age=timedelta(hours=12))
    assert http.n == 2                                     # stale -> re-downloaded
    store.fetch("src", "f.bin", "u", http, refresh=True)
    assert http.n == 3
    assert store.fetch("src", "f.bin", "u", None, offline=True).exists()
    with pytest.raises(OfflineCacheMiss):
        store.fetch("src", "missing.bin", "u", None, offline=True)
    assert len(store.manifest_path.read_text().strip().splitlines()) == 3
