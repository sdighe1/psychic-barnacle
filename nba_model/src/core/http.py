"""Polite HTTP client: per-host rate limiting and retries with exponential backoff."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import requests

RETRY_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class HttpError(RuntimeError):
    """A request failed permanently (non-retryable status or retries exhausted)."""

    def __init__(self, url: str, status: int | None, message: str) -> None:
        super().__init__(f"{message} [{status}] {url}")
        self.url = url
        self.status = status


class PoliteSession:
    """``requests`` wrapper that rate-limits per host and retries transient failures.

    Every request to a host waits until at least ``min_interval`` seconds have
    passed since the previous request to that host. Responses with status 429
    or 5xx and connection errors/timeouts are retried up to ``max_retries``
    times with exponential backoff (honouring ``Retry-After`` when present).
    Other 4xx statuses fail immediately.

    Args:
        min_interval: Minimum seconds between requests to the same host.
        max_retries: Retries after the first attempt.
        backoff_base: Backoff seconds for the first retry; doubles each retry.
        timeout: Per-request timeout in seconds.
        user_agent: ``User-Agent`` header sent with every request.
        session: Optional pre-built ``requests.Session`` (injected in tests).
        sleep: Sleep function (injected in tests).
        clock: Monotonic clock (injected in tests).
    """

    def __init__(
        self,
        min_interval: float = 1.0,
        max_retries: int = 4,
        backoff_base: float = 2.0,
        timeout: float = 60.0,
        user_agent: str = "nba-model-research/0.1",
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_interval = float(min_interval)
        self.max_retries = int(max_retries)
        self.backoff_base = float(backoff_base)
        self.timeout = float(timeout)
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self._sleep = sleep
        self._clock = clock
        self._last_request: dict[str, float] = {}
        self.request_count = 0

    @classmethod
    def from_config(cls, http_cfg: dict[str, Any]) -> "PoliteSession":
        """Build from the ``ingest.http`` config section."""
        return cls(
            min_interval=http_cfg.get("min_interval_seconds", 1.0),
            max_retries=http_cfg.get("max_retries", 4),
            backoff_base=http_cfg.get("backoff_base_seconds", 2.0),
            timeout=http_cfg.get("timeout_seconds", 60),
            user_agent=http_cfg.get("user_agent", "nba-model-research/0.1"),
        )

    def _throttle(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is not None:
            wait = self.min_interval - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self._last_request[host] = self._clock()

    def _backoff(self, attempt: int, resp: requests.Response | None) -> float:
        if resp is not None:
            retry_after = resp.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return max(float(retry_after), 0.0)
                except ValueError:
                    pass
        return self.backoff_base * (2**attempt) * (1.0 + 0.25 * random.random())

    def get(self, url: str, **kwargs: Any) -> requests.Response:
        """GET ``url`` politely; returns the successful (2xx/3xx-followed) response.

        Raises:
            HttpError: On a non-retryable status or after exhausting retries.
        """
        host = urlparse(url).netloc
        kwargs.setdefault("timeout", self.timeout)
        last_err: str = "unknown error"
        last_status: int | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle(host)
            self.request_count += 1
            resp: requests.Response | None = None
            try:
                resp = self.session.get(url, **kwargs)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_err, last_status = f"{type(exc).__name__}: {exc}", None
            else:
                if resp.status_code < 400:
                    return resp
                last_status = resp.status_code
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code not in RETRY_STATUSES:
                    raise HttpError(url, resp.status_code, "request failed")
            if attempt < self.max_retries:
                self._sleep(self._backoff(attempt, resp))
        raise HttpError(url, last_status, f"giving up after {self.max_retries + 1} attempts ({last_err})")
