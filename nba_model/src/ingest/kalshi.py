"""Kalshi NBA game markets: inventory, price history and pre-tip-off snapshots.

Read-only. Only public, unauthenticated *market data* endpoints are used
(``GET`` requests); nothing here can place, amend or cancel orders.

Series
------
* ``KXNBAGAME``  - winner. One event per game (``KXNBAGAME-26JAN20MIASAC`` =
  Jan 20 2026 (ET), Miami at Sacramento) with one binary market per team
  (ticker suffix = NBA tricode; YES pays $1 if that team wins).
* ``KXNBATOTAL`` - totals. One event per game holding a ladder of
  "Over X.5 points" markets (11 strikes 3 apart in 2025-26, ~29 strikes 2
  apart from Oct 2026).

Live vs historical data
-----------------------
Kalshi moves markets settled before ``GET /historical/cutoff`` ->
``market_settled_ts`` to separate ``/historical/...`` endpoints. The inventory
is pulled from both tiers (``/historical/markets`` and ``/markets``); a market's
tier decides where its candles are fetched, with a fallback to the other tier
when the first answer is empty or 404 (the cutoff moves forward over time).

Prices
------
For each selected market we download **one** request: 1-minute candlesticks
over ``[T - 24h - pad, T]`` where ``T`` is the scheduled tip-off from the games
table. A candle with ``end_period_ts = e`` covers ``(e - 60s, e]``, so every
candle we use ends at or before the snapshot time - no lookahead. From it we
take, at each snapshot (24h / 6h / 1h before T, and T itself = "close"):

* best ``yes_bid`` / ``yes_ask`` and the mid (the market's implied probability);
* ``last_price`` - the most recent trade at or before the snapshot (for the
  ``close`` snapshot this is the *last trade before tip-off*);
* open interest and the time of the observation (to measure staleness).

Volume: contracts traded in ``(T - 24h, T]`` and the market's lifetime volume.

Selected markets: the **home team's** winner market (its order book is the
full two-way market for the game) and, for totals, three strikes around the
centre of the *initial* ladder (strikes listed when the event was created), so
the choice never depends on later information.

Raw responses are cached gzipped under ``data/raw/kalshi/`` exactly as
returned; candle files for past windows never change and are never re-fetched.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from ..core.http import HttpError, PoliteSession
from ..core.rawstore import RawStore
from .odds import kalshi_mid, parse_price

log = logging.getLogger(__name__)

SOURCE = "kalshi"
TIERS = ("historical", "live")
_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}
EVENT_RE = re.compile(r"^(?P<series>[A-Z0-9]+)-(?P<yy>\d{2})(?P<mon>[A-Z]{3})(?P<dd>\d{2})(?P<away>[A-Z]{3})(?P<home>[A-Z]{3})$")
VALID_RESULTS = ("yes", "no")


# ------------------------------------------------------------------ parsing --
@dataclass(frozen=True)
class EventInfo:
    """Parsed event ticker."""

    series: str
    game_date: date
    away: str
    home: str


def parse_event_ticker(event_ticker: str) -> EventInfo | None:
    """``KXNBAGAME-26JAN20MIASAC`` -> (series, 2026-01-20, away MIA, home SAC); None if unparseable."""
    m = EVENT_RE.match(event_ticker)
    if not m or m["mon"] not in _MONTHS:
        return None
    try:
        d = date(2000 + int(m["yy"]), _MONTHS[m["mon"]], int(m["dd"]))
    except ValueError:
        return None
    return EventInfo(m["series"], d, m["away"], m["home"])


MARKET_COLUMNS: dict[str, str] = {
    "ticker": "string", "event_ticker": "string", "series": "string", "kind": "string", "tier": "string",
    "title": "string", "game_date": "object", "home": "string", "away": "string",
    "yes_team": "string", "strike": "float64", "strike_type": "string",
    "created_utc": "datetime64[us, UTC]", "open_utc": "datetime64[us, UTC]", "close_utc": "datetime64[us, UTC]",
    "status": "string", "result": "string", "void": "bool", "volume_total": "float64", "last_price": "float64",
}


def _ts(x: Any) -> pd.Timestamp:
    return pd.to_datetime(x, utc=True, format="ISO8601") if x else pd.NaT


def markets_frame(raw: dict[tuple[str, str], list[dict]], series_kind: dict[str, str]) -> pd.DataFrame:
    """Flatten inventory lists keyed by ``(series, tier)`` into one row per market.

    A ticker found in both tiers (the cutoff moved between pulls) keeps its
    historical record. ``void`` marks markets that did not settle yes/no
    (``scalar`` = postponed/cancelled game) - their prices are not used.
    """
    rows = []
    for (series, tier), markets in raw.items():
        for m in markets:
            ev = parse_event_ticker(m.get("event_ticker", ""))
            kind = series_kind.get(series, series)
            result = (m.get("result") or "").lower()
            rows.append({
                "ticker": m["ticker"], "event_ticker": m.get("event_ticker"), "series": series, "kind": kind,
                "tier": tier, "title": m.get("title"),
                "game_date": ev.game_date if ev else None, "home": ev.home if ev else None,
                "away": ev.away if ev else None,
                "yes_team": m["ticker"].rsplit("-", 1)[-1] if kind == "winner" else None,
                "strike": float(m["floor_strike"]) if m.get("floor_strike") is not None else np.nan,
                "strike_type": m.get("strike_type"),
                "created_utc": _ts(m.get("created_time")), "open_utc": _ts(m.get("open_time")),
                "close_utc": _ts(m.get("close_time")),
                "status": m.get("status"), "result": result,
                "void": result not in VALID_RESULTS and m.get("status") in ("finalized", "settled"),
                "volume_total": float(m.get("volume_fp") or m.get("volume") or 0.0),
                "last_price": parse_price(m.get("last_price_dollars", m.get("last_price"))),
            })
    df = pd.DataFrame(rows, columns=list(MARKET_COLUMNS))
    if df.empty:
        return df
    df["_pref"] = df["tier"].map({"historical": 0, "live": 1})
    df = df.sort_values(["ticker", "_pref"]).drop_duplicates("ticker").drop(columns="_pref")
    for c, t in MARKET_COLUMNS.items():
        if t != "object":
            df[c] = df[c].astype(t)
    return df.sort_values(["game_date", "event_ticker", "ticker"]).reset_index(drop=True)


def events_frame(markets: pd.DataFrame) -> pd.DataFrame:
    """One row per event: ``event_ticker, series, kind, game_date, home, away, void, n_markets``."""
    if markets.empty:
        return pd.DataFrame(columns=["event_ticker", "series", "kind", "game_date", "home", "away", "void", "n_markets"])
    return (markets.groupby("event_ticker", as_index=False)
            .agg(series=("series", "first"), kind=("kind", "first"), game_date=("game_date", "first"),
                 home=("home", "first"), away=("away", "first"), void=("void", "any"),
                 n_markets=("ticker", "size")))


# ---------------------------------------------------------------- selection --
def initial_strikes(ladder: pd.DataFrame, batch_minutes: float) -> pd.DataFrame:
    """Strikes listed within ``batch_minutes`` of the ladder's first listing."""
    first = ladder["created_utc"].min()
    return ladder[ladder["created_utc"] <= first + pd.Timedelta(minutes=batch_minutes)]


def pick_total_strikes(ladder: pd.DataFrame, n: int = 3, offset: float = 3.0,
                       batch_minutes: float = 15.0) -> pd.DataFrame:
    """Choose ``n`` strikes around the centre of the initial ladder.

    Targets are ``centre + offset * k`` for k in ``-(n//2) .. n//2``; each maps to
    the nearest initial strike (the one nearer the centre on ties). Uses only listing-time
    information, never prices or later-added strikes.
    """
    init = initial_strikes(ladder.dropna(subset=["strike"]), batch_minutes).sort_values("strike")
    if init.empty:
        return init
    strikes = init["strike"].to_numpy()
    centre = strikes[(len(strikes) - 1) // 2]
    picks: list[int] = []
    for k in range(-(n // 2), n - n // 2):
        i = int(np.argmin(np.abs(strikes - (centre + offset * k)) + 1e-9 * np.abs(strikes - centre)))
        if i not in picks:
            picks.append(i)
    return init.iloc[sorted(picks)]


def select_markets(markets: pd.DataFrame, games: pd.DataFrame, now: pd.Timestamp,
                   settle_delay_minutes: float = 5.0, n_total_strikes: int = 3,
                   strike_offset: float = 3.0, batch_minutes: float = 15.0) -> pd.DataFrame:
    """Markets whose price history we fetch.

    Args:
        markets: :func:`markets_frame` output with a ``game_id`` column (NA = unmatched).
        games: Processed games table (``game_id``, ``tipoff_utc``, ``home_team``).
        now: Only games with ``tipoff_utc + settle_delay`` before ``now`` are selected.

    Returns:
        ``ticker, series, tier, kind, role, strike, game_id, tipoff_utc`` with
        ``role`` in ``home_win`` / ``away_win`` (fallback when the home market is
        missing) / ``over``.
    """
    m = markets[markets["game_id"].notna() & ~markets["void"]]
    m = m.merge(games[["game_id", "tipoff_utc", "home_team", "away_team"]], on="game_id")
    m = m[m["tipoff_utc"] + pd.Timedelta(minutes=settle_delay_minutes) < now]
    return choose_markets(m, n_total_strikes, strike_offset, batch_minutes)


def choose_markets(m: pd.DataFrame, n_total_strikes: int = 3, strike_offset: float = 3.0,
                   batch_minutes: float = 15.0) -> pd.DataFrame:
    """The home winner market of each game and the totals strikes of :func:`pick_total_strikes`.

    Args:
        m: Matched markets joined with ``tipoff_utc, home_team, away_team`` (shared by the backtest and
            the live log, so both trade the same contracts).
    """
    cols = ["ticker", "series", "tier", "kind", "role", "strike", "game_id", "tipoff_utc"]
    out = []
    win = m[m["kind"] == "winner"]
    for gid, g in win.groupby("game_id", sort=False):
        home = g[g["yes_team"] == g["home_team"]]
        if len(home):
            out.append(home.iloc[[0]].assign(role="home_win"))
        else:
            away = g[g["yes_team"] == g["away_team"]]
            if len(away):
                out.append(away.iloc[[0]].assign(role="away_win"))
    tot = m[m["kind"] == "total"]
    for (_gid, _ev), ladder in tot.groupby(["game_id", "event_ticker"], sort=False):
        picked = pick_total_strikes(ladder, n_total_strikes, strike_offset, batch_minutes)
        if len(picked):
            out.append(picked.assign(role="over"))
    if not out:
        return pd.DataFrame(columns=cols)
    sel = pd.concat(out, ignore_index=True)[cols]
    sel["_k"] = sel["kind"].map({"winner": 0, "total": 1})
    return sel.sort_values(["_k", "tipoff_utc", "ticker"]).drop(columns="_k").reset_index(drop=True)


# --------------------------------------------------------------- snapshots --
def _f(x: Any) -> float:
    return parse_price(x) if x is not None else float("nan")


def _field(d: dict | None, key: str, suffix: str) -> Any:
    """``d[key]``, falling back to ``d[key + suffix]``.

    The historical candlestick endpoint names fields ``close`` / ``volume``; the live endpoint names the
    same values ``close_dollars`` / ``volume_fp``. Both are accepted.
    """
    if not d:
        return None
    v = d.get(key)
    return d.get(key + suffix) if v is None else v


def candles_frame(candles: list[dict]) -> pd.DataFrame:
    """Raw candlestick list (historical or live schema) -> ``end_ts, yes_bid, yes_ask, price_close, volume,
    open_interest``."""
    rows = [{
        "end_ts": int(c["end_period_ts"]),
        "yes_bid": _f(_field(c.get("yes_bid"), "close", "_dollars")),
        "yes_ask": _f(_field(c.get("yes_ask"), "close", "_dollars")),
        "price_close": _f(_field(c.get("price"), "close", "_dollars")),
        "volume": float(_field(c, "volume", "_fp") or 0.0),
        "open_interest": float(_field(c, "open_interest", "_fp") or 0.0),
    } for c in candles]
    df = pd.DataFrame(rows, columns=["end_ts", "yes_bid", "yes_ask", "price_close", "volume", "open_interest"])
    return df.sort_values("end_ts").reset_index(drop=True)


def extract_snapshots(candles: pd.DataFrame, tipoff_ts: int, hours_before: dict[str, float]) -> list[dict]:
    """Quote at each snapshot from 1-minute candles (only candles ending at or before the snapshot).

    Args:
        candles: :func:`candles_frame` output.
        tipoff_ts: Scheduled tip-off, epoch seconds.
        hours_before: Snapshot name -> hours before tip-off (``close`` = 0).
    """
    end = candles["end_ts"].to_numpy()
    vol = candles["volume"].to_numpy()
    traded = vol > 0
    vol_24h = float(vol[(end > tipoff_ts - 86400) & (end <= tipoff_ts)].sum())
    out = []
    for name, h in hours_before.items():
        target = int(tipoff_ts - round(h * 3600))
        rec: dict[str, Any] = {"snapshot": name, "hours_before": float(h),
                               "target_utc": pd.Timestamp(target, unit="s", tz="UTC"),
                               "obs_utc": pd.NaT, "yes_bid": np.nan, "yes_ask": np.nan, "mid": np.nan,
                               "last_price": np.nan, "last_trade_utc": pd.NaT, "open_interest": np.nan,
                               "volume_24h_pre_tip": vol_24h}
        idx = np.flatnonzero(end <= target)
        if idx.size:
            i = idx[-1]
            bid, ask = candles.at[i, "yes_bid"], candles.at[i, "yes_ask"]
            rec.update(obs_utc=pd.Timestamp(int(end[i]), unit="s", tz="UTC"), yes_bid=bid, yes_ask=ask,
                       mid=kalshi_mid(bid, ask), open_interest=candles.at[i, "open_interest"])
        tidx = np.flatnonzero(traded & (end <= target))
        if tidx.size:
            j = tidx[-1]
            rec.update(last_price=candles.at[j, "price_close"],
                       last_trade_utc=pd.Timestamp(int(end[j]), unit="s", tz="UTC"))
        out.append(rec)
    return out


# ------------------------------------------------------------------- client --
def _gz_json(obj: Any) -> bytes:
    return gzip.compress(json.dumps(obj, separators=(",", ":")).encode("utf-8"), mtime=0)


def read_gz_json(path: Path) -> Any:
    """Load a gzipped JSON raw file."""
    return json.loads(gzip.decompress(path.read_bytes()))


@dataclass
class FetchStats:
    """Outcome of a price-history download run."""

    selected: int = 0
    cached: int = 0
    fetched: int = 0
    failed: int = 0
    remaining: int = 0
    requests: int = 0
    stopped_early: bool = False
    failures: list[str] = field(default_factory=list)


class KalshiClient:
    """Cached, rate-limited reader for Kalshi's public market-data endpoints (GET only).

    Args:
        cfg: The ``markets.kalshi`` config section.
        store: Raw file cache.
        http: Polite HTTP session (``None`` with ``offline=True``).
        offline: Serve only from cache.
    """

    def __init__(self, cfg: dict, store: RawStore, http: PoliteSession | None, offline: bool = False) -> None:
        self.cfg = cfg
        self.base = cfg["base_url"].rstrip("/")
        self.store = store
        self.http = http
        self.offline = offline

    def _url(self, path: str, params: dict[str, Any] | None = None) -> str:
        return f"{self.base}{path}" + (f"?{urlencode(params)}" if params else "")

    def _get(self, url: str) -> bytes:
        if self.http is None:
            raise RuntimeError("network access needed but no HTTP client (offline mode?)")
        return self.http.get(url).content

    def cutoff(self) -> dict:
        """``GET /historical/cutoff`` (cached for ``inventory_max_age_hours``)."""
        name = "historical_cutoff.json"
        max_age = timedelta(hours=float(self.cfg.get("inventory_max_age_hours", 6)))
        p = self.store.fetch(SOURCE, name, self._url("/historical/cutoff"), self.http,
                             max_age=max_age, offline=self.offline)
        return json.loads(p.read_bytes())

    def inventory(self, series: str, tier: str, refresh: bool = False) -> list[dict]:
        """All markets of ``series`` in ``tier`` (all pages, cached together)."""
        name = f"inventory/{series}_{tier}.json.gz"
        max_age = timedelta(hours=float(self.cfg.get("inventory_max_age_hours", 6)))
        path = "/historical/markets" if tier == "historical" else "/markets"
        if self.offline or (not refresh and self.store.is_fresh(SOURCE, name, max_age)):
            p = self.store.path_for(SOURCE, name)
            if not p.exists():
                return []
            return [m for page in read_gz_json(p)["pages"] for m in page.get("markets", [])]
        pages, cursor = [], None
        while True:
            params: dict[str, Any] = {"series_ticker": series, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            page = json.loads(self._get(self._url(path, params)))
            pages.append(page)
            cursor = page.get("cursor")
            if not cursor or not page.get("markets"):
                break
        self.store.write(SOURCE, name, self._url(path, {"series_ticker": series}),
                         _gz_json({"series": series, "tier": tier, "pages": pages}))
        return [m for page in pages for m in page.get("markets", [])]

    def candle_name(self, ticker: str, start: int, end: int, period: int) -> str:
        """Cache file name of one candlestick request."""
        return f"candles/{ticker}_{period}m_{start}_{end}.json.gz"

    def has_candles(self, ticker: str, start: int, end: int, period: int = 1) -> bool:
        """True if this candle window is cached."""
        return self.store.path_for(SOURCE, self.candle_name(ticker, start, end, period)).exists()

    def candles(self, ticker: str, series: str, tier: str, start: int, end: int, period: int = 1) -> list[dict]:
        """Candlesticks for ``(start, end]`` (cached forever; tries the other tier if empty/404)."""
        name = self.candle_name(ticker, start, end, period)
        p = self.store.path_for(SOURCE, name)
        if p.exists():
            return read_gz_json(p).get("candlesticks") or []
        if self.offline:
            return []
        params = {"start_ts": start, "end_ts": end, "period_interval": period}
        order = [tier] + [t for t in TIERS if t != tier]
        last: tuple[str, bytes] | None = None
        for t in order:
            path = (f"/historical/markets/{ticker}/candlesticks" if t == "historical"
                    else f"/series/{series}/markets/{ticker}/candlesticks")
            url = self._url(path, params)
            try:
                body = self._get(url)
            except HttpError as exc:
                if exc.status == 404:
                    continue
                raise
            last = (url, body)
            if json.loads(body).get("candlesticks"):
                break
        if last is None:
            raise HttpError(ticker, 404, "market not found in either tier")
        url, body = last
        data = json.loads(body)
        self.store.write(SOURCE, name, url, gzip.compress(body, mtime=0))
        return data.get("candlesticks") or []


def window(tipoff_ts: int, hours_before: dict[str, float], pad_minutes: float) -> tuple[int, int]:
    """Candle request window ``(start, end)`` for a game (end = tip-off)."""
    start = int(tipoff_ts - max(hours_before.values()) * 3600 - pad_minutes * 60)
    return start, int(tipoff_ts)


def fetch_prices(client: KalshiClient, selected: pd.DataFrame, hours_before: dict[str, float],
                 pad_minutes: float, budget_seconds: float | None = None,
                 max_consecutive_failures: int = 20, clock: Callable[[], float] = time.monotonic,
                 progress_every: int = 250) -> FetchStats:
    """Download (or confirm cached) the candle window of every selected market.

    Stops cleanly when ``budget_seconds`` is used up (re-run to resume) or
    after ``max_consecutive_failures`` failed markets in a row.
    """
    st = FetchStats(selected=len(selected))
    t0 = clock()
    req0 = client.http.request_count if client.http else 0
    consecutive = 0
    for r in selected.itertuples(index=False):
        tip = int(pd.Timestamp(r.tipoff_utc).timestamp())
        start, end = window(tip, hours_before, pad_minutes)
        if client.has_candles(r.ticker, start, end):
            st.cached += 1
            continue
        if client.offline:
            st.remaining += 1
            continue
        if budget_seconds is not None and clock() - t0 > budget_seconds:
            st.stopped_early = True
            break
        try:
            client.candles(r.ticker, r.series, r.tier, start, end)
            st.fetched += 1
            consecutive = 0
        except (HttpError, ValueError) as exc:
            st.failed += 1
            consecutive += 1
            st.failures.append(f"{r.ticker}: {exc}")
            log.warning("kalshi candles failed for %s: %s", r.ticker, exc)
            if consecutive >= max_consecutive_failures:
                st.stopped_early = True
                break
        if progress_every and (st.fetched + st.failed) % progress_every == 0 and st.fetched:
            log.info("kalshi: %d fetched, %d cached, %d failed of %d (%.0fs)",
                     st.fetched, st.cached, st.failed, st.selected, clock() - t0)
    if st.stopped_early:
        st.remaining = sum(
            not client.has_candles(r.ticker, *window(int(pd.Timestamp(r.tipoff_utc).timestamp()),
                                                     hours_before, pad_minutes))
            for r in selected.itertuples(index=False))
    st.requests = (client.http.request_count if client.http else 0) - req0
    return st


def build_snapshots(client: KalshiClient, selected: pd.DataFrame, hours_before: dict[str, float],
                    pad_minutes: float) -> pd.DataFrame:
    """Long table: one row per (selected market, snapshot) from cached candles only."""
    rows = []
    for r in selected.itertuples(index=False):
        tip = int(pd.Timestamp(r.tipoff_utc).timestamp())
        start, end = window(tip, hours_before, pad_minutes)
        if not client.has_candles(r.ticker, start, end):
            continue
        p = client.store.path_for(SOURCE, client.candle_name(r.ticker, start, end, 1))
        cf = candles_frame(read_gz_json(p).get("candlesticks") or [])
        for s in extract_snapshots(cf, tip, hours_before):
            rows.append({"game_id": r.game_id, "ticker": r.ticker, "kind": r.kind, "role": r.role,
                         "strike": r.strike, "tipoff_utc": r.tipoff_utc, **s})
    cols = ["game_id", "ticker", "kind", "role", "strike", "tipoff_utc", "snapshot", "hours_before", "target_utc",
            "obs_utc", "yes_bid", "yes_ask", "mid", "last_price", "last_trade_utc", "open_interest",
            "volume_24h_pre_tip"]
    df = pd.DataFrame(rows, columns=cols)
    for c in ("target_utc", "obs_utc", "last_trade_utc"):
        df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[us, UTC]")
    return df


def game_prices(snapshots: pd.DataFrame, line_sd: float, snapshot_names: Iterable[str]) -> pd.DataFrame:
    """Wide per-game table: home win probability and total line at each snapshot.

    Winner columns (home perspective; an away-team market is inverted):
    ``p_home_mid_{s}``, ``home_bid_{s}``, ``home_ask_{s}``, ``p_home_last_{s}``, ``winner_age_min_{s}``.
    Totals: ``total_line_{s}`` (normal-ladder estimate from strike mids, last
    price when the book is empty) and ``total_strikes_{s}``. Plus 24h volumes.
    """
    from .odds import total_line_from_ladder

    names = list(snapshot_names)
    if snapshots.empty:
        return pd.DataFrame(columns=["game_id"])
    w = snapshots[snapshots["kind"] == "winner"].copy()
    inv = w["role"] == "away_win"
    bid, ask = w["yes_bid"].copy(), w["yes_ask"].copy()
    w.loc[inv, "yes_bid"], w.loc[inv, "yes_ask"] = 1 - ask[inv], 1 - bid[inv]
    w.loc[inv, "mid"] = 1 - w.loc[inv, "mid"]
    w.loc[inv, "last_price"] = 1 - w.loc[inv, "last_price"]
    w["age_min"] = (w["target_utc"] - w["obs_utc"]).dt.total_seconds() / 60
    parts = []
    if not w.empty:
        piv = w.pivot_table(index="game_id", columns="snapshot",
                            values=["mid", "yes_bid", "yes_ask", "last_price", "age_min"], aggfunc="first")
        ren = {"mid": "p_home_mid", "yes_bid": "home_bid", "yes_ask": "home_ask", "last_price": "p_home_last",
               "age_min": "winner_age_min"}
        piv.columns = [f"{ren[a]}_{b}" for a, b in piv.columns]
        meta = w.groupby("game_id").agg(winner_ticker=("ticker", "first"), winner_role=("role", "first"),
                                        winner_volume_24h=("volume_24h_pre_tip", "first"))
        parts.append(meta.join(piv))
    t = snapshots[snapshots["kind"] == "total"].copy()
    if not t.empty:
        t["p"] = t["mid"].where(t["mid"].notna(), t["last_price"])
        recs = []
        for (gid, snap), g in t.groupby(["game_id", "snapshot"]):
            ok = g["p"].notna()
            recs.append({"game_id": gid, "snapshot": snap,
                         "total_line": total_line_from_ladder(g["strike"], g["p"], line_sd),
                         "total_strikes": int(ok.sum())})
        tl = pd.DataFrame(recs).pivot(index="game_id", columns="snapshot", values=["total_line", "total_strikes"])
        tl.columns = [f"{a}_{b}" for a, b in tl.columns]
        vol = t.groupby(["game_id", "ticker"])["volume_24h_pre_tip"].first().groupby("game_id").sum()
        parts.append(tl.join(vol.rename("total_volume_24h")))
    out = pd.concat(parts, axis=1) if len(parts) > 1 else parts[0]
    ordered = [c for pre in ("p_home_mid", "home_bid", "home_ask", "p_home_last", "winner_age_min",
                             "total_line", "total_strikes") for c in (f"{pre}_{s}" for s in names)]
    lead = [c for c in ("winner_ticker", "winner_role", "winner_volume_24h", "total_volume_24h") if c in out.columns]
    for c in ordered:
        if c not in out.columns:
            out[c] = np.nan
    return out[lead + ordered].reset_index()
