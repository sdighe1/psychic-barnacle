"""Current Kalshi quotes for upcoming NBA games (read-only).

One ``GET /markets?series_ticker=...&status=open`` per series (paged), the response saved untouched under
``data/raw/kalshi_live/<series>/<UTC time>.json.gz`` with the time it was observed. Nothing here can place,
amend or cancel an order: the client only has ``GET``.

The contracts are the same as in the backtest (:func:`src.ingest.kalshi.choose_markets`): the home team's
winner market, and three strikes around the centre of each totals ladder as first listed. Each quote row
has ``game_id, kind, role, ticker, strike, bid, ask, mid, age_min`` (``age_min`` = 0: observed now), the
same columns :func:`src.backtest.strategy.candidates` reads, plus last price, volume and open interest.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..ingest import kalshi as K
from ..ingest.match import match_to_games
from ..ingest.odds import kalshi_mid, parse_price

log = logging.getLogger(__name__)

SOURCE = "kalshi_live"
QUOTE_COLUMNS = ["game_id", "kind", "role", "ticker", "event_ticker", "strike", "bid", "ask", "mid", "age_min",
                 "last_price", "volume", "volume_24h", "open_interest", "obs_utc", "occurrence_utc"]


def _stamp(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def fetch_open_markets(client: K.KalshiClient, series: str, now: pd.Timestamp, max_pages: int = 20
                       ) -> list[dict]:
    """Every open market of ``series`` right now (all pages). The raw pages are stored as one file.

    Offline, the most recent stored snapshot at or before ``now`` is returned instead (empty if none).
    """
    folder = client.store.path_for(SOURCE, series)
    if client.offline:
        files = sorted(p for p in folder.glob("*.json.gz") if p.name[:16] <= _stamp(now))
        if not files:
            return []
        return [m for page in K.read_gz_json(files[-1])["pages"] for m in page.get("markets", [])]
    pages, cursor = [], None
    for _ in range(max_pages):
        params: dict[str, Any] = {"series_ticker": series, "status": "open", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        page = json.loads(client._get(client._url("/markets", params)))
        pages.append(page)
        cursor = page.get("cursor")
        if not cursor or not page.get("markets"):
            break
    body = {"series": series, "observed_utc": now.isoformat(), "pages": pages}
    client.store.write(SOURCE, f"{series}/{_stamp(now)}.json.gz",
                       client._url("/markets", {"series_ticker": series, "status": "open"}),
                       gzip.compress(json.dumps(body, separators=(",", ":")).encode("utf-8"), mtime=0))
    return [m for page in pages for m in page.get("markets", [])]


def fetch_market(client: K.KalshiClient, ticker: str) -> dict | None:
    """``GET /markets/{ticker}``; stored once the market has a result (final), refetched until then."""
    name = f"market/{ticker}.json.gz"
    p = client.store.path_for(SOURCE, name)
    if p.exists():
        return K.read_gz_json(p).get("market")
    if client.offline:
        return None
    body = client._get(client._url(f"/markets/{ticker}"))
    m = json.loads(body).get("market")
    if m and (m.get("result") or "").lower() in ("yes", "no") and m.get("status") in ("finalized", "settled"):
        client.store.write(SOURCE, name, client._url(f"/markets/{ticker}"), gzip.compress(body, mtime=0))
    return m


def live_quotes(raw: Mapping[str, list[dict]], series_kind: Mapping[str, str], games: pd.DataFrame,
                now: pd.Timestamp, n_total_strikes: int = 3, strike_offset: float = 3.0,
                batch_minutes: float = 15.0, max_day_shift: int = 1) -> pd.DataFrame:
    """Quotes of the backtest's contracts for games that have not tipped off yet.

    Args:
        raw: Series ticker -> open markets (:func:`fetch_open_markets`).
        series_kind: Series ticker -> ``winner`` / ``total``.
        games: Games table (scheduled games with ``tipoff_utc``).
        now: Observation time; games with ``tipoff_utc <= now`` are left out.
    Returns:
        :data:`QUOTE_COLUMNS`, one row per selected contract.
    """
    mk = K.markets_frame({(s, "live"): ms for s, ms in raw.items()}, dict(series_kind))
    if mk.empty:
        return _typed(pd.DataFrame(columns=QUOTE_COLUMNS))
    ev = K.events_frame(mk)
    ev = ev[~ev["void"] & ev["game_date"].notna()]
    upcoming = games[games["tipoff_utc"] > now]
    matched = []
    for _series, e in ev.groupby("series"):
        res = match_to_games(e, upcoming, max_day_shift=max_day_shift)
        matched.append(res.matched[res.matched["match_type"].ne("duplicate_of_game")])
    if not matched:
        return _typed(pd.DataFrame(columns=QUOTE_COLUMNS))
    mt = pd.concat(matched, ignore_index=True)[["event_ticker", "game_id"]]
    m = mk.merge(mt, on="event_ticker").merge(upcoming[["game_id", "tipoff_utc", "home_team", "away_team"]],
                                              on="game_id")
    sel = K.choose_markets(m, n_total_strikes, strike_offset, batch_minutes)
    sel = sel[sel["role"].isin(["home_win", "over"])]           # the same contracts as the backtest
    by_ticker = {x["ticker"]: x for ms in raw.values() for x in ms}
    rows = []
    for r in sel.itertuples(index=False):
        x = by_ticker[r.ticker]
        bid, ask = parse_price(x.get("yes_bid_dollars")), parse_price(x.get("yes_ask_dollars"))
        occ = x.get("occurrence_datetime")
        rows.append({"game_id": r.game_id, "kind": r.kind, "role": r.role, "ticker": r.ticker,
                     "event_ticker": x.get("event_ticker"), "strike": r.strike, "bid": bid, "ask": ask,
                     "mid": kalshi_mid(bid, ask), "age_min": 0.0,
                     "last_price": parse_price(x.get("last_price_dollars")),
                     "volume": float(x.get("volume_fp") or 0.0), "volume_24h": float(x.get("volume_24h_fp") or 0.0),
                     "open_interest": float(x.get("open_interest_fp") or 0.0), "obs_utc": now,
                     "occurrence_utc": pd.to_datetime(occ, utc=True) if occ else pd.NaT})
    return _typed(pd.DataFrame(rows, columns=QUOTE_COLUMNS))


def _typed(q: pd.DataFrame) -> pd.DataFrame:
    for c in ("strike", "bid", "ask", "mid", "age_min", "last_price", "volume", "volume_24h", "open_interest"):
        q[c] = q[c].astype(float)
    for c in ("obs_utc", "occurrence_utc"):
        q[c] = pd.to_datetime(q[c], utc=True)
    return q


def close_quote(client: K.KalshiClient, ticker: str, series: str, tipoff_utc: pd.Timestamp,
                hours_before: Mapping[str, float], pad_minutes: float) -> dict[str, Any]:
    """The closing quote (last candle at or before tip-off) of one contract, as in the backtest.

    Uses the same cached 1-minute candle window as :mod:`src.ingest.kalshi`, so the live log's closing
    prices and the backtest's are the same numbers for the same game.
    """
    tip = int(pd.Timestamp(tipoff_utc).timestamp())
    start, end = K.window(tip, dict(hours_before), pad_minutes)
    cf = K.candles_frame(client.candles(ticker, series, "live", start, end))
    if cf.empty:
        return {"close_bid": np.nan, "close_ask": np.nan, "close_mid": np.nan, "close_obs_utc": pd.NaT,
                "close_last_price": np.nan}
    s = K.extract_snapshots(cf, tip, {"close": 0.0})[0]
    return {"close_bid": s["yes_bid"], "close_ask": s["yes_ask"], "close_mid": s["mid"],
            "close_obs_utc": s["obs_utc"], "close_last_price": s["last_price"]}
