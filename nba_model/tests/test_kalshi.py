"""Kalshi parsing, market selection, snapshot extraction (no lookahead), cached client."""

from __future__ import annotations

import gzip
import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.core.http import HttpError
from src.core.rawstore import RawStore
from src.ingest import kalshi

SERIES_KIND = {"KXNBAGAME": "winner", "KXNBATOTAL": "total"}
TIP = pd.Timestamp("2026-01-21 03:00", tz="UTC")       # 10pm ET Jan 20
TIP_TS = int(TIP.timestamp())
HOURS = {"t24h": 24.0, "t6h": 6.0, "t1h": 1.0, "close": 0.0}


# ------------------------------------------------------------------ helpers --
def mkt(ticker: str, created: str = "2026-01-18T12:00:00Z", result: str = "yes", strike: float | None = None,
        status: str = "finalized", volume: str = "100.00") -> dict:
    return {"ticker": ticker, "event_ticker": ticker.rsplit("-", 1)[0], "title": "Miami at Sacramento Winner?",
            "created_time": created, "open_time": created, "close_time": "2026-01-21T05:30:00Z",
            "status": status, "result": result, "floor_strike": strike,
            "strike_type": "greater" if strike is not None else "structured", "volume_fp": volume,
            "last_price_dollars": "0.5500"}


def candle(end_ts: int, bid: float, ask: float, price: float | None = None, vol: float = 0.0,
           oi: float = 10.0) -> dict:
    return {"end_period_ts": end_ts, "open_interest": f"{oi:.2f}", "volume": f"{vol:.2f}",
            "price": {"close": None if price is None else f"{price:.4f}", "previous": "0.5000"},
            "yes_bid": {"close": f"{bid:.4f}"}, "yes_ask": {"close": f"{ask:.4f}"}}


def games_df() -> pd.DataFrame:
    return pd.DataFrame({
        "game_id": ["g1", "g2"], "game_date": [date(2026, 1, 20), date(2026, 1, 25)],
        "home_team": ["SAC", "BOS"], "away_team": ["MIA", "NYK"], "season": ["2025-26"] * 2,
        "season_type": ["regular"] * 2,
        "tipoff_utc": [TIP, pd.Timestamp("2026-01-26 00:30", tz="UTC")],
    })


# ------------------------------------------------------------------ parsing --
def test_parse_event_ticker():
    ev = kalshi.parse_event_ticker("KXNBAGAME-26JAN20MIASAC")
    assert ev == kalshi.EventInfo("KXNBAGAME", date(2026, 1, 20), "MIA", "SAC")
    assert kalshi.parse_event_ticker("KXNBAGAME-26FOO20MIASAC") is None
    assert kalshi.parse_event_ticker("KXNBAGAME-26FEB30MIASAC") is None
    assert kalshi.parse_event_ticker("garbage") is None


def test_markets_frame_dedupes_tiers_and_flags_void():
    raw = {
        ("KXNBAGAME", "historical"): [mkt("KXNBAGAME-26JAN20MIASAC-SAC"), mkt("KXNBAGAME-26JAN20MIASAC-MIA", result="no")],
        ("KXNBAGAME", "live"): [mkt("KXNBAGAME-26JAN20MIASAC-SAC"), mkt("KXNBAGAME-26JAN08DALUTA-UTA", result="scalar")],
        ("KXNBATOTAL", "live"): [mkt("KXNBATOTAL-26JAN20MIASAC-230", strike=230.5, result="",
                                     status="active")],
    }
    df = kalshi.markets_frame(raw, SERIES_KIND)
    assert len(df) == 4
    sac = df.set_index("ticker").loc["KXNBAGAME-26JAN20MIASAC-SAC"]
    assert sac["tier"] == "historical" and sac["yes_team"] == "SAC" and sac["home"] == "SAC"
    assert df.set_index("ticker").loc["KXNBAGAME-26JAN08DALUTA-UTA", "void"]
    tot = df.set_index("ticker").loc["KXNBATOTAL-26JAN20MIASAC-230"]
    assert tot["kind"] == "total" and tot["strike"] == 230.5 and not tot["void"]   # active, not yet settled
    ev = kalshi.events_frame(df)
    assert set(ev["event_ticker"]) == {"KXNBAGAME-26JAN20MIASAC", "KXNBAGAME-26JAN08DALUTA", "KXNBATOTAL-26JAN20MIASAC"}


# ---------------------------------------------------------------- selection --
def _ladder(strikes, created="2026-01-20T02:00:00Z", late=()):
    rows = [mkt(f"KXNBATOTAL-26JAN20MIASAC-{int(s)}", created=created, strike=s) for s in strikes]
    rows += [mkt(f"KXNBATOTAL-26JAN20MIASAC-{int(s)}", created="2026-01-20T20:00:00Z", strike=s) for s in late]
    return kalshi.markets_frame({("KXNBATOTAL", "historical"): rows}, SERIES_KIND)


def test_pick_total_strikes_uses_initial_ladder_only():
    lad = _ladder([221.5, 224.5, 227.5, 230.5, 233.5, 236.5, 239.5], late=[260.5, 263.5, 266.5])
    picked = kalshi.pick_total_strikes(lad, n=3, offset=3.0, batch_minutes=15)
    assert picked["strike"].tolist() == [227.5, 230.5, 233.5]
    lad2 = _ladder([224.5, 226.5, 228.5, 230.5, 232.5])            # step 2: nearest to centre -/+ 3
    assert kalshi.pick_total_strikes(lad2, 3, 3.0, 15)["strike"].tolist() == [226.5, 228.5, 230.5]


def test_select_markets():
    raw = {
        ("KXNBAGAME", "historical"): [mkt("KXNBAGAME-26JAN20MIASAC-SAC"), mkt("KXNBAGAME-26JAN20MIASAC-MIA"),
                                      mkt("KXNBAGAME-26JAN25NYKBOS-NYK")],          # only the away market
        ("KXNBATOTAL", "historical"): [mkt(f"KXNBATOTAL-26JAN20MIASAC-{s}", strike=s + 0.5, created="2026-01-20T02:00:00Z")
                                       for s in (224, 227, 230, 233, 236)],
    }
    m = kalshi.markets_frame(raw, SERIES_KIND)
    m["game_id"] = m["event_ticker"].map({"KXNBAGAME-26JAN20MIASAC": "g1", "KXNBATOTAL-26JAN20MIASAC": "g1",
                                          "KXNBAGAME-26JAN25NYKBOS": "g2"}).astype("string")
    now = pd.Timestamp("2026-01-27", tz="UTC")
    sel = kalshi.select_markets(m, games_df(), now)
    assert sel[sel["kind"] == "winner"][["ticker", "role"]].values.tolist() == [
        ["KXNBAGAME-26JAN20MIASAC-SAC", "home_win"], ["KXNBAGAME-26JAN25NYKBOS-NYK", "away_win"]]
    assert sel[sel["kind"] == "total"]["strike"].tolist() == [227.5, 230.5, 233.5]
    assert sel["kind"].tolist()[:2] == ["winner", "winner"]                         # winners first
    # games that have not tipped (plus delay) yet are not selected
    early = kalshi.select_markets(m, games_df(), TIP + pd.Timedelta(minutes=2))
    assert early.empty
    m.loc[m["ticker"] == "KXNBAGAME-26JAN25NYKBOS-NYK", "void"] = True
    assert "g2" not in set(kalshi.select_markets(m, games_df(), now)["game_id"])


# ---------------------------------------------------------------- snapshots --
def _candles() -> list[dict]:
    c = [candle(TIP_TS - 24 * 3600 - 120, 0.60, 0.64, 0.62, vol=5),
         candle(TIP_TS - 24 * 3600 + 60, 0.70, 0.72),                 # after t24h -> not used at t24h
         candle(TIP_TS - 6 * 3600 - 300, 0.55, 0.57, 0.56, vol=10),
         candle(TIP_TS - 3600, 0.52, 0.54),                            # ends exactly at t1h -> used
         candle(TIP_TS - 120, 0.50, 0.52, 0.51, vol=7),
         candle(TIP_TS, 0.49, 0.51),
         candle(TIP_TS + 60, 0.99, 1.00, 0.99, vol=1000)]              # in-game -> never used
    return c


def test_extract_snapshots():
    cf = kalshi.candles_frame(_candles())
    s = {r["snapshot"]: r for r in kalshi.extract_snapshots(cf, TIP_TS, HOURS)}
    assert s["t24h"]["yes_bid"] == 0.60 and s["t24h"]["mid"] == pytest.approx(0.62)
    assert s["t24h"]["last_price"] == 0.62
    assert s["t6h"]["mid"] == pytest.approx(0.56) and s["t6h"]["obs_utc"] == TIP - pd.Timedelta(seconds=6 * 3600 + 300)
    assert s["t1h"]["mid"] == pytest.approx(0.53) and s["t1h"]["last_price"] == 0.56
    assert s["close"]["mid"] == pytest.approx(0.50)
    assert s["close"]["last_price"] == 0.51                          # last trade before tip-off
    assert s["close"]["last_trade_utc"] == TIP - pd.Timedelta(seconds=120)
    assert s["close"]["volume_24h_pre_tip"] == 17.0                  # 10 + 7 inside (T-24h, T]


def test_snapshots_have_no_lookahead():
    """Scrambling every candle after a snapshot time must not change that snapshot."""
    base = kalshi.candles_frame(_candles())
    rng = np.random.default_rng(0)
    for name, h in HOURS.items():
        target = TIP_TS - int(h * 3600)
        cf = base.copy()
        after = cf["end_ts"] > target
        cf.loc[after, ["yes_bid", "yes_ask", "price_close"]] = rng.uniform(0, 1, (after.sum(), 3))
        cf.loc[after, "volume"] = 999.0
        a = {r["snapshot"]: r for r in kalshi.extract_snapshots(base, TIP_TS, HOURS)}[name]
        b = {r["snapshot"]: r for r in kalshi.extract_snapshots(cf, TIP_TS, HOURS)}[name]
        for k in ("yes_bid", "yes_ask", "mid", "last_price", "obs_utc", "last_trade_utc"):
            assert (a[k] == b[k]) or (pd.isna(a[k]) and pd.isna(b[k])), (name, k)


def test_snapshot_before_market_existed_is_nan():
    cf = kalshi.candles_frame([candle(TIP_TS - 3000, 0.5, 0.52)])
    s = {r["snapshot"]: r for r in kalshi.extract_snapshots(cf, TIP_TS, HOURS)}
    assert math.isnan(s["t24h"]["mid"]) and pd.isna(s["t24h"]["obs_utc"])
    assert math.isnan(s["close"]["last_price"]) and s["close"]["mid"] == pytest.approx(0.51)


def _live_schema(c: dict) -> dict:
    """The same candle as the live endpoint returns it (``*_dollars`` / ``*_fp`` field names)."""
    def ren(d):
        return {f"{k}_dollars": v for k, v in d.items()}
    return {"end_period_ts": c["end_period_ts"], "open_interest_fp": c["open_interest"], "volume_fp": c["volume"],
            "price": ren(c["price"]), "yes_bid": ren(c["yes_bid"]), "yes_ask": ren(c["yes_ask"])}


def test_candles_frame_reads_live_schema():
    hist = kalshi.candles_frame(_candles())
    live = kalshi.candles_frame([_live_schema(c) for c in _candles()])
    pd.testing.assert_frame_equal(hist, live)
    assert live["yes_bid"].notna().all() and live["volume"].sum() > 0


def test_game_prices_inverts_away_market_and_builds_total_line():
    rows = []
    for snap, h in HOURS.items():
        t = TIP - pd.Timedelta(hours=h)
        base = {"game_id": "g1", "tipoff_utc": TIP, "snapshot": snap, "hours_before": h, "target_utc": t,
                "obs_utc": t, "open_interest": 1.0, "volume_24h_pre_tip": 50.0, "last_trade_utc": t}
        rows.append({**base, "ticker": "W", "kind": "winner", "role": "away_win", "strike": np.nan,
                     "yes_bid": 0.30, "yes_ask": 0.34, "mid": 0.32, "last_price": 0.33})
        for k, p in ((227.5, 0.62), (230.5, 0.55), (233.5, 0.48)):
            rows.append({**base, "ticker": f"T{k}", "kind": "total", "role": "over", "strike": k,
                         "yes_bid": p - 0.01, "yes_ask": p + 0.01, "mid": p, "last_price": p})
    gp = kalshi.game_prices(pd.DataFrame(rows), 18.0, HOURS.keys()).set_index("game_id")
    r = gp.loc["g1"]
    assert r["p_home_mid_close"] == pytest.approx(0.68)
    assert (r["home_bid_close"], r["home_ask_close"]) == pytest.approx((0.66, 0.70))
    assert r["p_home_last_close"] == pytest.approx(0.67)
    assert 231 < r["total_line_close"] < 233 and r["total_strikes_close"] == 3
    assert r["total_volume_24h"] == 150.0 and r["winner_role"] == "away_win"


# ------------------------------------------------------------------- client --
class Resp:
    def __init__(self, obj):
        self.content = json.dumps(obj).encode()


class ScriptedHttp:
    """Answers by URL prefix; raises HttpError(404) for unknown URLs."""

    def __init__(self, routes: dict[str, object]):
        self.routes, self.urls, self.request_count = routes, [], 0

    def get(self, url):
        self.urls.append(url)
        self.request_count += 1
        for prefix, obj in self.routes.items():
            if prefix in url:
                if isinstance(obj, list):
                    return Resp(obj.pop(0))
                return Resp(obj)
        raise HttpError(url, 404, "not found")


KCFG = {"base_url": "https://k.test/v2", "inventory_max_age_hours": 6}


def test_inventory_paginates_and_caches(tmp_path):
    http = ScriptedHttp({"/historical/markets?": [
        {"markets": [mkt("KXNBAGAME-26JAN20MIASAC-SAC")], "cursor": "abc"},
        {"markets": [mkt("KXNBAGAME-26JAN20MIASAC-MIA")], "cursor": ""}]})
    c = kalshi.KalshiClient(KCFG, RawStore(tmp_path), http)
    got = c.inventory("KXNBAGAME", "historical")
    assert [m["ticker"] for m in got] == ["KXNBAGAME-26JAN20MIASAC-SAC", "KXNBAGAME-26JAN20MIASAC-MIA"]
    assert "cursor=abc" in http.urls[1]
    again = c.inventory("KXNBAGAME", "historical")                     # fresh cache -> no requests
    assert len(http.urls) == 2 and len(again) == 2
    off = kalshi.KalshiClient(KCFG, RawStore(tmp_path), None, offline=True)
    assert len(off.inventory("KXNBAGAME", "historical")) == 2
    assert off.inventory("KXNBATOTAL", "live") == []


def test_candles_fall_back_to_other_tier_and_cache(tmp_path):
    http = ScriptedHttp({"/historical/markets/T1/candlesticks": {"candlesticks": [], "ticker": "T1"},
                         "/series/S/markets/T1/candlesticks": {"candlesticks": [candle(100, 0.4, 0.5)], "ticker": "T1"}})
    c = kalshi.KalshiClient(KCFG, RawStore(tmp_path), http)
    got = c.candles("T1", "S", "historical", 0, 100)
    assert len(got) == 1 and len(http.urls) == 2 and "period_interval=1" in http.urls[0]
    assert c.has_candles("T1", 0, 100)
    assert c.candles("T1", "S", "historical", 0, 100) == got and len(http.urls) == 2   # cached forever
    p = RawStore(tmp_path).path_for("kalshi", c.candle_name("T1", 0, 100, 1))
    assert json.loads(gzip.decompress(p.read_bytes()))["ticker"] == "T1"
    # 404 in the first tier also falls back; unknown in both -> HttpError
    http2 = ScriptedHttp({"/series/S/markets/T2/candlesticks": {"candlesticks": [candle(5, 0.1, 0.2)]}})
    assert len(kalshi.KalshiClient(KCFG, RawStore(tmp_path), http2).candles("T2", "S", "historical", 0, 5)) == 1
    with pytest.raises(HttpError):
        kalshi.KalshiClient(KCFG, RawStore(tmp_path), ScriptedHttp({})).candles("T3", "S", "live", 0, 5)


def test_fetch_prices_budget_and_resume(tmp_path):
    sel = pd.DataFrame({"ticker": ["A", "B", "C"], "series": "S", "tier": "live", "kind": "winner",
                        "role": "home_win", "strike": np.nan, "game_id": ["g1", "g2", "g3"],
                        "tipoff_utc": [TIP, TIP + pd.Timedelta(days=1), TIP + pd.Timedelta(days=2)]})
    http = ScriptedHttp({"/candlesticks": {"candlesticks": [candle(1, 0.4, 0.5)]}})
    c = kalshi.KalshiClient(KCFG, RawStore(tmp_path), http)
    ticks = iter(range(100))
    st = kalshi.fetch_prices(c, sel, HOURS, 30, budget_seconds=1.5, clock=lambda: next(ticks))
    assert st.stopped_early and st.fetched == 1 and st.remaining == 2
    st2 = kalshi.fetch_prices(c, sel, HOURS, 30)
    assert (st2.cached, st2.fetched, st2.remaining) == (1, 2, 0)
    snaps = kalshi.build_snapshots(c, sel, HOURS, 30)
    assert len(snaps) == 3 * len(HOURS)


def test_fetch_prices_stops_after_repeated_failures(tmp_path):
    sel = pd.DataFrame({"ticker": list("ABCDE"), "series": "S", "tier": "live", "kind": "winner",
                        "role": "home_win", "strike": np.nan, "game_id": list("12345"), "tipoff_utc": TIP})
    c = kalshi.KalshiClient(KCFG, RawStore(tmp_path), ScriptedHttp({}))
    st = kalshi.fetch_prices(c, sel, HOURS, 30, max_consecutive_failures=2)
    assert st.failed == 2 and st.stopped_early and st.remaining == 5
