"""Market stage end to end, offline, from seeded raw files (SBR page + Kalshi inventory + candles)."""

from __future__ import annotations

import gzip
import json
from datetime import date

import pandas as pd
import pytest
from scipy.stats import norm

from src.core.rawstore import RawStore
from src.core.seasons import Season
from src.ingest import kaggle_lines, kalshi, markets, sbr

from test_kalshi import HOURS, candle, mkt  # noqa: E402  (tests dir is on sys.path under pytest)
from test_sbr import ROWS, page  # noqa: E402
from test_kaggle_lines import fit_rows, row, zip_bytes  # noqa: E402

TIP = pd.Timestamp("2026-01-21 03:00", tz="UTC")


def _games() -> pd.DataFrame:
    rows = [
        # SBR games (2022-23)
        ("s1", date(2022, 10, 18), "BOS", "PHI", 126, 117, "2022-23"),
        ("s2", date(2022, 12, 31), "LAL", "GSW", 105, 100, "2022-23"),
        ("s3", date(2023, 1, 5), "SAS", "NYK", 100, 80, "2022-23"),
        # after the SBR archive ends: Kaggle (ESPN era)
        ("s4", date(2023, 2, 1), "UTA", "GSW", 110, 120, "2022-23"),
        # Kalshi game (2025-26) + the regular-season opener used for 'before_season_start'
        ("k0", date(2025, 10, 21), "OKC", "HOU", 125, 124, "2025-26"),
        ("k1", date(2026, 1, 20), "SAC", "MIA", 110, 120, "2025-26"),
    ]
    g = pd.DataFrame(rows, columns=["game_id", "game_date", "home_team", "away_team", "home_pts", "away_pts", "season"])
    g["season_type"] = "regular"
    g["status"] = "final"
    g["tipoff_utc"] = pd.to_datetime(g["game_date"].astype(str)).dt.tz_localize("UTC") + pd.Timedelta(hours=24)
    g.loc[g["game_id"] == "k1", "tipoff_utc"] = TIP
    g["home_win"] = (g["home_pts"] > g["away_pts"]).astype("boolean")
    g["total"] = (g["home_pts"] + g["away_pts"]).astype("Int64")
    return g


@pytest.fixture()
def seeded(cfg):
    cfg.data["markets"]["sbr"]["last_season"] = "2022-23"
    cfg.data["seasons"] = {"first": "2022-23", "last": "2025-26"}
    store = RawStore(cfg.path("raw"))
    store.write(sbr.SOURCE, sbr.raw_name(Season.parse("2022-23")), "test://sbr", page(ROWS).encode())
    kag = [row("2022-10-18", "phi", "bos", 117, 126, "home", 6.5, 216.0, 135, -155),   # = SBR game s1
           row("2023-02-01", "gs", "utah", 120, 110, "away", 3.5, 230.5),             # ESPN era
           row("2026-01-20", "mia", "sac", 120, 110, "away", 3.0, 231.5),             # SBR-median era, Kalshi game
           *fit_rows()]                                                                # 2009-10: sigma fit only
    store.write(kaggle_lines.SOURCE, kaggle_lines.raw_name(cfg["markets"]["kaggle"]), "test://kaggle", zip_bytes(kag))

    def inv(series, tier, ms):
        store.write("kalshi", f"inventory/{series}_{tier}.json.gz", "test://inv",
                    gzip.compress(json.dumps({"series": series, "tier": tier, "pages": [{"markets": ms}]}).encode()))

    inv("KXNBAGAME", "historical", [
        mkt("KXNBAGAME-26JAN20MIASAC-SAC", result="no"), mkt("KXNBAGAME-26JAN20MIASAC-MIA", result="yes"),
        mkt("KXNBAGAME-25OCT10GUASAS-SAS"),                       # exhibition vs non-NBA club
        mkt("KXNBAGAME-25OCT12BOSNYK-NYK"),                       # preseason
        mkt("KXNBAGAME-26JAN08DALUTA-UTA", result="scalar"),      # postponed -> void
    ])
    inv("KXNBAGAME", "live", [])
    inv("KXNBATOTAL", "historical", [mkt(f"KXNBATOTAL-26JAN20MIASAC-{s}", strike=s + 0.5,
                                         created="2026-01-20T02:00:00Z", result="yes" if s < 230 else "no")
                                     for s in (221, 224, 227, 230, 233, 236, 239)])
    inv("KXNBATOTAL", "live", [])
    tip = int(TIP.timestamp())
    start, end = kalshi.window(tip, HOURS, cfg["markets"]["kalshi"]["window_pad_minutes"])
    client = kalshi.KalshiClient(cfg["markets"]["kalshi"], store, None, offline=True)

    def put(ticker, cs):
        store.write("kalshi", client.candle_name(ticker, start, end, 1), "test://c",
                    gzip.compress(json.dumps({"candlesticks": cs, "ticker": ticker}).encode()))

    put("KXNBAGAME-26JAN20MIASAC-SAC", [candle(tip - 86400 - 60, 0.40, 0.42, 0.41, vol=3),
                                       candle(tip - 3 * 3600, 0.44, 0.46, 0.45, vol=5),
                                       candle(tip - 60, 0.45, 0.47, 0.46, vol=9)])
    for s, p in ((227.5, 0.60), (230.5, 0.53), (233.5, 0.46)):
        put(f"KXNBATOTAL-26JAN20MIASAC-{int(s)}", [candle(tip - 7 * 3600, p - 0.01, p + 0.01, p, vol=2)])
    return cfg


def test_market_stage_offline(seeded):
    cfg = seeded
    games = _games()
    mt = markets.build(cfg, [Season.parse("2022-23"), Season.parse("2025-26")], games,
                       now=pd.Timestamp("2026-02-01", tz="UTC"))
    # sportsbook lines: SBR 3/3 (swapped orientation handled) + Kaggle for the 2 games SBR lacks
    b = mt.book_lines
    assert b.groupby("source").size().to_dict() == {"kaggle": 2, "sbr": 3} and b["score_agrees"].all()
    assert set(b.loc[b["source"] == "sbr", "game_id"]) == {"s1", "s2", "s3"}
    assert (b.loc[b["source"] == "sbr", "p_home_book_method"] == "moneyline_novig").all()
    kag = b[b["source"] == "kaggle"].set_index("game_id")
    assert kag.loc["s4", "era"] == "espn" and kag.loc["k1", "era"] == "sbr_median"
    assert (kag["p_home_book_method"] == "spread_normal").all()
    assert kag.loc["k1", "spread_close_home"] == 3.0
    assert kag.loc["k1", "p_home_book"] == pytest.approx(norm.cdf(-3.0 / mt.book_fit["sigma"]))
    assert mt.book_fit["n"] == 61 and mt.kaggle_overlap["games"] == 1
    assert mt.kaggle_overlap["spread_close_home_agree"] == 1.0 and mt.kaggle_overlap["ml_home_agree"] == 1.0
    ms = mt.match_summary.set_index(["source", "season"])
    assert ms.loc[("kaggle", "2022-23"), "matched"] == 2 and ms.loc[("kaggle", "2025-26"), "matched"] == 1
    # Kalshi: winner + totals events both match game k1
    k = mt.kalshi_markets
    assert set(k.loc[k["game_id"].notna(), "event_ticker"]) == {"KXNBAGAME-26JAN20MIASAC", "KXNBATOTAL-26JAN20MIASAC"}
    reasons = mt.unmatched.groupby("reason").size().to_dict()
    assert reasons == {"non_nba_team": 1, "before_season_start": 1, "void_market": 1}
    # selection: home winner market + 3 strikes around the initial ladder centre (230.5)
    assert mt.kalshi_selected["ticker"].tolist() == [
        "KXNBAGAME-26JAN20MIASAC-SAC", "KXNBATOTAL-26JAN20MIASAC-227",
        "KXNBATOTAL-26JAN20MIASAC-230", "KXNBATOTAL-26JAN20MIASAC-233"]
    gp = mt.kalshi_game_prices.set_index("game_id").loc["k1"]
    assert gp["p_home_mid_t24h"] == pytest.approx(0.41)
    assert gp["p_home_mid_t6h"] == pytest.approx(0.41)     # T-3h candle is after the 6h snapshot
    assert gp["p_home_mid_t1h"] == pytest.approx(0.45)
    assert gp["p_home_last_close"] == pytest.approx(0.46)
    assert pd.isna(gp["total_line_t24h"]) and 230 < gp["total_line_close"] < 233

    counts = markets.write(mt, cfg.path("processed"))
    assert counts["kalshi_snapshots"] == 4 * len(HOURS)
    paths = markets.write_report(mt, games, cfg.path("reports"), cfg)
    md = paths["md"].read_text()
    assert "Match rates" in md and "kalshi:KXNBAGAME" in md and "Kalshi vs sportsbook" in md
    um = pd.read_csv(paths["csv"])
    assert set(um["reason"]) == {"non_nba_team", "before_season_start", "void_market"}
    rep = json.loads(paths["json"].read_text())
    eras = {(e["source"], e["era"]): e["games"] for e in rep["accuracy"]["book"]["by_era"]}
    assert eras == {("sbr", "sbr"): 3, ("kaggle", "espn"): 1, ("kaggle", "sbr_median"): 1}
    assert rep["accuracy"]["kalshi_vs_book"]["games"] == 1 and rep["kalshi_games_with_prices"] == 1
    # rebuilding from the same raw files is deterministic
    mt2 = markets.build(cfg, [Season.parse("2022-23"), Season.parse("2025-26")], games,
                        now=pd.Timestamp("2026-02-01", tz="UTC"))
    pd.testing.assert_frame_equal(mt.kalshi_game_prices, mt2.kalshi_game_prices)
