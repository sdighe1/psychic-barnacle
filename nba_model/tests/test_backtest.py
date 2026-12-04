"""Phase 5 backtest: edge and fee math, settlement, ROI interval, walk-forward, and holdout isolation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.backtest import backtest as BT
from src.backtest import strategy as S
from src.build import main as build_main
from src.model import adjusted as A

from simleague import simulate, simulate_players, simulate_stints, simulate_team_box

T0 = pd.Timestamp("2025-01-01 23:00", tz="UTC")


def _snap(gid, kind, ticker, strike, bid, ask, snapshot, age_min=0.0):
    target = T0 - pd.Timedelta(hours=1)
    return {"game_id": gid, "ticker": ticker, "kind": kind, "role": "home_win" if kind == "winner" else "over",
            "strike": strike, "tipoff_utc": T0, "snapshot": snapshot, "hours_before": 1.0, "target_utc": target,
            "obs_utc": target - pd.Timedelta(minutes=age_min), "yes_bid": bid, "yes_ask": ask,
            "mid": (bid + ask) / 2, "last_price": ask, "last_trade_utc": target, "open_interest": 1.0,
            "volume_24h_pre_tip": 1.0}


P = S.StrategyParams(contracts=100, max_spread=0.05, max_quote_age_minutes=30, min_price=0.05, max_price=0.95,
                     bootstrap_reps=2000, seed=1)


def test_edge_fee_and_side_choice():
    snaps = pd.DataFrame([_snap("g1", "winner", "W1", np.nan, 0.40, 0.41, "t1h"),
                          _snap("g1", "winner", "W1", np.nan, 0.45, 0.46, "close"),
                          _snap("g2", "winner", "W2", np.nan, 0.40, 0.41, "t1h"),
                          _snap("g2", "winner", "W2", np.nan, 0.35, 0.36, "close")])
    pred = pd.DataFrame({"game_id": ["g1", "g2"], "p_home_win": [0.50, 0.30], "pred_total": [220.0, 220.0],
                         "total_sd": [18.0, 18.0]})
    c = S.candidates(pred, S.quotes(snaps, "t1h"), S.quotes(snaps, "close"), P).set_index("game_id")
    fee_yes = 0.0170       # 0.07 * 100 * 0.41 * 0.59 = 1.6933 -> $1.70 per 100 contracts (cent rounding)
    assert c.loc["g1", "side"] == "yes" and c.loc["g1", "price"] == pytest.approx(0.41)
    assert c.loc["g1", "fee"] == pytest.approx(fee_yes)
    assert c.loc["g1", "edge"] == pytest.approx(0.50 - 0.41 - fee_yes)
    fee_no = 0.0168        # NO at 1 - bid = 0.60: 0.07 * 100 * 0.6 * 0.4 = 1.68
    assert c.loc["g2", "side"] == "no" and c.loc["g2", "price"] == pytest.approx(0.60)
    assert c.loc["g2", "edge"] == pytest.approx(0.70 - 0.60 - fee_no)
    assert c.loc["g2", "close_mid"] == pytest.approx(1 - 0.355)      # the NO side's closing mid


def test_totals_use_the_normal_ladder_and_bad_quotes_are_skipped():
    snaps = pd.DataFrame([_snap("g1", "total", "T1-220", 220.5, 0.48, 0.50, "t1h"),
                          _snap("g1", "total", "T1-226", 226.5, 0.30, 0.32, "t1h"),
                          _snap("g2", "winner", "W2", np.nan, 0.40, 0.50, "t1h"),               # too wide
                          _snap("g3", "winner", "W3", np.nan, 0.40, 0.41, "t1h", age_min=90)])  # stale
    pred = pd.DataFrame({"game_id": ["g1", "g2", "g3"], "p_home_win": [0.5, 0.9, 0.9],
                         "pred_total": [230.0, 220.0, 220.0], "total_sd": [18.0, 18.0, 18.0]})
    c = S.candidates(pred, S.quotes(snaps, "t1h"), S.quotes(snaps.iloc[:0], "close"), P)
    assert c["game_id"].tolist() == ["g1"]
    p_over = 1 - norm.cdf((226.5 - 230.0) / 18.0)
    row = c.iloc[0]
    assert row["ticker"] == "T1-226" and row["side"] == "yes"
    assert row["p_model"] == pytest.approx(p_over) and np.isnan(row["close_mid"])


def test_settlement_clv_and_roi_interval():
    bets = pd.DataFrame({"game_id": ["a", "b", "c"], "market": ["winner", "winner", "total"],
                         "strike": [np.nan, np.nan, 210.5], "side": ["yes", "no", "no"],
                         "price": [0.40, 0.60, 0.50], "fee": [0.017, 0.017, 0.018], "edge": [0.05, 0.02, 0.03],
                         "entry_mid": [0.395, 0.595, 0.49], "close_mid": [0.43, 0.58, 0.49]})
    games = pd.DataFrame({"game_id": ["a", "b", "c"], "status": "final", "home_win": [True, True, False],
                          "total": [200, 230, 205]})
    s = S.settle(bets, games, P).set_index("game_id")
    assert s["win"].tolist() == [1.0, 0.0, 1.0]
    assert s.loc["a", "profit"] == pytest.approx(100 - 100 * 0.417)
    assert s.loc["b", "profit"] == pytest.approx(-100 * 0.617)
    assert s.loc["a", "clv"] == pytest.approx(0.03) and s.loc["a", "move"] == pytest.approx(0.035)
    summ = S.summarize(s.reset_index(), P)
    assert summ["bets"] == 3 and summ["roi"] == pytest.approx(s["profit"].sum() / s["stake"].sum())
    assert summ["roi_lo"] <= summ["roi"] <= summ["roi_hi"]
    assert S.summarize(s.reset_index(), P) == summ                     # seeded: reproducible


def test_choose_threshold_needs_min_bets():
    rows = [{"threshold": 0.0, "bets": 500, "roi": -0.02}, {"threshold": 0.02, "bets": 150, "roi": 0.01},
            {"threshold": 0.05, "bets": 40, "roi": 0.30}]
    assert S.choose_threshold(rows, 100) == 0.02
    assert S.choose_threshold(rows, 1000) is None
    assert S.choose_threshold([{"threshold": 0.0, "bets": 500, "roi": -0.01}], 100) is None   # losing: no bets
    with pytest.raises(ValueError):
        S.StrategyParams.from_config({"thresholds": [0.0], "max_spred": 0.1})


def test_information_test():
    rng = np.random.default_rng(0)
    n = 4000
    truth = rng.uniform(0.15, 0.85, n)
    y = (rng.random(n) < truth).astype(float)
    market = np.clip(truth + rng.normal(0, 0.02, n), 0.01, 0.99)
    noise_model = np.clip(market + rng.normal(0, 0.05, n), 0.01, 0.99)
    r = BT.information_test(noise_model, market, y)
    assert abs(r["model_coef"]) < 3 * r["model_coef_se"] and r["p_value"] > 0.01
    # a market that ignores half the information: the model that has it gets a positive coefficient
    weak_market = np.clip(0.5 + 0.5 * (truth - 0.5) + rng.normal(0, 0.02, n), 0.01, 0.99)
    r2 = BT.information_test(truth, weak_market, y)
    assert r2["model_coef"] > 3 * r2["model_coef_se"] and r2["p_value"] < 1e-4


def test_final_flag_only_for_backtest_stage():
    with pytest.raises(SystemExit):
        build_main(["--stage", "model", "--final"])


# -------------------------------------------------------------- end to end ---
SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26")


@pytest.fixture()
def bcfg(cfg):
    cfg.data["model"]["splits"] = {"burn_in": ["2020-21"], "tune": ["2021-22", "2022-23"], "validate": ["2023-24"],
                                   "market_validate": ["2024-25"], "holdout": ["2025-26"]}
    cfg.data["backtest"] = {**cfg.data.get("backtest", {}), "min_bets": 20, "bootstrap_reps": 500}
    return cfg


def _kalshi(g: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic Kalshi tables for the last two seasons: a noisy market on the true outcome probability."""
    rng = np.random.default_rng(seed)
    gm = g[g["season"].isin(SEASONS[-2:])]
    lg_total = float(g["total"].mean())
    snaps, prices = [], []
    for r in gm.itertuples(index=False):
        p = float(np.clip(0.5 + rng.normal(0, 0.15), 0.08, 0.92))
        row = {"game_id": r.game_id, "season": r.season, "season_type": "regular"}
        for snap in BT.SNAPSHOTS:
            m = float(np.clip(p + rng.normal(0, 0.01), 0.06, 0.94))
            target = r.tipoff_utc - pd.Timedelta(hours={"t24h": 24, "t6h": 6, "t1h": 1, "close": 0}[snap])
            base = {"game_id": r.game_id, "tipoff_utc": r.tipoff_utc, "snapshot": snap, "hours_before": 1.0,
                    "target_utc": target, "obs_utc": target, "last_price": m, "last_trade_utc": target,
                    "open_interest": 1.0, "volume_24h_pre_tip": 1.0}
            snaps.append({**base, "ticker": f"W-{r.game_id}", "kind": "winner", "role": "home_win",
                          "strike": np.nan, "yes_bid": round(m - 0.005, 3), "yes_ask": round(m + 0.005, 3), "mid": m})
            for k in (-3, 0, 3):
                strike = round(lg_total) + k + 0.5
                po = float(np.clip(0.5 - k / 40 + rng.normal(0, 0.03), 0.1, 0.9))
                snaps.append({**base, "ticker": f"T-{r.game_id}-{k}", "kind": "total", "role": "over",
                              "strike": strike, "yes_bid": po - 0.01, "yes_ask": po + 0.01, "mid": po})
            row[f"p_home_mid_{snap}"] = m
            row[f"total_line_{snap}"] = lg_total
        prices.append(row)
    return pd.DataFrame(prices), pd.DataFrame(snaps)


def test_backtest_end_to_end_and_holdout_is_never_read(bcfg, tmp_path):
    lg = simulate(seasons=SEASONS, days=40, seed=8)
    g, pg, tg = lg.games, simulate_players(lg.games, seed=3), simulate_team_box(lg.games, seed=4)
    rng = np.random.default_rng(2)
    st = simulate_stints(g, pg, {p: float(rng.normal(0, 3)) for p in sorted(pg["player_id"].unique())}, seed=6)
    kp, ks = _kalshi(g, seed=5)
    res = BT.run(bcfg, g, kp, ks, None, pg, tg, stints=st)
    rep = res.report
    assert rep["splits"] == ["tune", "validate", "market_validate"] and not rep["final"]
    assert set(res.bets["split"]) == {"market_validate"}                # no Kalshi prices before it here
    assert rep["winner_vs_market"]["market_validate"]["games"] > 100
    assert rep["fit_on"]["market_validate"] == ["2021-22, 2022-23, 2023-24"]
    assert "holdout" not in rep["accuracy"] and "holdout" not in rep["strategy_results"]["winner"]["by_threshold"]

    # holdout outcomes changed -> identical report and bets
    g2 = g.copy()
    hold = g2["season"].eq("2025-26")
    g2.loc[hold, "home_win"] = ~g2.loc[hold, "home_win"].astype(bool)
    g2.loc[hold, ["home_pts", "margin", "total"]] = [300, 200, 400]
    st2 = st.copy()
    st2.loc[st2["game_id"].isin(g2.loc[hold, "game_id"]), "home_pts"] = 99.0
    res2 = BT.run(bcfg, g2, kp, ks, None, pg, tg, stints=st2)
    assert json.dumps(res2.report, default=str) == json.dumps(rep, default=str)
    pd.testing.assert_frame_equal(res2.bets, res.bets)

    # walk-forward: a season's predictions don't depend on its own (or later) outcomes
    g3 = g.copy()
    mv = g3["season"].eq("2024-25")
    g3.loc[mv, "margin"] = -3 * g3.loc[mv, "margin"]                  # outcomes the refit reads
    g3.loc[mv, "home_win"] = g3.loc[mv, "margin"] > 0
    g3.loc[mv, "total"] = g3.loc[mv, "total"] + 30
    p1 = BT.walk_forward(bcfg, A.run(bcfg, g, pg, team_games=tg, stints=st), g)
    p3 = BT.walk_forward(bcfg, A.run(bcfg, g3, pg, team_games=tg, stints=st), g3)
    cols = ["game_id", "p_home_win", "pred_margin", "pred_total"]
    for s in ("2023-24", "2024-25"):
        pd.testing.assert_frame_equal(p1.loc[p1["season"].eq(s), cols].reset_index(drop=True),
                                      p3.loc[p3["season"].eq(s), cols].reset_index(drop=True))
    assert not p1.loc[p1["season"].eq("2025-26"), "p_home_win"].equals(
        p3.loc[p3["season"].eq("2025-26"), "p_home_win"])                 # the next season is refitted

    # the final run is the only one that scores the holdout
    fin = BT.run(bcfg, g, kp, ks, None, pg, tg, final=True, stints=st)
    assert "holdout" in fin.report["accuracy"] and set(fin.bets["split"]) == {"market_validate", "holdout"}
    paths = BT.write_outputs(res, tmp_path, tmp_path / "reports")
    md = paths["md"].read_text()
    assert "## 4. Threshold strategy" in md and (tmp_path / "reports" / "figures" / "backtest_roi_by_threshold.png").exists()
