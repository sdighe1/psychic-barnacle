"""Decision-time predictions (no results after the decision) and the resting-order simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import execution as EX
from src.backtest import strategy as S
from src.backtest import timing as TM
from src.live import daily as D

from simleague import simulate, simulate_players, simulate_stints, simulate_team_box

T = pd.Timestamp("2026-01-10 00:00", tz="UTC")
P = S.StrategyParams(contracts=100, max_spread=0.05, max_quote_age_minutes=30, min_price=0.05, max_price=0.95,
                     bootstrap_reps=200, seed=1, thresholds=(0.0, 0.05), min_bets=1)


# ------------------------------------------------------------------ timing --
def test_shift_results_only_moves_publication_times():
    g = pd.DataFrame({"game_id": ["a"], "tipoff_utc": [T], "result_available_utc": [T + pd.Timedelta(hours=4)],
                      "home_pts": [100]})
    st = pd.DataFrame({"game_id": ["a"], "period": [1]})
    g2, st2 = TM.shift_results(24, g, st)
    assert g2["result_available_utc"].iloc[0] == T + pd.Timedelta(hours=28)
    assert g2["tipoff_utc"].iloc[0] == T and g2["home_pts"].iloc[0] == 100 and st2 is st
    assert g["result_available_utc"].iloc[0] == T + pd.Timedelta(hours=4)          # input untouched


@pytest.fixture()
def tcfg(cfg):
    cfg.data["model"]["splits"] = {"burn_in": ["2020-21"], "tune": ["2021-22", "2022-23"], "validate": ["2023-24"],
                                   "market_validate": ["2024-25"], "holdout": ["2025-26"]}
    return cfg


def test_decision_predictions_ignore_results_after_the_decision(tcfg):
    seasons = ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25")
    lg = simulate(seasons=seasons, days=12, seed=5)
    g, pg, tg = lg.games, simulate_players(lg.games, seed=1), simulate_team_box(lg.games, seed=2)
    rng = np.random.default_rng(0)
    st = simulate_stints(g, pg, {p: float(rng.normal(0, 3)) for p in sorted(pg["player_id"].unique())}, seed=3)
    lp = D.LiveParams.from_config(tcfg["live"])
    target = g[g["season"].eq("2024-25")].iloc[60]
    h = 24.0
    a = TM.decision_predictions(tcfg, lp, g, pg, tg, st, h)
    # scramble every result published after (target tip - 24 h): the target's prediction must not move
    cut = target["tipoff_utc"] - pd.Timedelta(hours=h)
    late = g["result_available_utc"] >= cut
    g2 = g.copy()
    g2.loc[late, ["home_pts", "away_pts"]] = g2.loc[late, ["away_pts", "home_pts"]].to_numpy()
    g2["margin"], g2["total"] = g2["home_pts"] - g2["away_pts"], g2["home_pts"] + g2["away_pts"]
    g2["home_win"] = g2["margin"] > 0
    pg2 = pg.copy()
    lateg = set(g.loc[late, "game_id"])
    pg2.loc[pg2["game_id"].isin(lateg), "player_id"] = "nobody"
    tg2 = tg.copy()
    tg2.loc[tg2["game_id"].isin(lateg), ["fg3m", "ftm"]] = 0.0
    st2 = st.copy()
    sl = st2["game_id"].isin(lateg)
    st2.loc[sl, ["home_pts", "away_pts"]] = st2.loc[sl, ["away_pts", "home_pts"]].to_numpy()
    b = TM.decision_predictions(tcfg, lp, g2, pg2, tg2, st2, h)
    cols = ["pred_margin", "pred_total", "p_home_win", "rapm_diff"]
    x = a.set_index("game_id").loc[target["game_id"], cols]
    y = b.set_index("game_id").loc[target["game_id"], cols]
    pd.testing.assert_series_equal(x, y)
    # ... while later games' predictions do move (the scramble reaches them)
    assert not a.set_index("game_id")[cols].equals(b.set_index("game_id")[cols])


# --------------------------------------------------------------- execution --
def _candles(rows):
    return pd.DataFrame(rows, columns=["end_ts", "volume", "trade_low", "trade_high", "ask_low", "bid_high"])


def test_fill_rules():
    t0 = int(T.timestamp())
    c = _candles([(t0 - 60, 5, 0.30, 0.30, 0.31, 0.30),           # before the decision: ignored
                  (t0 + 60, 0, np.nan, np.nan, 0.41, 0.39),          # no trade
                  (t0 + 120, 3, 0.40, 0.40, 0.41, 0.40),             # trade at 0.40
                  (t0 + 180, 2, 0.39, 0.42, 0.43, 0.39)])            # trades at 0.39 .. 0.42
    end = t0 + 3600
    assert EX.filled(c, "yes", 0.40, t0, end, "through") == (True, t0 + 180)      # traded below 0.40
    assert EX.filled(c, "yes", 0.40, t0, end, "touch") == (True, t0 + 120)        # traded at 0.40
    assert EX.filled(c, "yes", 0.39, t0, end, "through") == (False, None)
    assert EX.filled(c, "yes", 0.40, t0, t0 + 150, "through") == (False, None)    # tip-off came first
    # NO bid at 0.58 = YES offer at 0.42: needs a YES trade above 0.42 (through) or at it (touch)
    assert EX.filled(c, "no", 0.58, t0, end, "through") == (False, None)
    assert EX.filled(c, "no", 0.58, t0, end, "touch") == (True, t0 + 180)
    assert EX.filled(c, "no", 0.59, t0, end, "through") == (True, t0 + 180)       # offer 0.41 < 0.42 traded


def test_candle_extremes_reads_both_schemas():
    hist = {"end_period_ts": 10, "volume": "3.00", "price": {"low": "0.4000", "high": "0.4500"},
            "yes_ask": {"low": "0.4600"}, "yes_bid": {"high": "0.4400"}}
    live = {"end_period_ts": 11, "volume_fp": "2.00", "price": {"low_dollars": "0.4100", "high_dollars": "0.4200"},
            "yes_ask": {"low_dollars": "0.4300"}, "yes_bid": {"high_dollars": "0.4000"}}
    e = EX.candle_extremes([hist, live])
    assert e.values.tolist() == [[10, 3.0, 0.40, 0.45, 0.46, 0.44], [11, 2.0, 0.41, 0.42, 0.43, 0.40]]


def test_maker_prices_fees_and_edges():
    entry = pd.DataFrame({"game_id": ["g1"], "kind": ["winner"], "ticker": ["W"], "strike": [np.nan],
                          "bid": [0.40], "ask": [0.44], "mid": [0.42], "age_min": [0.0], "target_utc": [T]})
    close = pd.DataFrame({"ticker": ["W"], "mid": [0.45]})
    pred = pd.DataFrame({"game_id": ["g1"], "p_home_win": [0.50], "pred_total": [220.0], "total_sd": [18.0]})
    j = EX.maker_candidates(pred, entry, close, P, EX.MakerParams("join"))
    r = j.iloc[0]
    assert r["side"] == "yes" and r["price"] == pytest.approx(0.40)
    fee = 0.0042                           # 0.25 x 0.07 x 100 x 0.4 x 0.6 = 0.42 -> $0.42 per 100 contracts
    assert r["fee"] == pytest.approx(fee) and r["edge"] == pytest.approx(0.50 - 0.40 - fee)
    assert r["close_mid"] == pytest.approx(0.45) and r["decision_utc"] == T
    i = EX.maker_candidates(pred, entry, close, P, EX.MakerParams("improve")).iloc[0]
    assert i["price"] == pytest.approx(0.41)
    tight = entry.assign(ask=[0.41], mid=[0.405])
    assert EX.maker_candidates(pred, tight, close, P, EX.MakerParams("improve")).iloc[0]["price"] == \
        pytest.approx(0.40)                # 1-cent spread: cannot improve without crossing
    assert EX.maker_fee(0.40, P, EX.MakerParams()) < P.fees.fee(0.40, 100) / 100
    with pytest.raises(ValueError):
        EX.MakerParams("cross")


def test_simulate_and_summary():
    t0 = int(T.timestamp())
    c = {"W": _candles([(t0 + 60, 4, 0.38, 0.38, 0.39, 0.38)])}
    cands = pd.DataFrame({"game_id": ["g1", "g2"], "market": ["winner", "winner"], "ticker": ["W", "X"],
                          "strike": [np.nan, np.nan], "side": ["yes", "yes"], "p_model": [0.5, 0.5],
                          "price": [0.40, 0.40], "fee": [0.0042, 0.0042], "edge": [0.0958, 0.0958],
                          "entry_mid": [0.42, 0.42], "close_mid": [0.38, 0.45], "spread": [0.04, 0.04],
                          "decision_utc": [T, T]})
    tips = {"g1": T + pd.Timedelta(hours=1), "g2": T + pd.Timedelta(hours=1)}
    sim = EX.simulate(cands, c, tips, "through")
    assert sim["filled"].tolist() == [True, False]                      # no candles for X: never filled
    games = pd.DataFrame({"game_id": ["g1", "g2"], "status": "final", "home_win": [True, False],
                          "total": [200, 200], "game_date": [T.date(), T.date()]})
    rows = EX.summarize_orders(S.settle(sim, games, P), P)
    assert rows[0]["orders"] == 2 and rows[0]["fills"] == 1 and rows[0]["fill_rate"] == 0.5
    assert rows[0]["profit"] == pytest.approx(100 - 100 * (0.40 + 0.0042))
    assert rows[0]["clv_all_orders_cents"] == pytest.approx(100 * ((0.38 - 0.40) + (0.45 - 0.40)) / 2)


def test_totals_information_test_uses_one_contract_per_game():
    rng = np.random.default_rng(4)
    n = 400
    true_total = rng.normal(220, 18, n)
    games = pd.DataFrame({"game_id": [f"g{i}" for i in range(n)], "status": "final",
                          "total": np.round(true_total + rng.normal(0, 4, n))})
    pred = pd.DataFrame({"game_id": games["game_id"], "pred_total": true_total, "total_sd": 4.0})
    noise = np.round(rng.uniform(-0.04, 0.04, n), 2)    # a market that knows nothing about this game
    rows = []
    for i in range(n):
        for k, mid in ((-3, 0.6), (0, 0.5), (3, 0.4)):
            m = round(mid + noise[i], 2)
            rows.append({"game_id": f"g{i}", "kind": "total", "ticker": f"T{i}{k}", "strike": 220.5 + k,
                         "bid": m - 0.01, "ask": m + 0.01, "mid": m, "age_min": 0.0})
    r = TM.totals_information_test(pred, games, pd.DataFrame(rows), P)
    assert r["games"] == n and r["model_coef"] > 0.5 and r["p_value"] < 1e-6       # the model knows the total
    cov = TM.quote_coverage(pd.DataFrame(rows), set(games["game_id"][:10]), P)
    assert cov["total"] == {"contracts": 30, "usable": 30, "games_usable": 10, "games": 10,
                            "one_sided_or_empty": 0, "too_wide": 0}
