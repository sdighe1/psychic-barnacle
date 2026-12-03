"""Opponent-adjusted ratings: estimator correctness, recovery of known truth, and no lookahead."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.core.asof import Tables
from src.core.leakcheck import assert_no_lookahead
from src.features import ratings as R

from simleague import simulate

P = R.RatingParams()


def test_decayed_ridge_matches_direct_weighted_least_squares():
    rng = np.random.default_rng(1)
    k, hl = 5, 20.0
    rate = math.log(2) / hl
    times = np.sort(rng.uniform(0, 100, 60))
    X = rng.normal(size=(60, k))
    y = X @ rng.normal(size=k) + rng.normal(size=60)
    r = R.DecayedRidge(k, rate)
    for t, x, yy in zip(times, X, y):
        r.advance(t)
        r.add(np.arange(k), x, yy, t)
    now = 130.0
    r.advance(now)
    mean, prec = rng.normal(size=k), np.full(k, 3.0)
    w = 0.5 ** ((now - times) / hl)
    direct = np.linalg.solve(X.T @ (w[:, None] * X) + np.diag(prec), X.T @ (w * y) + prec * mean)
    np.testing.assert_allclose(r.solve(mean, prec), direct, rtol=1e-9)
    with pytest.raises(ValueError):
        r.advance(now - 1)


def test_late_result_is_weighted_by_game_time_not_arrival():
    """A result added after the clock has moved on still gets the weight of its tip-off time."""
    a, b = R.DecayedRidge(1, 0.1), R.DecayedRidge(1, 0.1)
    a.advance(0.0)
    a.add(np.array([0]), np.array([1.0]), 2.0, 0.0)
    a.advance(5.0)
    b.advance(5.0)
    b.add(np.array([0]), np.array([1.0]), 2.0, 0.0)
    np.testing.assert_allclose(a.A, b.A)
    np.testing.assert_allclose(a.b, b.b)


def test_recovers_true_ratings_hca_and_pace():
    lg = simulate(seasons=("2020-21",), days=160, seed=3)
    pred = R.pregame_predictions(lg.games, P)
    last = pred.iloc[-200:]
    # end-of-season team ratings vs the truth
    tbl = Tables(lg.games, pd.DataFrame({"result_available_utc": pd.Series(dtype="datetime64[ns, UTC]")}),
                 pd.DataFrame({"result_available_utc": pd.Series(dtype="datetime64[ns, UTC]")}))
    fr = R.ratings_asof(tbl.at(lg.games["result_available_utc"].max() + pd.Timedelta(hours=1)), P)
    o, d, pc = lg.off["2020-21"], lg.deff["2020-21"], lg.pace["2020-21"]
    assert np.corrcoef(fr["off"], o)[0, 1] > 0.85
    assert np.corrcoef(fr["def"], d)[0, 1] > 0.85
    assert np.corrcoef(fr["net"], o - d)[0, 1] > 0.9
    assert np.corrcoef(fr["pace"], pc)[0, 1] > 0.9
    # the home edge is estimated from data (initial prior is 0)
    assert last["hca_eff"].mean() == pytest.approx(lg.hca_eff, abs=0.8)
    assert (fr["games"] > 50).all()


def test_neutral_site_has_no_home_edge():
    lg = simulate(seasons=("2020-21",), days=40, seed=4, neutral_every=5)
    pred = R.pregame_predictions(lg.games, P).merge(lg.games[["game_id", "neutral_site"]], on="game_id",
                                                     suffixes=("", "_g"))
    assert (pred.loc[pred["neutral_site"], "hca_pts"] == 0).all()
    late = pred.iloc[100:]
    assert (late.loc[~late["neutral_site"], "hca_pts"] > 0).all()
    np.testing.assert_allclose(pred["pred_margin"], pred["rating_diff_pts"] + pred["hca_pts"])


def test_prediction_ignores_own_and_later_results_but_uses_earlier_same_day():
    lg = simulate(seasons=("2020-21",), days=20, seed=5)
    g = lg.games
    base = R.pregame_predictions(g, P).set_index("game_id")
    i = 70
    gid = g.loc[i, "game_id"]
    tip = g.loc[i, "tipoff_utc"]
    changed = g.copy()
    changed.loc[i, ["home_pts", "away_pts"]] = [200, 50]
    alt = R.pregame_predictions(changed, P).set_index("game_id")
    cols = ["pred_margin", "pred_total"]
    not_yet = g.loc[g["tipoff_utc"] <= tip + pd.Timedelta(hours=4), "game_id"]    # result public at tip + 4h
    pd.testing.assert_frame_equal(base.loc[not_yet, cols], alt.loc[not_yet, cols])
    later = g.loc[g["tipoff_utc"] > tip + pd.Timedelta(hours=4), "game_id"]
    assert (base.loc[later, "pred_margin"] != alt.loc[later, "pred_margin"]).any()
    assert base.loc[gid, "pred_margin"] == alt.loc[gid, "pred_margin"]


def test_bulk_predictions_have_no_lookahead_under_scrambling():
    lg = simulate(seasons=("2020-21", "2021-22"), days=30, seed=6)
    g = lg.games
    base = R.pregame_predictions(g, P).set_index("game_id")
    rng = np.random.default_rng(0)
    for cut in (g["tipoff_utc"].iloc[50], g["tipoff_utc"].iloc[260], g["tipoff_utc"].iloc[300]):
        s = g.copy()
        fut = s["result_available_utc"] >= cut
        s.loc[fut, "home_pts"] = rng.integers(60, 180, fut.sum())
        s.loc[fut, "away_pts"] = rng.integers(60, 180, fut.sum())
        s.loc[fut, ["possessions", "pace"]] = rng.uniform(80, 120, (fut.sum(), 2))
        s.loc[fut, "game_minutes"] = 53.0
        alt = R.pregame_predictions(s, P).set_index("game_id")
        known = g.loc[g["tipoff_utc"] <= cut, "game_id"]
        pd.testing.assert_frame_equal(base.loc[known], alt.loc[known])


def test_ratings_asof_passes_the_leak_checker():
    lg = simulate(seasons=("2020-21", "2021-22"), days=25, seed=7)
    g = lg.games
    empty = pd.DataFrame({"game_id": pd.Series(dtype="string"),
                          "result_available_utc": pd.Series(dtype="datetime64[ns, UTC]")})
    tbl = Tables(g, empty, empty)

    def feature(view):
        return R.ratings_asof(view, P)

    times = [g["tipoff_utc"].iloc[i] for i in (10, 120, 180, 200, 330)]
    assert_no_lookahead(feature, tbl, times)


def test_new_season_starts_from_regressed_prior():
    lg = simulate(seasons=("2020-21", "2021-22"), days=60, seed=8)
    g = lg.games
    first_s2 = g.index[g["season"].eq("2021-22")][0]
    p0 = R.pregame_predictions(g, P.with_(carryover=0.0, pace_carryover=0.0)).iloc[first_s2]
    assert p0["rating_diff_pts"] == pytest.approx(0.0, abs=1e-9)        # everyone back to league average
    p1 = R.pregame_predictions(g, P.with_(carryover=1.0)).iloc[first_s2]
    assert abs(p1["rating_diff_pts"]) > 0.1                              # last season carried over
    assert p0["home_games"] == 0 and p0["away_games"] == 0
    assert p0["hca_eff"] == pytest.approx(p1["hca_eff"])                 # home edge carried in full


def test_params_from_config():
    p = R.RatingParams.from_config({"half_life_days": float("inf"), "prior_games": 5})
    assert math.isinf(p.half_life_days) and p.prior_games == 5.0
    with pytest.raises(ValueError):
        R.RatingParams.from_config({"nope": 1})
