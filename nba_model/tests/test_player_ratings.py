"""Player ratings (RAPM) and team strength from who plays: recovery, formula, no lookahead, tuning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import player_ratings as PR
from src.features.players import appearances
from simleague import simulate, simulate_players, simulate_stints


@pytest.fixture(scope="module")
def world():
    lg = simulate(seasons=("2020-21", "2021-22"), days=60, seed=11)
    pg = simulate_players(lg.games, seed=4)
    rng = np.random.default_rng(7)
    truth = {p: float(rng.normal(0, 3)) for p in sorted(pg["player_id"].unique())}
    st = simulate_stints(lg.games, pg, truth, seed=9)
    return lg.games, pg, st, truth


def test_recovers_player_ratings(world):
    g, pg, _, truth = world
    st = simulate_stints(g, pg, truth, noise=4.0, seed=9)        # low noise: test the estimator, not the sample
    tab = PR.ratings_table(g, st, pg, g["result_available_utc"].max() + pd.Timedelta(hours=1),
                           PR.RapmParams(ridge=2.0, half_life_days=float("inf"), box_prior_scale=0.0))
    tab["truth"] = tab["player_id"].map(truth)
    assert np.corrcoef(tab["rating"], tab["truth"])[0, 1] > 0.85
    # ratings are relative: the five-v-five design does not pin the overall level, the ridge centres it
    assert abs(tab["rating"].mean()) < 0.5


def test_strength_uses_240_minutes_with_replacement_fill():
    p = PR.RapmParams(rotation_min_minutes=10.0, replacement_rating=-4.0)
    st = PR.RapmState(p, n_players=3, t0=0.0)
    st.add_game(0.0, None, {"AAA": {"x": 40.0, "y": 30.0, "z": 5.0}})
    index = {"x": 1, "y": 2, "z": 3}
    beta = np.array([0.0, 6.0, -2.0, 50.0])
    # z expects 5 minutes: below the rotation cut, left out; 170 minutes known, 70 at replacement level
    s, m = st._strength(beta, {"x": 1.0, "y": 1.0, "z": 1.0}, index)
    assert m == pytest.approx(70.0)
    assert s == pytest.approx(5 * (6 * 40 - 2 * 30 + (240 - 70) * -4.0) / 240)
    # more than 240 expected minutes: scaled down, no fill
    st2 = PR.RapmState(p, n_players=3, t0=0.0)
    st2.add_game(0.0, None, {"AAA": {"x": 200.0, "y": 100.0}})
    s2, m2 = st2._strength(beta, {"x": 1.0, "y": 1.0}, index)
    assert m2 == pytest.approx(300.0) and s2 == pytest.approx(5 * (6 * 200 - 2 * 100) / 300)


def test_usual_plus_availability_adds_up(world):
    g, pg, st, _ = world
    f = PR.rapm_features(g, st, pg, appearances(pg))
    ok = f.dropna()
    np.testing.assert_allclose(ok["rapm_diff"], ok["rapm_usual_diff"] + ok["rapm_avail_diff"], atol=1e-9)
    # nobody ever missing: today's lineup is the usual one, so availability adds nothing
    pg_full = simulate_players(g, p_absent=0.0, seed=4)
    f2 = PR.rapm_features(g, st, pg_full, appearances(pg_full))
    late = f2[f2["game_id"].isin(g.loc[g["season"].eq("2021-22"), "game_id"])]
    assert late["rapm_avail_diff"].abs().max() < 1e-9
    assert late["rapm_diff"].abs().max() > 0.5


def test_no_lookahead(world):
    g, pg, st, _ = world
    ap = appearances(pg)
    cutoff = g.loc[g["season"].eq("2021-22"), "tipoff_utc"].sort_values().iloc[100]
    before = PR.rapm_features(g, st, pg, ap)
    fut = set(g.loc[g["result_available_utc"] >= cutoff, "game_id"])
    rng = np.random.default_rng(0)
    st2 = st.copy()
    m = st2["game_id"].isin(fut)
    st2.loc[m, "home_pts"] = rng.uniform(0, 40, m.sum())
    st2.loc[m, ["h1", "a1"]] = st2.loc[m, ["a1", "h1"]].to_numpy()      # lineups too
    pg2 = pg.copy()
    mp = pg2["game_id"].isin(fut) & pg2["minutes"].gt(0)
    pg2.loc[mp, "minutes"] = rng.uniform(1, 48, mp.sum())                  # still played: same appearances
    pg2.loc[mp, "pts"] = rng.uniform(0, 60, mp.sum())
    g2 = g.copy()
    g2.loc[g2["game_id"].isin(fut), "home_pts"] = 200
    after = PR.rapm_features(g2, st2, pg2, appearances(pg2), PR.RapmParams(box_prior_scale=0.5))
    before_box = PR.rapm_features(g, st, pg, ap, PR.RapmParams(box_prior_scale=0.5))
    known = set(g.loc[g["tipoff_utc"] <= cutoff, "game_id"])
    for x, y in ((before_box, after),):
        a = x[x["game_id"].isin(known)].reset_index(drop=True)
        b = y[y["game_id"].isin(known)].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
        later = ~x["game_id"].isin(known)
        assert not np.allclose(x.loc[later, "rapm_diff"].fillna(0), y.loc[later, "rapm_diff"].fillna(0))
    assert len(before) == len(g)


def test_params_and_tuning_reads_tune_seasons_only(world):
    g, pg, st, _ = world
    with pytest.raises(ValueError):
        PR.RapmParams.from_config({"ridge": 5, "bogus": 1})
    assert PR.RapmParams.from_config({"ridge": 5}).ridge == 5.0
    base_pred = g[["game_id"]].assign(pred_margin=0.0)
    res = PR.tune(g, st, pg, base_pred, {"ridge": [3.0, 30.0]}, ["2020-21"],
                  start=PR.RapmParams(box_prior_scale=0.0), rounds=1)
    assert len(res["evaluated"]) == 3
    assert res["best_cv_rmse_blend"] == min(r["cv_rmse_blend"] for r in res["evaluated"])
    # scrambling a later season changes nothing
    st2 = st.copy()
    later = st2["game_id"].isin(g.loc[g["season"].eq("2021-22"), "game_id"])
    st2.loc[later, "home_pts"] = 99.0
    p = PR.RapmParams(box_prior_scale=0.0)
    assert PR.score_params(g, st, pg, base_pred, p, ["2020-21"]) == PR.score_params(g, st2, pg, base_pred, p, ["2020-21"])
