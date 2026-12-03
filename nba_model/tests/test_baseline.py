"""Baseline model: splits, sigma fit, metrics, and that the holdout never influences anything."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.model import baseline as B

from simleague import simulate

SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24")


@pytest.fixture()
def mcfg(cfg):
    cfg.data["model"]["splits"] = {"burn_in": ["2020-21"], "tune": ["2021-22"], "validate": ["2022-23"],
                                   "holdout": ["2023-24"]}
    cfg.data["model"]["tuning"] = {"margin_grid": {"half_life_days": [30, 90], "prior_games": [5, 15]},
                                   "pace_grid": {"pace_half_life_days": [14, 60]}}
    return cfg


@pytest.fixture(scope="module")
def league():
    return simulate(seasons=SEASONS, days=50, seed=11)


def test_season_splits(mcfg):
    assert B.season_splits(mcfg) == {"2020-21": "burn_in", "2021-22": "tune", "2022-23": "validate",
                                     "2023-24": "holdout"}
    mcfg.data["model"]["splits"]["validate"] = ["2021-22"]
    with pytest.raises(ValueError):
        B.season_splits(mcfg)


def test_fit_sigma_methods():
    rng = np.random.default_rng(0)
    pred = pd.Series(rng.normal(0, 6, 20000))
    actual = pred + rng.normal(0, 12, 20000)
    assert B.fit_sigma(pred, actual, "residual") == pytest.approx(12.0, abs=0.2)
    assert B.fit_sigma(pred, actual, "probit") == pytest.approx(12.0, abs=0.8)
    with pytest.raises(ValueError):
        B.fit_sigma(pred[:5], actual[:5])
    with pytest.raises(ValueError):
        B.fit_sigma(pred, actual, "nope")


def test_win_prob():
    p = B.win_prob(np.array([-5.0, 0.0, 5.0]), 12.0)
    assert p[1] == pytest.approx(0.5) and p[0] + p[2] == pytest.approx(1.0)
    assert p[2] == pytest.approx(norm.cdf(5 / 12))


def test_metrics_and_calibration():
    d = pd.DataFrame({"margin": [10.0, -4.0, 3.0], "pred_margin": [8.0, -1.0, 1.0], "total": [210.0, 220.0, 230.0],
                      "pred_total": [212.0, 219.0, 225.0], "home_win": [1.0, 0.0, 1.0],
                      "p_home_win": [0.8, 0.3, 0.6]})
    m = B.metrics(d)
    assert m["games"] == 3 and m["margin_mae"] == pytest.approx((2 + 3 + 2) / 3)
    assert m["accuracy"] == 1.0 and m["total_bias"] == pytest.approx((-2 + 1 + 5) / 3)
    cal = B.calibration_table(d["p_home_win"], d["home_win"], bins=5)
    assert cal["games"].sum() == 3


def test_run_fits_sigma_on_tune_only_and_holdout_is_never_read(mcfg, league):
    g = league.games
    res = B.run(mcfg, g)
    assert set(res.predictions["split"]) == {"burn_in", "tune", "validate", "holdout"}
    tune = B.attach_outcomes(res.predictions[res.predictions["split"].eq("tune")], g)
    assert res.sigma == pytest.approx(B.fit_sigma(tune["pred_margin"], tune["margin"], res.sigma_method))
    ev = B.evaluate(res, g)
    # wreck the holdout's outcomes: sigma, predictions before it and the whole evaluation are unchanged
    g2 = g.copy()
    hold = g2["season"].eq("2023-24")
    g2.loc[hold, "home_pts"] = 300
    g2.loc[hold, "margin"] = 200
    g2.loc[hold, "home_win"] = True
    res2 = B.run(mcfg, g2)
    assert res2.sigma == res.sigma
    ev2 = B.evaluate(res2, g2)
    assert ev2["by_split"] == ev["by_split"] and ev2["hca"] == ev["hca"]
    assert "2023-24" not in {r["season"] for r in ev["by_season"]}
    m = ev["by_split"]["validate"]
    assert m["games"] > 300 and 0.45 < m["logloss"] < 0.69 and 0.7 < m["margin_slope"] < 1.4


def test_run_needs_tune_games(mcfg, league):
    mcfg.data["model"]["splits"] = {"tune": ["1999-00"]}
    with pytest.raises(B.NotEnoughData):
        B.run(mcfg, league.games)


def test_tune_uses_only_tune_seasons(mcfg, league, tmp_path):
    g = league.games
    r1 = B.tune(mcfg, g)
    assert len(r1["margin"]) == 4 and len(r1["pace"]) == 2
    assert set(r1["best"]) == {"half_life_days", "prior_games", "pace_half_life_days"}
    g2 = g.copy()
    later = g2["season"].isin(["2022-23", "2023-24"])            # validate + holdout outcomes changed
    g2.loc[later, "away_pts"] = 10
    r2 = B.tune(mcfg, g2)
    assert r2["best"] == r1["best"]
    pd.testing.assert_frame_equal(r1["margin"], r2["margin"])
    p = B.write_tuning_report(r1, tmp_path, B.rating_params(mcfg))
    assert "Stage 1" in p.read_text()


def test_report_and_predictions_written(mcfg, league, tmp_path):
    res = B.run(mcfg, league.games)
    paths = B.write_report(B.evaluate(res, league.games), tmp_path)
    md = paths["md"].read_text()
    assert "Accuracy by split" in md and "Calibration (validate)" in md and "holdout" in md
    p = B.write_predictions(res, tmp_path)
    back = pd.read_parquet(p)
    assert len(back) == len(league.games) and "margin" not in back.columns        # no outcomes stored
