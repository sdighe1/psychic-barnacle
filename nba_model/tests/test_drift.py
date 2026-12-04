"""Recent totals bias: earlier results only, regular season only, shrunk toward zero."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.drift import DriftParams, recent_total_bias
from simleague import simulate


@pytest.fixture(scope="module")
def games():
    g = simulate(seasons=("2020-21", "2021-22"), days=40, seed=3).games
    g["season_type"] = "regular"
    g.loc[g.index[-30:], "season_type"] = "playoff"
    return g


def _pred(g: pd.DataFrame, total: float = 220.0) -> pd.DataFrame:
    return g[["game_id"]].assign(pred_total=total)


def test_constant_error_is_shrunk_and_first_game_is_zero(games):
    g = games.assign(home_pts=115, away_pts=115)                   # always 10 above the prediction
    f = recent_total_bias(g, _pred(g), DriftParams(half_life_days=7.0, prior_games=20.0))
    f = f.set_index("game_id").loc[g.sort_values("tipoff_utc")["game_id"], "total_bias_recent"]
    assert f.iloc[0] == 0.0
    # steady state: ~7 games a day x 10.1 days of weight = 71 games vs a prior of 20 -> 10 x 71 / 91 = 7.8
    assert ((f >= 0) & (f < 10)).all() and 7.0 < f.iloc[200] < 7.9
    # more prior games: shrunk harder
    f2 = recent_total_bias(g, _pred(g), DriftParams(half_life_days=7.0, prior_games=200.0)).set_index("game_id")
    pos = f[f > 0].index                                             # before any result is public both are 0
    assert len(pos) > 400 and (f2.loc[pos, "total_bias_recent"] < f.loc[pos]).all()


def test_uses_earlier_regular_season_results_only(games):
    base = recent_total_bias(games, _pred(games)).set_index("game_id")["total_bias_recent"]
    cutoff = games["tipoff_utc"].sort_values().iloc[300]
    g2 = games.copy()
    fut = g2["result_available_utc"] >= cutoff
    g2.loc[fut, "home_pts"] = 300
    after = recent_total_bias(g2, _pred(g2)).set_index("game_id")["total_bias_recent"]
    early = games.loc[games["tipoff_utc"] < cutoff, "game_id"]
    pd.testing.assert_series_equal(base.loc[early], after.loc[early])
    assert not np.allclose(base.drop(early), after.drop(early))
    # the outcome column the model is fitted on is not read; playoff scores are not either
    g3 = games.copy()
    g3["total"] = 0
    g3.loc[g3["season_type"].eq("playoff"), "home_pts"] = 300
    pd.testing.assert_series_equal(base, recent_total_bias(g3, _pred(g3)).set_index("game_id")["total_bias_recent"])
