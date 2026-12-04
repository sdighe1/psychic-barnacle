"""Minutes model: predictors from earlier games only, returns from absences, fit on the given seasons."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.features import minutes as M
from src.features.players import appearances
from simleague import simulate, simulate_players


@pytest.fixture(scope="module")
def world():
    lg = simulate(seasons=("2020-21", "2021-22"), days=50, seed=5)
    pg = simulate_players(lg.games, seed=2, p_absent=0.15)
    return lg.games, pg


def _tiny() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Team A plays four games; x plays games 1, 2 and 4 (36, 30, 24 minutes), y plays all four."""
    t0 = pd.Timestamp("2021-01-01 00:00", tz="UTC")
    g = pd.DataFrame({"game_id": ["1", "2", "3", "4"], "season": "2020-21", "status": "final",
                      "tipoff_utc": [t0 + pd.Timedelta(days=d) for d in range(4)],
                      "home_team": "A", "away_team": "B"})
    g["result_available_utc"] = g["tipoff_utc"] + pd.Timedelta(hours=3)
    rows = []
    for gid, xm in zip("1234", (36.0, 30.0, np.nan, 24.0)):
        rows.append({"game_id": gid, "team": "A", "player_id": "x", "minutes": xm, "starter": True})
        rows.append({"game_id": gid, "team": "A", "player_id": "y", "minutes": 20.0, "starter": False})
        rows.append({"game_id": gid, "team": "B", "player_id": "z", "minutes": 30.0, "starter": True})
    pg = pd.DataFrame(rows).assign(season="2020-21")
    return g, pg


def test_predictors_track_returns_and_new_players():
    g, pg = _tiny()
    X = M.predictors(g, pg, appearances(pg), M.MinutesParams(long_half_life_days=float("inf")))
    assert not set(X.columns) & {"minutes", "pts", "starter"}                 # no outcomes
    assert "1" not in set(X["game_id"])                                        # nobody seen before game 1
    x2 = X[(X["game_id"] == "2") & (X["player_id"] == "x")].iloc[0]
    assert (x2["m_long"], x2["last"], x2["returning"], x2["start_rate"]) == (36.0, 36.0, 0.0, 1.0)
    x4 = X[(X["game_id"] == "4") & (X["player_id"] == "x")].iloc[0]
    assert x4["m_long"] == pytest.approx(33.0) and x4["last"] == 30.0
    assert x4["returning"] == 1.0 and x4["log_missed"] == pytest.approx(math.log1p(1.0))
    assert x4["returning_x_m"] == pytest.approx(33.0) and x4["new_team"] == 0.0
    # game 3: x (usual 33-minute starter) is out, so y (bench) has minutes to absorb
    y3 = X[(X["game_id"] == "3") & (X["player_id"] == "y")].iloc[0]
    assert y3["out_x_bench"] > 0 and y3["out_x_start"] == 0.0
    y4 = X[(X["game_id"] == "4") & (X["player_id"] == "y")].iloc[0]
    assert y4["out_x_bench"] == 0.0 and y4["returning"] == 0.0


def test_predictors_use_earlier_results_only(world):
    g, pg = world
    cutoff = g["tipoff_utc"].sort_values().iloc[len(g) // 2]
    fut = set(g.loc[g["result_available_utc"] >= cutoff, "game_id"])
    pg2 = pg.copy()
    m = pg2["game_id"].isin(fut) & pg2["minutes"].gt(0)
    pg2.loc[m, "minutes"] = np.random.default_rng(1).uniform(1, 48, m.sum())    # same appearances
    pg2.loc[m, "starter"] = ~pg2.loc[m, "starter"].astype(bool)
    a = M.predictors(g, pg, appearances(pg))
    b = M.predictors(g, pg2, appearances(pg2))
    early = set(g.loc[g["tipoff_utc"] < cutoff, "game_id"])
    pd.testing.assert_frame_equal(a[a["game_id"].isin(early)].reset_index(drop=True),
                                  b[b["game_id"].isin(early)].reset_index(drop=True))
    assert not a[~a["game_id"].isin(early)].equals(b[~b["game_id"].isin(early)])


def test_fit_beats_recent_average_and_reads_fit_seasons_only(world):
    g, pg = world
    X = M.predictors(g, pg, appearances(pg))
    model = M.fit(X, pg, ["2020-21"])
    assert model.n_train > 1000 and set(model.coef) == {"const", *M.PREDICTORS}
    act = pg[pg["minutes"] > 0][["game_id", "team", "player_id", "minutes"]]
    d = X[X["season"].eq("2021-22")].merge(act, on=["game_id", "team", "player_id"])
    pred = model.predict(d)
    assert ((pred >= 0) & (pred <= 48)).all()
    # teammates out -> more minutes for those who play: the model sees it, the average does not
    assert np.abs(d["minutes"] - pred).mean() < np.abs(d["minutes"] - d["m_long"]).mean()
    # outcomes of other seasons are not read
    pg2 = pg.copy()
    later = pg2["season"].eq("2021-22") & pg2["minutes"].gt(0)
    pg2.loc[later, "minutes"] = 1.0
    assert M.fit(X, pg2, ["2020-21"]).coef == model.coef
    mp = M.as_mapping(X, model)
    k = next(iter(mp))
    assert isinstance(mp[k], dict) and all(0 <= v <= 48 for v in mp[k].values())
    with pytest.raises(ValueError):
        M.MinutesParams.from_config({"bogus": 1})
