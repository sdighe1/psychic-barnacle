"""Shooting-luck features: league rates from public results only, and no lookahead in the shifts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import shot_luck as S
from src.features.ratings import RatingParams, pregame_predictions

from simleague import simulate, simulate_team_box


def _tg(rows):
    t0 = pd.Timestamp("2025-01-01", tz="UTC")
    return pd.DataFrame([{"game_id": gid, "team": team, "season": season,
                          "result_available_utc": t0 + pd.Timedelta(days=day),
                          "fg3m": m3, "fg3a": a3, "ftm": mf, "fta": af}
                         for gid, team, season, day, m3, a3, mf, af in rows])


def test_luck_points_use_league_rates_to_date():
    p = S.ShotLuckParams(prior_attempts=100, initial_fg3_pct=0.35, initial_ft_pct=0.80)
    tg = _tg([("1", "BOS", "2024-25", 0, 20, 40, 16, 20),     # hot from 3
              ("2", "NYK", "2024-25", 1, 10, 40, 14, 20),
              ("3", "BOS", "2025-26", 2, 12, 40, np.nan, np.nan)])
    lk = S.luck_points(tg, p).set_index("game_id")
    p3 = (20 + 100 * 0.35) / (40 + 100)                      # season to date includes the game itself
    pft = (16 + 100 * 0.80) / (20 + 100)
    assert lk.loc["1", "luck_pts"] == pytest.approx(3 * (20 - 40 * p3) + (16 - 20 * pft))
    # the next season starts from last season's final league rate (30/80 from 3); an incomplete box
    # score adds nothing to the league rate
    assert lk.loc["3", "p3"] == pytest.approx(30 / 80)
    assert lk.loc["3", "luck_pts"] == 0.0                     # incomplete box score -> no correction
    # a later game never changes an earlier game's luck
    later = tg.copy()
    later.loc[later["game_id"].eq("2"), "fg3m"] = 40
    assert S.luck_points(later, p).set_index("game_id").loc["1", "luck_pts"] == lk.loc["1", "luck_pts"]


@pytest.fixture(scope="module")
def lg():
    league = simulate(seasons=("2020-21",), days=60, seed=3)
    return league.games, simulate_team_box(league.games, seed=4)


def test_hot_shooting_lowers_the_luck_adjusted_rating(lg):
    g, tg = lg
    hot = tg.copy()
    hot.loc[hot["team"].eq("BOS"), "fg3m"] += 4               # 12 points of 3-point luck per game
    params = RatingParams()
    base = pregame_predictions(g, params)
    f = S.shot_luck_features(g, hot, params, base).merge(g[["game_id", "home_team", "away_team"]], on="game_id")
    late = f.iloc[len(f) // 2:]
    assert (late.loc[late["home_team"].eq("BOS"), "luck_off_shift"] < -1).all()
    assert (late.loc[late["away_team"].eq("BOS"), "luck_off_shift"] > 1).all()
    np.testing.assert_allclose(f["luck_margin_shift"], f["luck_off_shift"] + f["luck_def_shift"])


def test_shot_luck_features_have_no_lookahead(lg):
    """Scrambling every score and box score from a cut-off on leaves earlier features unchanged."""
    g, tg = lg
    params = RatingParams()
    base = pregame_predictions(g, params)
    f = S.shot_luck_features(g, tg, params, base).set_index("game_id")
    cut = g["tipoff_utc"].iloc[len(g) // 2]
    rng = np.random.default_rng(0)
    g2, tg2 = g.copy(), tg.copy()
    after = g2["tipoff_utc"] >= cut
    g2.loc[after, "home_pts"] = rng.integers(60, 160, after.sum())
    late_ids = set(g2.loc[after, "game_id"])
    m = tg2["game_id"].isin(late_ids)
    tg2.loc[m, "fg3m"] = rng.integers(0, 30, m.sum()).astype(float)
    tg2.loc[m, "ftm"] = rng.integers(0, 30, m.sum()).astype(float)
    f2 = S.shot_luck_features(g2, tg2, params, pregame_predictions(g2, params)).set_index("game_id")
    early = g.loc[~after, "game_id"]
    pd.testing.assert_frame_equal(f.loc[early], f2.loc[early])
    assert not f.loc[list(late_ids)].equals(f2.loc[list(late_ids)])     # the scramble did reach later games
