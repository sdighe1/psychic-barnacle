"""Missing-player features: who is missing, weighted by value from earlier games only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.asof import Tables
from src.core.leakcheck import assert_no_lookahead
from src.features import players as P

from simleague import simulate, simulate_players


@pytest.fixture(scope="module")
def lg():
    league = simulate(seasons=("2020-21",), days=40, seed=21)
    return league.games, simulate_players(league.games, seed=1)


def test_game_score():
    row = pd.DataFrame([{"pts": 20, "fgm": 8, "fga": 15, "fta": 4, "ftm": 3, "oreb": 2, "dreb": 5, "stl": 1,
                         "ast": 4, "blk": 1, "pf": 2, "tov": 3}])
    assert P.game_score(row).iloc[0] == pytest.approx(20 + 3.2 - 10.5 - 0.4 + 1.4 + 1.5 + 1 + 2.8 + 0.7 - 0.8 - 3)


def test_appearances_only_counts_minutes(lg):
    g, pg = lg
    ap = P.appearances(pg)
    gid = g["game_id"].iloc[0]
    team = g["home_team"].iloc[0]
    rows = pg[(pg["game_id"] == gid) & (pg["team"] == team)]
    assert ap[gid][team] == frozenset(rows.loc[rows["minutes"].fillna(0) > 0, "player_id"])


def test_missing_star_counts_and_returning_star_counts_negative(lg):
    g, pg = lg
    team = "BOS"
    star = f"{team}_0"
    ap = P.appearances(pg)
    gids = g.loc[(g["home_team"] == team) | (g["away_team"] == team), "game_id"].tolist()
    target = gids[15]
    side = "home" if g.set_index("game_id").loc[target, "home_team"] == team else "away"
    with_star = {**ap, target: {**ap[target], team: ap[target][team] | {star}}}
    without = {**ap, target: {**ap[target], team: ap[target][team] - {star}}}
    fa = P.missing_player_features(g, pg, with_star, game_ids={target}).iloc[0]
    fb = P.missing_player_features(g, pg, without, game_ids={target}).iloc[0]
    assert fb[f"miss_min_{side}"] - fa[f"miss_min_{side}"] == pytest.approx(36 * 240 / 240, rel=0.25)
    assert fb[f"n_missing_{side}"] >= fa[f"n_missing_{side}"] + 1
    # a scheduled game with no availability info gets NaN
    sched = P.missing_player_features(g, pg, {}, game_ids={target}).iloc[0]
    assert np.isnan(sched["miss_min_home"])


def test_only_the_appearance_of_the_game_itself_is_used(lg):
    """Scrambling everything at/after tip-off (incl. the game's own stats) changes nothing; appearances are separate."""
    g, pg = lg
    i = 200
    gid, tip = g["game_id"].iloc[i], g["tipoff_utc"].iloc[i]
    ap = P.appearances(pg)
    pg = pg.assign(stats_available=True)
    tbl = Tables(g, pd.DataFrame({"game_id": pd.Series(dtype="string"),
                                  "result_available_utc": pd.Series(dtype="datetime64[ns, UTC]")}), pg)

    def feature(view):
        known = view.results()
        target = view.schedule().loc[lambda d: d["game_id"].eq(gid)]
        games = pd.concat([known, target], ignore_index=True)
        return P.missing_player_features(games, view.player_games(), {gid: ap[gid]}, game_ids={gid})

    assert_no_lookahead(feature, tbl, [tip])
    # and the bulk computation agrees with the as-of one
    bulk = P.missing_player_features(g, pg, ap, game_ids={gid}).reset_index(drop=True)
    pd.testing.assert_frame_equal(bulk, feature(tbl.at(tip)).reset_index(drop=True))
