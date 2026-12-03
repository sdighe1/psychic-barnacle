"""No-lookahead guarantees: the as-of view and the leak checker."""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.asof import Tables
from src.core.leakcheck import LookaheadError, assert_no_lookahead, scramble_future
from src.core.seasons import Season
from src.ingest import sdv, tables

from conftest import game_spec, sdv_raw


def _season_specs() -> list[dict]:
    """~3 weeks of games for 4 teams, one or two per night, some same-day."""
    teams = [2, 18, 9, 13]
    specs, gid = [], 1
    for day in range(21):
        a, b = teams[day % 4], teams[(day + 1) % 4]
        specs.append(game_spec(gid, f"2024-11-{day + 1:02d}T23:30Z", a, b,
                               100 + (gid * 7) % 25, 95 + (gid * 11) % 25))
        gid += 1
        if day % 3 == 0:                                       # afternoon + evening same day
            c, d = teams[(day + 2) % 4], teams[(day + 3) % 4]
            specs.append(game_spec(gid, f"2024-11-{day + 1:02d}T18:00Z", c, d, 104, 99))
            gid += 1
    specs.append(game_spec(gid, "2024-12-01T23:30Z", 2, 9, None, None, status="STATUS_SCHEDULED"))
    return specs


@pytest.fixture
def tbl(cfg) -> Tables:
    pt = tables.build_tables(sdv.normalize_season(sdv_raw(_season_specs()), Season.parse("2024-25")), cfg)
    return Tables(pt.games, pt.team_games, pt.player_games)


def test_game_is_never_visible_at_its_own_tipoff(tbl):
    for _, game in tbl.games.iterrows():
        v = tbl.at(game["tipoff_utc"])
        assert game["game_id"] not in set(v.results()["game_id"])
        assert game["game_id"] not in set(v.team_games()["game_id"])
        assert game["game_id"] not in set(v.player_games()["game_id"])


def test_boundary_is_strict(tbl):
    g = tbl.games.iloc[0]
    ra = g["result_available_utc"]
    assert g["game_id"] not in set(tbl.at(ra).results()["game_id"])
    assert g["game_id"] in set(tbl.at(ra + pd.Timedelta(seconds=1)).results()["game_id"])


def test_same_day_earlier_game_visible_only_after_delay(tbl):
    g = tbl.games.set_index("game_id")
    aft, eve = g.loc["2"], g.loc["1"]                 # day 1: 18:00Z and 23:30Z
    assert aft["tipoff_utc"] < eve["tipoff_utc"]
    # 18:00Z + 4h delay = 22:00Z < 23:30Z -> the afternoon result is known at evening tip-off
    assert "2" in set(tbl.at(eve["tipoff_utc"]).results()["game_id"])


def test_schedule_masks_postgame_columns(tbl):
    t = pd.Timestamp("2024-11-10T12:00Z")
    s = tbl.at(t).schedule().set_index("game_id")
    future = s[s["tipoff_utc"] > t]
    past = s[s["result_available_utc"] < t]
    assert future[["home_pts", "away_pts", "margin", "possessions", "home_win"]].isna().all().all()
    assert (future["status"] == "scheduled").all()
    assert future["home_team"].notna().all() and future["tipoff_utc"].notna().all()  # pre-game info kept
    assert past["home_pts"].notna().all()
    up = tbl.at(t).upcoming(until="2024-11-12T12:00Z")
    assert len(up) >= 1 and (up["tipoff_utc"] >= t).all()


def test_naive_timestamps_rejected(tbl):
    with pytest.raises(ValueError):
        tbl.at(pd.Timestamp("2024-11-10 12:00"))


def test_scramble_only_touches_future(tbl):
    t = pd.Timestamp("2024-11-10T12:00Z")
    sc = scramble_future(tbl, t, seed=3)
    past = tbl.games["result_available_utc"] < t
    pd.testing.assert_frame_equal(sc.games[past], tbl.games[past])
    assert not sc.games.loc[~past, "home_pts"].equals(tbl.games.loc[~past, "home_pts"])


AS_OF = [pd.Timestamp(f"2024-11-{d:02d}T20:00Z") for d in (3, 8, 14, 20)]


def avg_points_by_team(view) -> pd.Series:
    """A clean feature: season-to-date points per game, from the as-of view only."""
    tg = view.team_games()
    return tg.groupby("team")["pts"].mean().sort_index()


def minutes_share(view) -> pd.Series:
    """A clean player feature: total minutes per player to date."""
    pg = view.player_games()
    return pg.groupby("player_id")["minutes"].sum().sort_index()


def schedule_based(view) -> pd.Series:
    """Clean: uses schedule() which masks future scores."""
    s = view.schedule()
    return s.groupby("home_team")["home_pts"].mean().sort_index()


def leaky_full_table(view) -> pd.Series:
    """LEAKY on purpose: bypasses the view and reads all results."""
    g = view._t.games
    return g.groupby("home_team")["home_pts"].mean().sort_index()


def leaky_includes_today(view) -> pd.Series:
    """LEAKY on purpose: uses tip-off instead of result availability to filter."""
    tg = view._t.team_games
    return tg[tg["tipoff_utc"] <= view.as_of + pd.Timedelta(hours=6)].groupby("team")["pts"].mean().sort_index()


@pytest.mark.parametrize("fn", [avg_points_by_team, minutes_share, schedule_based])
def test_leakcheck_passes_clean_features(tbl, fn):
    assert_no_lookahead(fn, tbl, AS_OF)


@pytest.mark.parametrize("fn", [leaky_full_table, leaky_includes_today])
def test_leakcheck_catches_leaky_features(tbl, fn):
    with pytest.raises(LookaheadError):
        assert_no_lookahead(fn, tbl, AS_OF)
