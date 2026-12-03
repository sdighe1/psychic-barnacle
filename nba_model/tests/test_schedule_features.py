"""Rest and travel features (schedule only) and the venue reference table."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.core.asof import Tables
from src.core.leakcheck import assert_no_lookahead
from src.core.venues import CITIES, HOME_CITY, haversine_km, utc_offset_hours, venue_city
from src.features.schedule import ScheduleParams, game_context, rest_travel
from src.features.ratings import TEAM_CODES


def _g(gid, day, hour, home, away, city):
    tip = pd.Timestamp(f"2025-{day} {hour}:00", tz="UTC")
    return {"game_id": gid, "tipoff_utc": tip, "game_date": (tip - pd.Timedelta(hours=5)).date(),
            "home_team": home, "away_team": away, "venue_city": city, "status": "final",
            "result_available_utc": tip + pd.Timedelta(hours=4), "home_pts": 100, "away_pts": 90,
            "season": "2025-26"}


GAMES = pd.DataFrame([
    _g("1", "11-01", "23", "BOS", "LAL", "Boston"),
    _g("2", "11-02", "23", "NYK", "LAL", "New York"),          # LAL: road back-to-back, short hop
    _g("3", "11-03", "23", "BOS", "MIA", "Boston"),            # BOS: 1 day rest
    _g("4", "11-05", "03", "LAL", "BOS", "Los Angeles"),        # 11-04 ET. LAL: 3rd in 4 nights; BOS: b2b + flight west
    _g("5", "11-15", "23", "LAL", "MIA", None),                 # unknown city -> LAL's home city; long gap
])


def test_venue_table_covers_every_home_city():
    assert set(HOME_CITY) == set(TEAM_CODES)
    assert all(c in CITIES for c in HOME_CITY.values())
    assert venue_city(None, "LAL") == "Los Angeles" and venue_city("Paris", "SAS") == "Paris"
    assert haversine_km(CITIES["Boston"], CITIES["Los Angeles"]) == pytest.approx(4180, rel=0.02)
    jan, jul = pd.Timestamp("2025-01-15", tz="UTC"), pd.Timestamp("2025-07-15", tz="UTC")
    assert utc_offset_hours(CITIES["Phoenix"], jan) == -7 and utc_offset_hours(CITIES["Phoenix"], jul) == -7
    assert utc_offset_hours(CITIES["Boston"], jan) == -5 and utc_offset_hours(CITIES["Boston"], jul) == -4


def test_rest_b2b_and_travel():
    f = rest_travel(GAMES, ScheduleParams(rest_cap=3, travel_window_days=3)).set_index("game_id")
    assert f.loc["1", "rest_home"] == 3 and f.loc["1", "b2b_away"] == 0           # first game: fully rested
    assert f.loc["2", "b2b_away"] == 1 and f.loc["2", "rest_away"] == 0
    assert f.loc["2", "travel_km_away"] == pytest.approx(haversine_km(CITIES["Boston"], CITIES["New York"]))
    assert f.loc["3", "rest_home"] == 1 and f.loc["3", "b2b_home"] == 0
    assert f.loc["4", "three_in_four_home"] == 1 and f.loc["4", "b2b_away"] == 1
    assert f.loc["4", "tz_west_away"] == 3 and f.loc["4", "tz_east_away"] == 0
    assert f.loc["4", "tz_west_home"] == 3                                           # LAL flew home from NY
    assert f.loc["5", "rest_home"] == 3 and f.loc["5", "travel_km_home"] == 0       # 11 days later: no trip effect


def test_schedule_features_have_no_lookahead():
    tbl = Tables(GAMES, pd.DataFrame({"result_available_utc": pd.Series(dtype="datetime64[ns, UTC]")}),
                 pd.DataFrame({"result_available_utc": pd.Series(dtype="datetime64[ns, UTC]")}))

    def feature(view):
        return rest_travel(view.schedule()).set_index("game_id").sort_index()

    assert_no_lookahead(feature, tbl, [GAMES["tipoff_utc"].iloc[i] for i in (1, 3)])
    # the masked as-of schedule gives the same features as the full table
    pd.testing.assert_frame_equal(rest_travel(tbl.at(GAMES["tipoff_utc"].iloc[0]).schedule()), rest_travel(GAMES))


def test_game_context_flags():
    g = pd.DataFrame([
        {"game_id": "a", "home_team": "DEN", "venue_city": "Denver", "neutral_site": False, "season_type": "regular"},
        {"game_id": "b", "home_team": "UTA", "venue_city": None, "neutral_site": False, "season_type": "playoff"},
        {"game_id": "c", "home_team": "BOS", "venue_city": "Denver", "neutral_site": False, "season_type": "play_in"},
        {"game_id": "d", "home_team": "SAS", "venue_city": "Mexico City", "neutral_site": True,
         "season_type": "regular"},
        {"game_id": "e", "home_team": "DEN", "venue_city": "Las Vegas", "neutral_site": True,
         "season_type": "regular"},
    ])
    c = game_context(g).set_index("game_id")
    assert c["altitude_home"].tolist() == [1, 1, 0, 0, 0]     # own high arena only; not neutral Mexico City
    assert c["postseason"].tolist() == [0, 1, 1, 0, 0]
