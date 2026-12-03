"""Processed-table enrichment: flags, venues, possessions, as-of timestamps, cleaning."""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.seasons import Season
from src.ingest import nba_stats, sdv, tables
from src.ingest.tables import CUP_FINAL_PATTERN, IntegrityError, possessions_estimate, result_available

from conftest import game_spec, sdv_raw, standard_specs
from test_ingest_sources import nba_payloads

S2425 = Season.parse("2024-25")


@pytest.fixture
def built(cfg):
    return tables.build_tables(sdv.normalize_season(sdv_raw(standard_specs()), S2425), cfg)


def test_possessions_formula():
    s = possessions_estimate(pd.Series([88]), pd.Series([10]), pd.Series([13]), pd.Series([22]))
    assert s.iloc[0] == pytest.approx(88 - 10 + 13 + 0.44 * 22)


def test_result_available_known_and_unknown_times():
    tip = pd.Series(pd.to_datetime(["2024-11-01T23:30Z", "2024-11-01T16:00Z"], utc=True))
    known = pd.Series([True, False])
    ra = result_available(tip, known, 4, "America/New_York")
    assert ra.iloc[0] == pd.Timestamp("2024-11-02T03:30Z")
    assert ra.iloc[1] == pd.Timestamp("2024-11-02 03:00", tz="America/New_York")


@pytest.mark.parametrize("note,expected", [
    ("NBA Cup Championship", True), ("NBA In-Season Tournament Championship", True),
    ("NBA Cup Final", True), ("NBA Cup - Quarterfinals", False), ("NBA Cup - Semifinals", False),
    ("NBA Paris Game", False), ("", False),
])
def test_cup_final_pattern(note, expected):
    assert bool(pd.Series([note]).str.contains(CUP_FINAL_PATTERN, regex=True).iloc[0]) is expected


def test_game_level_enrichment(built):
    g = built.games.set_index("game_id")
    assert {"1008", "1009", "1010"}.isdisjoint(g.index)
    assert (g["season_flag"] == "normal").all()
    assert g.loc["1001", "game_key"] == "2024-11-01_NYK@BOS"
    assert g.loc["1002", "game_date"].isoformat() == "2024-11-01"      # 02:30Z = 22:30 ET previous day
    assert g.loc["1001", "margin"] == 8 and g.loc["1001", "total"] == 216 and bool(g.loc["1001", "home_win"])
    assert g.loc["1002", "game_minutes"] == 53
    poss = 88 - 10 + 13 + 0.44 * 22
    assert g.loc["1001", "possessions"] == pytest.approx(poss)
    assert g.loc["1002", "pace"] == pytest.approx(poss * 48 / 53)
    assert (g["result_available_utc"] > g["tipoff_utc"]).all()
    assert pd.isna(g.loc["1013", "home_win"]) and not g.loc["1013", "has_team_box"]
    assert bool(g.loc["1006", "is_cup_final"]) and not bool(g.loc["1007", "is_cup_final"])


def test_venue_classification(built):
    g = built.games.set_index("game_id")
    assert g.loc["1001", "venue_type"] == "home"
    assert g.loc["1004", "venue_type"] == "alt_home"     # Spurs in Austin: same state
    assert g.loc["1006", "venue_type"] == "neutral"      # source-flagged neutral
    assert g.loc["1007", "venue_type"] == "neutral"      # BOS "home" in Las Vegas, not source-flagged
    assert g["neutral_site"].sum() == 2


def test_bubble_games_are_neutral(cfg):
    specs = [game_spec(1, "2020-03-01T00:00Z", 13, 2), game_spec(2, "2020-03-03T00:00Z", 13, 9),
             game_spec(3, "2020-08-01T00:00Z", 13, 2,
                       venue=("vWDW", "ESPN Wide World of Sports", "Lake Buena Vista", "FL"))]
    pt = tables.build_tables(sdv.normalize_season(sdv_raw(specs), Season.parse("2019-20")), cfg)
    g = pt.games.set_index("game_id")
    assert g.loc["3", "season_flag"] == "bubble" and g.loc["3", "neutral_site"]
    assert g.loc["1", "season_flag"] == "normal" and not g.loc["1", "neutral_site"]


def test_team_and_player_tables(built):
    tg = built.team_games
    assert len(tg) == 2 * built.games["has_team_box"].sum()
    row = tg[(tg["game_id"] == "1001") & (tg["team"] == "BOS")].iloc[0]
    assert row["opp_pts"] == 104 and row["opponent"] == "NYK" and row["is_home"]
    pg = built.player_games
    assert {"tipoff_utc", "result_available_utc", "is_home", "opponent", "played"} <= set(pg.columns)
    assert not pg.loc[pg["did_not_play"], "played"].any()
    mins = pg[pg["game_id"] == "1002"].groupby("team")["minutes"].sum()
    assert (mins == 265).all()


def test_cleaning_rules(cfg):
    raw = sdv_raw([game_spec(1, "2024-11-01T23:30Z", 2, 18), game_spec(2, "2024-11-03T23:30Z", 9, 13)])
    pb = raw["player_box"]
    pb.loc[pb.index[0], "athlete_id"] = None                     # placeholder row without id
    gsw = (pb["game_id"] == 2) & (pb["team_id"] == 9) & ~pb["did_not_play"]
    pb.loc[gsw, ["minutes"]] = None                              # zero-filled box score for one team
    pb.loc[gsw, ["points", "field_goals_attempted"]] = 0.0
    pt = tables.build_tables(sdv.normalize_season(raw, S2425), cfg)
    assert pt.cleaning == {"player_rows_without_id_dropped": 1, "player_rows_zero_filled_stats_nulled": 10}
    pg = pt.player_games
    bad = pg[(pg["game_id"] == "2") & (pg["team"] == "GSW") & ~pg["did_not_play"]]
    assert (~bad["stats_available"]).all() and bad["pts"].isna().all() and bad["played"].isna().all()
    g = pt.games.set_index("game_id")
    assert g.loc["1", "has_player_box"] and not g.loc["2", "has_player_box"]


def test_integrity_error_on_duplicates(cfg):
    st = sdv.normalize_season(sdv_raw([game_spec(1, "2024-11-01T23:30Z", 2, 18)]), S2425)
    st.games = pd.concat([st.games, st.games], ignore_index=True)
    with pytest.raises(IntegrityError):
        tables.build_tables(st, cfg)


def test_date_only_source_gets_safe_timestamps(cfg):
    pt = tables.build_tables(nba_stats.normalize_season(nba_payloads(), S2425), cfg)
    g = pt.games
    et = g["tipoff_utc"].dt.tz_convert("America/New_York")
    assert (et.dt.hour == 12).all() and (g["game_date"].astype(str) == "2024-11-01").all()
    # results of same-day games become public only the next morning
    assert (g["result_available_utc"] == pd.Timestamp("2024-11-02 03:00", tz="America/New_York")).all()
    assert (g["venue_type"] == "home").all()
