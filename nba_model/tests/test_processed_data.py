"""Invariants on the real processed tables (skipped until `python -m src.build` has run)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.core.asof import Tables
from src.core.config import load_config
from src.core.seasons import Season
from src.core.teams import TRICODES

PROC = load_config().path("processed")
pytestmark = pytest.mark.skipif(not (PROC / "games.parquet").exists(), reason="processed data not built")


@pytest.fixture(scope="module")
def data():
    return {n: pd.read_parquet(PROC / f"{n}.parquet") for n in ("games", "team_games", "player_games")}


def test_keys_and_teams(data):
    g = data["games"]
    assert g["game_id"].is_unique
    assert g["home_team"].isin(TRICODES).all() and g["away_team"].isin(TRICODES).all()
    assert not data["team_games"].duplicated(["game_id", "team"]).any()
    assert not data["player_games"].duplicated(["game_id", "player_id"]).any()


def test_timestamps(data):
    g = data["games"]
    assert (g["result_available_utc"] > g["tipoff_utc"]).all()
    for t in ("team_games", "player_games"):
        merged = data[t][["game_id", "result_available_utc"]].merge(
            g[["game_id", "result_available_utc"]], on="game_id", suffixes=("", "_g"))
        assert (merged["result_available_utc"] == merged["result_available_utc_g"]).all()


def test_completed_regular_seasons_complete(data):
    cfg = load_config()
    exp = cfg["quality"]["expected_regular_season_games"]
    g = data["games"]
    reg = g[g["status"].eq("final") & g["season_type"].eq("regular") & ~g["is_cup_final"]]
    for season, n in reg.groupby("season").size().items():
        if not Season.parse(season).is_open(date.today()):
            assert n == int(exp.get(season, exp["default"])), season


def test_box_scores_plausible(data):
    g = data["games"]
    f = g[g["status"].eq("final") & g["has_team_box"]]
    assert f["pace"].between(80, 130).all()
    tg = data["team_games"]
    assert (tg.groupby("game_id").size() == 2).all()


def test_no_game_visible_at_tipoff_sample(data):
    t = Tables(data["games"], data["team_games"], data["player_games"])
    sample = data["games"][data["games"]["status"].eq("final")].sample(25, random_state=0)
    for _, game in sample.iterrows():
        v = t.at(game["tipoff_utc"])
        assert game["game_id"] not in set(v.results()["game_id"])
        assert game["game_id"] not in set(v.player_games()["game_id"])
