"""Source modules: sportsdataverse (sdv) and nba_api normalize to the common schema."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from src.core.rawstore import OfflineCacheMiss, RawStore
from src.core.seasons import Season
from src.ingest import nba_stats, sdv
from src.ingest.schema import GAME_COLUMNS, PLAYER_GAME_COLUMNS, TEAM_GAME_COLUMNS

from conftest import game_spec, sdv_raw, standard_specs

S2425 = Season.parse("2024-25")


# ---------------------------------------------------------------- sdv -------
def test_sdv_normalize_filters_and_maps():
    st = sdv.normalize_season(sdv_raw(standard_specs()), S2425)
    g = st.games.set_index("game_id")
    assert list(st.games.columns) == list(GAME_COLUMNS)
    assert list(st.team_games.columns) == list(TEAM_GAME_COLUMNS)
    assert list(st.player_games.columns) == list(PLAYER_GAME_COLUMNS)
    # preseason, All-Star and postponed are excluded and recorded
    assert {"1008", "1009", "1010"}.isdisjoint(g.index)
    reasons = dict(zip(st.dropped["game_id"], st.dropped["reason"]))
    assert reasons == {"1008": "season_type", "1009": "non_nba_teams", "1010": "status"}
    # ESPN abbreviations -> NBA tricodes
    assert g.loc["1002", ["home_team", "away_team"]].tolist() == ["GSW", "LAL"]
    assert g.loc["1004", "home_team"] == "SAS"
    assert g.loc["1011", "season_type"] == "playoff" and g.loc["1012", "season_type"] == "play_in"
    assert g.loc["1002", "n_ot"] == 1 and g.loc["1001", "n_ot"] == 0
    assert g.loc["1001", "tipoff_utc"] == pd.Timestamp("2024-11-01T23:30Z")
    # scheduled game: no score
    assert g.loc["1013", "status"] == "scheduled" and pd.isna(g.loc["1013", "home_pts"])
    # turnovers use the total (player + team) count
    assert set(st.team_games["tov"]) == {13}


def test_sdv_turnover_fallback_and_player_fields():
    raw = sdv_raw([game_spec(1, "2024-11-01T23:30Z", 2, 18)])
    raw["team_box"].loc[0, "total_turnovers"] = None   # -> turnovers + team_turnovers
    st = sdv.normalize_season(raw, S2425)
    assert sorted(st.team_games["tov"].tolist()) == [13, 13]
    p = st.player_games
    dnp = p[p["did_not_play"]]
    assert len(dnp) == 2 and dnp["minutes"].isna().all()
    assert (dnp["dnp_reason"] == "RIGHT ANKLE SPRAIN").all()
    played = p[~p["did_not_play"]]
    assert played["dnp_reason"].isna().all()            # ESPN's "COACH'S DECISION" noise removed
    assert set(played["plus_minus"].unique()) == {3.0, -2.0}
    assert p["player_id"].str.fullmatch(r"\d+").all()


def test_sdv_download_urls_and_cache(cfg, tmp_path):
    class Http:
        def __init__(self):
            self.urls = []

        def get(self, url):
            self.urls.append(url)

            class R:
                content = b"x"
            return R()

    store = RawStore(tmp_path / "raw")
    http = Http()
    sdv.download(cfg, [S2425], store, http, today=date(2026, 12, 3))
    sdv.download(cfg, [S2425], store, http, today=date(2026, 12, 3))   # cached: no new requests
    assert len(http.urls) == 3
    assert any(u.endswith("espn_nba_team_boxscores/team_box_2025.parquet") for u in http.urls)
    with pytest.raises(OfflineCacheMiss):
        sdv.download(cfg, [Season.parse("2023-24")], store, None, today=date(2026, 12, 3), offline=True)


# ------------------------------------------------------------ nba_api -------
TEAM_HEADERS = ["SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "GAME_ID", "GAME_DATE", "MATCHUP",
                "WL", "MIN", "FGM", "FGA", "FG3M", "FG3A", "FT_PCT", "FTM", "FTA", "OREB", "DREB", "REB",
                "AST", "STL", "BLK", "TOV", "PF", "PTS", "PLUS_MINUS", "VIDEO_AVAILABLE"]
PLAYER_HEADERS = ["SEASON_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME",
                  "GAME_ID", "GAME_DATE", "MATCHUP", "WL", "MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA",
                  "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS", "PLUS_MINUS"]


def _team_row(gid, date_, tid, abbr, matchup, mins, pts):
    vals = dict(SEASON_ID="22024", TEAM_ID=tid, TEAM_ABBREVIATION=abbr, TEAM_NAME=abbr, GAME_ID=gid,
                GAME_DATE=date_, MATCHUP=matchup, WL="W", MIN=mins, FGM=40, FGA=88, FG3M=12, FG3A=35,
                FT_PCT=0.8, FTM=18, FTA=22, OREB=10, DREB=33, REB=43, AST=25, STL=7, BLK=5, TOV=13, PF=19,
                PTS=pts, PLUS_MINUS=0, VIDEO_AVAILABLE=1)
    return [vals[h] for h in TEAM_HEADERS]


def _payload(headers, rows):
    return {"resource": "leaguegamelog", "resultSets": [{"name": "LeagueGameLog", "headers": headers,
                                                         "rowSet": rows}]}


def nba_payloads():
    team = _payload(TEAM_HEADERS, [
        _team_row("0022400001", "2024-11-01", 1610612738, "BOS", "BOS vs. NYK", 240, 112),
        _team_row("0022400001", "2024-11-01", 1610612752, "NYK", "NYK @ BOS", 240, 104),
        _team_row("0022400002", "2024-11-01", 1610612744, "GSW", "GSW vs. LAL", 265, 120),
        _team_row("0022400002", "2024-11-01", 1610612747, "LAL", "LAL @ GSW", 265, 118),
    ])
    prow = dict(SEASON_ID="22024", PLAYER_ID=201939, PLAYER_NAME="Some Guard", TEAM_ID=1610612744,
                TEAM_ABBREVIATION="GSW", TEAM_NAME="GSW", GAME_ID="0022400002", GAME_DATE="2024-11-01",
                MATCHUP="GSW vs. LAL", WL="W", MIN=38, FGM=10, FGA=20, FG3M=5, FG3A=11, FTM=3, FTA=3,
                OREB=0, DREB=5, REB=5, AST=7, STL=1, BLK=0, TOV=3, PF=2, PTS=28, PLUS_MINUS=6)
    player = _payload(PLAYER_HEADERS, [[prow[h] for h in PLAYER_HEADERS]])
    return {("regular", "team"): team, ("regular", "player"): player}


def test_nba_api_normalize():
    st = nba_stats.normalize_season(nba_payloads(), S2425)
    g = st.games.set_index("game_id")
    assert g.loc["0022400001", ["home_team", "away_team"]].tolist() == ["BOS", "NYK"]
    assert g.loc["0022400002", "n_ot"] == 1
    assert not g["tipoff_time_known"].any()
    # date-only: local (ET) midnight placeholder
    assert g.loc["0022400001", "tipoff_utc"] == pd.Timestamp("2024-11-01 00:00", tz="America/New_York")
    assert len(st.team_games) == 4 and set(st.team_games["is_home"]) == {True, False}
    p = st.player_games.iloc[0]
    assert p["player_id"] == "201939" and p["team"] == "GSW" and p["minutes"] == 38.0


def test_nba_api_download_caches_throttles_and_retries(cfg, tmp_path):
    calls, sleeps = [], []
    fail_once = {"n": 0}

    def fetcher(season_label, stype, flag):
        calls.append((season_label, stype, flag))
        if fail_once["n"] == 0:
            fail_once["n"] += 1
            raise ConnectionError("transient")
        return nba_payloads()[("regular", "team" if flag == "T" else "player")]

    store = RawStore(tmp_path / "raw")
    paths = nba_stats.download(cfg, [S2425], store, date(2026, 12, 3), fetcher=fetcher, sleep=sleeps.append)
    assert len(paths) == 6                      # 3 season types x (team, player)
    assert len(calls) == 7                      # one retry
    assert sleeps and min(sleeps) > 0
    n = len(calls)
    nba_stats.download(cfg, [S2425], store, date(2026, 12, 3), fetcher=fetcher, sleep=sleeps.append)
    assert len(calls) == n                      # everything served from cache
    cached = json.loads(store.path_for("nba_stats", nba_stats.raw_name(S2425, "regular", "team")).read_text())
    assert cached["resultSets"][0]["headers"] == TEAM_HEADERS
