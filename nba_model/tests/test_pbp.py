"""Play-by-play -> stints: lineup tracking, period starts, ordering, QA and the per-season cache."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.core.rawstore import RawStore
from src.core.seasons import season_range
from src.ingest import pbp, sdv

H = [f"{i}" for i in range(1, 9)]          # home players 1..8
A = [f"{i}" for i in range(11, 19)]        # away players 11..18


def _ev(rows: list[tuple]) -> pd.DataFrame:
    """Events from ``(period, seq, type, min, sec, home_score, away_score, a1, a2[, points_attempted, made])``."""
    out = []
    for r in rows:
        p, seq, typ, mn, sc, hs, as_, a1, a2, *shot = r
        pa, made = shot if shot else (0, False)
        out.append({"game_id": "g1", "period_number": p, "sequence_number": str(seq), "type_text": typ,
                    "clock_minutes": mn, "clock_seconds": sc, "home_score": hs, "away_score": as_,
                    "athlete_id_1": a1, "athlete_id_2": a2, "athlete_id_3": None, "points_attempted": pa,
                    "scoring_play": made})
    return pd.DataFrame(out)


SIDE = {**{p: "home" for p in H}, **{p: "away" for p in A}}
STARTERS = {"home": H[:5], "away": A[:5]}


def test_stints_split_at_substitutions_and_periods():
    ev = _ev([(1, 1, "Jump Shot", 11, 30, 2, 0, 1, None),
              (1, 2, "Substitution", 6, 0, 2, 0, 6, 1),             # 6 in for 1 at 6:00
              (1, 3, "Jump Shot", 3, 0, 2, 3, 11, None),
              (2, 4, "Jump Shot", 10, 0, 4, 3, 7, None),             # period 2: 7 is on the court
              (2, 5, "Substitution", 9, 0, 4, 3, 2, 7)])
    rows = pd.DataFrame(pbp.parse_game(ev, SIDE, STARTERS, "g1"))
    assert len(rows) == 4
    first, second = rows.iloc[0], rows.iloc[1]
    assert (first["start_s"], first["end_s"], first["home_pts"], first["away_pts"]) == (0, 360, 2, 0)
    assert (second["start_s"], second["end_s"], second["away_pts"]) == (360, 720, 3)
    assert "1" not in set(second[[f"h{i}" for i in range(1, 6)]]) and "6" in set(second[[f"h{i}" for i in range(1, 6)]])
    # period 2 starts with 7 (seen in an event before being subbed out) + 3-6 carried over (2 is subbed in)
    p2 = rows.iloc[2]
    home2 = set(p2[[f"h{i}" for i in range(1, 6)]])
    assert "7" in home2 and len(home2) == 5 and p2["start_s"] == 720 and p2["end_s"] == 900   # 9:00 left = 180 s in
    assert rows["seconds"].sum() == pytest.approx(1440)
    assert rows["home_pts"].sum() == 4 and rows["away_pts"].sum() == 3


def test_events_are_ordered_by_clock_not_sequence():
    # the substitution was logged late (higher sequence number) but happened first
    ev = _ev([(1, 9, "Substitution", 10, 0, 0, 0, 6, 1),
              (1, 2, "Jump Shot", 5, 0, 2, 0, 6, None)])
    rows = pd.DataFrame(pbp.parse_game(ev, SIDE, STARTERS, "g1"))
    assert list(rows["end_s"]) == [120, 720]
    assert rows.iloc[1]["home_pts"] == 2 and rows.iloc[0]["home_pts"] == 0


def test_lost_lineup_drops_the_rest_of_the_period():
    ev = _ev([(1, 1, "Substitution", 10, 0, 0, 0, 7, 8),               # 8 is not on the court
              (1, 2, "Jump Shot", 5, 0, 2, 0, 6, None)])
    rows = pd.DataFrame(pbp.parse_game(ev, SIDE, STARTERS, "g1"))
    assert list(rows["end_s"]) == [120]                                  # only the stint before the error


def test_coach_challenge_and_technicals_do_not_put_players_on_the_court():
    ev = _ev([(1, 1, "Jump Shot", 11, 0, 2, 0, 1, None),
              (2, 2, "Technical Foul", 11, 50, 2, 0, 8, None),           # bench player gets a technical
              (2, 3, "Coach's Challenge (Overturned)", 11, 40, 2, 0, 18, None),
              (2, 4, "Jump Shot", 11, 0, 4, 0, 1, None)])
    rows = pd.DataFrame(pbp.parse_game(ev, SIDE, STARTERS, "g1"))
    p2 = rows[rows["period"].eq(2)].iloc[0]
    assert set(p2[[f"h{i}" for i in range(1, 6)]]) == set(H[:5])
    assert set(p2[[f"a{i}" for i in range(1, 6)]]) == set(A[:5])


def _player_rows() -> pd.DataFrame:
    rows = [{"game_id": "g1", "player_id": p, "is_home": p in H, "starter": p in H[:5] + A[:5],
             "minutes": 12.0 if p in H[:5] + A[:5] else 0.0, "season": "2024-25"} for p in H + A]
    return pd.DataFrame(rows)


def test_build_stints_qa_and_summary():
    ev = _ev([(1, 1, "Jump Shot", 11, 30, 2, 0, 1, None)])
    st, qa = pbp.build_stints(ev, _player_rows())
    assert len(st) == 1 and list(st.columns) == pbp.STINT_COLUMNS
    assert qa.iloc[0]["valid_share"] == 1.0
    # each starter played the whole 12-minute period: minutes match the box exactly
    assert qa.iloc[0]["minutes_mae"] == pytest.approx(0.0)
    s = pbp.qa_summary(qa.assign(season="2024-25"))
    assert s["overall"]["games"] == 1 and s["by_season"]["2024-25"]["valid_share"] == 1.0


def test_shot_counts_follow_the_shooter_and_the_stint():
    ev = _ev([(1, 1, "Jump Shot", 11, 30, 3, 0, 1, None, 3, True),           # home 3 made
              (1, 2, "Free Throw - 1 of 2", 11, 0, 3, 0, 11, None, 1, False),  # away FT missed
              (1, 3, "Free Throw - 2 of 2", 11, 0, 3, 1, 11, None, 1, True),   # away FT made
              (1, 4, "Substitution", 6, 0, 3, 1, 6, 1),
              (1, 5, "Jump Shot", 5, 0, 3, 1, 2, None, 3, False),             # home 3 missed
              (1, 6, "Layup", 4, 0, 5, 1, 2, None, 2, True)])                  # 2-pointers are not counted
    rows = pd.DataFrame(pbp.parse_game(ev, SIDE, STARTERS, "g1"))
    a, b = rows.iloc[0], rows.iloc[1]
    assert (a["h_fg3a"], a["h_fg3m"], a["a_fta"], a["a_ftm"], a["h_fta"]) == (1, 1, 2, 1, 0)
    assert (b["h_fg3a"], b["h_fg3m"], b["a_fta"]) == (1, 0, 0)
    assert rows[["h_fg3a", "a_fta"]].sum().tolist() == [2, 2]


def test_shot_type_read_from_text_when_points_attempted_is_empty():
    ev = _ev([(1, 1, "Jump Shot", 11, 30, 3, 0, 1, None, None, True),
              (1, 2, "Free Throw - 1 of 1", 11, 0, 3, 1, 11, None, None, True),
              (1, 3, "Jump Shot", 10, 0, 3, 1, 2, None, None, False),
              (1, 4, "Rebound", 10, 0, 3, 1, 3, None, None, False)])
    ev["shooting_play"] = [True, True, True, False]
    ev["text"] = ["A makes 25-foot three point jumper", "K makes free throw 1 of 1", "B misses 15-foot jumper",
                  "C defensive rebound"]
    rows = pd.DataFrame(pbp.parse_game(ev, SIDE, STARTERS, "g1"))
    assert rows[["h_fg3a", "h_fg3m", "a_fta", "a_ftm"]].sum().tolist() == [1, 1, 1, 1]
    # threes without "three point" in the text: by points scored, stated distance, or shot location
    ev2 = pd.DataFrame({"text": ["A makes 25-foot step back jumpshot", "B misses 26-foot pullup jump shot",
                                 "C misses running pullup jump shot", "D misses running pullup jump shot",
                                 "E misses 22-foot jumper", "F misses jump shot"],
                        "score_value": [3, 0, 0, 0, 0, 0], "coordinate_x_raw": [25, 25, 25, 48, 25, 25],
                        "coordinate_y_raw": [30, 30, 30, 3, 27, 12]})
    assert pbp._is_three(ev2).tolist() == [True, True, True, True, False, False]


def test_load_stints_caches_per_season(cfg, tmp_path, monkeypatch):
    store = RawStore(cfg.path("raw"))
    season = season_range("2024-25", "2024-25")[0]
    path = store.path_for(sdv.SOURCE, sdv.raw_name(pbp.KIND, season))
    path.parent.mkdir(parents=True, exist_ok=True)
    ev = _ev([(1, 1, "Jump Shot", 11, 30, 2, 0, 1, None)])
    ev.to_parquet(path, index=False)
    calls = []
    real = pbp.build_stints
    monkeypatch.setattr(pbp, "build_stints", lambda e, p: calls.append(1) or real(e, p))
    cache = tmp_path / "cache"
    st1, _ = pbp.load_stints(cfg, [season], store, _player_rows(), cache_dir=cache)
    st2, _ = pbp.load_stints(cfg, [season], store, _player_rows(), cache_dir=cache)
    assert len(calls) == 1 and st1.equals(st2)
    pr = _player_rows()
    pr.loc[0, "minutes"] = 30.0                                          # player rows changed: rebuilt
    pbp.load_stints(cfg, [season], store, pr, cache_dir=cache)
    assert len(calls) == 2


def test_offline_download_skips_missing_seasons(cfg):
    store = RawStore(cfg.path("raw"))
    seasons = season_range("2024-25", "2024-25")
    assert pbp.download(cfg, seasons, store, None, date(2025, 1, 1), offline=True) == {}
