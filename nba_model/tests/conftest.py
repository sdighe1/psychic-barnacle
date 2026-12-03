"""Shared fixtures: tiny synthetic raw files that mimic each source (no network)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import Config, load_config  # noqa: E402

# ESPN ids: 2 BOS, 18 NY(K), 9 GS(W), 13 LAL, 24 SA(S), 6 DAL
VENUES = {
    2: ("v2", "TD Garden", "Boston", "MA"),
    18: ("v18", "Madison Square Garden", "New York", "NY"),
    9: ("v9", "Chase Center", "San Francisco", "CA"),
    13: ("v13", "Crypto.com Arena", "Los Angeles", "CA"),
    24: ("v24", "Frost Bank Center", "San Antonio", "TX"),
    6: ("v6", "American Airlines Center", "Dallas", "TX"),
}


def game_spec(
    game_id: int,
    when_utc: str,
    home: int,
    away: int,
    home_score: int | None = 110,
    away_score: int | None = 100,
    status: str = "STATUS_FINAL",
    season_type: int = 2,
    period: int = 4,
    venue: tuple[str, str, str, str] | None = None,
    neutral: bool = False,
    notes: str = "",
    time_valid: bool = True,
) -> dict[str, Any]:
    """One synthetic ESPN schedule row (only the columns the normalizer reads)."""
    v = venue or VENUES.get(home, (f"v{home}", f"Arena {home}", f"City {home}", "ZZ"))
    return {
        "game_id": game_id, "season_type": season_type, "home_id": str(home), "away_id": str(away),
        "home_abbreviation": f"H{home}", "away_abbreviation": f"A{away}", "notes_headline": notes,
        "status_type_name": status, "date": when_utc, "game_date_time": pd.Timestamp(when_utc),
        "status_period": float(period), "time_valid": time_valid,
        "home_score": None if home_score is None else str(home_score),
        "away_score": None if away_score is None else str(away_score),
        "venue_id": v[0], "venue_full_name": v[1], "venue_address_city": v[2], "venue_address_state": v[3],
        "neutral_site": neutral, "attendance": 18000.0,
    }


def _team_box_rows(g: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for side, tid, oid, score in (("home", g["home_id"], g["away_id"], g["home_score"]),
                                  ("away", g["away_id"], g["home_id"], g["away_score"])):
        rows.append({
            "game_id": g["game_id"], "team_id": int(tid), "opponent_team_id": int(oid),
            "team_home_away": side, "team_score": int(score),
            "field_goals_made": 40, "field_goals_attempted": 88,
            "three_point_field_goals_made": 12, "three_point_field_goals_attempted": 35,
            "free_throws_made": 18, "free_throws_attempted": 22,
            "offensive_rebounds": 10, "defensive_rebounds": 33, "assists": 25, "steals": 7,
            "blocks": 5, "total_turnovers": 13.0, "turnovers": 12, "team_turnovers": 1.0, "fouls": 19,
        })
    return rows


def _player_rows(g: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    n_ot = int(g["status_period"]) - 4
    for tid, score in ((g["home_id"], g["home_score"]), (g["away_id"], g["away_score"])):
        tid = int(tid)
        total_min = 240 + 25 * n_ot
        mins = [36] * 5 + [12] * 5
        mins[0] += total_min - 240
        pts = [int(score) // 10] * 10
        pts[0] += int(score) - sum(pts)
        for i in range(10):
            rows.append({
                "game_id": g["game_id"], "team_id": tid, "athlete_id": float(tid * 100 + i),
                "athlete_display_name": f"P{tid}_{i}", "starter": i < 5, "did_not_play": False,
                "reason": "COACH'S DECISION", "minutes": float(mins[i]), "points": float(pts[i]),
                "field_goals_made": 4.0, "field_goals_attempted": 9.0,
                "three_point_field_goals_made": 1.0, "three_point_field_goals_attempted": 3.0,
                "free_throws_made": 2.0, "free_throws_attempted": 2.0, "offensive_rebounds": 1.0,
                "defensive_rebounds": 3.0, "assists": 2.0, "steals": 1.0, "blocks": 0.0,
                "turnovers": 1.0, "fouls": 2.0, "plus_minus": "+3" if i % 2 else "-2",
            })
        rows.append({
            "game_id": g["game_id"], "team_id": tid, "athlete_id": float(tid * 100 + 99),
            "athlete_display_name": f"P{tid}_injured", "starter": False, "did_not_play": True,
            "reason": "RIGHT ANKLE SPRAIN", "minutes": None, "points": None,
            "field_goals_made": None, "field_goals_attempted": None,
            "three_point_field_goals_made": None, "three_point_field_goals_attempted": None,
            "free_throws_made": None, "free_throws_attempted": None, "offensive_rebounds": None,
            "defensive_rebounds": None, "assists": None, "steals": None, "blocks": None,
            "turnovers": None, "fouls": None, "plus_minus": None,
        })
    return rows


def sdv_raw(specs: list[dict[str, Any]], skip_box: set[int] | None = None) -> dict[str, pd.DataFrame]:
    """Build the three raw sdv frames from schedule specs.

    Box scores are generated for final games between NBA teams, except ids in ``skip_box``.
    """
    skip_box = skip_box or set()
    sched = pd.DataFrame(specs)
    tb, pb = [], []
    for g in specs:
        if g["status_type_name"] != "STATUS_FINAL" or g["game_id"] in skip_box:
            continue
        if int(g["home_id"]) > 30 or int(g["away_id"]) > 30:
            continue
        tb += _team_box_rows(g)
        pb += _player_rows(g)
    return {"schedule": sched, "team_box": pd.DataFrame(tb), "player_box": pd.DataFrame(pb)}


def standard_specs() -> list[dict[str, Any]]:
    """A small 2024-25-like slate exercising the main edge cases."""
    return [
        game_spec(1001, "2024-11-01T23:30Z", 2, 18, 112, 104),                 # BOS vs NYK
        game_spec(1002, "2024-11-02T02:30Z", 9, 13, 120, 118, period=5),       # GSW vs LAL, 1 OT
        game_spec(1003, "2024-11-03T00:00Z", 18, 2, 99, 101),                  # NYK vs BOS
        game_spec(1004, "2024-11-04T01:00Z", 24, 6, 115, 109,
                  venue=("vAUS", "Moody Center", "Austin", "TX")),             # SAS alt home
        game_spec(1005, "2024-11-05T01:00Z", 24, 9, 101, 111),                 # SAS home
        game_spec(1014, "2024-11-07T01:00Z", 24, 18, 104, 97),                 # SAS home
        game_spec(1006, "2024-12-17T02:00Z", 13, 2, 105, 100, neutral=True,
                  venue=("vLV", "T-Mobile Arena", "Las Vegas", "NV"), notes="NBA Cup Championship"),
        game_spec(1007, "2024-12-14T01:00Z", 2, 6, 108, 102,
                  venue=("vLV", "T-Mobile Arena", "Las Vegas", "NV"), notes="NBA Cup - Semifinals"),
        game_spec(1008, "2024-10-10T23:00Z", 2, 18, 90, 88, season_type=1),     # preseason -> dropped
        game_spec(1009, "2025-02-17T01:00Z", 111, 222, 180, 175),              # All-Star -> dropped
        game_spec(1010, "2024-11-06T00:00Z", 2, 9, None, None, status="STATUS_POSTPONED"),  # dropped
        game_spec(1011, "2025-04-20T19:00Z", 2, 18, 101, 95, season_type=3),   # playoff
        game_spec(1012, "2025-04-16T23:00Z", 9, 6, 98, 96, season_type=5),     # play-in
        game_spec(1013, "2025-01-10T00:00Z", 13, 9, None, None, status="STATUS_SCHEDULED"),
    ]


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Project config with data/report paths redirected into a temp dir."""
    base = load_config()
    data = yaml.safe_load(yaml.safe_dump(base.data))
    data["paths"] = {"raw": "data/raw", "processed": "data/processed", "reports": "reports"}
    data["seasons"] = {"first": "2024-25", "last": "2024-25"}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(tmp_path / "config.yaml")
