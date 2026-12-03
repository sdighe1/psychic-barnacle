"""Market-row -> game matcher."""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.ingest.match import match_to_games


def _games() -> pd.DataFrame:
    rows = [
        ("g1", date(2025, 10, 22), "BOS", "NYK", "regular"),
        ("g2", date(2025, 10, 22), "LAL", "GSW", "regular"),
        ("g3", date(2025, 10, 24), "SAS", "DAL", "regular"),
        ("g4", date(2026, 3, 1), "MIA", "ORL", "regular"),
    ]
    return pd.DataFrame(rows, columns=["game_id", "game_date", "home_team", "away_team", "season_type"]).assign(
        season="2025-26")


def _rows(*items) -> pd.DataFrame:
    return pd.DataFrame(items, columns=["key", "game_date", "home", "away"])


def test_exact_swapped_and_date_shift():
    rows = _rows(("a", date(2025, 10, 22), "BOS", "NYK"),     # exact
                 ("b", date(2025, 10, 22), "GSW", "LAL"),     # home/away reversed
                 ("c", date(2025, 10, 25), "SAS", "DAL"))     # listed a day late
    res = match_to_games(rows, _games())
    m = res.matched.set_index("key")
    assert m.loc["a", "game_id"] == "g1" and m.loc["a", "match_type"] == "exact"
    assert m.loc["b", "game_id"] == "g2" and m.loc["b", "match_type"] == "swapped"
    assert m.loc["c", "game_id"] == "g3" and m.loc["c", "match_type"] == "date_shift"
    assert res.rate() == 1.0 and res.unmatched.empty
    assert m.loc["a", "season"] == "2025-26"


def test_date_shift_respects_limit():
    res = match_to_games(_rows(("c", date(2025, 10, 27), "SAS", "DAL")), _games(), max_day_shift=1)
    assert res.matched.empty and res.unmatched["reason"].tolist() == ["no_game_found"]


def test_duplicates_are_flagged():
    rows = _rows(("a", date(2025, 10, 22), "BOS", "NYK"), ("a2", date(2025, 10, 22), "BOS", "NYK"))
    res = match_to_games(rows, _games())
    assert sorted(res.matched["match_type"]) == ["duplicate_of_game", "exact"]


def test_unmatched_reasons():
    rows = _rows(("x", date(2025, 10, 10), "BOS", "GUA"),     # exhibition vs non-NBA club
                 ("y", date(2025, 10, 10), "BOS", "NYK"),     # preseason (within 30 days before start)
                 ("z", date(2027, 1, 1), "BOS", "NYK"),       # after the last game in the table
                 ("w", date(2025, 12, 1), "BOS", "NYK"))      # in range but no game
    res = match_to_games(rows, _games())
    reasons = res.unmatched.set_index("key")["reason"].to_dict()
    assert reasons == {"x": "non_nba_team", "y": "before_season_start", "z": "outside_range",
                       "w": "no_game_found"}
    assert res.rate() == 0.0


def test_rows_with_own_season_column_keep_it():
    rows = _rows(("a", date(2025, 10, 22), "BOS", "NYK")).assign(season="from-source")
    res = match_to_games(rows, _games())
    assert res.matched["season"].tolist() == ["from-source"]
