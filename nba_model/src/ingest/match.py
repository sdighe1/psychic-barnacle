"""Join market rows (date + teams) to the processed games table.

Each market source produces rows with a local (ET) ``game_date`` and NBA
tricodes ``home`` / ``away``. Matching rules, tried in order:

1. ``exact``     - same date, same home and away;
2. ``swapped``   - same date, home/away reversed (neutral sites, data entry);
3. ``date_shift``- same home and away within +/- ``max_day_shift`` days
                   (time-zone or listing-date differences).

Rows that still don't match get a reason (``non_nba_team``, ``outside_range``,
``before_season_start``, ``no_game_found``) and go to a review file.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..core.teams import TRICODES


@dataclass
class MatchResult:
    """Matched rows (with ``game_id`` and ``match_type``) and unmatched rows (with ``reason``)."""

    matched: pd.DataFrame
    unmatched: pd.DataFrame

    def rate(self) -> float:
        """Share of rows that matched (NaN when there are no rows)."""
        n = len(self.matched) + len(self.unmatched)
        return len(self.matched) / n if n else float("nan")


def match_to_games(rows: pd.DataFrame, games: pd.DataFrame, max_day_shift: int = 1) -> MatchResult:
    """Attach ``game_id`` to each row of ``rows`` (needs ``game_date``, ``home``, ``away``).

    A game is matched at most once per source key: if two rows claim the same
    game, both are kept but the second is flagged ``duplicate_of_game``.
    """
    r = rows.copy().reset_index(drop=True)
    r["_row"] = range(len(r))
    r["game_date"] = pd.to_datetime(r["game_date"]).dt.date
    gcols = ["game_id", "game_date", "home_team", "away_team"] + ([] if "season" in r.columns else ["season"])
    g = games[gcols].copy()
    g["game_date"] = pd.to_datetime(g["game_date"]).dt.date

    exact = r.merge(g, left_on=["game_date", "home", "away"], right_on=["game_date", "home_team", "away_team"])
    exact["match_type"] = "exact"
    done = set(exact["_row"])

    rest = r[~r["_row"].isin(done)]
    swapped = rest.merge(g, left_on=["game_date", "home", "away"], right_on=["game_date", "away_team", "home_team"])
    swapped["match_type"] = "swapped"
    done |= set(swapped["_row"])

    rest = r[~r["_row"].isin(done)]
    shifted_parts = []
    if max_day_shift > 0 and not rest.empty:
        cand = rest.merge(g.rename(columns={"game_date": "g_date"}),
                          left_on=["home", "away"], right_on=["home_team", "away_team"])
        cand["shift"] = (pd.to_datetime(cand["g_date"]) - pd.to_datetime(cand["game_date"])).dt.days
        cand["abs_shift"] = cand["shift"].abs()
        cand = cand[cand["abs_shift"].between(1, max_day_shift)]
        cand = cand.sort_values(["_row", "abs_shift"]).drop_duplicates("_row")
        if not cand.empty:
            cand["match_type"] = "date_shift"
            shifted_parts.append(cand.drop(columns=["g_date", "shift", "abs_shift"]))
    matched = pd.concat([exact, swapped, *shifted_parts], ignore_index=True)
    matched = matched.drop(columns=["home_team", "away_team"], errors="ignore")
    dup = matched["game_id"].duplicated(keep="first")
    matched.loc[dup, "match_type"] = "duplicate_of_game"

    um = r[~r["_row"].isin(set(matched["_row"]))].copy()
    if not um.empty:
        first, last = g["game_date"].min(), g["game_date"].max()
        season_start = (games[games["season_type"].eq("regular")]
                        .groupby("season")["game_date"].min())
        def _reason(row: pd.Series) -> str:
            if not (row["home"] in TRICODES and row["away"] in TRICODES):
                return "non_nba_team"
            for start in season_start:
                if pd.Timestamp(start) - pd.Timedelta(days=30) <= pd.Timestamp(row["game_date"]) < pd.Timestamp(start):
                    return "before_season_start"
            if row["game_date"] < first or row["game_date"] > last:
                return "outside_range"
            return "no_game_found"
        um["reason"] = um.apply(_reason, axis=1)
    else:
        um["reason"] = pd.Series(dtype="string")
    return MatchResult(matched.drop(columns="_row").reset_index(drop=True),
                       um.drop(columns="_row").reset_index(drop=True))
