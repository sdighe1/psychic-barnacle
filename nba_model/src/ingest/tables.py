"""Turn source-normalized tables into the processed, analysis-ready tables.

Source-independent enrichment:

* ``season_flag`` (normal / bubble / limited_fans) and ``game_date`` (local ET);
* venue classification: ``venue_type`` (home / alt_home / neutral) and ``neutral_site``;
* ``is_cup_final`` (NBA Cup championship: counts for nothing in the standings);
* possession estimates and pace;
* ``result_available_utc`` - when a game's result is treated as public, which
  the as-of layer uses to prevent lookahead;
* cleaning of known source defects (player rows with no id; zero-filled
  player stats for team-games whose box score is missing).

Hard integrity problems (duplicate ids, bad team codes, a result that would be
"available" before tip-off) raise :class:`IntegrityError`; softer anomalies are
left for the data-quality report.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.config import Config
from ..core.seasons import SEASON_FLAG_BUBBLE, Season, season_flag
from ..core.teams import TRICODES
from .schema import BOX_STATS, SourceTables

CUP_FINAL_PATTERN = r"(?i)(?:nba cup|in-season tournament).*(?:championship|\bfinal\b)"
UNKNOWN_TIME_TIPOFF_HOUR_ET = 12      # placeholder tip-off when a source has dates only
UNKNOWN_TIME_RESULT_HOUR_ET = 3       # ...and its result counts as public at 03:00 ET next day


class IntegrityError(ValueError):
    """Processed data violates an invariant the rest of the pipeline relies on."""


@dataclass
class ProcessedTables:
    """The three processed tables plus bookkeeping for the quality report."""

    games: pd.DataFrame
    team_games: pd.DataFrame
    player_games: pd.DataFrame
    dropped: pd.DataFrame
    cleaning: dict[str, int]


def possessions_estimate(fga: pd.Series, oreb: pd.Series, tov: pd.Series, fta: pd.Series) -> pd.Series:
    """Standard single-team possession estimate: FGA - OREB + TOV + 0.44 * FTA."""
    return fga.astype(float) - oreb.astype(float) + tov.astype(float) + 0.44 * fta.astype(float)


def result_available(tipoff_utc: pd.Series, time_known: pd.Series, delay_hours: float, tz: str) -> pd.Series:
    """When each game's result becomes public.

    Known tip-off: ``tipoff + delay_hours``. Unknown tip-off (date-only sources):
    03:00 local time the next day, so same-day games never see each other.
    """
    known = tipoff_utc + pd.Timedelta(hours=delay_hours)
    local_day = tipoff_utc.dt.tz_convert(tz).dt.normalize()
    unknown = (local_day + pd.Timedelta(days=1, hours=UNKNOWN_TIME_RESULT_HOUR_ET)).dt.tz_convert("UTC")
    return known.where(time_known.astype(bool), unknown)


def classify_venues(games: pd.DataFrame) -> pd.DataFrame:
    """Add ``venue_type`` and ``neutral_site``.

    A team's home venue for a season is the venue it hosts most games at.
    ``neutral`` = the source says neutral, the game is in the bubble, or it is
    away from the home venue *and* in a different state/country (Las Vegas Cup
    games, Mexico City, Paris...). Same-state alternates (Spurs in Austin) are
    ``alt_home``. Games with no venue info are assumed ``home``.
    """
    g = games.copy()
    known = g[g["venue_id"].notna()]
    counts = known.groupby(["season", "home_team", "venue_id"]).size().rename("n").reset_index()
    counts = counts.sort_values(["season", "home_team", "n", "venue_id"], ascending=[True, True, False, True])
    home_venue = counts.drop_duplicates(["season", "home_team"]).set_index(["season", "home_team"])["venue_id"]
    home_venue = home_venue.rename("_home_venue")
    venue_state = known.drop_duplicates("venue_id").set_index("venue_id")["venue_state"]
    g = g.join(home_venue, on=["season", "home_team"])
    g["_home_state"] = g["_home_venue"].map(venue_state)

    def _str(s: pd.Series) -> pd.Series:
        return s.astype("string").fillna("")

    same_venue = (_str(g["venue_id"]) != "") & (_str(g["venue_id"]) == _str(g["_home_venue"]))
    same_state = (_str(g["venue_state"]) != "") & (_str(g["venue_state"]) == _str(g["_home_state"]))
    same_venue, same_state = same_venue.astype(bool), same_state.astype(bool)
    forced_neutral = g["source_neutral"].fillna(False).astype(bool) | g["season_flag"].eq(SEASON_FLAG_BUBBLE)
    no_venue = g["venue_id"].isna()

    venue_type = np.select(
        [forced_neutral, no_venue | same_venue, same_state],
        ["neutral", "home", "alt_home"],
        default="neutral",
    )
    g["venue_type"] = pd.Series(venue_type, index=g.index, dtype="string")
    g["neutral_site"] = g["venue_type"].eq("neutral").astype(bool)
    return g.drop(columns=["_home_venue", "_home_state"])


def _check_integrity(games: pd.DataFrame, team_games: pd.DataFrame, player_games: pd.DataFrame) -> None:
    problems: list[str] = []
    if games["game_id"].duplicated().any():
        problems.append(f"duplicate game_id: {games.loc[games['game_id'].duplicated(), 'game_id'].tolist()[:5]}")
    bad = ~games["home_team"].isin(TRICODES) | ~games["away_team"].isin(TRICODES)
    if bad.any():
        problems.append(f"unknown team codes in {int(bad.sum())} games")
    if (games["home_team"] == games["away_team"]).any():
        problems.append("a team plays itself")
    if games["tipoff_utc"].isna().any():
        problems.append(f"{int(games['tipoff_utc'].isna().sum())} games without tip-off time")
    if not (games["result_available_utc"] > games["tipoff_utc"]).all():
        problems.append("result_available_utc must be strictly after tipoff_utc")
    if team_games.duplicated(["game_id", "team"]).any():
        problems.append("duplicate (game_id, team) in team_games")
    if player_games.duplicated(["game_id", "player_id"]).any():
        problems.append("duplicate (game_id, player_id) in player_games")
    orphans = set(team_games["game_id"]) - set(games["game_id"])
    if orphans:
        problems.append(f"{len(orphans)} team_games rows reference unknown games")
    if problems:
        raise IntegrityError("; ".join(problems))


def build_tables(src: SourceTables, cfg: Config) -> ProcessedTables:
    """Enrich source tables into the processed games / team_games / player_games."""
    tz = cfg.get("timezone", "America/New_York")
    delay = float(cfg["asof"]["result_delay_hours"])
    flags_cfg = cfg.get("season_flags") or {}
    keep_types = set(cfg.get("season_types") or ["regular", "play_in", "playoff"])
    cleaning: dict[str, int] = {}

    g = src.games[src.games["season_type"].isin(keep_types)].copy()
    g = g.sort_values(["tipoff_utc", "game_id"]).reset_index(drop=True)

    # Date-only sources: put tip-off at local noon (flagged via tipoff_time_known).
    unknown = ~g["tipoff_time_known"]
    if unknown.any():
        local_day = g.loc[unknown, "tipoff_utc"].dt.tz_convert(tz).dt.normalize()
        g.loc[unknown, "tipoff_utc"] = (local_day + pd.Timedelta(hours=UNKNOWN_TIME_TIPOFF_HOUR_ET)).dt.tz_convert("UTC")

    g["game_date"] = g["tipoff_utc"].dt.tz_convert(tz).dt.date
    g["season_end_year"] = g["season"].map(lambda s: Season.parse(s).end_year).astype("int64")
    flag_lookup = {
        (s, d): season_flag(Season.parse(s), d, flags_cfg)
        for s, d in g[["season", "game_date"]].drop_duplicates().itertuples(index=False)
    }
    g["season_flag"] = pd.Series(
        [flag_lookup[(s, d)] for s, d in zip(g["season"], g["game_date"])], index=g.index, dtype="string"
    )
    g["result_available_utc"] = result_available(g["tipoff_utc"], g["tipoff_time_known"], delay, tz)
    g = classify_venues(g)
    g["is_cup_final"] = g["notes"].fillna("").str.contains(CUP_FINAL_PATTERN, regex=True).astype(bool)
    g["game_minutes"] = (48 + 5 * g["n_ot"]).astype("Int64")
    g["game_key"] = (
        g["game_date"].astype(str) + "_" + g["away_team"].astype(str) + "@" + g["home_team"].astype(str)
    ).astype("string")
    final = g["status"].eq("final")
    g["home_win"] = (g["home_pts"] > g["away_pts"]).astype("boolean").where(final)
    g["margin"] = (g["home_pts"] - g["away_pts"]).astype("Int64")
    g["total"] = (g["home_pts"] + g["away_pts"]).astype("Int64")
    ids = set(g["game_id"])

    # ---- team_games -------------------------------------------------------
    tg = src.team_games[src.team_games["game_id"].isin(ids)].copy()
    tg["poss_est"] = possessions_estimate(tg["fga"], tg["oreb"], tg["tov"], tg["fta"])
    per_game = tg.groupby("game_id").agg(n_rows=("team", "size"), possessions=("poss_est", "mean"))
    per_game.loc[per_game["n_rows"] != 2, "possessions"] = np.nan
    g = g.join(per_game["possessions"], on="game_id")
    g["has_team_box"] = g["game_id"].map(per_game["n_rows"]).eq(2).fillna(False).astype(bool)
    g["pace"] = g["possessions"] * 48.0 / g["game_minutes"].astype(float)

    opp = tg[["game_id", "team", "pts"]].rename(columns={"team": "opponent", "pts": "opp_pts"})
    tg = tg.merge(opp, on=["game_id", "opponent"], how="left")
    ctx_cols = ["game_id", "season", "season_end_year", "season_type", "game_date", "tipoff_utc",
                "result_available_utc", "season_flag", "venue_type", "neutral_site", "is_cup_final",
                "game_minutes", "possessions", "pace"]
    tg = tg.merge(g[ctx_cols], on="game_id", how="left")
    tg["opp_pts"] = tg["opp_pts"].astype("Int64")
    tg = tg.sort_values(["tipoff_utc", "game_id", "is_home"]).reset_index(drop=True)

    # ---- player_games -----------------------------------------------------
    pg = src.player_games[src.player_games["game_id"].isin(ids)].copy()
    no_id = pg["player_id"].isna()
    cleaning["player_rows_without_id_dropped"] = int(no_id.sum())
    pg = pg[~no_id]
    minutes_by_tg = pg.groupby(["game_id", "team"])["minutes"].sum(min_count=1)
    has_minutes = minutes_by_tg.fillna(0).gt(0)
    pg = pg.join(has_minutes.rename("stats_available"), on=["game_id", "team"])
    pg["stats_available"] = pg["stats_available"].fillna(False).astype(bool)
    fake = ~pg["stats_available"] & ~pg["did_not_play"]
    cleaning["player_rows_zero_filled_stats_nulled"] = int(fake.sum())
    pg.loc[fake, list(BOX_STATS) + ["plus_minus", "minutes"]] = np.nan
    pg["played"] = (pg["minutes"].fillna(0) > 0).astype("boolean").where(pg["stats_available"] | pg["did_not_play"])
    pg.loc[pg["did_not_play"], "played"] = False

    side = pd.concat([
        g[["game_id", "home_team", "away_team"]].rename(columns={"home_team": "team", "away_team": "opponent"}).assign(is_home=True),
        g[["game_id", "away_team", "home_team"]].rename(columns={"away_team": "team", "home_team": "opponent"}).assign(is_home=False),
    ])
    pg = pg.merge(side, on=["game_id", "team"], how="left")
    pg = pg.merge(g[["game_id", "season", "season_end_year", "season_type", "game_date", "tipoff_utc",
                     "result_available_utc", "season_flag"]], on="game_id", how="left")
    pg = pg.sort_values(["tipoff_utc", "game_id", "team", "player_id"]).reset_index(drop=True)

    tg_with_minutes = has_minutes[has_minutes].reset_index().groupby("game_id").size()
    g["has_player_box"] = g["game_id"].map(tg_with_minutes).eq(2).fillna(False).astype(bool)

    game_cols = [
        "game_id", "game_key", "source", "season", "season_end_year", "season_type", "status",
        "game_date", "tipoff_utc", "tipoff_time_known", "result_available_utc",
        "home_team", "away_team", "home_pts", "away_pts", "home_win", "margin", "total",
        "n_ot", "game_minutes", "possessions", "pace",
        "season_flag", "venue_type", "neutral_site", "is_cup_final",
        "venue_id", "venue_name", "venue_city", "venue_state", "source_neutral", "attendance", "notes",
        "has_team_box", "has_player_box",
    ]
    g = g[game_cols]
    _check_integrity(g, tg, pg)
    return ProcessedTables(g, tg, pg, src.dropped.copy(), cleaning)


def write_tables(tables: ProcessedTables, out_dir: str | Path) -> dict[str, int]:
    """Write processed tables as parquet; returns row counts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name in ("games", "team_games", "player_games", "dropped"):
        df: pd.DataFrame = getattr(tables, name)
        df.to_parquet(out / f"{name}.parquet", index=False)
        counts[name] = len(df)
    return counts


def read_tables(in_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Read processed parquet tables written by :func:`write_tables`."""
    d = Path(in_dir)
    return {name: pd.read_parquet(d / f"{name}.parquet")
            for name in ("games", "team_games", "player_games", "dropped")}


__all__ = [
    "IntegrityError", "ProcessedTables", "build_tables", "classify_venues",
    "possessions_estimate", "read_tables", "result_available", "write_tables",
]
