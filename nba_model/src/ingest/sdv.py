"""sportsdataverse (ESPN) mirror: download + normalize to the common schema.

The sportsdataverse project republishes ESPN NBA schedules, team box scores
and player box scores as per-season parquet files on GitHub releases, updated
nightly during the season. Source: https://github.com/sportsdataverse/sportsdataverse-data
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..core.config import Config
from ..core.http import PoliteSession
from ..core.rawstore import RawStore
from ..core.seasons import Season
from ..core.teams import tricode_from_espn_id
from .schema import (
    DROPPED_COLUMNS,
    GAME_COLUMNS,
    PLAYER_GAME_COLUMNS,
    TEAM_GAME_COLUMNS,
    SourceTables,
    enforce,
)

SOURCE = "sdv"
KINDS: tuple[str, ...] = ("schedule", "team_box", "player_box")

# ESPN season_type codes: 1 preseason, 2 regular, 3 postseason, 5 play-in.
ESPN_SEASON_TYPES: dict[int, str] = {2: "regular", 3: "playoff", 5: "play_in"}

ESPN_STATUS: dict[str, str] = {
    "STATUS_FINAL": "final",
    "STATUS_SCHEDULED": "scheduled",
    "STATUS_IN_PROGRESS": "in_progress",
    "STATUS_HALFTIME": "in_progress",
    "STATUS_END_PERIOD": "in_progress",
}


def raw_name(kind: str, season: Season) -> str:
    """Cache file name for one raw file, e.g. ``team_box_2025.parquet``."""
    return f"{kind}_{season.end_year}.parquet"


def raw_url(cfg: Config, kind: str, season: Season) -> str:
    """Download URL for one raw file."""
    sdv = cfg["ingest"]["sdv"]
    return f"{sdv['base_url'].rstrip('/')}/{sdv['files'][kind].format(year=season.end_year)}"


def download(
    cfg: Config,
    seasons: list[Season],
    store: RawStore,
    http: PoliteSession | None,
    today: date,
    offline: bool = False,
    refresh: bool = False,
) -> dict[tuple[str, Season], Path]:
    """Ensure every raw file for ``seasons`` is cached; returns their paths.

    Completed seasons are fetched once. Seasons still in progress are
    re-fetched when the cached copy is older than ``ingest.open_season_max_age_hours``.
    """
    max_age_open = timedelta(hours=float(cfg["ingest"].get("open_season_max_age_hours", 12)))
    out: dict[tuple[str, Season], Path] = {}
    for season in seasons:
        max_age = max_age_open if season.is_open(today) else None
        for kind in KINDS:
            out[(kind, season)] = store.fetch(
                SOURCE,
                raw_name(kind, season),
                raw_url(cfg, kind, season),
                http,
                max_age=max_age,
                offline=offline,
                refresh=refresh,
            )
    return out


def load_raw(store: RawStore, season: Season) -> dict[str, pd.DataFrame]:
    """Read the cached raw parquet files for one season."""
    return {kind: pd.read_parquet(store.path_for(SOURCE, raw_name(kind, season))) for kind in KINDS}


def _dropped(ids: pd.Series, season: Season, reason: str, detail: pd.Series | str) -> pd.DataFrame:
    return pd.DataFrame(
        {"game_id": ids.astype(str).to_numpy(), "season": season.label, "reason": reason,
         "detail": detail.to_numpy() if isinstance(detail, pd.Series) else detail}
    )


def normalize_season(raw: dict[str, pd.DataFrame], season: Season) -> SourceTables:
    """Convert one season of raw sportsdataverse files to the common schema.

    Drops preseason, All-Star/Rising-Stars and other non-NBA-team games,
    postponed/cancelled placeholders (the replayed game has its own id) and
    unresolved "TBD" bracket slots. Every dropped game is recorded in
    ``SourceTables.dropped`` with a reason.
    """
    s = raw["schedule"].copy()
    s["game_id"] = s["game_id"].astype("int64").astype(str)
    drops: list[pd.DataFrame] = []

    st = pd.to_numeric(s["season_type"], errors="coerce")
    keep_type = st.isin(list(ESPN_SEASON_TYPES))
    drops.append(_dropped(s.loc[~keep_type, "game_id"], season, "season_type",
                          "espn season_type=" + st[~keep_type].astype(str)))
    s, st = s[keep_type], st[keep_type]

    home = s["home_id"].map(tricode_from_espn_id)
    away = s["away_id"].map(tricode_from_espn_id)
    is_nba = home.notna() & away.notna()
    drops.append(_dropped(s.loc[~is_nba, "game_id"], season, "non_nba_teams",
                          s.loc[~is_nba, "home_abbreviation"].astype(str) + " vs "
                          + s.loc[~is_nba, "away_abbreviation"].astype(str) + " | "
                          + s.loc[~is_nba, "notes_headline"].fillna("").astype(str)))
    s, st, home, away = s[is_nba], st[is_nba], home[is_nba], away[is_nba]

    status = s["status_type_name"].map(ESPN_STATUS)
    drops.append(_dropped(s.loc[status.isna(), "game_id"], season, "status",
                          s.loc[status.isna(), "status_type_name"].astype(str)))
    keep = status.notna()
    s, st, home, away, status = s[keep], st[keep], home[keep], away[keep], status[keep]

    final = status == "final"
    tipoff = pd.to_datetime(s["date"], utc=True, errors="coerce")
    tipoff = tipoff.fillna(pd.to_datetime(s["game_date_time"], utc=True, errors="coerce"))
    period = pd.to_numeric(s["status_period"], errors="coerce")

    games = pd.DataFrame({
        "game_id": s["game_id"],
        "source": SOURCE,
        "season": season.label,
        "season_type": st.map(ESPN_SEASON_TYPES),
        "status": status,
        "tipoff_utc": tipoff,
        "tipoff_time_known": s["time_valid"].fillna(True).astype(bool),
        "home_team": home,
        "away_team": away,
        "home_pts": pd.to_numeric(s["home_score"], errors="coerce").where(final),
        "away_pts": pd.to_numeric(s["away_score"], errors="coerce").where(final),
        "n_ot": (period - 4).clip(lower=0).where(final),
        "venue_id": s["venue_id"].astype("string"),
        "venue_name": s["venue_full_name"],
        "venue_city": s["venue_address_city"],
        "venue_state": s["venue_address_state"],
        "source_neutral": s["neutral_site"].astype("boolean"),
        "attendance": pd.to_numeric(s["attendance"], errors="coerce").where(final),
        "notes": s["notes_headline"].replace("", pd.NA),
    })
    games = enforce(games, GAME_COLUMNS)
    ids = set(games["game_id"])

    t = raw["team_box"].copy()
    t["game_id"] = t["game_id"].astype("int64").astype(str)
    t = t[t["game_id"].isin(ids)]
    tov = pd.to_numeric(t["total_turnovers"], errors="coerce")
    tov = tov.fillna(pd.to_numeric(t["turnovers"], errors="coerce")
                     + pd.to_numeric(t["team_turnovers"], errors="coerce").fillna(0))
    team_games = enforce(pd.DataFrame({
        "game_id": t["game_id"],
        "team": t["team_id"].map(tricode_from_espn_id),
        "opponent": t["opponent_team_id"].map(tricode_from_espn_id),
        "is_home": t["team_home_away"].eq("home"),
        "pts": t["team_score"],
        "fgm": t["field_goals_made"],
        "fga": t["field_goals_attempted"],
        "fg3m": t["three_point_field_goals_made"],
        "fg3a": t["three_point_field_goals_attempted"],
        "ftm": t["free_throws_made"],
        "fta": t["free_throws_attempted"],
        "oreb": t["offensive_rebounds"],
        "dreb": t["defensive_rebounds"],
        "ast": t["assists"],
        "stl": t["steals"],
        "blk": t["blocks"],
        "tov": tov,
        "pf": t["fouls"],
    }), TEAM_GAME_COLUMNS)

    p = raw["player_box"].copy()
    p["game_id"] = p["game_id"].astype("int64").astype(str)
    p = p[p["game_id"].isin(ids)]
    dnp = p["did_not_play"].fillna(False).astype(bool)
    pm = pd.to_numeric(p["plus_minus"].astype("string").str.replace("+", "", regex=False), errors="coerce")
    player_games = enforce(pd.DataFrame({
        "game_id": p["game_id"],
        "team": p["team_id"].map(tricode_from_espn_id),
        "player_id": pd.to_numeric(p["athlete_id"], errors="coerce").astype("Int64").astype("string"),
        "player_name": p["athlete_display_name"],
        "starter": p["starter"].astype("boolean"),
        "did_not_play": dnp,
        # ESPN fills "COACH'S DECISION" for players who did play; keep reasons only for DNPs.
        "dnp_reason": p["reason"].where(dnp),
        "minutes": pd.to_numeric(p["minutes"], errors="coerce").where(~dnp),
        "pts": p["points"],
        "fgm": p["field_goals_made"],
        "fga": p["field_goals_attempted"],
        "fg3m": p["three_point_field_goals_made"],
        "fg3a": p["three_point_field_goals_attempted"],
        "ftm": p["free_throws_made"],
        "fta": p["free_throws_attempted"],
        "oreb": p["offensive_rebounds"],
        "dreb": p["defensive_rebounds"],
        "ast": p["assists"],
        "stl": p["steals"],
        "blk": p["blocks"],
        "tov": p["turnovers"],
        "pf": p["fouls"],
        "plus_minus": pm,
    }), PLAYER_GAME_COLUMNS)

    dropped = enforce(pd.concat(drops, ignore_index=True), DROPPED_COLUMNS)
    return SourceTables(games, team_games, player_games, dropped)


def load(cfg: Config, seasons: list[Season], store: RawStore) -> SourceTables:
    """Normalize every requested season from the raw cache."""
    return SourceTables.concat([normalize_season(load_raw(store, s), s) for s in seasons])
