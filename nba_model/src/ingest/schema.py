"""Common, source-independent schema that every game-data ingest module produces.

Each source module returns a :class:`SourceTables` with three frames whose
columns and dtypes are fixed here. ``src.ingest.tables`` then enriches them
(season flags, possessions, as-of timestamps, venue classification) into the
processed tables, so downstream code never depends on which source was used.

Column semantics are split into *pre-game* information (known before tip-off:
teams, schedule, venue) and *post-game* information (scores, box scores, who
played). The as-of layer (``src.core.asof``) hides post-game columns until a
game's result is public.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SEASON_TYPES: tuple[str, ...] = ("regular", "play_in", "playoff")
STATUSES: tuple[str, ...] = ("final", "scheduled", "in_progress")

# column -> pandas dtype
GAME_COLUMNS: dict[str, str] = {
    "game_id": "string",
    "source": "string",
    "season": "string",
    "season_type": "string",
    "status": "string",
    "tipoff_utc": "datetime64[ns, UTC]",
    "tipoff_time_known": "bool",
    "home_team": "string",
    "away_team": "string",
    "home_pts": "Int64",
    "away_pts": "Int64",
    "n_ot": "Int64",
    "venue_id": "string",
    "venue_name": "string",
    "venue_city": "string",
    "venue_state": "string",
    "source_neutral": "boolean",
    "attendance": "Int64",
    "notes": "string",
}

BOX_STATS: tuple[str, ...] = (
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
    "oreb", "dreb", "ast", "stl", "blk", "tov", "pf",
)

TEAM_GAME_COLUMNS: dict[str, str] = {
    "game_id": "string",
    "team": "string",
    "opponent": "string",
    "is_home": "bool",
    **{c: "Int64" for c in BOX_STATS},
}

PLAYER_GAME_COLUMNS: dict[str, str] = {
    "game_id": "string",
    "team": "string",
    "player_id": "string",
    "player_name": "string",
    "starter": "boolean",
    "did_not_play": "bool",
    "dnp_reason": "string",
    "minutes": "float64",
    **{c: "float64" for c in BOX_STATS},
    "plus_minus": "float64",
}

# Post-game columns of the processed games table (hidden by the as-of layer
# until the result is public). Everything else in ``games`` is pre-game info.
POSTGAME_GAME_COLUMNS: tuple[str, ...] = (
    "home_pts", "away_pts", "n_ot", "game_minutes", "attendance",
    "possessions", "pace", "has_team_box", "has_player_box", "home_win", "margin", "total",
)


# Rows a source deliberately excluded (All-Star, postponed, ...) for the quality report.
DROPPED_COLUMNS: dict[str, str] = {
    "game_id": "string",
    "season": "string",
    "reason": "string",
    "detail": "string",
}


@dataclass
class SourceTables:
    """Normalized output of one ingest source for one or more seasons."""

    games: pd.DataFrame
    team_games: pd.DataFrame
    player_games: pd.DataFrame
    dropped: pd.DataFrame

    @classmethod
    def concat(cls, parts: list["SourceTables"]) -> "SourceTables":
        """Stack several per-season results."""
        if not parts:
            return cls(
                empty(GAME_COLUMNS), empty(TEAM_GAME_COLUMNS),
                empty(PLAYER_GAME_COLUMNS), empty(DROPPED_COLUMNS),
            )
        return cls(
            games=pd.concat([p.games for p in parts], ignore_index=True),
            team_games=pd.concat([p.team_games for p in parts], ignore_index=True),
            player_games=pd.concat([p.player_games for p in parts], ignore_index=True),
            dropped=pd.concat([p.dropped for p in parts], ignore_index=True),
        )


def empty(columns: dict[str, str]) -> pd.DataFrame:
    """Empty frame with the given schema."""
    return enforce(pd.DataFrame({c: [] for c in columns}), columns)


def enforce(df: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Select ``columns`` in order and cast to the declared dtypes.

    Raises:
        KeyError: If a declared column is missing.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"missing columns: {missing}")
    out = df.loc[:, list(columns)].copy()
    for col, dtype in columns.items():
        if dtype.startswith("datetime64"):
            out[col] = pd.to_datetime(out[col], utc=True).astype(dtype)
        elif dtype == "Int64":
            out[col] = pd.to_numeric(out[col], errors="coerce").round().astype("Int64")
        elif dtype == "float64":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        elif dtype == "bool":
            if out[col].isna().any():
                raise ValueError(f"column {col} has nulls but is declared non-null bool")
            out[col] = out[col].astype(bool)
        else:
            out[col] = out[col].astype(dtype)
    return out.reset_index(drop=True)
