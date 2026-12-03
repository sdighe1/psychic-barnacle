"""stats.nba.com via the ``nba_api`` package: download + normalize to the common schema.

Alternative to the sportsdataverse mirror. stats.nba.com refuses most cloud /
datacenter IPs, so run this from a residential connection:

    python -m src.build --source nba_api

Uses ``LeagueGameLog`` (2 calls per season and game type: team rows and player
rows), so a 6-season rebuild is ~36 requests. Raw JSON responses are cached
under ``data/raw/nba_stats/``.

Limitations vs. the sdv source (documented in the README):

* no tip-off times (dates only) -> ``tipoff_time_known = False``; the as-of
  layer then treats same-day games as mutually invisible;
* no venue / attendance / neutral-site info;
* player logs list only players who played (no DNP rows or injury reasons);
* the NBA Cup final (game id ``006...``) is not part of these logs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ..core.config import Config
from ..core.rawstore import OfflineCacheMiss, RawStore
from ..core.seasons import Season
from ..core.teams import TRICODES, tricode_from_nba_id
from .schema import (
    DROPPED_COLUMNS,
    GAME_COLUMNS,
    PLAYER_GAME_COLUMNS,
    TEAM_GAME_COLUMNS,
    SourceTables,
    enforce,
)

SOURCE = "nba_stats"
# our season_type -> stats.nba.com SeasonType parameter
SEASON_TYPES: dict[str, str] = {"regular": "Regular Season", "play_in": "PlayIn", "playoff": "Playoffs"}
KINDS: dict[str, str] = {"team": "T", "player": "P"}

# Fetcher signature: (season_label, season_type_param, player_or_team) -> raw JSON dict
Fetcher = Callable[[str, str, str], dict[str, Any]]


def raw_name(season: Season, season_type: str, kind: str) -> str:
    """Cache file name, e.g. ``leaguegamelog_2024-25_regular_team.json``."""
    return f"leaguegamelog_{season.label}_{season_type}_{kind}.json"


def nba_api_fetcher(timeout: float = 60.0) -> Fetcher:
    """Fetcher backed by ``nba_api`` (imported lazily; only needed for this source)."""
    from nba_api.stats.endpoints import leaguegamelog  # noqa: PLC0415

    def fetch(season_label: str, season_type_param: str, player_or_team: str) -> dict[str, Any]:
        ep = leaguegamelog.LeagueGameLog(
            season=season_label,
            season_type_all_star=season_type_param,
            player_or_team_abbreviation=player_or_team,
            timeout=timeout,
        )
        return ep.get_dict()

    return fetch


def download(
    cfg: Config,
    seasons: list[Season],
    store: RawStore,
    today: date,
    fetcher: Fetcher | None = None,
    offline: bool = False,
    refresh: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[tuple[Season, str, str], Path]:
    """Ensure every LeagueGameLog response for ``seasons`` is cached.

    Requests are spaced by ``ingest.nba_api.min_interval_seconds`` and retried
    with exponential backoff on failure.
    """
    api_cfg = cfg["ingest"].get("nba_api", {})
    http_cfg = cfg["ingest"].get("http", {})
    interval = float(api_cfg.get("min_interval_seconds", 1.5))
    retries = int(http_cfg.get("max_retries", 4))
    backoff = float(http_cfg.get("backoff_base_seconds", 2.0))
    max_age_open = timedelta(hours=float(cfg["ingest"].get("open_season_max_age_hours", 12)))
    keep_types = [t for t in SEASON_TYPES if t in set(cfg.get("season_types") or SEASON_TYPES)]

    out: dict[tuple[Season, str, str], Path] = {}
    first_request = True
    for season in seasons:
        max_age = max_age_open if season.is_open(today) else None
        for stype in keep_types:
            for kind, flag in KINDS.items():
                name = raw_name(season, stype, kind)
                path = store.path_for(SOURCE, name)
                if offline:
                    if not path.exists():
                        raise OfflineCacheMiss(f"{path} is not cached and offline mode is on")
                    out[(season, stype, kind)] = path
                    continue
                if not refresh and store.is_fresh(SOURCE, name, max_age):
                    out[(season, stype, kind)] = path
                    continue
                if fetcher is None:
                    fetcher = nba_api_fetcher(float(api_cfg.get("timeout_seconds", 60)))
                url = (f"https://stats.nba.com/stats/leaguegamelog?Season={season.label}"
                       f"&SeasonType={SEASON_TYPES[stype]}&PlayerOrTeam={flag}")
                for attempt in range(retries + 1):
                    if not first_request:
                        sleep(interval)
                    first_request = False
                    try:
                        payload = fetcher(season.label, SEASON_TYPES[stype], flag)
                        break
                    except Exception:  # network errors surface from nba_api as many types
                        if attempt == retries:
                            raise
                        sleep(backoff * 2**attempt)
                data = json.dumps(payload).encode("utf-8")
                out[(season, stype, kind)] = store.write(SOURCE, name, url, data)
    return out


def _result_frame(payload: dict[str, Any]) -> pd.DataFrame:
    rs = payload["resultSets"][0] if isinstance(payload.get("resultSets"), list) else payload["resultSet"]
    return pd.DataFrame(rs["rowSet"], columns=rs["headers"])


def normalize_season(raw: dict[tuple[str, str], dict[str, Any]], season: Season) -> SourceTables:
    """Convert cached LeagueGameLog payloads for one season to the common schema.

    Args:
        raw: ``{(season_type, "team"|"player"): payload}``.
        season: The season these payloads belong to.
    """
    games_parts, team_parts, player_parts, drops = [], [], [], []
    for stype in SEASON_TYPES:
        if (stype, "team") not in raw:
            continue
        t = _result_frame(raw[(stype, "team")])
        if t.empty:
            continue
        t["team"] = t["TEAM_ID"].map(tricode_from_nba_id).fillna(t["TEAM_ABBREVIATION"])
        bad = ~t["team"].isin(TRICODES)
        if bad.any():
            drops.append(pd.DataFrame({"game_id": t.loc[bad, "GAME_ID"].astype(str), "season": season.label,
                                       "reason": "non_nba_teams", "detail": t.loc[bad, "MATCHUP"].astype(str)}))
        bad_games = set(t.loc[bad, "GAME_ID"])
        t = t[~t["GAME_ID"].isin(bad_games)].copy()
        t["is_home"] = t["MATCHUP"].str.contains(" vs. ", regex=False)
        opp = t[["GAME_ID", "team"]].rename(columns={"team": "opponent"})
        t = t.merge(opp, on="GAME_ID")
        t = t[t["team"] != t["opponent"]]

        home = t[t["is_home"]].set_index("GAME_ID")
        away = t[~t["is_home"]].set_index("GAME_ID")
        both = home.index.intersection(away.index)
        home, away = home.loc[both], away.loc[both]
        n_ot = ((pd.to_numeric(home["MIN"], errors="coerce") - 240) / 25).round().clip(lower=0)
        # Date only (US Eastern game date): placeholder local midnight; tables.py moves it to local noon.
        tipoff = pd.to_datetime(home["GAME_DATE"]).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        games_parts.append(pd.DataFrame({
            "game_id": both.astype(str),
            "source": SOURCE,
            "season": season.label,
            "season_type": stype,
            "status": "final",
            "tipoff_utc": tipoff.to_numpy(),
            "tipoff_time_known": False,
            "home_team": home["team"].to_numpy(),
            "away_team": away["team"].to_numpy(),
            "home_pts": home["PTS"].to_numpy(),
            "away_pts": away["PTS"].to_numpy(),
            "n_ot": n_ot.to_numpy(),
            "venue_id": pd.NA, "venue_name": pd.NA, "venue_city": pd.NA, "venue_state": pd.NA,
            "source_neutral": pd.NA, "attendance": pd.NA, "notes": pd.NA,
        }))
        team_parts.append(pd.DataFrame({
            "game_id": t["GAME_ID"].astype(str), "team": t["team"], "opponent": t["opponent"],
            "is_home": t["is_home"], "pts": t["PTS"], "fgm": t["FGM"], "fga": t["FGA"],
            "fg3m": t["FG3M"], "fg3a": t["FG3A"], "ftm": t["FTM"], "fta": t["FTA"],
            "oreb": t["OREB"], "dreb": t["DREB"], "ast": t["AST"], "stl": t["STL"],
            "blk": t["BLK"], "tov": t["TOV"], "pf": t["PF"],
        }))
        if (stype, "player") in raw:
            p = _result_frame(raw[(stype, "player")])
            p = p[p["GAME_ID"].isin(set(both))]
            player_parts.append(pd.DataFrame({
                "game_id": p["GAME_ID"].astype(str),
                "team": p["TEAM_ID"].map(tricode_from_nba_id).fillna(p["TEAM_ABBREVIATION"]),
                "player_id": p["PLAYER_ID"].astype(str), "player_name": p["PLAYER_NAME"],
                "starter": pd.NA, "did_not_play": False, "dnp_reason": pd.NA,
                "minutes": p["MIN"], "pts": p["PTS"], "fgm": p["FGM"], "fga": p["FGA"],
                "fg3m": p["FG3M"], "fg3a": p["FG3A"], "ftm": p["FTM"], "fta": p["FTA"],
                "oreb": p["OREB"], "dreb": p["DREB"], "ast": p["AST"], "stl": p["STL"],
                "blk": p["BLK"], "tov": p["TOV"], "pf": p["PF"], "plus_minus": p["PLUS_MINUS"],
            }))

    def cat(parts: list[pd.DataFrame], cols: dict[str, str]) -> pd.DataFrame:
        return enforce(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({c: [] for c in cols}), cols)

    return SourceTables(
        games=cat(games_parts, GAME_COLUMNS),
        team_games=cat(team_parts, TEAM_GAME_COLUMNS),
        player_games=cat(player_parts, PLAYER_GAME_COLUMNS),
        dropped=cat(drops, DROPPED_COLUMNS),
    )


def load(cfg: Config, seasons: list[Season], store: RawStore) -> SourceTables:
    """Normalize every requested season from the raw cache."""
    parts = []
    for season in seasons:
        raw: dict[tuple[str, str], dict[str, Any]] = {}
        for stype in SEASON_TYPES:
            for kind in KINDS:
                p = store.path_for(SOURCE, raw_name(season, stype, kind))
                if p.exists():
                    raw[(stype, kind)] = json.loads(p.read_text(encoding="utf-8"))
        parts.append(normalize_season(raw, season))
    return SourceTables.concat(parts)
