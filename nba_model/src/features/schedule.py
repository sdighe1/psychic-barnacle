"""Rest and travel features from the schedule (pre-game information: dates, teams, venues).

For each team in each game, looking only at that team's **previous** games:

* ``days_since``: calendar days (US Eastern game dates) since its last game; ``rest`` = ``days_since - 1``
  capped at ``rest_cap`` (a back-to-back has rest 0; a season opener gets the cap);
* ``b2b``: played yesterday. The away team's ``b2b`` is the road back-to-back;
* ``three_in_four``: this is its third game in four nights;
* ``travel_km``: great-circle distance from the previous game's city to this one;
* ``tz_east`` / ``tz_west``: hours of time-zone change eastward / westward (daylight saving aware).

Travel and time-zone change count only when the previous game was at most ``travel_window_days`` earlier;
after a longer break the trip no longer matters, so they are set to 0.

:func:`game_context` adds per-game flags, also known in advance:

* ``postseason``: a playoff or play-in game;
* ``altitude_home``: the home team plays in its own arena and that arena is high (>= 1,000 m: Denver,
  Salt Lake City). Neutral-site games at altitude (Mexico City) don't count: neither team lives there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..core.venues import (CITIES, ELEVATION_M, HIGH_ALTITUDE_M, HOME_CITY, haversine_km, utc_offset_hours,
                           venue_city)

SIDES = ("home", "away")
TEAM_FEATURES = ("days_since", "rest", "b2b", "three_in_four", "travel_km", "tz_east", "tz_west")


@dataclass(frozen=True)
class ScheduleParams:
    """``model.adjustments.schedule`` in ``config.yaml``."""

    rest_cap: int = 3
    travel_window_days: int = 3

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None) -> "ScheduleParams":
        """Build from config (missing keys keep their defaults)."""
        return cls(**{k: int(v) for k, v in (d or {}).items()})


def team_schedule(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game: ``game_id, team, side, tipoff_utc, game_date, city``.

    Uses only pre-game columns, so it works on an as-of view's (masked) schedule too.
    """
    rows = []
    for side, team_col in (("home", "home_team"), ("away", "away_team")):
        d = games[["game_id", "tipoff_utc", "game_date", "home_team", "venue_city"]].copy()
        d["team"] = games[team_col].to_numpy()
        d["side"] = side
        rows.append(d)
    long = pd.concat(rows, ignore_index=True)
    long["city"] = [venue_city(c, h) for c, h in zip(long["venue_city"], long["home_team"])]
    return long[["game_id", "team", "side", "tipoff_utc", "game_date", "city"]].sort_values(
        ["team", "tipoff_utc", "game_id"]).reset_index(drop=True)


def rest_travel(games: pd.DataFrame, params: ScheduleParams | None = None) -> pd.DataFrame:
    """Rest and travel features for every game, wide (``<feature>_home`` / ``<feature>_away``).

    Args:
        games: Games table (or an as-of schedule); only pre-game columns are read.
        params: Caps and windows.
    """
    p = params or ScheduleParams()
    ts = team_schedule(games)
    gd = pd.to_datetime(ts["game_date"])
    grp = ts.groupby("team", sort=False)
    prev_date, prev2_date = grp["game_date"].shift(1), grp["game_date"].shift(2)
    prev_city = grp["city"].shift(1)
    days = (gd - pd.to_datetime(prev_date)).dt.days
    ts["days_since"] = days
    ts["rest"] = (days - 1).clip(lower=0, upper=p.rest_cap).fillna(p.rest_cap)
    ts["b2b"] = days.eq(1).astype(float)
    ts["three_in_four"] = ((gd - pd.to_datetime(prev2_date)).dt.days <= 3).astype(float)
    near = days.le(p.travel_window_days) & prev_city.notna()
    km, east, west = np.zeros(len(ts)), np.zeros(len(ts)), np.zeros(len(ts))
    for i in np.flatnonzero(near.to_numpy()):
        a, b = CITIES[prev_city.iat[i]], CITIES[ts["city"].iat[i]]
        km[i] = haversine_km(a, b)
        shift = utc_offset_hours(b, ts["tipoff_utc"].iat[i]) - utc_offset_hours(a, ts["tipoff_utc"].iat[i])
        east[i], west[i] = max(shift, 0.0), max(-shift, 0.0)
    ts["travel_km"], ts["tz_east"], ts["tz_west"] = km, east, west
    wide = ts.pivot(index="game_id", columns="side", values=list(TEAM_FEATURES))
    wide.columns = [f"{f}_{s}" for f, s in wide.columns]
    return wide.reset_index()


POSTSEASON_TYPES = ("playoff", "play_in")


def game_context(games: pd.DataFrame) -> pd.DataFrame:
    """``game_id, postseason, altitude_home`` (see the module docstring). Reads pre-game columns only."""
    city = [venue_city(c, h) for c, h in zip(games["venue_city"], games["home_team"])]
    neutral = games["neutral_site"].fillna(False).astype(bool).to_numpy()
    high = np.array([ELEVATION_M.get(c, 0.0) >= HIGH_ALTITUDE_M for c in city])
    own = np.array([c == HOME_CITY.get(h) for c, h in zip(city, games["home_team"])])
    return pd.DataFrame({"game_id": games["game_id"].to_numpy(),
                         "postseason": games["season_type"].isin(POSTSEASON_TYPES).astype(float).to_numpy(),
                         "altitude_home": (high & own & ~neutral).astype(float)})
