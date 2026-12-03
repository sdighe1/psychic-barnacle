"""Locations of every city the games table has hosted a game in (for travel features).

Coordinates are approximate arena locations (decimal degrees); time zones are IANA names, so UTC
offsets are computed per date (daylight saving included). This is version-controlled reference code,
not a data file. Games in a city missing from this table fall back to the home team's usual city.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd


@dataclass(frozen=True)
class Location:
    """A venue city."""

    lat: float
    lon: float
    tz: str


CITIES: dict[str, Location] = {
    "Atlanta": Location(33.757, -84.396, "America/New_York"),
    "Austin": Location(30.282, -97.732, "America/Chicago"),
    "Berlin": Location(52.507, 13.443, "Europe/Berlin"),
    "Boston": Location(42.366, -71.062, "America/New_York"),
    "Brooklyn": Location(40.683, -73.976, "America/New_York"),
    "Charlotte": Location(35.225, -80.839, "America/New_York"),
    "Chicago": Location(41.881, -87.674, "America/Chicago"),
    "Cleveland": Location(41.497, -81.688, "America/New_York"),
    "Dallas": Location(32.790, -96.810, "America/Chicago"),
    "Denver": Location(39.749, -105.008, "America/Denver"),
    "Detroit": Location(42.341, -83.055, "America/Detroit"),
    "Houston": Location(29.751, -95.362, "America/Chicago"),
    "Indianapolis": Location(39.764, -86.155, "America/Indiana/Indianapolis"),
    "Inglewood": Location(33.945, -118.343, "America/Los_Angeles"),
    "Las Vegas": Location(36.103, -115.178, "America/Los_Angeles"),
    "London": Location(51.503, 0.003, "Europe/London"),
    "Los Angeles": Location(34.043, -118.267, "America/Los_Angeles"),
    "Manchester": Location(53.486, -2.196, "Europe/London"),
    "Memphis": Location(35.138, -90.051, "America/Chicago"),
    "Mexico City": Location(19.488, -99.182, "America/Mexico_City"),
    "Miami": Location(25.781, -80.188, "America/New_York"),
    "Milwaukee": Location(43.045, -87.917, "America/Chicago"),
    "Minneapolis": Location(44.979, -93.276, "America/Chicago"),
    "New Orleans": Location(29.949, -90.082, "America/Chicago"),
    "New York": Location(40.751, -73.993, "America/New_York"),
    "Oklahoma City": Location(35.463, -97.515, "America/Chicago"),
    "Orlando": Location(28.539, -81.384, "America/New_York"),
    "Paris": Location(48.839, 2.379, "Europe/Paris"),
    "Philadelphia": Location(39.901, -75.172, "America/New_York"),
    "Phoenix": Location(33.446, -112.071, "America/Phoenix"),
    "Portland": Location(45.532, -122.667, "America/Los_Angeles"),
    "Sacramento": Location(38.580, -121.500, "America/Los_Angeles"),
    "Salt Lake City": Location(40.768, -111.901, "America/Denver"),
    "San Antonio": Location(29.427, -98.438, "America/Chicago"),
    "San Francisco": Location(37.768, -122.388, "America/Los_Angeles"),
    "Tampa": Location(27.943, -82.452, "America/New_York"),
    "Toronto": Location(43.643, -79.379, "America/Toronto"),
    "Washington": Location(38.898, -77.021, "America/New_York"),
}

HOME_CITY: dict[str, str] = {
    "ATL": "Atlanta", "BKN": "Brooklyn", "BOS": "Boston", "CHA": "Charlotte", "CHI": "Chicago",
    "CLE": "Cleveland", "DAL": "Dallas", "DEN": "Denver", "DET": "Detroit", "GSW": "San Francisco",
    "HOU": "Houston", "IND": "Indianapolis", "LAC": "Los Angeles", "LAL": "Los Angeles", "MEM": "Memphis",
    "MIA": "Miami", "MIL": "Milwaukee", "MIN": "Minneapolis", "NOP": "New Orleans", "NYK": "New York",
    "OKC": "Oklahoma City", "ORL": "Orlando", "PHI": "Philadelphia", "PHX": "Phoenix", "POR": "Portland",
    "SAC": "Sacramento", "SAS": "San Antonio", "TOR": "Toronto", "UTA": "Salt Lake City", "WAS": "Washington",
}

# Approximate arena elevation (metres) of the cities above 1,000 m; every other city is near sea level
# for this purpose.
ELEVATION_M: dict[str, float] = {"Denver": 1609.0, "Salt Lake City": 1288.0, "Mexico City": 2240.0}
HIGH_ALTITUDE_M = 1000.0

EARTH_RADIUS_KM = 6371.0


def venue_city(city: object, home_team: str) -> str:
    """The game's city if we know it, else the home team's usual city."""
    c = str(city) if isinstance(city, str) else ""
    return c if c in CITIES else HOME_CITY[home_team]


def haversine_km(a: Location, b: Location) -> float:
    """Great-circle distance between two locations."""
    p1, p2 = math.radians(a.lat), math.radians(b.lat)
    dp, dl = p2 - p1, math.radians(b.lon - a.lon)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


@lru_cache(maxsize=4096)
def _offset(tz: str, day: str) -> float:
    return pd.Timestamp(day).tz_localize(ZoneInfo(tz)).utcoffset().total_seconds() / 3600.0


def utc_offset_hours(loc: Location, when: pd.Timestamp) -> float:
    """UTC offset of ``loc`` on the (UTC) date of ``when`` (e.g. -5.0 for New York in winter)."""
    return _offset(loc.tz, when.tz_convert("UTC").strftime("%Y-%m-%d") + " 12:00")
