"""SportsbookReviewsOnline NBA odds archive: download + parse closing lines.

Source: https://www.sportsbookreviewsonline.com/scoresoddsarchives/nba/nbaoddsarchives.htm
(robots.txt allows these pages). One HTML table per season, two rows per game
(visitor then home; ``N`` = neutral site). Columns: Date (MMDD), Rot, VH, Team,
quarter scores, Final, Open, Close, ML, 2H.

``Open``/``Close`` hold the point spread on the *favourite's* row and the game
total on the other row ("pk" = pick'em). We tell them apart by magnitude (a
value > 100 is a total). ``ML`` is the closing American moneyline.

Coverage (checked Dec 2026): full seasons through 2021-22; **2022-23 stops on
Jan 16, 2023**; nothing later. Pages for completed seasons never change, so
they are cached forever.
"""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.config import Config
from ..core.http import PoliteSession
from ..core.rawstore import RawStore
from ..core.seasons import Season
from .odds import american_to_prob, remove_vig_frame

SOURCE = "sbr"

TEAM_ALIASES: dict[str, str] = {
    "Atlanta": "ATL", "Boston": "BOS", "Brooklyn": "BKN", "Charlotte": "CHA", "Chicago": "CHI",
    "Cleveland": "CLE", "Dallas": "DAL", "Denver": "DEN", "Detroit": "DET", "GoldenState": "GSW",
    "Golden State": "GSW", "Houston": "HOU", "Indiana": "IND", "LAClippers": "LAC", "LA Clippers": "LAC",
    "LALakers": "LAL", "LA Lakers": "LAL", "Memphis": "MEM", "Miami": "MIA", "Milwaukee": "MIL",
    "Minnesota": "MIN", "NewOrleans": "NOP", "New Orleans": "NOP", "NewYork": "NYK", "New York": "NYK",
    "OklahomaCity": "OKC", "Oklahoma City": "OKC", "Orlando": "ORL", "Philadelphia": "PHI",
    "Phoenix": "PHX", "Portland": "POR", "Sacramento": "SAC", "SanAntonio": "SAS", "San Antonio": "SAS",
    "Toronto": "TOR", "Utah": "UTA", "Washington": "WAS",
}

LINE_COLUMNS: dict[str, str] = {
    "source": "string", "season": "string", "game_date": "object", "home": "string", "away": "string",
    "neutral": "bool", "home_final": "Int64", "away_final": "Int64",
    "ml_home": "float64", "ml_away": "float64",
    "spread_open_home": "float64", "spread_close_home": "float64",
    "total_open": "float64", "total_close": "float64", "rot_home": "Int64",
}


def available_seasons(cfg: Config, seasons: list[Season]) -> list[Season]:
    """Requested seasons that the archive covers (``markets.sbr.last_season``)."""
    last = Season.parse(cfg["markets"]["sbr"]["last_season"])
    return [s for s in seasons if s <= last]


def raw_name(season: Season) -> str:
    """Cache file name for one season page."""
    return f"nba-odds-{season.label}.html"


def download(cfg: Config, seasons: list[Season], store: RawStore, http: PoliteSession | None,
             offline: bool = False, refresh: bool = False) -> dict[Season, Path]:
    """Cache each covered season's page (completed seasons never expire)."""
    tmpl = cfg["markets"]["sbr"]["url_template"]
    out: dict[Season, Path] = {}
    for s in available_seasons(cfg, seasons):
        out[s] = store.fetch(SOURCE, raw_name(s), tmpl.format(season=s.label), http,
                             max_age=None, offline=offline, refresh=refresh)
    return out


def _num(v: object) -> float:
    s = str(v).strip().lower()
    if s in ("pk", "pick", "p"):
        return 0.0
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return float("nan")


TOTAL_THRESHOLD = 100.0  # NBA totals are ~180-260, spreads are < 30


def split_line(visitor_val: float, home_val: float) -> tuple[float, float]:
    """Return ``(total, home_spread)`` from one Open/Close column pair.

    The favourite's row carries the spread (positive number, points given) and
    the other row carries the total. Home spread is negative when home is
    favoured (``-6.5`` = home gives 6.5). Missing or ambiguous values -> NaN.
    """
    a, b = visitor_val, home_val
    a_tot = not np.isnan(a) and a > TOTAL_THRESHOLD
    b_tot = not np.isnan(b) and b > TOTAL_THRESHOLD
    if a_tot and not b_tot:
        return a, (-b if not np.isnan(b) else np.nan)   # home row has the spread -> home favoured
    if b_tot and not a_tot:
        return b, (a if not np.isnan(a) else np.nan)    # visitor row has the spread -> home underdog
    return np.nan, np.nan


def parse_season(html: str, season: Season) -> pd.DataFrame:
    """Parse one season page into one row per game (see :data:`LINE_COLUMNS`)."""
    tables = pd.read_html(io.StringIO(html))
    df = max(tables, key=len)
    header = [str(c).strip() for c in df.iloc[0]]
    df = df.iloc[1:].copy()
    df.columns = header
    df = df.reset_index(drop=True)
    if len(df) % 2:
        raise ValueError(f"{season}: odd number of team rows ({len(df)})")

    # Dates are MMDD in chronological order; roll the year forward when the month wraps.
    year, prev_month, dates = season.start_year, None, []
    for raw in df["Date"].astype(str):
        mmdd = raw.strip().zfill(4)
        month, day = int(mmdd[:2]), int(mmdd[2:])
        if prev_month is not None and month < prev_month:
            year += 1
        prev_month = month
        dates.append(date(year, month, day))
    df["game_date"] = dates

    rows = []
    for i in range(0, len(df), 2):
        v, h = df.iloc[i], df.iloc[i + 1]
        if v["game_date"] != h["game_date"]:
            raise ValueError(f"{season}: rows {i}/{i + 1} have different dates")
        neutral = str(v["VH"]).strip().upper() == "N"
        lines = {col: split_line(_num(v[col]), _num(h[col])) for col in ("Open", "Close")}
        rows.append({
            "source": SOURCE, "season": season.label, "game_date": v["game_date"],
            "home": TEAM_ALIASES.get(str(h["Team"]).strip(), str(h["Team"]).strip()),
            "away": TEAM_ALIASES.get(str(v["Team"]).strip(), str(v["Team"]).strip()),
            "neutral": neutral,
            "home_final": _num(h["Final"]), "away_final": _num(v["Final"]),
            "ml_home": _num(h["ML"]), "ml_away": _num(v["ML"]),
            "spread_open_home": lines["Open"][1], "spread_close_home": lines["Close"][1],
            "total_open": lines["Open"][0], "total_close": lines["Close"][0],
            "rot_home": _num(h["Rot"]),
        })
    out = pd.DataFrame(rows)
    for c, t in LINE_COLUMNS.items():
        out[c] = out[c].astype(t) if t != "object" else out[c]
    return out[list(LINE_COLUMNS)]


def implied_probabilities(lines: pd.DataFrame, method: str) -> pd.DataFrame:
    """Add raw and vig-free home/away win probabilities from the closing moneylines."""
    out = lines.copy()
    out["p_home_raw"] = out["ml_home"].map(american_to_prob)
    out["p_away_raw"] = out["ml_away"].map(american_to_prob)
    out["overround"] = out["p_home_raw"] + out["p_away_raw"] - 1.0
    out["p_home_novig"], out["p_away_novig"] = remove_vig_frame(out["p_home_raw"], out["p_away_raw"], method)
    out["vig_method"] = method
    return out


def load(cfg: Config, seasons: list[Season], store: RawStore) -> pd.DataFrame:
    """Parse every cached season page into a single lines table with implied probabilities."""
    parts = []
    for s in available_seasons(cfg, seasons):
        p = store.path_for(SOURCE, raw_name(s))
        if p.exists():
            parts.append(parse_season(p.read_text(encoding="utf-8", errors="replace"), s))
    if not parts:
        return pd.DataFrame(columns=list(LINE_COLUMNS))
    return implied_probabilities(pd.concat(parts, ignore_index=True), cfg["markets"]["vig_method"])
