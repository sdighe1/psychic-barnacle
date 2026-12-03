"""Reference table of the 30 NBA franchises and their IDs in each source.

Canonical team identifier throughout the project is the NBA tricode
(``GSW``, ``NYK``, ``UTA``...). ESPN uses different abbreviations (``GS``,
``NY``, ``UTAH``) and its own numeric IDs; stats.nba.com uses 1610612xxx IDs.
This is version-controlled reference code, not a data file.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Team:
    """One NBA franchise."""

    tricode: str
    name: str
    espn_id: int
    espn_abbr: str
    nba_id: int


TEAMS: tuple[Team, ...] = (
    Team("ATL", "Atlanta Hawks", 1, "ATL", 1610612737),
    Team("BOS", "Boston Celtics", 2, "BOS", 1610612738),
    Team("BKN", "Brooklyn Nets", 17, "BKN", 1610612751),
    Team("CHA", "Charlotte Hornets", 30, "CHA", 1610612766),
    Team("CHI", "Chicago Bulls", 4, "CHI", 1610612741),
    Team("CLE", "Cleveland Cavaliers", 5, "CLE", 1610612739),
    Team("DAL", "Dallas Mavericks", 6, "DAL", 1610612742),
    Team("DEN", "Denver Nuggets", 7, "DEN", 1610612743),
    Team("DET", "Detroit Pistons", 8, "DET", 1610612765),
    Team("GSW", "Golden State Warriors", 9, "GS", 1610612744),
    Team("HOU", "Houston Rockets", 10, "HOU", 1610612745),
    Team("IND", "Indiana Pacers", 11, "IND", 1610612754),
    Team("LAC", "LA Clippers", 12, "LAC", 1610612746),
    Team("LAL", "Los Angeles Lakers", 13, "LAL", 1610612747),
    Team("MEM", "Memphis Grizzlies", 29, "MEM", 1610612763),
    Team("MIA", "Miami Heat", 14, "MIA", 1610612748),
    Team("MIL", "Milwaukee Bucks", 15, "MIL", 1610612749),
    Team("MIN", "Minnesota Timberwolves", 16, "MIN", 1610612750),
    Team("NOP", "New Orleans Pelicans", 3, "NO", 1610612740),
    Team("NYK", "New York Knicks", 18, "NY", 1610612752),
    Team("OKC", "Oklahoma City Thunder", 25, "OKC", 1610612760),
    Team("ORL", "Orlando Magic", 19, "ORL", 1610612753),
    Team("PHI", "Philadelphia 76ers", 20, "PHI", 1610612755),
    Team("PHX", "Phoenix Suns", 21, "PHX", 1610612756),
    Team("POR", "Portland Trail Blazers", 22, "POR", 1610612757),
    Team("SAC", "Sacramento Kings", 23, "SAC", 1610612758),
    Team("SAS", "San Antonio Spurs", 24, "SA", 1610612759),
    Team("TOR", "Toronto Raptors", 28, "TOR", 1610612761),
    Team("UTA", "Utah Jazz", 26, "UTAH", 1610612762),
    Team("WAS", "Washington Wizards", 27, "WSH", 1610612764),
)

BY_TRICODE: dict[str, Team] = {t.tricode: t for t in TEAMS}
BY_ESPN_ID: dict[int, Team] = {t.espn_id: t for t in TEAMS}
BY_NBA_ID: dict[int, Team] = {t.nba_id: t for t in TEAMS}
TRICODES: frozenset[str] = frozenset(BY_TRICODE)


def tricode_from_espn_id(espn_id: int | str | float) -> str | None:
    """NBA tricode for an ESPN team id, or ``None`` for non-NBA teams (All-Star etc.)."""
    try:
        team = BY_ESPN_ID.get(int(espn_id))
    except (TypeError, ValueError):
        return None
    return team.tricode if team else None


def tricode_from_nba_id(nba_id: int | str | float) -> str | None:
    """NBA tricode for a stats.nba.com team id, or ``None`` if unknown."""
    try:
        team = BY_NBA_ID.get(int(nba_id))
    except (TypeError, ValueError):
        return None
    return team.tricode if team else None
