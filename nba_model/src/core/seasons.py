"""Season labels, season ranges and special-season flags."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

_LABEL_RE = re.compile(r"^(\d{4})-(\d{2})$")


@dataclass(frozen=True, order=True)
class Season:
    """An NBA season identified by its end year (2024-25 -> ``end_year=2025``)."""

    end_year: int

    @property
    def start_year(self) -> int:
        """Calendar year the season starts in."""
        return self.end_year - 1

    @property
    def label(self) -> str:
        """NBA-style label, e.g. ``"2024-25"``."""
        return f"{self.start_year}-{self.end_year % 100:02d}"

    @property
    def nba_api_label(self) -> str:
        """Label format used by stats.nba.com (same as :attr:`label`)."""
        return self.label

    def is_open(self, today: date) -> bool:
        """True if the season may still produce new games (before July 1 of its end year)."""
        return today < date(self.end_year, 7, 1)

    @classmethod
    def parse(cls, label: str | int) -> "Season":
        """Parse ``"2024-25"`` (or an end-year int like ``2025``)."""
        if isinstance(label, int):
            return cls(label)
        m = _LABEL_RE.match(str(label).strip())
        if not m:
            raise ValueError(f"bad season label {label!r}; expected like '2024-25'")
        start = int(m.group(1))
        end2 = int(m.group(2))
        if (start + 1) % 100 != end2:
            raise ValueError(f"bad season label {label!r}: years are not consecutive")
        return cls(start + 1)

    def __str__(self) -> str:
        return self.label


def season_range(first: str, last: str) -> list[Season]:
    """All seasons from ``first`` to ``last`` inclusive."""
    a, b = Season.parse(first), Season.parse(last)
    if b < a:
        raise ValueError(f"season range is empty: {first} .. {last}")
    return [Season(y) for y in range(a.end_year, b.end_year + 1)]


def season_for_date(d: date) -> Season:
    """Season a calendar date belongs to (seasons roll over on July 1)."""
    return Season(d.year + 1 if d.month >= 7 else d.year)


SEASON_FLAG_NORMAL = "normal"
SEASON_FLAG_BUBBLE = "bubble"
SEASON_FLAG_LIMITED_FANS = "limited_fans"


def season_flag(season: Season, game_date: date, flags_cfg: dict) -> str:
    """Classify a game as ``normal``, ``bubble`` or ``limited_fans``.

    Args:
        season: The game's season.
        game_date: Local (ET) date of the game.
        flags_cfg: The ``season_flags`` section of the config.
    """
    bubble = flags_cfg.get("bubble") or {}
    if bubble and season == Season.parse(bubble["season"]):
        if game_date >= date.fromisoformat(str(bubble["start_date"])):
            return SEASON_FLAG_BUBBLE
    limited = (flags_cfg.get("limited_fans") or {}).get("seasons", [])
    if season in {Season.parse(s) for s in limited}:
        return SEASON_FLAG_LIMITED_FANS
    return SEASON_FLAG_NORMAL
