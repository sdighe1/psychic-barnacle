"""A simulated league with known true ratings, in the processed ``games`` schema (for model tests)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.ratings import TEAM_CODES


@dataclass
class League:
    """Simulated games plus the truth they were drawn from (per season)."""

    games: pd.DataFrame
    off: dict[str, np.ndarray]
    deff: dict[str, np.ndarray]
    pace: dict[str, np.ndarray]
    hca_eff: float


def simulate(seasons: tuple[str, ...] = ("2020-21", "2021-22"), games_per_day: int = 7, days: int = 150,
             noise: float = 11.0, hca_eff: float = 3.0, seed: int = 0, persistence: float = 0.6,
             neutral_every: int = 0) -> League:
    """Round-robin-ish random schedule; per-100 efficiencies drawn around the true ratings.

    Each season's true ratings = ``persistence`` x last season's + fresh noise. Results become public
    4 hours after tip-off. ``neutral_every`` > 0 makes every n-th game a neutral-site game.
    """
    rng = np.random.default_rng(seed)
    n = len(TEAM_CODES)
    rows, offs, defs, paces = [], {}, {}, {}
    o, d, pc = rng.normal(0, 3, n), rng.normal(0, 3, n), rng.normal(0, 2, n)
    gid = 0
    for si, season in enumerate(seasons):
        if si:
            o = persistence * o + rng.normal(0, 3 * np.sqrt(1 - persistence ** 2), n)
            d = persistence * d + rng.normal(0, 3 * np.sqrt(1 - persistence ** 2), n)
            pc = persistence * pc + rng.normal(0, 2 * np.sqrt(1 - persistence ** 2), n)
        offs[season], defs[season], paces[season] = o.copy(), d.copy(), pc.copy()
        start = pd.Timestamp(f"{int(season[:4])}-10-20 23:00", tz="UTC")
        for day in range(days):
            perm = rng.permutation(n)
            for k in range(games_per_day):
                h, a = int(perm[2 * k]), int(perm[2 * k + 1])
                gid += 1
                neutral = bool(neutral_every and gid % neutral_every == 0)
                s = 0.0 if neutral else 1.0
                pace = 99.0 + pc[h] + pc[a] + rng.normal(0, 3)
                eh = 112.0 + s * hca_eff / 2 + o[h] - d[a] + rng.normal(0, noise)
                ea = 112.0 - s * hca_eff / 2 + o[a] - d[h] + rng.normal(0, noise)
                hp, ap = int(round(eh * pace / 100)), int(round(ea * pace / 100))
                if hp == ap:
                    hp += 1
                tip = start + pd.Timedelta(days=day, minutes=30 * k)
                rows.append({"game_id": f"g{gid:05d}", "season": season, "season_type": "regular",
                             "status": "final", "game_date": tip.date(), "tipoff_utc": tip,
                             "result_available_utc": tip + pd.Timedelta(hours=4),
                             "home_team": TEAM_CODES[h], "away_team": TEAM_CODES[a], "neutral_site": neutral,
                             "home_pts": hp, "away_pts": ap, "possessions": pace, "pace": pace,
                             "game_minutes": 48.0})
    g = pd.DataFrame(rows)
    g["margin"] = g["home_pts"] - g["away_pts"]
    g["total"] = g["home_pts"] + g["away_pts"]
    g["home_win"] = g["margin"] > 0
    return League(g, offs, defs, paces, hca_eff)
