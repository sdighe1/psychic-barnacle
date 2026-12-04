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
    g["venue_city"] = None                       # real schema column; None -> the home team's city
    return League(g, offs, defs, paces, hca_eff)


def simulate_players(games: pd.DataFrame, roster: int = 10, p_absent: float = 0.1, seed: int = 0) -> pd.DataFrame:
    """Player rows for simulated games: fixed rosters, random absences (no effect on the scores)."""
    rng = np.random.default_rng(seed)
    base_min = np.linspace(36, 8, roster)
    rows = []
    for g in games.itertuples(index=False):
        for team, opp, home in ((g.home_team, g.away_team, True), (g.away_team, g.home_team, False)):
            out = rng.random(roster) < p_absent
            mins = np.where(out, 0.0, base_min)
            mins = mins * 240.0 / mins.sum()
            for k in range(roster):
                played = not out[k]
                rows.append({"game_id": g.game_id, "team": team, "player_id": f"{team}_{k}",
                             "minutes": float(mins[k]) if played else np.nan,
                             "pts": float(rng.poisson(mins[k] * (0.6 - 0.04 * k))) if played else np.nan,
                             "fgm": 4.0 if played else np.nan, "fga": 9.0 if played else np.nan,
                             "ftm": 1.0, "fta": 2.0, "oreb": 1.0, "dreb": 3.0, "ast": 2.0, "stl": 1.0,
                             "blk": 0.0, "tov": 1.0, "pf": 2.0,
                             "plus_minus": float(rng.normal(0, 8)) if played else np.nan,
                             "did_not_play": not played, "played": played, "starter": played and k < 5,
                             "is_home": home, "opponent": opp,
                             "season": g.season, "tipoff_utc": g.tipoff_utc,
                             "result_available_utc": g.result_available_utc})
    return pd.DataFrame(rows)


def simulate_team_box(games: pd.DataFrame, seed: int = 0, p3: float = 0.36, pft: float = 0.78) -> pd.DataFrame:
    """Team shooting rows for simulated games (pure noise around fixed rates; not tied to the scores)."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in games.itertuples(index=False):
        for team in (g.home_team, g.away_team):
            fg3a, fta = int(rng.poisson(35)), int(rng.poisson(22))
            rows.append({"game_id": g.game_id, "team": team, "season": g.season,
                         "result_available_utc": g.result_available_utc,
                         "fg3a": float(fg3a), "fg3m": float(rng.binomial(fg3a, p3)),
                         "fta": float(fta), "ftm": float(rng.binomial(fta, pft))})
    return pd.DataFrame(rows)


def simulate_stints(games: pd.DataFrame, player_games: pd.DataFrame, ratings: dict[str, float],
                    hca: float = 3.0, stints_per_game: int = 12, noise: float = 13.0, seed: int = 0,
                    scoring: dict[str, float] | None = None, total_noise: float = 0.0,
                    shots: bool = False) -> pd.DataFrame:
    """Stints (``src.ingest.pbp.STINT_COLUMNS``) whose margins follow the given player ratings.

    Each stint is ``2880 / stints_per_game`` seconds; lineups are five of the players who played, drawn
    with probability proportional to minutes. Stint margin = length share x (home edge + sum of home ratings
    - sum of away ratings) + normal noise (``noise`` = SD over a whole game). With ``scoring``, the stint
    total = share x (216 + sum of all ten players' scoring effects) + normal noise (``total_noise``). With
    ``shots``, each side's 3-point and free-throw attempts and makes are drawn (36% / 78%) and their luck
    (makes above expectation, in points) is added to that side's points.
    """
    rng = np.random.default_rng(seed)
    played = player_games[player_games["minutes"].fillna(0) > 0]
    by = {(gid, team): (g["player_id"].to_numpy(str), g["minutes"].to_numpy(float))
          for (gid, team), g in played.groupby(["game_id", "team"], sort=False)}
    sec = 2880.0 / stints_per_game
    share = sec / 2880.0
    rows = []
    for g in games.itertuples(index=False):
        if any((g.game_id, t) not in by or len(by[(g.game_id, t)][0]) < 5 for t in (g.home_team, g.away_team)):
            continue                                       # no full lineup: no play-by-play
        site = 0.0 if g.neutral_site else 1.0
        for k in range(stints_per_game):
            lineups = []
            for team in (g.home_team, g.away_team):
                ids, mins = by[(g.game_id, team)]
                lineups.append(sorted(rng.choice(ids, size=5, replace=False, p=mins / mins.sum())))
            h, a = lineups
            m = share * (site * hca + sum(ratings[p] for p in h) - sum(ratings[p] for p in a)) \
                + rng.normal(0, noise * np.sqrt(share))
            tot = 18.0
            if scoring is not None:
                tot = share * (216.0 + sum(scoring[p] for p in (*h, *a))) + rng.normal(0, total_noise * np.sqrt(share))
            hp, ap = tot / 2 + m / 2, tot / 2 - m / 2
            extra: dict[str, float] = {}
            if shots:
                for side in ("h", "a"):
                    f3a, fta = rng.poisson(3.0), rng.poisson(2.0)
                    f3m, ftm = rng.binomial(f3a, 0.36), rng.binomial(fta, 0.78)
                    extra.update({f"{side}_fg3a": f3a, f"{side}_fg3m": f3m, f"{side}_fta": fta, f"{side}_ftm": ftm})
                    luck = 3 * (f3m - 0.36 * f3a) + (ftm - 0.78 * fta)
                    if side == "h":
                        hp += luck
                    else:
                        ap += luck
            rows.append({"game_id": g.game_id, "period": 1 + k * 4 // stints_per_game, "start_s": k * sec,
                         "end_s": (k + 1) * sec, "seconds": sec, "home_pts": hp, "away_pts": ap,
                         **{f"h{i + 1}": p for i, p in enumerate(h)}, **{f"a{i + 1}": p for i, p in enumerate(a)},
                         **extra})
    return pd.DataFrame(rows)
