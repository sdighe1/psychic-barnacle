"""Missing-player features: who is missing today, weighted by how much each player matters.

For each team in each game, over its **rotation players** (expected minutes >= ``rotation_min_minutes``)::

    d_p        = share_p - appears_p
    miss_min   = sum_p d_p * m_p                       (rotation minutes missing)
    miss_<v>   = sum_p d_p * m_p * rate_p(<v>)         (value missing, per metric <v>)

* ``appears_p``: 1 if the player plays in this game. **For backtesting this is inferred from who actually
  played**, as a stand-in for the pre-game injury report; live use must supply it from injury reports.
  It is the *only* same-game information used, and it is passed in separately (:func:`appearances`).
* ``share_p``: the player's share of the team's recent games, weighted with the same decay as the team
  ratings (``share_half_life_days``). The team rating already reflects the lineups it was estimated on,
  so only the *change* from the usual lineup counts. A star out for weeks stops counting as the rating
  adapts; a returning star counts positive.
* ``m_p``: expected minutes when he plays (decayed average, ``minutes_half_life_days``).
* ``rate_p``: value per minute relative to an average player, from earlier games only, decayed
  (``value_half_life_days``) and shrunk toward 0 by ``value_prior_minutes`` of average play:

  * ``box``: Hollinger Game Score per minute, minus the league average per minute;
  * ``pm``: plus-minus minus the team's margin times the share of the game he played (on-court
    differential relative to his team).

A positive feature means value is missing. The ratings use the team's results; these use the player rows.
Results feed the state only once public (``result_available_utc``), as everywhere else.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

_DAY = 86400.0
METRICS = ("box", "pm")
FEATURES = ("miss_min", "miss_box", "miss_pm", "n_missing")


@dataclass(frozen=True)
class PlayerParams:
    """``model.adjustments.players`` in ``config.yaml``."""

    rotation_min_minutes: float = 12.0
    share_half_life_days: float = 60.0
    minutes_half_life_days: float = 30.0
    value_half_life_days: float = 365.0
    value_prior_minutes: float = 300.0

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None) -> "PlayerParams":
        """Build from config (missing keys keep their defaults)."""
        return cls(**{k: float(v) for k, v in (d or {}).items()})


def game_score(p: pd.DataFrame) -> pd.Series:
    """Hollinger Game Score from box-score columns."""
    f = p.fillna({c: 0.0 for c in ("pts", "fgm", "fga", "fta", "ftm", "oreb", "dreb", "stl", "ast", "blk", "pf", "tov")})
    return (f["pts"] + 0.4 * f["fgm"] - 0.7 * f["fga"] - 0.4 * (f["fta"] - f["ftm"]) + 0.7 * f["oreb"]
            + 0.3 * f["dreb"] + f["stl"] + 0.7 * f["ast"] + 0.7 * f["blk"] - 0.4 * f["pf"] - f["tov"])


def appearances(player_games: pd.DataFrame) -> dict[str, dict[str, frozenset[str]]]:
    """``game_id -> team -> players who played (minutes > 0)``: the stand-in for pre-game availability."""
    pl = player_games[player_games["minutes"].fillna(0) > 0]
    out: dict[str, dict[str, frozenset[str]]] = defaultdict(dict)
    for (gid, team), g in pl.groupby(["game_id", "team"], sort=False):
        out[str(gid)][str(team)] = frozenset(g["player_id"].astype(str))
    return dict(out)


def _rate(half_life: float) -> float:
    return 0.0 if not math.isfinite(half_life) else math.log(2.0) / half_life


class PlayerState:
    """Decayed player/team sums, fed with results in the order they become public.

    Sums are stored scaled by ``exp(rate * (t - t0))`` so that decaying is a lookup-time multiplication.
    """

    def __init__(self, p: PlayerParams, t0: float) -> None:
        self.p, self.t0 = p, t0
        self.ls, self.lm, self.lv = (_rate(p.share_half_life_days), _rate(p.minutes_half_life_days),
                                     _rate(p.value_half_life_days))
        self.team_w: dict[str, float] = defaultdict(float)
        self.team_players: dict[str, set[str]] = defaultdict(set)
        self.appeared: dict[tuple[str, str], float] = defaultdict(float)
        self.min_num: dict[str, float] = defaultdict(float)
        self.min_den: dict[str, float] = defaultdict(float)
        self.val: dict[str, dict[str, float]] = {m: defaultdict(float) for m in METRICS}
        self.val_min: dict[str, float] = defaultdict(float)
        self.lg_gmsc, self.lg_min = 0.0, 0.0

    def _e(self, lam: float, t: float) -> float:
        return math.exp(lam * (t - self.t0))

    def update(self, t: float, team_rows: Mapping[str, "_Rows"], margins: Mapping[str, float]) -> None:
        """Add one final game. ``team_rows``: team -> its played rows; ``margins``: team -> its margin."""
        es, em, ev = self._e(self.ls, t), self._e(self.lm, t), self._e(self.lv, t)
        for team, r in team_rows.items():
            self.team_w[team] += es
            self.lg_gmsc += float(r.gmsc.sum())
            self.lg_min += float(r.minutes.sum())
            lg_rate = self.lg_gmsc / self.lg_min if self.lg_min else 0.0
            for pid, mn, gs, pmv in zip(r.pids, r.minutes, r.gmsc, r.pm):
                self.appeared[(team, pid)] += es
                self.team_players[team].add(pid)
                self.min_num[pid] += mn * em
                self.min_den[pid] += em
                self.val["box"][pid] += (gs - lg_rate * mn) * ev
                self.val["pm"][pid] += (pmv - margins[team] * mn / 48.0) * ev
                self.val_min[pid] += mn * ev

    def features(self, t: float, team: str, appears: frozenset[str]) -> dict[str, float]:
        """Missing-player features for ``team`` at time ``t`` given who appears."""
        out = {f: 0.0 for f in FEATURES}
        w = self.team_w.get(team, 0.0)
        if w <= 0:
            return out
        dv = math.exp(-self.lv * (t - self.t0))
        k = self.p.value_prior_minutes
        gone = [pid for pid in self.team_players[team]
                if pid not in appears and self.appeared.get((team, pid), 0.0) < 1e-4 * w]
        self.team_players[team].difference_update(gone)        # long gone: share ~ 0, re-added if he plays again
        for pid in self.team_players[team] | appears:
            den = self.min_den.get(pid, 0.0)
            if den <= 0:
                continue
            m = self.min_num[pid] / den
            if m < self.p.rotation_min_minutes:
                continue
            share = self.appeared.get((team, pid), 0.0) / w
            a = 1.0 if pid in appears else 0.0
            d = share - a
            if abs(d) < 1e-6:
                continue
            vmin = self.val_min[pid] * dv
            out["miss_min"] += d * m
            for metric in METRICS:
                out[f"miss_{metric}"] += d * m * (self.val[metric][pid] * dv) / (vmin + k)
            if a == 0.0 and share >= 0.5:
                out["n_missing"] += 1
        return out


@dataclass
class _Rows:
    """One team's played rows in one game, as arrays."""

    pids: list[str]
    minutes: np.ndarray
    gmsc: np.ndarray
    pm: np.ndarray


def _rows_by_game(player_games: pd.DataFrame) -> dict[str, dict[str, _Rows]]:
    pl = player_games[player_games["minutes"].fillna(0) > 0].copy()
    pl["_gmsc"] = game_score(pl)
    pl["_pm"] = pl["plus_minus"].fillna(0.0)
    out: dict[str, dict[str, _Rows]] = defaultdict(dict)
    for (gid, team), g in pl.groupby(["game_id", "team"], sort=False):
        out[str(gid)][str(team)] = _Rows(g["player_id"].astype(str).tolist(), g["minutes"].to_numpy(float),
                                         g["_gmsc"].to_numpy(float), g["_pm"].to_numpy(float))
    return dict(out)


def missing_player_features(games: pd.DataFrame, player_games: pd.DataFrame,
                            appear: Mapping[str, Mapping[str, frozenset[str]]],
                            params: PlayerParams | None = None,
                            game_ids: set[str] | None = None) -> pd.DataFrame:
    """Features for every game (or ``game_ids``) as of its tip-off, wide (``<feature>_home`` / ``_away``).

    Args:
        games: Games table. Final games feed the player state once their result is public.
        player_games: Player rows (history). Only rows of games public before a tip-off are used for it.
        appear: Who appears in each game (:func:`appearances`). Games without an entry get NaN features.
        params: Hyperparameters.
        game_ids: Restrict the output to these games.
    """
    p = params or PlayerParams()
    tip = games["tipoff_utc"].map(lambda x: x.timestamp() / _DAY)
    t0 = float(tip.min()) if len(games) else 0.0
    st = PlayerState(p, t0)
    fin = games[games["status"].eq("final")].assign(
        avail=lambda d: d["result_available_utc"].map(lambda x: x.timestamp() / _DAY),
        tip=lambda d: d["tipoff_utc"].map(lambda x: x.timestamp() / _DAY)).sort_values(["avail", "game_id"])
    rows_by_game = _rows_by_game(player_games)
    q = games.assign(tip=tip).sort_values(["tip", "game_id"])
    if game_ids is not None:
        q = q[q["game_id"].isin(game_ids)]
    res = list(fin.itertuples(index=False))
    ri, out = 0, []
    for g in q.itertuples(index=False):
        while ri < len(res) and res[ri].avail < g.tip:
            r = res[ri]
            pr = rows_by_game.get(str(r.game_id))
            if pr is not None and np.isfinite(float(r.home_pts)):
                m = float(r.home_pts) - float(r.away_pts)
                st.update(r.tip, pr, {r.home_team: m, r.away_team: -m})
            ri += 1
        rec: dict[str, Any] = {"game_id": g.game_id}
        ap = appear.get(str(g.game_id))
        for side, team in (("home", g.home_team), ("away", g.away_team)):
            if ap is None or team not in ap:
                rec.update({f"{f}_{side}": np.nan for f in FEATURES})
            else:
                rec.update({f"{f}_{side}": v for f, v in st.features(g.tip, team, ap[team]).items()})
        out.append(rec)
    cols = ["game_id"] + [f"{f}_{s}" for f in FEATURES for s in ("home", "away")]
    return pd.DataFrame(out, columns=cols)
