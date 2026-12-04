"""Expected minutes for each player who appears in a game (Phase 4d).

A linear model of a player's minutes when he plays, from information public before tip-off plus **who
appears** (the same same-game input as :mod:`src.features.players`):

* ``m_long``, ``m_short``: decayed average minutes when playing (half-lives ``long_half_life_days``,
  ``short_half_life_days``) and ``last``: minutes in his last game;
* ``start_rate``: decayed share of his games he started (earlier games only; today's starters are not used);
* ``missed``: the team's games he missed since he last played for it (``returning`` = missed > 0,
  ``log_missed`` and ``returning x m_long``: players coming back play less);
* ``new_team``: first game for this team (trades, signings);
* ``out_x_start``, ``out_x_bench``: minutes of the team's usual rotation players (expected minutes >=
  ``usual_min_minutes``, weighted by their share of the team's recent games) who are **not** appearing today,
  per 48 minutes, times the player's start rate / bench rate: who absorbs the minutes of missing teammates.

Coefficients are fitted by least squares on the tune seasons (:func:`fit`) and applied to every game.
Predictions are clipped to [0, 48]. Players never seen before get no prediction.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import pandas as pd

_DAY = 86400.0
PREDICTORS = ("m_long", "m_short", "last", "start_rate", "returning", "log_missed", "returning_x_m", "new_team",
              "out_x_start", "out_x_bench")
_KEY = ("game_id", "team", "player_id")


@dataclass(frozen=True)
class MinutesParams:
    """``model.adjustments.minutes`` in ``config.yaml``."""

    long_half_life_days: float = 30.0
    short_half_life_days: float = 7.0
    start_half_life_days: float = 30.0
    share_half_life_days: float = 60.0
    usual_min_minutes: float = 14.0

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None) -> "MinutesParams":
        """Build from config (unknown keys are an error)."""
        bad = set(d or {}) - {f.name for f in fields(cls)}
        if bad:
            raise ValueError(f"unknown minutes settings {sorted(bad)}")
        return cls(**{k: float(v) for k, v in (d or {}).items()})


class _Sum:
    """Exponentially decayed sums keyed by anything (stored scaled; ratios need no unscaling)."""

    def __init__(self, half_life: float, t0: float) -> None:
        self.lam = math.log(2.0) / half_life if math.isfinite(half_life) else 0.0
        self.t0 = t0
        self.v: dict[Any, float] = defaultdict(float)

    def add(self, key: Any, x: float, t: float) -> None:
        if self.lam * (t - self.t0) > 30:
            f = math.exp(-self.lam * (t - self.t0))
            for k in self.v:
                self.v[k] *= f
            self.t0 = t
        self.v[key] += x * math.exp(self.lam * (t - self.t0))

    def get(self, key: Any) -> float:
        return self.v.get(key, 0.0)


def predictors(games: pd.DataFrame, player_games: pd.DataFrame,
               appear: Mapping[str, Mapping[str, frozenset[str]]], params: MinutesParams | None = None,
               game_ids: set[str] | None = None) -> pd.DataFrame:
    """Pre-game predictors for every player who appears (players with earlier games only).

    Returns ``game_id, team, player_id, season`` + :data:`PREDICTORS`. No outcome columns.
    """
    p = params or MinutesParams()
    g = games.assign(game_id=games["game_id"].astype(str))
    pl = player_games[player_games["minutes"].fillna(0) > 0]
    pl = pl.assign(game_id=pl["game_id"].astype(str), player_id=pl["player_id"].astype(str),
                   _start=pl["starter"].fillna(False).astype(bool).astype(float) if "starter" in pl.columns else 0.0)
    played: dict[str, dict[str, list[tuple[str, float, float]]]] = defaultdict(dict)
    for (gid, team), d in pl.groupby(["game_id", "team"], sort=False):
        played[gid][str(team)] = list(zip(d["player_id"], d["minutes"].astype(float), d["_start"]))
    tip = g["tipoff_utc"].map(lambda x: x.timestamp() / _DAY)
    t0 = float(tip.min()) if len(g) else 0.0
    m_num, m_den = _Sum(p.long_half_life_days, t0), _Sum(p.long_half_life_days, t0)
    s_num, s_den = _Sum(p.short_half_life_days, t0), _Sum(p.short_half_life_days, t0)
    st_num, st_den = _Sum(p.start_half_life_days, t0), _Sum(p.start_half_life_days, t0)
    team_w, share = _Sum(p.share_half_life_days, t0), _Sum(p.share_half_life_days, t0)
    roster: dict[str, set[str]] = defaultdict(set)
    last: dict[str, float] = {}
    team_n: dict[str, int] = defaultdict(int)
    last_n: dict[tuple[str, str], int] = {}
    fin = g[g["status"].eq("final")].assign(
        avail=lambda d: d["result_available_utc"].map(lambda x: x.timestamp() / _DAY),
        tip=lambda d: d["tipoff_utc"].map(lambda x: x.timestamp() / _DAY)).sort_values(["avail", "game_id"])
    res = list(fin[["game_id", "avail", "tip"]].itertuples(index=False))
    q = g.assign(tip=tip).sort_values(["tip", "game_id"])
    if game_ids is not None:
        q = q[q["game_id"].isin({str(x) for x in game_ids})]
    ri, out = 0, []
    for row in q[["game_id", "tip", "season", "home_team", "away_team"]].itertuples(index=False):
        while ri < len(res) and res[ri].avail < row.tip:
            r = res[ri]
            ri += 1
            for team, rows in played.get(r.game_id, {}).items():
                team_n[team] += 1
                team_w.add(team, 1.0, r.tip)
                for pid, m, s in rows:
                    m_num.add(pid, m, r.tip)
                    m_den.add(pid, 1.0, r.tip)
                    s_num.add(pid, m, r.tip)
                    s_den.add(pid, 1.0, r.tip)
                    st_num.add(pid, s, r.tip)
                    st_den.add(pid, 1.0, r.tip)
                    share.add((team, pid), 1.0, r.tip)
                    roster[team].add(pid)
                    last[pid] = m
                    last_n[(team, pid)] = team_n[team]
        ap = appear.get(row.game_id, {})
        for team in (row.home_team, row.away_team):
            here = ap.get(team)
            if not here:
                continue
            w = team_w.get(team)
            out_min = 0.0
            if w > 0:
                for pid in roster[team]:
                    if pid in here or m_den.get(pid) <= 0:
                        continue
                    m = m_num.get(pid) / m_den.get(pid)
                    if m >= p.usual_min_minutes:
                        out_min += share.get((team, pid)) / w * m
            for pid in here:
                if m_den.get(pid) <= 0:
                    continue
                k = (team, pid)
                missed = float(team_n[team] - last_n[k]) if k in last_n else 0.0
                m_long = m_num.get(pid) / m_den.get(pid)
                sr = st_num.get(pid) / st_den.get(pid)
                out.append((row.game_id, team, pid, row.season, m_long, s_num.get(pid) / s_den.get(pid), last[pid],
                            sr, float(missed > 0), math.log1p(missed), float(missed > 0) * m_long,
                            float(k not in last_n), out_min / 48.0 * sr, out_min / 48.0 * (1.0 - sr)))
    return pd.DataFrame(out, columns=[*_KEY, "season", *PREDICTORS])


@dataclass
class MinutesModel:
    """Fitted coefficients (``const`` + :data:`PREDICTORS`)."""

    coef: dict[str, float]
    mae_train: float = float("nan")
    n_train: int = 0

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Expected minutes, clipped to [0, 48]."""
        y = self.coef["const"] + sum(self.coef[c] * X[c].to_numpy(float) for c in PREDICTORS)
        return np.clip(y, 0.0, 48.0)


def fit(X: pd.DataFrame, player_games: pd.DataFrame, seasons: Sequence[str]) -> MinutesModel:
    """Least squares of actual minutes (players who played) on the predictors, over ``seasons``."""
    act = player_games[player_games["minutes"].fillna(0) > 0][["game_id", "team", "player_id", "minutes"]]
    act = act.assign(game_id=act["game_id"].astype(str), player_id=act["player_id"].astype(str), team=act["team"].astype(str))
    d = X[X["season"].isin(list(seasons))].merge(act, on=list(_KEY), how="inner")
    if len(d) < len(PREDICTORS) + 1:
        raise ValueError("not enough player games to fit the minutes model")
    A = np.c_[np.ones(len(d)), d[list(PREDICTORS)].to_numpy(float)]
    b = np.linalg.lstsq(A, d["minutes"].to_numpy(float), rcond=None)[0]
    m = MinutesModel(dict(zip(("const", *PREDICTORS), map(float, b))), n_train=len(d))
    m.mae_train = float(np.abs(d["minutes"].to_numpy(float) - m.predict(d)).mean())
    return m


def as_mapping(X: pd.DataFrame, model: MinutesModel) -> dict[tuple[str, str], dict[str, float]]:
    """``(game_id, team) -> player -> expected minutes``."""
    pred = model.predict(X)
    out: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for gid, team, pid, m in zip(X["game_id"], X["team"], X["player_id"], pred):
        out[(gid, team)][pid] = float(m)
    return dict(out)


def expected_minutes(games: pd.DataFrame, player_games: pd.DataFrame,
                     appear: Mapping[str, Mapping[str, frozenset[str]]], fit_seasons: Sequence[str],
                     params: MinutesParams | None = None
                     ) -> tuple[dict[tuple[str, str], dict[str, float]], MinutesModel]:
    """Predictors for every game, model fitted on ``fit_seasons`` only, predictions as a mapping."""
    X = predictors(games, player_games, appear, params)
    model = fit(X, player_games, fit_seasons)
    return as_mapping(X, model), model
