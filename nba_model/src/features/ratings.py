"""Opponent-adjusted team ratings (points per 100 possessions) and pace, updated game by game.

Model
-----
For every team-game (team ``i`` against ``j``)::

    100 * pts_i / possessions  =  mu + eta * s_i + o_i - d_j + noise

* ``mu``: league-average efficiency; ``o_i``: offensive rating relative to it; ``d_j``: defensive rating
  (positive = better defence, i.e. the opponent scores less);
* ``s_i`` = +1 for the home team, -1 for the away team, 0 at a neutral site. So ``eta`` is half the home edge
  in points per 100 possessions, and it is **estimated from the data** like every other coefficient.

Pace (possessions per 48 minutes) is a separate additive model: ``pace = mu_p + p_home + p_away + noise``.

Estimation, as of any instant ``t``
-----------------------------------
Weighted least squares over the current season's games whose result was public before ``t``, with

* **decay**: a game played ``a`` days before ``t`` has weight ``0.5 ** (a / half_life_days)``;
* **preseason blend**: a Gaussian prior on each coefficient (a ridge penalty). Its mean is last season's
  final rating times ``carryover``, i.e. regressed toward the league average, and its weight is
  ``prior_games`` full-weight games. Early in the season the prior dominates; as games accumulate the
  data takes over. ``mu`` and ``eta`` get last season's values with their own weights.

The normal equations are kept as running sums. Exponential decay multiplies every past weight by the same
factor, so moving the clock forward is one scalar multiplication, and each new result adds a rank-2
update. The ratings before a game use exactly the results public before its tip-off
(``result_available_utc < tipoff_utc``), the same rule as :mod:`src.core.asof`.

Prediction for home ``H`` vs away ``A`` (points)::

    possessions = (mu_p + p_H + p_A) * mean_game_minutes / 48
    rating_diff = ((o_H - d_A) - (o_A - d_H)) * possessions / 100
    hca         = 2 * eta * possessions / 100            (0 at a neutral site)
    margin      = rating_diff + hca
    total       = (2 * mu + o_H + o_A - d_A - d_H) * possessions / 100

``mean_game_minutes`` is the average length of all games known so far (overtime included), so the
expected total includes the expected overtime.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from ..core.asof import AsOfView
from ..core.teams import TEAMS

TEAM_CODES: tuple[str, ...] = tuple(t.tricode for t in TEAMS)
TEAM_INDEX: dict[str, int] = {c: i for i, c in enumerate(TEAM_CODES)}
N_TEAMS = len(TEAM_CODES)
_DAY = 86400.0

# coefficient layout
_MU, _ETA, _O0, _D0 = 0, 1, 2, 2 + N_TEAMS
_K_EFF = 2 + 2 * N_TEAMS
_MUP, _P0 = 0, 1
_K_PACE = 1 + N_TEAMS


@dataclass(frozen=True)
class RatingParams:
    """Hyperparameters (``model.ratings`` in ``config.yaml``)."""

    half_life_days: float = 60.0          # decay: weight halves every this many days (inf = no decay)
    prior_games: float = 10.0             # preseason blend weight for o/d, in full-weight games
    carryover: float = 0.7                # share of last season's o/d kept (rest regressed to league avg)
    hca_prior_games: float = 200.0        # weight of last season's home edge
    league_prior_games: float = 50.0      # weight of last season's league-average efficiency
    pace_half_life_days: float = 60.0
    pace_prior_games: float = 10.0
    pace_carryover: float = 0.7
    initial_league_eff: float = 112.0     # first season only (no history): burn-in priors
    initial_hca_eff: float = 0.0
    initial_pace: float = 100.0

    @classmethod
    def from_config(cls, d: Mapping[str, Any]) -> "RatingParams":
        """Build from the ``model.ratings`` mapping (unknown keys are rejected)."""
        known = set(cls.__dataclass_fields__)
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown rating parameters: {sorted(bad)}")
        return cls(**{k: float(v) for k, v in d.items()})

    def with_(self, **kw: float) -> "RatingParams":
        """Copy with some fields changed."""
        return replace(self, **kw)

    def as_dict(self) -> dict[str, float]:
        """Plain dict (for reports)."""
        return asdict(self)


def _decay_rate(half_life_days: float) -> float:
    return 0.0 if not math.isfinite(half_life_days) else math.log(2.0) / float(half_life_days)


class DecayedRidge:
    """Weighted least squares with exponentially decaying weights and a Gaussian prior.

    Keeps ``A = sum_k w_k x_k x_k'`` and ``b = sum_k w_k y_k x_k`` where ``w_k = exp(-rate * (now - t_k))``.

    Args:
        k: Number of coefficients.
        rate: Decay per day (0 = no decay).
    """

    def __init__(self, k: int, rate: float) -> None:
        self.k, self.rate = k, rate
        self.A = np.zeros((k, k))
        self.b = np.zeros(k)
        self.now: float | None = None

    def advance(self, t_days: float) -> None:
        """Move the clock to ``t_days`` (never backwards), decaying all past weights."""
        if self.now is not None:
            if t_days < self.now - 1e-9:
                raise ValueError("clock moved backwards")
            if self.rate:
                f = math.exp(-self.rate * (t_days - self.now))
                self.A *= f
                self.b *= f
        self.now = t_days if self.now is None else max(self.now, t_days)

    def add(self, idx: np.ndarray, val: np.ndarray, y: float, t_days: float) -> None:
        """Add an observation ``y = x . beta`` made at ``t_days`` (sparse ``x``: indices + values)."""
        if self.now is None:
            self.now = t_days
        w = math.exp(-self.rate * (self.now - t_days)) if self.rate else 1.0
        self.A[np.ix_(idx, idx)] += w * np.outer(val, val)
        self.b[idx] += w * y * val

    def solve(self, prior_mean: np.ndarray, prior_prec: np.ndarray) -> np.ndarray:
        """Posterior mode: ``(A + diag(prec)) beta = b + prec * mean``."""
        return np.linalg.solve(self.A + np.diag(prior_prec), self.b + prior_prec * prior_mean)


@dataclass
class _Prior:
    eff_mean: np.ndarray
    eff_prec: np.ndarray
    pace_mean: np.ndarray
    pace_prec: np.ndarray


def _initial_prior(p: RatingParams) -> _Prior:
    em = np.zeros(_K_EFF)
    em[_MU], em[_ETA] = p.initial_league_eff, p.initial_hca_eff
    ep = np.full(_K_EFF, p.prior_games)
    ep[_MU], ep[_ETA] = p.league_prior_games, p.hca_prior_games
    pm = np.zeros(_K_PACE)
    pm[_MUP] = p.initial_pace
    pp = np.full(_K_PACE, p.pace_prior_games)
    pp[_MUP] = p.league_prior_games
    return _Prior(em, ep, pm, pp)


def _carry(p: RatingParams, eff: np.ndarray, pace: np.ndarray, base: _Prior) -> _Prior:
    """Next season's prior from last season's final coefficients (centred, then shrunk)."""
    o, d = eff[_O0:_D0], eff[_D0:]
    em = np.empty(_K_EFF)
    em[_MU] = eff[_MU] + o.mean() - d.mean()
    em[_ETA] = eff[_ETA]
    em[_O0:_D0] = p.carryover * (o - o.mean())
    em[_D0:] = p.carryover * (d - d.mean())
    pt = pace[_P0:]
    pm = np.empty(_K_PACE)
    pm[_MUP] = pace[_MUP] + 2 * pt.mean()
    pm[_P0:] = p.pace_carryover * (pt - pt.mean())
    return _Prior(em, base.eff_prec, pm, base.pace_prec)


def _results_frame(games: pd.DataFrame) -> pd.DataFrame:
    """Final games with the columns the engine needs, sorted by when their result became public."""
    r = games[games["status"].eq("final")].copy()
    r = r[r["home_team"].isin(TEAM_INDEX) & r["away_team"].isin(TEAM_INDEX)]
    r["avail_days"] = r["result_available_utc"].map(lambda t: t.timestamp() / _DAY)
    r["tip_days"] = r["tipoff_utc"].map(lambda t: t.timestamp() / _DAY)
    return r.sort_values(["avail_days", "game_id"]).reset_index(drop=True)


def _site(neutral: bool) -> tuple[float, float]:
    return (0.0, 0.0) if neutral else (1.0, -1.0)


@dataclass
class TeamRatings:
    """Solved coefficients at one instant."""

    season: str | None
    eff: np.ndarray
    pace: np.ndarray
    mean_minutes: float
    games_played: np.ndarray        # current-season games known per team

    def frame(self) -> pd.DataFrame:
        """One row per team: ``ortg`` / ``drtg`` (points per 100 scored / allowed vs an average team), ``net``,
        ``off``, ``def`` (relative), ``pace`` (vs an average opponent), ``games``."""
        mu, o, d = self.eff[_MU], self.eff[_O0:_D0], self.eff[_D0:]
        mup, pt = self.pace[_MUP], self.pace[_P0:]
        return pd.DataFrame({
            "team": TEAM_CODES, "off": o, "def": d, "ortg": mu + o - d.mean(), "drtg": mu + o.mean() - d,
            "net": o - d - (o.mean() - d.mean()), "pace": mup + pt + pt.mean(), "games": self.games_played,
        })


class RatingEngine:
    """Replays results in the order they became public and solves ratings on request.

    Args:
        params: Hyperparameters.
    """

    def __init__(self, params: RatingParams) -> None:
        self.p = params
        self._base = _initial_prior(params)
        self._prior = self._base
        self.season: str | None = None
        self._eff = DecayedRidge(_K_EFF, _decay_rate(params.half_life_days))
        self._pace = DecayedRidge(_K_PACE, _decay_rate(params.pace_half_life_days))
        self._minutes_sum, self._minutes_n = 0.0, 0
        self._gp = np.zeros(N_TEAMS, dtype=int)
        self.history: dict[str, dict[str, float]] = {}   # season -> end-of-season eta, mu (for reports)

    # -- state -----------------------------------------------------------
    def _switch(self, season: str, now: float) -> None:
        if self.season is not None:
            if season < self.season:
                raise ValueError(f"season went backwards: {self.season} -> {season}")
            end = self.solve()
            self.history[self.season] = {"eta": float(end.eff[_ETA]), "mu": float(end.eff[_MU]),
                                         "mu_pace": float(end.pace[_MUP])}
            self._prior = _carry(self.p, end.eff, end.pace, self._base)
        self.season = season
        self._eff = DecayedRidge(_K_EFF, _decay_rate(self.p.half_life_days))
        self._pace = DecayedRidge(_K_PACE, _decay_rate(self.p.pace_half_life_days))
        self._eff.advance(now)
        self._pace.advance(now)
        self._gp = np.zeros(N_TEAMS, dtype=int)

    def advance(self, season: str, now_days: float) -> None:
        """Move to ``now_days`` in ``season`` (starting a new season resets the data and sets the prior)."""
        if season != self.season:
            self._switch(season, now_days)
        self._eff.advance(now_days)
        self._pace.advance(now_days)

    def add_result(self, g: Any) -> None:
        """Add one final game (a row of :func:`_results_frame`). The clock must already be past its result."""
        self.advance(g.season, max(g.avail_days, self._eff.now or g.avail_days))
        h, a = TEAM_INDEX[g.home_team], TEAM_INDEX[g.away_team]
        sh, sa = _site(bool(g.neutral_site))
        poss, pace = float(g.possessions), float(g.pace)
        if np.isfinite(poss) and poss > 0:
            for i, j, s, pts in ((h, a, sh, float(g.home_pts)), (a, h, sa, float(g.away_pts))):
                self._eff.add(np.array([_MU, _ETA, _O0 + i, _D0 + j]), np.array([1.0, s, 1.0, -1.0]),
                              100.0 * pts / poss, g.tip_days)
        if np.isfinite(pace) and pace > 0:
            self._pace.add(np.array([_MUP, _P0 + h, _P0 + a]), np.array([1.0, 1.0, 1.0]), pace, g.tip_days)
        if np.isfinite(float(g.game_minutes)):
            self._minutes_sum += float(g.game_minutes)
            self._minutes_n += 1
        self._gp[h] += 1
        self._gp[a] += 1

    def solve(self) -> TeamRatings:
        """Ratings now (posterior mode)."""
        eff = self._eff.solve(self._prior.eff_mean, self._prior.eff_prec)
        pace = self._pace.solve(self._prior.pace_mean, self._prior.pace_prec)
        mm = self._minutes_sum / self._minutes_n if self._minutes_n else 48.0
        return TeamRatings(self.season, eff, pace, mm, self._gp.copy())


def predict_game(r: TeamRatings, home: str, away: str, neutral: bool) -> dict[str, float]:
    """Pre-game prediction for one game from solved ratings (see module docstring)."""
    h, a = TEAM_INDEX[home], TEAM_INDEX[away]
    e, pc = r.eff, r.pace
    sh, sa = _site(neutral)
    pace = pc[_MUP] + pc[_P0 + h] + pc[_P0 + a]
    poss = pace * r.mean_minutes / 48.0
    oh, dh, oa, da = e[_O0 + h], e[_D0 + h], e[_O0 + a], e[_D0 + a]
    eff_h = e[_MU] + e[_ETA] * sh + oh - da
    eff_a = e[_MU] + e[_ETA] * sa + oa - dh
    diff = ((oh - da) - (oa - dh)) * poss / 100.0
    hca = (sh - sa) * e[_ETA] * poss / 100.0
    return {"home_off": oh, "home_def": dh, "away_off": oa, "away_def": da, "league_eff": e[_MU],
            "hca_eff": 2 * e[_ETA], "pace_hat": pace, "poss_hat": poss, "home_eff_hat": eff_h,
            "away_eff_hat": eff_a, "rating_diff_pts": diff, "hca_pts": hca, "pred_margin": diff + hca,
            "pred_total": (eff_h + eff_a) * poss / 100.0,
            # the league-average part of the total (average teams at league pace) and the teams' part
            "league_total_pts": 2 * e[_MU] * pc[_MUP] * r.mean_minutes / 48.0 / 100.0,
            "rating_total_dev_pts": (eff_h + eff_a) * poss / 100.0 - 2 * e[_MU] * pc[_MUP] * r.mean_minutes / 48.0 / 100.0,
            "home_games": int(r.games_played[h]), "away_games": int(r.games_played[a])}


def _replay(games: pd.DataFrame, params: RatingParams, queries: pd.DataFrame
            ) -> Iterator[tuple[Any, TeamRatings]]:
    """Yield ``(query_row, ratings)`` for each query (rows with ``season`` and ``t_days``), in time order.

    Ratings for a query at ``t`` use the results with ``result_available_utc < t`` only.
    """
    res = _results_frame(games)
    eng = RatingEngine(params)
    q = queries.sort_values(["t_days"], kind="stable")
    ai = 0
    avail = res["avail_days"].to_numpy()
    cache: tuple[float, str, TeamRatings] | None = None
    rows = list(res.itertuples(index=False))
    for qr in q.itertuples(index=False):
        while ai < len(rows) and avail[ai] < qr.t_days:
            eng.add_result(rows[ai])
            ai += 1
        if cache is None or cache[0] != qr.t_days or cache[1] != qr.season:
            eng.advance(qr.season, qr.t_days)
            cache = (qr.t_days, qr.season, eng.solve())
        yield qr, cache[2]


def pregame_predictions(games: pd.DataFrame, params: RatingParams) -> pd.DataFrame:
    """Ratings-based prediction for every game in ``games`` (final or scheduled), as of its tip-off.

    Only results that were public before each tip-off are used, so this is safe to evaluate on any game.
    Returns one row per game with the inputs (team ratings, pace, home edge) and ``pred_margin`` /
    ``pred_total``.
    """
    g = games[games["home_team"].isin(TEAM_INDEX) & games["away_team"].isin(TEAM_INDEX)]
    q = pd.DataFrame({"game_id": g["game_id"].to_numpy(), "season": g["season"].to_numpy(),
                      "t_days": g["tipoff_utc"].map(lambda t: t.timestamp() / _DAY).to_numpy(),
                      "home": g["home_team"].to_numpy(), "away": g["away_team"].to_numpy(),
                      "neutral": g["neutral_site"].fillna(False).astype(bool).to_numpy()})
    out = []
    for qr, r in _replay(games, params, q):
        out.append({"game_id": qr.game_id, **predict_game(r, qr.home, qr.away, qr.neutral)})
    pred = pd.DataFrame(out)
    keep = ["game_id", "season", "season_type", "game_date", "tipoff_utc", "home_team", "away_team", "neutral_site"]
    return g[keep].merge(pred, on="game_id", how="left").reset_index(drop=True)


def ratings_asof(view: AsOfView, params: RatingParams, season: str | None = None) -> pd.DataFrame:
    """Team ratings at ``view.as_of`` from the results visible in the view (one row per team).

    Args:
        view: Point-in-time view.
        params: Hyperparameters.
        season: Season the ratings are for (default: the latest season with a visible result).
    """
    res = view.results()
    if season is None:
        season = str(res["season"].max()) if len(res) else None
    if season is None:
        eng = RatingEngine(params)
        return eng.solve().frame()
    q = pd.DataFrame({"season": [season], "t_days": [view.as_of.timestamp() / _DAY]})
    (_, r), = list(_replay(res, params, q))
    return r.frame()
