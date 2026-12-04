"""Player ratings from play-by-play (RAPM) and team strength from who plays (Phases 4c, 4d).

**Ratings.** Regularized adjusted plus-minus, fitted on stints (:mod:`src.ingest.pbp`): for each stretch with
the same ten players on the court::

    home_pts - away_pts  ~  (seconds / 2880) * (hca * site + sum_home beta_p - sum_away beta_p)

``beta_p`` is a player's margin per 48 minutes relative to an average player (a lineup of five average
players = 0). Weighted least squares with weight ``seconds / 2880`` (a full game = 1), a ridge penalty
``ridge`` (in full-game units) pulling every player toward 0, and exponential decay of old stints with
``half_life_days`` (so last season counts, less). ``site`` = 0 at neutral sites. Ratings are re-solved before
every tip-off from the stints of games whose result was public by then (``result_available_utc``).

**Shooting luck** (Phase 4d, ``luck_weight``): a stint's 3-point and free-throw makes are partly luck. Each
side's ``luck = 3 * (3PM - 3PA * league 3P%) + (FTM - FTA * league FT%)`` and the stint's margin is reduced
by ``luck_weight * (luck_home - luck_away)`` before fitting (0 = no adjustment, 1 = all of it treated as
luck). League rates are season to date (results public no later than the game's own) plus
``league_prior_attempts`` attempts at last season's rate.

**Scoring ratings** (Phase 4d): a second ridge fit of the stint's **total** points per 48 minutes on all ten
players (``+1`` each) plus a league level: ``tau_p`` = points per 48 a player adds to the game total (offense and
defense together). Penalty ``ridge_total``, luck share ``luck_weight_total``, prior 0, its own half-life
``half_life_total_days`` (0 = the margin ratings'). Team scoring =
the same 240-minute formula with ``tau`` (uncovered minutes at 0); ``rapm_total_sum`` = home + away.

**Box-score prior** (optional, ``box_prior_scale`` > 0): instead of toward 0, each player is pulled toward
``box_prior_scale * 48 * (Game Score - league rate * minutes) / (minutes + box_prior_minutes)``, his decayed
(``box_half_life_days``) box-score value per 48 minutes, shrunk toward average. It helps most for players with
little on-court time together with others (rookies, call-ups, early season).

**Team strength.** For each team in a game, over the players who appear (the same stand-in for the
pre-game injury report as :mod:`src.features.players`) whose **expected minutes** ``m_p`` are at least
``rotation_min_minutes``. ``m_p`` is the decayed average when playing (``minutes_half_life_days``, earlier games
only) or, with ``minutes_model`` = 1, the prediction of :mod:`src.features.minutes` (Phase 4d: recent form,
starts, returning from an absence, teammates out)::

    M        = sum_p m_p
    strength = 5 * (sum_p beta_p * m_p + max(240 - M, 0) * replacement_rating) / max(M, 240)

i.e. the team's 240 minutes: expected minutes scaled down if they add up to more, and minutes nobody
known covers (depleted rosters, call-ups, rookies' first games) played at ``replacement_rating``. It is a
margin per 48 minutes. ``rapm_diff`` = home strength - away strength (no home edge; the model has its own).

**Usual lineup.** The same formula with every recent player of the team weighted by his share of the team's
recent games (decayed, ``share_half_life_days``) instead of whether he appears: ``rapm_usual_diff``.
``rapm_avail_diff = rapm_diff - rapm_usual_diff`` is the part that comes from **who is in or out today**
(the only same-game input), used to split the prediction in the backtest's late-move check and in live use.

Players below the rotation cut are left out on purpose: deep-bench players mostly appear in blowouts,
so counting them would leak the result.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, cho_factor, cho_solve

_DAY = 86400.0
_GAME_SECONDS = 2880.0
_REBASE = 30.0               # rebase the scaled sums once exp(rate * dt) exceeds e^30
FEATURES = ("rapm_home", "rapm_away", "rapm_diff", "rapm_usual_diff", "rapm_avail_diff", "rapm_hca",
            "rapm_minutes_home", "rapm_minutes_away", "rapm_total_home", "rapm_total_away", "rapm_total_sum")
SHOT_COLUMNS = ("h_fg3a", "h_fg3m", "h_fta", "h_ftm", "a_fg3a", "a_fg3m", "a_fta", "a_ftm")
TOTAL_PARAMS = ("ridge_total", "luck_weight_total", "half_life_total_days")   # tuned on the totals criterion
HOME = [f"h{i}" for i in range(1, 6)]
AWAY = [f"a{i}" for i in range(1, 6)]


@dataclass(frozen=True)
class RapmParams:
    """``model.adjustments.player_ratings`` in ``config.yaml``."""

    half_life_days: float = 365.0
    ridge: float = 25.0
    hca_ridge: float = 1.0
    rotation_min_minutes: float = 14.0
    minutes_half_life_days: float = 30.0
    replacement_rating: float = -3.0
    share_half_life_days: float = 60.0
    box_prior_scale: float = 0.5
    box_prior_minutes: float = 250.0
    box_half_life_days: float = 365.0
    luck_weight: float = 0.0
    luck_weight_total: float = 0.0
    ridge_total: float = 25.0
    half_life_total_days: float = 0.0       # scoring ratings' own decay; 0 = same as half_life_days
    league_prior_attempts: float = 2000.0
    minutes_model: float = 0.0

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None) -> "RapmParams":
        """Build from config (missing keys keep their defaults; unknown keys are an error)."""
        known = {f.name for f in fields(cls)}
        bad = set(d or {}) - known
        if bad:
            raise ValueError(f"unknown player_ratings settings {sorted(bad)}")
        return cls(**{k: float(v) for k, v in (d or {}).items()})

    def with_(self, **kw: float) -> "RapmParams":
        """Copy with some values replaced."""
        return RapmParams(**{**self.__dict__, **{k: float(v) for k, v in kw.items()}})


def _rate(half_life: float) -> float:
    return 0.0 if not math.isfinite(half_life) else math.log(2.0) / half_life


@dataclass
class _GameStats:
    """One game's contribution: global indices and local blocks of the margin (``A, b``; index 0 = home edge)
    and total (``At, bt``; index 0 = league level) systems."""

    idx: np.ndarray
    A: np.ndarray
    b: np.ndarray
    At: np.ndarray
    bt: np.ndarray


def league_shooting_rates(stints: pd.DataFrame, games: pd.DataFrame, prior_attempts: float = 2000.0,
                          initial: tuple[float, float] = (0.36, 0.78)) -> dict[str, tuple[float, float]]:
    """League 3P% and FT% for each game: season to date (results public no later than its own) + prior."""
    if not set(SHOT_COLUMNS) <= set(stints.columns):
        return {}
    per = stints.groupby("game_id")[list(SHOT_COLUMNS)].sum()
    tot = pd.DataFrame({"fg3a": per["h_fg3a"] + per["a_fg3a"], "fg3m": per["h_fg3m"] + per["a_fg3m"],
                        "fta": per["h_fta"] + per["a_fta"], "ftm": per["h_ftm"] + per["a_ftm"]})
    g = games[["game_id", "season", "result_available_utc"]].assign(game_id=lambda d: d["game_id"].astype(str))
    g = g[g["game_id"].isin(tot.index)].sort_values(["result_available_utc", "game_id"])
    out: dict[str, tuple[float, float]] = {}
    prev = initial
    for _, d in g.groupby("season", sort=True):
        c = tot.loc[d["game_id"]].cumsum()
        p3 = (c["fg3m"] + prior_attempts * prev[0]) / (c["fg3a"] + prior_attempts)
        pft = (c["ftm"] + prior_attempts * prev[1]) / (c["fta"] + prior_attempts)
        out.update(zip(d["game_id"], zip(p3.to_numpy(float), pft.to_numpy(float))))
        last = c.iloc[-1]
        prev = (float(last["fg3m"] / last["fg3a"]) if last["fg3a"] else prev[0],
                float(last["ftm"] / last["fta"]) if last["fta"] else prev[1])
    return out


def game_stats(stints: pd.DataFrame, index: Mapping[str, int], neutral: Mapping[str, bool],
               rates: Mapping[str, tuple[float, float]] | None = None, luck_weight: float = 0.0,
               luck_weight_total: float = 0.0) -> dict[str, _GameStats]:
    """Per-game sufficient statistics from the stints (margin and total systems; see module docstring)."""
    st = stints[stints["seconds"] > 0]
    use_luck = (luck_weight or luck_weight_total) and rates and set(SHOT_COLUMNS) <= set(st.columns)
    out: dict[str, _GameStats] = {}
    for gid, g in st.groupby("game_id", sort=False):
        h = g[HOME].to_numpy(str)
        a = g[AWAY].to_numpy(str)
        players = np.unique(np.concatenate([h.ravel(), a.ravel()]))
        loc = {p: i + 1 for i, p in enumerate(players)}
        X = np.zeros((len(g), len(players) + 1))
        X[:, 0] = 0.0 if neutral.get(str(gid), False) else 1.0
        rows = np.arange(len(g))
        for j in range(5):
            X[rows, [loc[p] for p in h[:, j]]] = 1.0
            X[rows, [loc[p] for p in a[:, j]]] = -1.0
        w = g["seconds"].to_numpy(float) / _GAME_SECONDS
        d = (g["home_pts"] - g["away_pts"]).to_numpy(float)
        tot = (g["home_pts"] + g["away_pts"]).to_numpy(float)
        if use_luck and str(gid) in rates:
            p3, pft = rates[str(gid)]
            lh = 3 * (g["h_fg3m"] - p3 * g["h_fg3a"]) + (g["h_ftm"] - pft * g["h_fta"])
            la = 3 * (g["a_fg3m"] - p3 * g["a_fg3a"]) + (g["a_ftm"] - pft * g["a_fta"])
            d = d - luck_weight * (lh - la).to_numpy(float)
            tot = tot - luck_weight_total * (lh + la).to_numpy(float)
        Xt = np.abs(X)
        Xt[:, 0] = 1.0
        idx = np.array([0] + [index[p] for p in players])
        out[str(gid)] = _GameStats(idx, (X * w[:, None]).T @ X, X.T @ d, (Xt * w[:, None]).T @ Xt, Xt.T @ tot)
    return out


class _Decayed:
    """Scalar sums stored scaled by ``exp(rate * (t - t0))`` (decay = a lookup-time multiplication)."""

    def __init__(self, rate: float, t0: float) -> None:
        self.rate, self.t0 = rate, t0
        self.v: dict[Any, float] = defaultdict(float)

    def add(self, key: Any, x: float, t: float) -> None:
        if self.rate and self.rate * (t - self.t0) > _REBASE:
            f = math.exp(-self.rate * (t - self.t0))
            for k in self.v:
                self.v[k] *= f
            self.t0 = t
        self.v[key] += x * math.exp(self.rate * (t - self.t0))

    def get(self, key: Any) -> float:
        """Scaled value (ratios of two sums with the same rate need no unscaling)."""
        return self.v.get(key, 0.0)


class RapmState:
    """Decayed RAPM sums, expected minutes and lineup shares, fed with results in the order they become public."""

    def __init__(self, p: RapmParams, n_players: int, t0: float) -> None:
        self.p, self.t0, self.t0t = p, t0, t0
        self.r = _rate(p.half_life_days)
        self.rt = _rate(p.half_life_total_days) if p.half_life_total_days > 0 else self.r
        self.A = np.zeros((n_players + 1, n_players + 1))
        self.b = np.zeros(n_players + 1)
        self.At = np.zeros((n_players + 1, n_players + 1))
        self.bt = np.zeros(n_players + 1)
        self._tau: np.ndarray | None = None
        self.min_num = _Decayed(_rate(p.minutes_half_life_days), t0)
        self.min_den = _Decayed(_rate(p.minutes_half_life_days), t0)
        self.team_w = _Decayed(_rate(p.share_half_life_days), t0)
        self.appeared = _Decayed(_rate(p.share_half_life_days), t0)
        self.team_players: dict[str, set[str]] = defaultdict(set)
        self.box_val = _Decayed(_rate(p.box_half_life_days), t0)
        self.box_min = _Decayed(_rate(p.box_half_life_days), t0)
        self.lg_gmsc = self.lg_min = 0.0
        self._beta: np.ndarray | None = None

    def add_box(self, t: float, gmsc: Mapping[str, float], minutes: Mapping[str, float]) -> None:
        """Add one public game's Game Scores (box-score prior)."""
        for pid, gs in gmsc.items():
            self.lg_gmsc += gs
            self.lg_min += minutes[pid]
        rate = self.lg_gmsc / self.lg_min if self.lg_min else 0.0
        for pid, gs in gmsc.items():
            self.box_val.add(pid, gs - rate * minutes[pid], t)
            self.box_min.add(pid, minutes[pid], t)
        self._beta = None

    def box_prior(self, index: Mapping[str, int]) -> np.ndarray:
        """Prior means (0 everywhere unless ``box_prior_scale`` > 0; the home edge's is 0)."""
        mu = np.zeros(len(self.b))
        if self.p.box_prior_scale <= 0:
            return mu
        d = math.exp(-self.box_min.rate * (self._t - self.box_min.t0)) if self.box_min.rate else 1.0
        for pid, j in index.items():
            v = self.box_val.get(pid)
            if v:
                mu[j] = self.p.box_prior_scale * 48.0 * v * d / (self.box_min.get(pid) * d + self.p.box_prior_minutes)
        return mu

    def add_game(self, t: float, gs: _GameStats | None, minutes: Mapping[str, Mapping[str, float]]) -> None:
        """Add one public result: its stints (``gs``, may be missing) and ``team -> player -> minutes``."""
        if gs is not None:
            if self.r and self.r * (t - self.t0) > _REBASE:
                f = math.exp(-self.r * (t - self.t0))
                self.A *= f
                self.b *= f
                self.t0 = t
            if self.rt and self.rt * (t - self.t0t) > _REBASE:
                f = math.exp(-self.rt * (t - self.t0t))
                self.At *= f
                self.bt *= f
                self.t0t = t
            e, et = math.exp(self.r * (t - self.t0)), math.exp(self.rt * (t - self.t0t))
            ix = np.ix_(gs.idx, gs.idx)
            self.A[ix] += e * gs.A
            self.b[gs.idx] += e * gs.b
            self.At[ix] += et * gs.At
            self.bt[gs.idx] += et * gs.bt
            self._beta = self._tau = None
        for team, pm in minutes.items():
            self.team_w.add(team, 1.0, t)
            for pid, m in pm.items():
                self.min_num.add(pid, m, t)
                self.min_den.add(pid, 1.0, t)
                self.appeared.add((team, pid), 1.0, t)
                self.team_players[team].add(pid)

    def ratings(self, t: float, index: Mapping[str, int] | None = None) -> np.ndarray:
        """Ratings as of ``t`` (index 0 = home edge). Players without stints get their prior mean."""
        if self._beta is not None:
            return self._beta
        self._t = t
        mu = self.box_prior(index) if index is not None else np.zeros(len(self.b))
        d = math.exp(-self.r * (t - self.t0))
        act = np.flatnonzero(np.diag(self.A) > 0)
        beta = mu.copy()
        if len(act):
            A = self.A[np.ix_(act, act)] * d
            prec = np.where(act == 0, self.p.hca_ridge, self.p.ridge)
            A[np.diag_indices_from(A)] += prec
            rhs = self.b[act] * d + prec * mu[act]
            try:
                beta[act] = cho_solve(cho_factor(A, check_finite=False), rhs, check_finite=False)
            except LinAlgError:
                beta[act] = np.linalg.lstsq(A, rhs, rcond=None)[0]
        self._beta = beta
        return beta

    def ratings_total(self, t: float) -> np.ndarray:
        """Scoring ratings as of ``t`` (index 0 = league level per 48 minutes). Players never seen are 0."""
        if self._tau is not None:
            return self._tau
        d = math.exp(-self.rt * (t - self.t0t))
        act = np.flatnonzero(np.diag(self.At) > 0)
        tau = np.zeros(len(self.bt))
        if len(act):
            A = self.At[np.ix_(act, act)] * d
            A[np.diag_indices_from(A)] += np.where(act == 0, 1e-3, self.p.ridge_total)
            try:
                tau[act] = cho_solve(cho_factor(A, check_finite=False), self.bt[act] * d, check_finite=False)
            except LinAlgError:
                tau[act] = np.linalg.lstsq(A, self.bt[act] * d, rcond=None)[0]
        self._tau = tau
        return tau

    def expected_minutes(self, pid: str) -> float:
        """Decayed average minutes when playing (NaN if never seen)."""
        den = self.min_den.get(pid)
        return self.min_num.get(pid) / den if den > 0 else float("nan")

    def _strength(self, beta: np.ndarray, weights: Mapping[str, float], index: Mapping[str, int],
                  minutes: Mapping[str, float] | None = None, tau: np.ndarray | None = None
                  ) -> tuple[float, float, float]:
        """Margin strength, scoring strength (0 without ``tau``) and known minutes ``M``."""
        num = tnum = mins = 0.0
        for pid, w in weights.items():
            m = minutes.get(pid, float("nan")) if minutes is not None else self.expected_minutes(pid)
            if not (m >= self.p.rotation_min_minutes) or w <= 0:
                continue
            j = index.get(pid)
            num += (beta[j] if j is not None else 0.0) * w * m
            if tau is not None and j is not None:
                tnum += tau[j] * w * m
            mins += w * m
        fill = max(240.0 - mins, 0.0)
        scale = 5.0 / max(mins, 240.0)
        return scale * (num + fill * self.p.replacement_rating), scale * tnum, mins

    def strength(self, t: float, players: frozenset[str], index: Mapping[str, int],
                 minutes: Mapping[str, float] | None = None) -> tuple[float, float]:
        """Team strength (margin per 48) with ``players`` appearing, and the known expected minutes ``M``."""
        s, _, m = self._strength(self.ratings(t, index), {p: 1.0 for p in players}, index, minutes)
        return s, m

    def strengths(self, t: float, players: frozenset[str], index: Mapping[str, int],
                  minutes: Mapping[str, float] | None = None) -> tuple[float, float, float]:
        """Margin strength, scoring strength (points per 48 added to the total) and known minutes."""
        return self._strength(self.ratings(t, index), {p: 1.0 for p in players}, index, minutes,
                              self.ratings_total(t))

    def usual_strength(self, t: float, team: str, index: Mapping[str, int]) -> float:
        """Team strength with its usual lineup (players weighted by their share of the team's recent games)."""
        w = self.team_w.get(team)
        if w <= 0:
            return self._strength(self.ratings(t, index), {}, index)[0]
        shares = {pid: self.appeared.get((team, pid)) / w for pid in self.team_players[team]}
        gone = [pid for pid, s in shares.items() if s < 1e-4]
        self.team_players[team].difference_update(gone)          # long gone; re-added if he plays again
        return self._strength(self.ratings(t, index), shares, index)[0]          # decayed-average minutes


def _minutes_by_game(player_games: pd.DataFrame) -> tuple[dict[str, dict[str, dict[str, float]]],
                                                          dict[str, dict[str, float]]]:
    """``game_id -> team -> player -> minutes`` and ``game_id -> player -> Game Score`` (players who played)."""
    from .players import game_score

    pl = player_games[player_games["minutes"].fillna(0) > 0]
    pl = pl.assign(_gs=game_score(pl).to_numpy(float), player_id=pl["player_id"].astype(str))
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    gsc: dict[str, dict[str, float]] = {}
    for (gid, team), g in pl.groupby(["game_id", "team"], sort=False):
        out[str(gid)][str(team)] = dict(zip(g["player_id"], g["minutes"].astype(float)))
        gsc.setdefault(str(gid), {}).update(zip(g["player_id"], g["_gs"]))
    return dict(out), gsc


def player_index(stints: pd.DataFrame, player_games: pd.DataFrame) -> dict[str, int]:
    """Column of every player (1-based; 0 is the home edge), in sorted id order."""
    ids = set(player_games["player_id"].astype(str))
    for c in (*HOME, *AWAY):
        ids.update(stints[c].astype(str))
    return {p: i + 1 for i, p in enumerate(sorted(ids))}


def _setup(games: pd.DataFrame, stints: pd.DataFrame, player_games: pd.DataFrame, p: RapmParams
           ) -> tuple[Any, ...]:
    g = games.assign(game_id=games["game_id"].astype(str))
    stints = stints.assign(game_id=stints["game_id"].astype(str))
    pg = player_games.assign(game_id=player_games["game_id"].astype(str))
    index = player_index(stints, pg)
    neutral = dict(zip(g["game_id"], g["neutral_site"].fillna(False).astype(bool)))
    mins, gsc = _minutes_by_game(pg)
    rates = league_shooting_rates(stints, g, p.league_prior_attempts) if (p.luck_weight or p.luck_weight_total) else {}
    return g, index, game_stats(stints, index, neutral, rates, p.luck_weight, p.luck_weight_total), mins, gsc


def _feed(st: RapmState, t: float, gid: str, stats: Mapping[str, _GameStats], mins: Mapping[str, Any],
          gsc: Mapping[str, Mapping[str, float]]) -> None:
    m = mins.get(gid, {})
    st.add_game(t, stats.get(gid), m)
    if st.p.box_prior_scale > 0 and gid in gsc:
        flat = {pid: x for team in m.values() for pid, x in team.items()}
        st.add_box(t, {pid: v for pid, v in gsc[gid].items() if pid in flat}, flat)


def rapm_features(games: pd.DataFrame, stints: pd.DataFrame, player_games: pd.DataFrame,
                  appear: Mapping[str, Mapping[str, frozenset[str]]], params: RapmParams | None = None,
                  game_ids: set[str] | None = None,
                  minutes: Mapping[tuple[str, str], Mapping[str, float]] | None = None) -> pd.DataFrame:
    """Team strength from player ratings for every game (or ``game_ids``) as of its tip-off.

    Args:
        games: Games table. Final games feed the state once their result is public.
        stints: Stints (:func:`src.ingest.pbp.build_stints`); games without stints add only minutes.
        player_games: Player rows (expected minutes and lineup shares; history only).
        appear: Who appears in each game (:func:`src.features.players.appearances`). Games without an entry
            get NaN.
        params: Hyperparameters.
        game_ids: Restrict the output to these games.
        minutes: ``(game_id, team) -> player -> expected minutes`` (:func:`src.features.minutes.as_mapping`);
            used for the players who appear when ``params.minutes_model`` is 1.
    Returns:
        ``game_id`` + :data:`FEATURES`.
    """
    p = params or RapmParams()
    if p.minutes_model and minutes is None:
        raise ValueError("minutes_model = 1 needs the minutes predictions")
    g, index, stats, mins, gsc = _setup(games, stints, player_games, p)
    tip = g["tipoff_utc"].map(lambda x: x.timestamp() / _DAY)
    st = RapmState(p, len(index), float(tip.min()) if len(g) else 0.0)
    fin = g[g["status"].eq("final")].assign(
        avail=lambda d: d["result_available_utc"].map(lambda x: x.timestamp() / _DAY),
        tip=lambda d: d["tipoff_utc"].map(lambda x: x.timestamp() / _DAY)).sort_values(["avail", "game_id"])
    q = g.assign(tip=tip).sort_values(["tip", "game_id"])
    if game_ids is not None:
        q = q[q["game_id"].isin({str(x) for x in game_ids})]
    res = list(fin[["game_id", "avail", "tip"]].itertuples(index=False))
    ri, out = 0, []
    for row in q[["game_id", "tip", "home_team", "away_team"]].itertuples(index=False):
        while ri < len(res) and res[ri].avail < row.tip:
            r = res[ri]
            _feed(st, r.tip, r.game_id, stats, mins, gsc)
            ri += 1
        rec: dict[str, Any] = {"game_id": row.game_id}
        ap = appear.get(row.game_id)
        if ap is None or row.home_team not in ap or row.away_team not in ap:
            rec.update({f: np.nan for f in FEATURES})
        else:
            mm = (lambda team: minutes.get((row.game_id, team), {})) if p.minutes_model else (lambda team: None)
            sh, th, mh = st.strengths(row.tip, ap[row.home_team], index, mm(row.home_team))
            sa, ta, ma = st.strengths(row.tip, ap[row.away_team], index, mm(row.away_team))
            usual = st.usual_strength(row.tip, row.home_team, index) - st.usual_strength(row.tip, row.away_team, index)
            rec.update({"rapm_home": sh, "rapm_away": sa, "rapm_diff": sh - sa, "rapm_usual_diff": usual,
                        "rapm_avail_diff": (sh - sa) - usual, "rapm_hca": float(st.ratings(row.tip, index)[0]),
                        "rapm_minutes_home": mh, "rapm_minutes_away": ma, "rapm_total_home": th,
                        "rapm_total_away": ta, "rapm_total_sum": th + ta})
        out.append(rec)
    return pd.DataFrame(out, columns=["game_id", *FEATURES])


def ratings_table(games: pd.DataFrame, stints: pd.DataFrame, player_games: pd.DataFrame, as_of: pd.Timestamp,
                  params: RapmParams | None = None) -> pd.DataFrame:
    """Every player's rating and expected minutes as of ``as_of`` (results public before it only)."""
    p = params or RapmParams()
    g, index, stats, mins, gsc = _setup(games, stints, player_games, p)
    t = as_of.timestamp() / _DAY
    fin = g[g["status"].eq("final") & (g["result_available_utc"] < as_of)].sort_values(
        ["result_available_utc", "game_id"])
    st = RapmState(p, len(index), float(fin["tipoff_utc"].min().timestamp() / _DAY) if len(fin) else t)
    for r in fin.itertuples(index=False):
        _feed(st, r.tipoff_utc.timestamp() / _DAY, r.game_id, stats, mins, gsc)
    beta, tau = st.ratings(t, index), st.ratings_total(t)
    d = math.exp(-st.r * (t - st.t0))
    rows = [{"player_id": pid, "rating": float(beta[j]), "scoring_rating": float(tau[j]),
             "expected_minutes": st.expected_minutes(pid), "weight_games": float(st.A[j, j] * d)}
            for pid, j in index.items()]
    return pd.DataFrame(rows).sort_values("rating", ascending=False, ignore_index=True)


# ------------------------------------------------------------------ tuning --
def blend_cv_rmse(d: pd.DataFrame, cols: tuple[str, ...] = ("base_pred_margin", "rapm_diff", "site")) -> float:
    """Leave-one-season-out RMSE of ``margin ~ cols`` (least squares, no intercept) over ``d``'s seasons."""
    d = d.dropna(subset=[*cols, "margin"])
    sq = []
    for s in d["season"].unique():
        tr, te = d[d["season"] != s], d[d["season"] == s]
        b = np.linalg.lstsq(tr[list(cols)].to_numpy(float), tr["margin"].to_numpy(float), rcond=None)[0]
        sq.append((te["margin"].to_numpy(float) - te[list(cols)].to_numpy(float) @ b) ** 2)
    return float(np.sqrt(np.concatenate(sq).mean())) if sq else float("nan")


def total_cv_rmse(d: pd.DataFrame, cols: tuple[str, ...] = ("rapm_total_sum", "rating_total_dev_pts",
                                                         "total_bias_recent")) -> float:
    """Leave-one-season-out RMSE of ``total - base_pred_total ~ cols`` (no intercept) over ``d``'s seasons."""
    d = d.dropna(subset=[*cols, "total", "base_pred_total"]).assign(resid=lambda x: x["total"] - x["base_pred_total"])
    return blend_cv_rmse(d.assign(margin=d["resid"]), cols)


def score_params(games: pd.DataFrame, stints: pd.DataFrame, player_games: pd.DataFrame, base_pred: pd.DataFrame,
                 params: RapmParams, tune_seasons: list[str],
                 minutes: Mapping[tuple[str, str], Mapping[str, float]] | None = None) -> dict[str, float]:
    """Tune-season criteria for one parameter set; seasons after the last tune season are never computed.

    ``cv_rmse_blend``: leave-one-season-out RMSE of ``margin ~ base_pred_margin + rapm_diff + site`` across
    the tune seasons. ``cv_rmse_rapm``: the same with ``rapm_diff + site`` only. ``cv_rmse_total``: the same
    for the baseline's total error on ``rapm_total_sum + rating_total_dev_pts + total_bias_recent`` (the recent
    totals bias, :mod:`src.features.drift`, corrects the league level, which otherwise swamps the team part
    across seasons; needs ``pred_total`` and ``rating_total_dev_pts`` in ``base_pred``; NaN otherwise). ``minutes``: the minutes model's predictions
    (fitted on tune seasons only), needed when ``params.minutes_model`` is 1.
    """
    from .players import appearances

    last = max(tune_seasons)
    g = games[games["season"].astype(str) <= last]
    ids = set(g["game_id"].astype(str))
    st = stints[stints["game_id"].astype(str).isin(ids)]
    pg = player_games[player_games["game_id"].astype(str).isin(ids)]
    scored = g[g["season"].isin(tune_seasons) & g["status"].eq("final")].assign(
        game_id=lambda x: x["game_id"].astype(str))
    keep = [c for c in ("pred_margin", "pred_total", "rating_total_dev_pts") if c in base_pred.columns]
    bp = base_pred[["game_id", *keep]].rename(columns={"pred_margin": "base_pred_margin",
                                                       "pred_total": "base_pred_total"}).assign(
        game_id=lambda x: x["game_id"].astype(str))
    f = rapm_features(g, st, pg, appearances(pg), params, game_ids=set(scored["game_id"]), minutes=minutes)
    d = scored.merge(f, on="game_id").merge(bp, on="game_id")
    d["site"] = (~d["neutral_site"].fillna(False).astype(bool)).astype(float)
    if "base_pred_total" in d.columns:
        from .drift import recent_total_bias
        bias = recent_total_bias(g, base_pred.assign(game_id=base_pred["game_id"].astype(str)))
        d = d.merge(bias, on="game_id", how="left")
    tot = total_cv_rmse(d) if {"base_pred_total", "rating_total_dev_pts", "total"} <= set(d.columns) else float("nan")
    return {"games": int(d["rapm_diff"].notna().sum()), "cv_rmse_blend": blend_cv_rmse(d),
            "cv_rmse_rapm": blend_cv_rmse(d, ("rapm_diff", "site")), "cv_rmse_total": tot}


_WORKER: dict[str, Any] = {}
_BLAS_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _init_worker(*args: Any) -> None:
    _WORKER["args"] = args


def _score_worker(p: RapmParams) -> dict[str, float]:
    games, stints, player_games, base_pred, tune_seasons, minutes = _WORKER["args"]
    return score_params(games, stints, player_games, base_pred, p, tune_seasons, minutes)


def tune(games: pd.DataFrame, stints: pd.DataFrame, player_games: pd.DataFrame, base_pred: pd.DataFrame,
         grid: Mapping[str, list[float]], tune_seasons: list[str], start: RapmParams | None = None,
         rounds: int = 3, processes: int = 1,
         minutes: Mapping[tuple[str, str], Mapping[str, float]] | None = None) -> dict[str, Any]:
    """Coordinate search on the tune seasons: vary one setting over its grid, keep the best, repeat.

    Each setting's values are scored together (in ``processes`` worker processes); the best one is kept
    if it beats the current score: ``cv_rmse_total`` for the scoring-rating settings (:data:`TOTAL_PARAMS`,
    which do not change the margin ratings), ``cv_rmse_blend`` for the rest. Stops when a full round
    changes nothing (or after ``rounds``). Every evaluated setting is returned. Deterministic: the result
    does not depend on ``processes``. ``minutes``: minutes-model predictions, needed if ``minutes_model``
    can be 1.
    """
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor

    cur = start or RapmParams()
    cache: dict[tuple, dict[str, float]] = {}
    args = (games, stints, player_games, base_pred, tune_seasons, minutes)
    saved_env = {k: os.environ.get(k) for k in _BLAS_THREADS}
    pool = None
    if processes > 1:
        # fresh ("spawn") workers with one linear-algebra thread each: n workers x n threads oversubscribes the CPU
        os.environ.update({k: "1" for k in _BLAS_THREADS})
        pool = ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_worker, initargs=args)

    def key(p: RapmParams) -> tuple:
        return tuple(sorted(p.__dict__.items()))

    def score_all(ps: list[RapmParams], crit: str = "cv_rmse_blend") -> list[float]:
        todo = list({key(p): p for p in ps if key(p) not in cache}.values())
        if pool is not None:
            done = list(pool.map(_score_worker, todo))
        else:
            done = [score_params(*args[:4], p, tune_seasons, minutes) for p in todo]
        cache.update({key(p): r for p, r in zip(todo, done)})
        return [cache[key(p)][crit] for p in ps]

    try:
        score_all([cur])
        for _ in range(rounds):
            changed = False
            for name, values in grid.items():
                crit = "cv_rmse_total" if name in TOTAL_PARAMS else "cv_rmse_blend"
                cands = [cur.with_(**{name: v}) for v in values]
                scores = score_all(cands, crit)
                i = int(np.nanargmin(scores)) if not np.all(np.isnan(scores)) else 0
                if scores[i] < cache[key(cur)][crit] - 1e-9:
                    cur, changed = cands[i], True
            if not changed:
                break
    finally:
        if pool is not None:
            pool.shutdown()
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rows = [{**dict(k), **v} for k, v in cache.items()]
    return {"best": cur.__dict__, "best_cv_rmse_blend": cache[key(cur)]["cv_rmse_blend"],
            "best_cv_rmse_total": cache[key(cur)]["cv_rmse_total"],
            "evaluated": sorted(rows, key=lambda r: r["cv_rmse_blend"])}
