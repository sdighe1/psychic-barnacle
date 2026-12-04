"""Phase 4: adjustments on top of the baseline ratings, added one group at a time.

``pred_margin = baseline margin + X_margin . beta`` and ``pred_total = baseline total + X_total . gamma``,
fitted by least squares (no intercept) on the baseline's errors in the **tune** seasons.

Groups, tried in order (``model.adjustments.order``):

* ``rest``: rest-day difference (capped), back-to-back for the home team, back-to-back for the away team
  (the road back-to-back). Totals: number of teams on a back-to-back.
* ``travel``: distance from the previous game (thousands of km) and time zones crossed east / west, as
  home-minus-away differences. Totals: none.
* ``player_ratings`` (Phase 4c): team strength from play-by-play player ratings (RAPM) of the players who
  appear (:mod:`src.features.player_ratings`). Variants: ``player_ratings`` (``rapm_diff`` alone, added to
  the baseline) and ``player_ratings_blend`` (``rapm_diff`` and the baseline's own rating difference, so the
  fit chooses the weights of the two). Margin only.
* ``player_totals`` (Phase 4d): the same players' **scoring** ratings (points per 48 they add to the game
  total), summed over both teams. Variants: ``player_totals`` (``rapm_total_sum`` alone) and
  ``player_totals_blend`` (plus the baseline's own team part of the total, ``rating_total_dev_pts``).
  Totals only.
* ``totals_drift`` (Phase 4d): how far totals have recently landed above the baseline's prediction
  (:mod:`src.features.drift`). Totals only.
* ``players``: missing-player value. Variants: ``players_box`` (Game Score), ``players_pm`` (plus-minus)
  and ``players_both``; the best one by tune-season cross-validation is the candidate. Margin: home minus
  away; totals: sum of both teams.
* ``postseason`` (Phase 4b): playoff / play-in flag, for margin (extra home edge) and totals.
* ``shot_luck`` (Phase 4b): how much the prediction moves if the ratings ignore 3-point and free-throw
  shooting luck (:mod:`src.features.shot_luck`); the coefficient is how much of that correction to trust.
  Variants: ``shot_luck`` (one margin coefficient) and ``shot_luck_split`` (separate offense / defense).
  Totals: the shift in the predicted total.
* ``altitude`` (Phase 4b): home team at its own high-altitude arena (Denver, Salt Lake City). Margin only.
* ``scale``: the baseline's rating difference itself, which lets the fit stretch the ratings (the baseline
  was slightly under-confident). Not in the spec's list; tried last and kept only if it helps.

A candidate's margin part is **kept only if it lowers the out-of-sample log loss by at least
``min_logloss_gain`` both in leave-one-season-out cross-validation within the tune seasons and on the
validate season**. Its totals part is kept only if it lowers total RMSE by at least ``min_total_rmse_gain``
in both. The thresholds stop noise-level "gains" from being kept. Win probability is ``Phi(pred_margin / sigma)``, with ``sigma`` refitted
(probit) on the training games every time. The holdout seasons are predicted but never evaluated.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.config import Config
from ..features.drift import DriftParams, recent_total_bias
from ..features.minutes import MinutesParams, expected_minutes
from ..features.player_ratings import FEATURES as RAPM_FEATURES
from ..features.player_ratings import RapmParams, rapm_features
from ..features.players import PlayerParams, appearances, missing_player_features
from ..features.ratings import RatingParams
from ..features.schedule import ScheduleParams, game_context, rest_travel
from ..features.shot_luck import FEATURES as LUCK_FEATURES
from ..features.shot_luck import ShotLuckParams, shot_luck_features
from . import baseline as B

log = logging.getLogger(__name__)

# group -> (margin features, total features)
GROUPS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "rest": (("rest_diff", "b2b_home", "b2b_away"), ("b2b_sum",)),
    "travel": (("travel_kkm_diff", "tz_east_diff", "tz_west_diff"), ()),
    "player_ratings": (("rapm_diff",), ()),
    "player_ratings_blend": (("rapm_diff", "rating_diff_pts"), ()),
    "player_totals": ((), ("rapm_total_sum",)),
    "player_totals_blend": ((), ("rapm_total_sum", "rating_total_dev_pts")),
    "totals_drift": ((), ("total_bias_recent",)),
    "players_box": (("miss_box_diff", "miss_min_diff"), ("miss_box_sum", "miss_min_sum")),
    "players_pm": (("miss_pm_diff", "miss_min_diff"), ("miss_pm_sum", "miss_min_sum")),
    "players_both": (("miss_box_diff", "miss_pm_diff", "miss_min_diff"), ("miss_box_sum", "miss_pm_sum", "miss_min_sum")),
    "postseason": (("postseason",), ("postseason",)),
    "shot_luck": (("luck_margin_shift",), ("luck_total_shift",)),
    "shot_luck_split": (("luck_off_shift", "luck_def_shift"), ("luck_total_shift",)),
    "altitude": (("altitude_home",), ()),
    "scale": (("rating_diff_pts",), ()),
}
VARIANTS = {"player_ratings": ("player_ratings", "player_ratings_blend"),
            "player_totals": ("player_totals", "player_totals_blend"),
            "players": ("players_box", "players_pm", "players_both"), "shot_luck": ("shot_luck", "shot_luck_split")}
DEFAULT_ORDER = ("rest", "travel", "totals_drift", "player_ratings", "player_totals", "players", "postseason",
                 "shot_luck", "altitude", "scale")
EXTRA_COLUMNS = ("players_known", "n_missing_home", "n_missing_away", "rapm_usual_diff", "rapm_avail_diff",
                 "rapm_known", "rapm_total_home", "rapm_total_away")


# --------------------------------------------------------------- features ---
def build_features(cfg: Config, games: pd.DataFrame, player_games: pd.DataFrame,
                   baseline_pred: pd.DataFrame, team_games: pd.DataFrame | None = None,
                   rating_params: RatingParams | None = None, stints: pd.DataFrame | None = None,
                   appear: Mapping[str, Mapping[str, frozenset[str]]] | None = None) -> pd.DataFrame:
    """Baseline predictions + every candidate feature, one row per game (all pre-game).

    Missing-player and player-rating features use who actually played as the availability input (see
    :mod:`src.features.players`) unless ``appear`` is given (live use: the projection of
    :mod:`src.live.availability`); games without an entry get 0 for the missing-player features and the
    baseline's rating difference for ``rapm_diff``. Shooting-luck features need ``team_games`` and the
    baseline's ``rating_params``, player ratings need ``stints``; without them they are 0 (never selected).
    The minutes model (when ``player_ratings.minutes_model`` is 1) is fitted on the tune seasons only.
    """
    acfg = cfg["model"].get("adjustments", {})
    rt = rest_travel(games, ScheduleParams.from_config(acfg.get("schedule")))
    appear = appearances(player_games) if appear is None else appear
    mp = missing_player_features(games, player_games, appear, PlayerParams.from_config(acfg.get("players")))
    f = (baseline_pred.merge(rt, on="game_id", how="left").merge(mp, on="game_id", how="left")
         .merge(game_context(games), on="game_id", how="left"))
    if team_games is not None and rating_params is not None:
        lk = shot_luck_features(games, team_games, rating_params, baseline_pred,
                                ShotLuckParams.from_config(acfg.get("shot_luck")))
        f = f.merge(lk, on="game_id", how="left")
    else:
        log.warning("no team box scores given: shooting-luck features set to 0")
        f = f.assign(**{c: 0.0 for c in LUCK_FEATURES})
    if stints is not None:
        rparams = RapmParams.from_config(acfg.get("player_ratings"))
        minutes = None
        if rparams.minutes_model:
            tune_seasons = [s for s, v in B.season_splits(cfg).items() if v == "tune"]
            minutes, mm = expected_minutes(games, player_games, appear, tune_seasons,
                                           MinutesParams.from_config(acfg.get("minutes")))
            log.info("minutes model: %d tune player-games, in-sample MAE %.2f", mm.n_train, mm.mae_train)
        rp = rapm_features(games, stints, player_games, appear, rparams, minutes=minutes)
        f = f.merge(rp, on="game_id", how="left")
        f["rapm_known"] = f["rapm_diff"].notna()
        f["rapm_diff"] = f["rapm_diff"].fillna(f["rating_diff_pts"])
        f["rapm_usual_diff"] = f["rapm_usual_diff"].fillna(f["rating_diff_pts"])
        f["rapm_avail_diff"] = f["rapm_avail_diff"].fillna(0.0)
        f["rapm_total_sum"] = f["rapm_total_sum"].fillna(f["rating_total_dev_pts"])
    else:
        log.warning("no stints given: player-rating features set to 0")
        f = f.assign(**{c: 0.0 for c in RAPM_FEATURES}, rapm_known=False)
    f = f.merge(recent_total_bias(games, baseline_pred, DriftParams.from_config(acfg.get("totals_drift"))),
                on="game_id", how="left")
    f["total_bias_recent"] = f["total_bias_recent"].fillna(0.0)
    f["rest_diff"] = f["rest_home"] - f["rest_away"]
    f["b2b_sum"] = f["b2b_home"] + f["b2b_away"]
    f["travel_kkm_diff"] = (f["travel_km_home"] - f["travel_km_away"]) / 1000.0
    f["tz_east_diff"] = f["tz_east_home"] - f["tz_east_away"]
    f["tz_west_diff"] = f["tz_west_home"] - f["tz_west_away"]
    f["players_known"] = f["miss_min_home"].notna() & f["miss_min_away"].notna()
    for m in ("min", "box", "pm"):
        h, a = f[f"miss_{m}_home"].fillna(0.0), f[f"miss_{m}_away"].fillna(0.0)
        f[f"miss_{m}_diff"] = h - a
        f[f"miss_{m}_sum"] = h + a
    return f


# ------------------------------------------------------------------ fitting --
def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and standard errors (no intercept)."""
    if X.shape[1] == 0:
        return np.zeros(0), np.zeros(0)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid) / max(len(y) - X.shape[1], 1)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    return beta, se


@dataclass
class Fit:
    """A fitted adjustment model."""

    margin_features: tuple[str, ...]
    total_features: tuple[str, ...]
    beta: np.ndarray
    beta_se: np.ndarray
    gamma: np.ndarray
    gamma_se: np.ndarray
    sigma: float

    def predict(self, f: pd.DataFrame) -> pd.DataFrame:
        """Adjusted margin, total and home win probability."""
        Xm = f[list(self.margin_features)].fillna(0.0).to_numpy(float)
        Xt = f[list(self.total_features)].fillna(0.0).to_numpy(float)
        out = pd.DataFrame({"game_id": f["game_id"].to_numpy()})
        out["adj_margin"] = Xm @ self.beta if len(self.beta) else 0.0
        out["adj_total"] = Xt @ self.gamma if len(self.gamma) else 0.0
        out["pred_margin"] = f["pred_margin"].to_numpy(float) + out["adj_margin"]
        out["pred_total"] = f["pred_total"].to_numpy(float) + out["adj_total"]
        out["p_home_win"] = B.win_prob(out["pred_margin"], self.sigma)
        return out

    def coefficients(self) -> list[dict[str, Any]]:
        """Coefficient table (for the report)."""
        rows = [{"target": "margin", "feature": n, "coef": float(b), "se": float(s)}
                for n, b, s in zip(self.margin_features, self.beta, self.beta_se)]
        rows += [{"target": "total", "feature": n, "coef": float(b), "se": float(s)}
                 for n, b, s in zip(self.total_features, self.gamma, self.gamma_se)]
        return rows


def fit(train: pd.DataFrame, margin_features: Sequence[str], total_features: Sequence[str],
        sigma_method: str = "probit") -> Fit:
    """Fit the adjustments on ``train`` (final games with ``margin``/``total``)."""
    tm = train.dropna(subset=["margin", "pred_margin"])
    beta, bse = _ols(tm[list(margin_features)].fillna(0.0).to_numpy(float),
                     (tm["margin"] - tm["pred_margin"]).to_numpy(float))
    tt = train.dropna(subset=["total", "pred_total"])
    gamma, gse = _ols(tt[list(total_features)].fillna(0.0).to_numpy(float),
                      (tt["total"] - tt["pred_total"]).to_numpy(float))
    part = Fit(tuple(margin_features), tuple(total_features), beta, bse, gamma, gse, sigma=1.0)
    pm = part.predict(tm)["pred_margin"]
    part.sigma = B.fit_sigma(pm, tm["margin"], sigma_method)
    return part


def _score(pred: pd.DataFrame, d: pd.DataFrame) -> dict[str, float]:
    j = pred.merge(d[["game_id", "margin", "total", "home_win"]], on="game_id")
    return B.metrics(j)


def evaluate_candidate(f: pd.DataFrame, margin_features: Sequence[str], total_features: Sequence[str],
                       sigma_method: str) -> dict[str, dict[str, float]]:
    """In-sample (tune), leave-one-season-out CV within tune, and validate metrics for one feature set."""
    tune = f[f["split"].eq("tune")]
    val = f[f["split"].eq("validate")]
    full = fit(tune, margin_features, total_features, sigma_method)
    cv_preds = []
    for s in sorted(tune["season"].unique()):
        m = fit(tune[tune["season"].ne(s)], margin_features, total_features, sigma_method)
        cv_preds.append(m.predict(tune[tune["season"].eq(s)]))
    return {"in_sample": _score(full.predict(tune), tune), "cv": _score(pd.concat(cv_preds), tune),
            "validate": _score(full.predict(val), val)}


# ---------------------------------------------------------------- selection --
@dataclass
class Selection:
    """Step-by-step record of the forward selection."""

    steps: list[dict[str, Any]] = field(default_factory=list)
    margin_features: tuple[str, ...] = ()
    total_features: tuple[str, ...] = ()
    kept_groups: list[str] = field(default_factory=list)


def _row(step: str, cand: str, res: dict[str, dict[str, float]], **extra: Any) -> dict[str, Any]:
    r: dict[str, Any] = {"step": step, "candidate": cand}
    for k in ("in_sample", "cv", "validate"):
        for m in ("logloss", "margin_rmse", "total_rmse"):
            r[f"{k}_{m}"] = res[k][m]
    r.update({"note": "", **extra})
    return r


def select(f: pd.DataFrame, order: Sequence[str], sigma_method: str = "probit", min_logloss_gain: float = 0.0005,
           min_total_rmse_gain: float = 0.01) -> Selection:
    """Forward selection, one group at a time, keeping only what lowers out-of-sample error enough."""
    sel = Selection()
    cur = evaluate_candidate(f, (), (), sigma_method)
    sel.steps.append(_row("baseline", "baseline", cur, margin_kept=None, total_kept=None))
    for group in order:
        cands = VARIANTS.get(group, (group,))
        tried = []
        for c in cands:
            mf, tf = GROUPS[c]
            m_new = tuple(dict.fromkeys(sel.margin_features + mf))
            t_new = tuple(dict.fromkeys(sel.total_features + tf))
            tried.append((c, m_new, t_new, evaluate_candidate(f, m_new, t_new, sigma_method)))
        # totals-only groups: pick the variant by total RMSE (log loss does not move)
        crit = "logloss" if any(GROUPS[c][0] for c in cands) else "total_rmse"
        best = min(tried, key=lambda x: x[3]["cv"][crit])
        for c, _, _, res in tried:
            if c != best[0]:
                sel.steps.append(_row(group, c, res, margin_kept=None, total_kept=None, note="variant not chosen"))
        c, m_new, t_new, res = best
        keep_m = all(cur[k]["logloss"] - res[k]["logloss"] >= min_logloss_gain for k in ("cv", "validate"))
        has_t = len(t_new) > len(sel.total_features)
        keep_t = has_t and all(cur[k]["total_rmse"] - res[k]["total_rmse"] >= min_total_rmse_gain
                               for k in ("cv", "validate"))
        sel.steps.append(_row(group, c, res, margin_kept=keep_m, total_kept=keep_t if has_t else None))
        if keep_m or keep_t:
            mf, tf = GROUPS[c]
            if keep_m:
                sel.margin_features = m_new
            if keep_t:
                sel.total_features = t_new
            sel.kept_groups.append(c + ("" if keep_m and (keep_t or not has_t) else
                                        " (margin only)" if keep_m else " (totals only)"))
            cur = evaluate_candidate(f, sel.margin_features, sel.total_features, sigma_method)
    return sel


# ---------------------------------------------------------------------- run --
@dataclass
class AdjustedResult:
    """Final adjusted model + the record of how it was chosen."""

    features: pd.DataFrame
    selection: Selection
    model: Fit
    predictions: pd.DataFrame
    min_logloss_gain: float = 0.0005
    min_total_rmse_gain: float = 0.01


def run(cfg: Config, games: pd.DataFrame, player_games: pd.DataFrame,
        base: B.BaselineResult | None = None, team_games: pd.DataFrame | None = None,
        stints: pd.DataFrame | None = None) -> AdjustedResult:
    """Features -> forward selection -> final fit on the tune seasons -> predictions for every game."""
    base = base or B.run(cfg, games)
    f = build_features(cfg, games, player_games, base.predictions, team_games, base.params, stints)
    f = B.attach_outcomes(f, games)
    # outcomes of the holdout are dropped before anything is fitted or scored
    f.loc[f["split"].eq("holdout"), ["margin", "total", "home_win"]] = np.nan
    acfg = cfg["model"].get("adjustments", {})
    method = cfg["model"]["win_prob"].get("sigma_method", "probit")
    sel = select(f, acfg.get("order", list(DEFAULT_ORDER)), method,
                 float(acfg.get("min_logloss_gain", 0.0005)), float(acfg.get("min_total_rmse_gain", 0.01)))
    model = fit(f[f["split"].eq("tune")], sel.margin_features, sel.total_features, method)
    pred = model.predict(f)
    keep = ["game_id", "season", "split", "season_type", "game_date", "tipoff_utc", "home_team", "away_team"]
    feats = sorted({c for g in GROUPS.values() for part in g for c in part} | set(EXTRA_COLUMNS))
    out = f[keep + feats].rename(columns={"rating_diff_pts": "base_rating_diff_pts"}).merge(
        f[["game_id", "pred_margin", "pred_total", "p_home_win"]].rename(
            columns={"pred_margin": "base_pred_margin", "pred_total": "base_pred_total",
                     "p_home_win": "base_p_home_win"}), on="game_id").merge(pred, on="game_id")
    out["sigma"] = model.sigma
    return AdjustedResult(f.drop(columns=["margin", "total", "home_win"]), sel, model, out,
                          float(acfg.get("min_logloss_gain", 0.0005)), float(acfg.get("min_total_rmse_gain", 0.01)))


def evaluate(res: AdjustedResult, games: pd.DataFrame, book: pd.DataFrame | None = None) -> dict[str, Any]:
    """Final metrics on tune / validate (baseline vs adjusted vs book); the holdout is never read."""
    p = res.predictions[res.predictions["split"].isin(B.SCORED)]
    d = B.attach_outcomes(p, games)
    base = d.drop(columns=["pred_margin", "pred_total", "p_home_win"]).rename(
        columns={"base_pred_margin": "pred_margin", "base_pred_total": "pred_total", "base_p_home_win": "p_home_win"})
    out: dict[str, Any] = {"sigma": res.model.sigma, "coefficients": res.model.coefficients(),
                           "min_logloss_gain": res.min_logloss_gain, "min_total_rmse_gain": res.min_total_rmse_gain,
                           "kept_groups": res.selection.kept_groups, "steps": res.selection.steps,
                           "by_split": {}}
    for s in B.SCORED:
        out["by_split"][s] = {"baseline": B.metrics(base[base["split"].eq(s)]),
                              "adjusted": B.metrics(d[d["split"].eq(s)])}
    if book is not None and len(book):
        j = d.merge(book[["game_id", "p_home_book", "spread_close_home", "total_close"]], on="game_id")
        j = j.dropna(subset=["p_home_book", "spread_close_home", "margin"])
        rows = []
        for s, g in j.groupby("split"):
            y = g["home_win"].to_numpy(float)
            gt = g.dropna(subset=["total_close"])
            rows.append({"split": s, "games": len(g),
                         "adjusted_logloss": B._logloss(g["p_home_win"].to_numpy(float), y),
                         "book_logloss": B._logloss(g["p_home_book"].to_numpy(float), y),
                         "adjusted_margin_mae": float((g["margin"] - g["pred_margin"]).abs().mean()),
                         "book_margin_mae": float((g["margin"] + g["spread_close_home"]).abs().mean()),
                         "adjusted_total_mae": float((gt["total"] - gt["pred_total"]).abs().mean()),
                         "book_total_mae": float((gt["total"] - gt["total_close"]).abs().mean())})
        out["vs_book"] = rows
    known = d[d["players_known"].astype(bool)]
    out["players_known_share"] = float(len(known) / len(d)) if len(d) else None
    return out


def write_report(ev: dict[str, Any], reports: Path) -> dict[str, Path]:
    """``adjustments.md`` + ``.json``."""
    reports.mkdir(parents=True, exist_ok=True)
    jp = reports / "adjustments.json"
    jp.write_text(json.dumps(ev, indent=2, default=str), encoding="utf-8")
    steps = pd.DataFrame(ev["steps"])
    for c in ("margin_kept", "total_kept"):
        steps[c] = steps[c].map(lambda v: "" if v is None or pd.isna(v) else ("yes" if v else "no"))
    steps["note"] = steps["note"].fillna("")
    md = ["# Phase 4: adjustments", "",
          "Generated by `python -m src.build --stage adjust`. Predictions: `data/processed/predictions_adjusted.parquet`.", "",
          "Each group was added on top of what was already kept and fitted on the baseline's errors in the tune "
          "seasons. `cv_*` = leave-one-season-out cross-validation within the tune seasons (out of sample); "
          "`validate_*` = fitted on all tune seasons, scored on the validate season; `in_sample_*` = fitted and "
          "scored on the tune seasons (for the overfitting gap). A group's margin part is kept only if both "
          f"`cv_logloss` and `validate_logloss` improve by at least {ev['min_logloss_gain']}; its totals part only if "
          f"both total RMSEs improve by at least {ev['min_total_rmse_gain']}.", "",
          "**Missing players: availability is inferred from who actually played** (a stand-in for the pre-game "
          "injury report; live use needs injury reports). Player values use earlier games only.", "",
          f"Kept: **{', '.join(ev['kept_groups']) or 'nothing'}**", "",
          "## Steps", "", B._md(steps),
          "## Final coefficients (fitted on the tune seasons)", "",
          "Margin coefficients are points of home margin per unit of the feature; totals coefficients points of "
          "total.", "", B._md(pd.DataFrame(ev["coefficients"]), "{:.4f}"),
          f"Win probability sigma (probit, tune seasons): **{ev['sigma']:.2f}**", "",
          "## Baseline vs adjusted", ""]
    rows = []
    for s, v in ev["by_split"].items():
        for k in ("baseline", "adjusted"):
            rows.append({"split": s, "model": k, **v[k]})
    md += [B._md(pd.DataFrame(rows))]
    if ev.get("vs_book"):
        md += ["## Versus sportsbook closing lines (same games)", "", B._md(pd.DataFrame(ev["vs_book"]))]
    mp = reports / "adjustments.md"
    mp.write_text("\n".join(md), encoding="utf-8")
    return {"md": mp, "json": jp}


def write_predictions(res: AdjustedResult, processed: Path) -> Path:
    """``predictions_adjusted.parquet``: features + baseline and adjusted predictions (no outcomes)."""
    p = processed / "predictions_adjusted.parquet"
    res.predictions.to_parquet(p, index=False)
    return p
