"""Baseline rating model: pre-game margin, total and home win probability; tuning; evaluation.

* Ratings and point predictions come from :mod:`src.features.ratings` (as of each tip-off).
* Win probability: ``P(home wins) = Phi(pred_margin / sigma)``. ``sigma`` is fitted on the **tune**
  seasons only: by default it is the root-mean-square of ``actual - predicted margin``, the maximum
  likelihood sd of a normal centred on the prediction. ``probit`` maximises the likelihood of the win/loss
  outcomes instead.
* Seasons are split (``model.splits``): ``burn_in`` (the first season, which has no previous season to
  blend with; it warms the ratings up and is not scored), ``tune`` (hyperparameters and ``sigma`` are
  chosen here), ``validate`` (the next season, out of sample) and ``holdout`` (the most recent seasons,
  **never evaluated here**; they are left untouched for the final evaluation).
"""

from __future__ import annotations

import itertools
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from ..core.config import Config
from ..features.ratings import RatingParams, pregame_predictions

log = logging.getLogger(__name__)

SPLITS = ("burn_in", "tune", "validate", "market_validate", "holdout")
MIN_TUNE_GAMES = 30


class NotEnoughData(ValueError):
    """The tune seasons have too few final games to fit the model."""
SCORED = ("tune", "validate")


# ------------------------------------------------------------------ splits --
def season_splits(cfg: Config) -> dict[str, str]:
    """Season label -> split name, from ``model.splits``. Every season may appear in one split only."""
    out: dict[str, str] = {}
    for split in SPLITS:
        for s in cfg["model"]["splits"].get(split) or []:
            if s in out:
                raise ValueError(f"season {s} is in two splits ({out[s]}, {split})")
            out[str(s)] = split
    return out


def rating_params(cfg: Config) -> RatingParams:
    """Hyperparameters from ``model.ratings``."""
    return RatingParams.from_config(cfg["model"]["ratings"])


# -------------------------------------------------------------- win prob ----
def fit_sigma(pred_margin: pd.Series, margin: pd.Series, method: str = "residual") -> float:
    """Standard deviation of the margin around the prediction.

    Args:
        pred_margin: Predicted home margins.
        margin: Actual home margins.
        method: ``residual`` (RMS of the errors) or ``probit`` (maximise the win/loss likelihood).
    """
    x = np.asarray(pred_margin, dtype=float)
    y = np.asarray(margin, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 30:
        raise ValueError(f"too few games to fit sigma ({len(x)})")
    if method == "residual":
        return float(np.sqrt(np.mean((y - x) ** 2)))
    if method == "probit":
        win = y > 0

        def nll(s: float) -> float:
            p = np.clip(norm.cdf(x / s), 1e-9, 1 - 1e-9)
            return float(-np.mean(np.where(win, np.log(p), np.log(1 - p))))

        return float(minimize_scalar(nll, bounds=(3.0, 40.0), method="bounded", options={"xatol": 1e-4}).x)
    raise ValueError(f"unknown sigma method {method!r}")


def win_prob(pred_margin: pd.Series | np.ndarray, sigma: float) -> np.ndarray:
    """``Phi(pred_margin / sigma)``."""
    return norm.cdf(np.asarray(pred_margin, dtype=float) / float(sigma))


# ---------------------------------------------------------------- metrics ---
def attach_outcomes(pred: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Add the actual ``margin``, ``total`` and ``home_win`` (final games only; NaN otherwise)."""
    fin = games.loc[games["status"].eq("final"), ["game_id", "margin", "total", "home_win"]]
    out = pred.merge(fin, on="game_id", how="left")
    for c in ("margin", "total"):
        out[c] = out[c].astype(float)
    out["home_win"] = out["home_win"].astype(float)
    return out


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def metrics(d: pd.DataFrame, prob_col: str = "p_home_win") -> dict[str, float]:
    """Accuracy of margin, total and win probability on rows with outcomes."""
    d = d.dropna(subset=["margin", "pred_margin"])
    if d.empty:
        return {"games": 0}
    em = d["margin"] - d["pred_margin"]
    et = (d["total"] - d["pred_total"]).dropna()
    p, y = d[prob_col].to_numpy(float), d["home_win"].to_numpy(float)
    slope = float(np.polyfit(d["pred_margin"], d["margin"], 1)[0]) if len(d) > 2 else np.nan
    return {"games": int(len(d)), "margin_mae": float(em.abs().mean()), "margin_rmse": float(np.sqrt((em ** 2).mean())),
            "margin_bias": float(em.mean()), "margin_slope": slope,
            "logloss": _logloss(p, y), "brier": float(np.mean((p - y) ** 2)),
            "accuracy": float(np.mean((p > 0.5) == (y > 0.5))),
            "total_mae": float(et.abs().mean()), "total_rmse": float(np.sqrt((et ** 2).mean())),
            "total_bias": float(et.mean())}


def calibration_table(p: pd.Series, y: pd.Series, bins: int = 10) -> pd.DataFrame:
    """Predicted vs actual home win rate in equal-width probability buckets."""
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)}).dropna()
    edges = np.linspace(0, 1, bins + 1)
    d["bucket"] = pd.cut(d["p"], edges, include_lowest=True)
    t = d.groupby("bucket", observed=True).agg(games=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    t["se"] = np.sqrt(t["actual"] * (1 - t["actual"]) / t["games"])
    return t.reset_index().assign(bucket=lambda x: x["bucket"].astype(str))


# ------------------------------------------------------------------ model ----
@dataclass
class BaselineResult:
    """Predictions for every game plus the fitted pieces."""

    predictions: pd.DataFrame
    params: RatingParams
    sigma: float
    sigma_method: str
    splits: dict[str, str]


def run(cfg: Config, games: pd.DataFrame, params: RatingParams | None = None) -> BaselineResult:
    """Pre-game predictions for all games; ``sigma`` fitted on the tune seasons."""
    params = params or rating_params(cfg)
    splits = season_splits(cfg)
    pred = pregame_predictions(games, params)
    pred["split"] = pred["season"].map(splits).fillna("unassigned")
    d = attach_outcomes(pred, games)
    method = cfg["model"]["win_prob"].get("sigma_method", "residual")
    tune = d[d["split"].eq("tune")].dropna(subset=["margin"])
    if len(tune) < MIN_TUNE_GAMES:
        raise NotEnoughData(f"only {len(tune)} final games in the tune seasons; need {MIN_TUNE_GAMES}")
    sigma = fit_sigma(tune["pred_margin"], tune["margin"], method)
    pred["p_home_win"] = win_prob(pred["pred_margin"], sigma)
    pred["sigma"] = sigma
    return BaselineResult(pred, params, sigma, method, splits)


# ----------------------------------------------------------------- tuning ---
def _grid(spec: Mapping[str, Sequence[float]]) -> list[dict[str, float]]:
    keys = list(spec)
    return [dict(zip(keys, map(float, vals))) for vals in itertools.product(*(spec[k] for k in keys))]


def tune(cfg: Config, games: pd.DataFrame) -> dict[str, Any]:
    """Grid search on the **tune** seasons only.

    Stage 1 picks the efficiency parameters (``model.tuning.margin_grid``) by margin RMSE. Stage 2 then
    picks the pace parameters (``model.tuning.pace_grid``) by total RMSE, with stage 1's best fixed.
    """
    splits = season_splits(cfg)
    base = rating_params(cfg)
    fin = games.loc[games["status"].eq("final"), ["game_id", "margin", "total"]]
    tune_ids = set(games.loc[games["season"].map(splits).eq("tune"), "game_id"])

    def score(p: RatingParams) -> dict[str, float]:
        pr = pregame_predictions(games, p)
        d = pr[pr["game_id"].isin(tune_ids)].merge(fin, on="game_id")
        em, et = d["margin"].astype(float) - d["pred_margin"], d["total"].astype(float) - d["pred_total"]
        return {"games": len(d), "margin_rmse": float(np.sqrt((em ** 2).mean())), "margin_mae": float(em.abs().mean()),
                "total_rmse": float(np.sqrt((et ** 2).mean())), "total_mae": float(et.abs().mean())}

    tcfg = cfg["model"]["tuning"]
    rows1 = []
    for g in _grid(tcfg["margin_grid"]):
        rows1.append({**g, **score(base.with_(**g))})
        log.info("tune margin %s -> rmse %.4f", g, rows1[-1]["margin_rmse"])
    t1 = pd.DataFrame(rows1).sort_values("margin_rmse").reset_index(drop=True)
    best1 = {k: float(t1.loc[0, k]) for k in tcfg["margin_grid"]}
    rows2 = []
    for g in _grid(tcfg["pace_grid"]):
        rows2.append({**g, **score(base.with_(**best1, **g))})
        log.info("tune pace %s -> total rmse %.4f", g, rows2[-1]["total_rmse"])
    t2 = pd.DataFrame(rows2).sort_values("total_rmse").reset_index(drop=True)
    best2 = {k: float(t2.loc[0, k]) for k in tcfg["pace_grid"]}
    return {"margin": t1, "pace": t2, "best": {**best1, **best2},
            "tune_seasons": sorted(s for s, v in splits.items() if v == "tune")}


def write_tuning_report(res: dict[str, Any], reports: Path, current: RatingParams) -> Path:
    """``rating_tuning.md`` (+ ``.json``): the grids, ranked, and the best values."""
    reports.mkdir(parents=True, exist_ok=True)
    best = res["best"]
    md = ["# Rating hyperparameter tuning", "",
          f"Grid search on the **tune** seasons only ({', '.join(res['tune_seasons'])}). "
          "Run with `python -m src.build --stage tune`; copy the best values into `config.yaml` "
          "(`model.ratings`).", "",
          "Best: " + ", ".join(f"`{k}` = {v:g}" for k, v in best.items()), "",
          "Currently in config: " + ", ".join(f"`{k}` = {getattr(current, k):g}" for k in best), "",
          "## Stage 1: efficiency parameters (by margin RMSE)", "", _md(res["margin"].head(15)),
          "## Stage 2: pace parameters (by total RMSE, stage-1 best fixed)", "", _md(res["pace"].head(15))]
    p = reports / "rating_tuning.md"
    p.write_text("\n".join(md), encoding="utf-8")
    (reports / "rating_tuning.json").write_text(json.dumps(
        {"best": best, "tune_seasons": res["tune_seasons"], "margin": res["margin"].to_dict("records"),
         "pace": res["pace"].to_dict("records")}, indent=2), encoding="utf-8")
    return p


# ----------------------------------------------------------------- report ---
def _md(df: pd.DataFrame, fmt: str = "{:.4g}") -> str:
    if df.empty:
        return "_none_\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else fmt.format(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in d.itertuples(index=False)) + "\n"


def evaluate(res: BaselineResult, games: pd.DataFrame, book: pd.DataFrame | None = None) -> dict[str, Any]:
    """Metrics on the scored splits (tune, validate); the holdout is never touched.

    Args:
        res: Model output.
        games: Games table (for outcomes).
        book: Optional sportsbook lines (``market_lines``) for a same-games comparison.
    """
    d = attach_outcomes(res.predictions[res.predictions["split"].isin(SCORED)], games)
    scored = d.dropna(subset=["margin"])
    out: dict[str, Any] = {"sigma": res.sigma, "sigma_method": res.sigma_method, "params": res.params.as_dict()}
    out["by_split"] = {s: metrics(scored[scored["split"].eq(s)]) for s in SCORED}
    out["by_season"] = [{"season": s, "split": g["split"].iloc[0], **metrics(g)}
                        for s, g in scored.groupby("season")]
    gp = scored[["home_games", "away_games"]].min(axis=1)
    bands = pd.cut(gp, [-1, 4, 9, 19, 39, 1000], labels=["0-4", "5-9", "10-19", "20-39", "40+"])
    out["by_games_played"] = [{"min_games_played": str(b), **metrics(g)}
                              for b, g in scored.groupby(bands, observed=True)]
    out["calibration"] = {s: calibration_table(g["p_home_win"], g["home_win"]).to_dict("records")
                          for s, g in scored.groupby("split")}
    # Holdout seasons are left out entirely: even their pre-game predictions learn from earlier holdout results.
    seen = attach_outcomes(res.predictions[~res.predictions["split"].eq("holdout")], games)
    hca = seen.groupby("season").agg(split=("split", "first"), hca_pts_mean=("hca_pts", "mean"),
                                     actual_home_margin=("margin", "mean")).reset_index()
    out["hca"] = hca.to_dict("records")
    if book is not None and len(book):
        b = book[["game_id", "p_home_book", "spread_close_home", "total_close", "era"]]
        j = scored.merge(b, on="game_id").dropna(subset=["p_home_book", "spread_close_home"])
        rows = []
        for s, g in j.groupby("split"):
            y = g["home_win"].to_numpy(float)
            gt = g.dropna(subset=["total_close"])
            rows.append({"split": s, "games": len(g),
                         "model_logloss": _logloss(g["p_home_win"].to_numpy(float), y),
                         "book_logloss": _logloss(g["p_home_book"].to_numpy(float), y),
                         "model_margin_mae": float((g["margin"] - g["pred_margin"]).abs().mean()),
                         "book_margin_mae": float((g["margin"] + g["spread_close_home"]).abs().mean()),
                         "model_total_mae": float((gt["total"] - gt["pred_total"]).abs().mean()),
                         "book_total_mae": float((gt["total"] - gt["total_close"]).abs().mean()),
                         "corr_margin_vs_spread": float(np.corrcoef(g["pred_margin"], -g["spread_close_home"])[0, 1])})
        out["vs_book"] = rows
    return out


def write_report(ev: dict[str, Any], reports: Path) -> dict[str, Path]:
    """``baseline_model.md`` + ``.json``."""
    reports.mkdir(parents=True, exist_ok=True)
    jp = reports / "baseline_model.json"
    jp.write_text(json.dumps(ev, indent=2, default=str), encoding="utf-8")
    P = ev["params"]
    md = ["# Baseline rating model", "",
          "Generated by `python -m src.build --stage model`. Predictions: `data/processed/predictions_baseline.parquet`.", "",
          "Every prediction uses only results public before the game's tip-off. Scored here: **tune** and "
          "**validate** seasons. The **holdout** seasons are predicted but not evaluated; they are kept for the "
          "final evaluation.", "",
          "## Parameters", "",
          f"* decay half-life **{P['half_life_days']:g} days**; preseason blend **{P['prior_games']:g} games** at "
          f"carryover **{P['carryover']:g}** (share of last season's rating kept)",
          f"* pace: half-life {P['pace_half_life_days']:g} days, blend {P['pace_prior_games']:g} games, carryover "
          f"{P['pace_carryover']:g}",
          f"* home edge and league average: estimated as of each game (prior weights {P['hca_prior_games']:g} / "
          f"{P['league_prior_games']:g} games from last season)",
          f"* win probability: `Phi(pred_margin / sigma)`, **sigma = {ev['sigma']:.2f}** pts "
          f"(`{ev['sigma_method']}`, fitted on the tune seasons)", "",
          "## Accuracy by split", "",
          _md(pd.DataFrame([{"split": k, **v} for k, v in ev["by_split"].items()])),
          "`margin_slope` = OLS slope of the actual on the predicted margin (1 = the ratings are neither over- "
          "nor under-confident).", "",
          "## By season", "", _md(pd.DataFrame(ev["by_season"])),
          "## By games played (fewer games of the two teams)", "",
          "Shows how quickly the ratings settle as the preseason prior gives way to this season's games.", "",
          _md(pd.DataFrame(ev["by_games_played"])),
          "## Home-court advantage", "",
          "`hca_pts_mean` = the model's home edge (estimated as of each game), averaged over the season's games. "
          "`actual_home_margin` = mean home margin (neutral sites included). Holdout seasons are not shown.", "",
          _md(pd.DataFrame(ev["hca"]))]
    for split, rows in ev["calibration"].items():
        md += [f"## Calibration ({split})", "", _md(pd.DataFrame(rows), "{:.3f}")]
    if ev.get("vs_book"):
        md += ["## Versus sportsbook closing lines (same games)", "",
               "Book probability = no-vig moneyline, or the spread-implied probability where there is no moneyline. "
               "Book margin = minus the closing home spread.", "", _md(pd.DataFrame(ev["vs_book"]))]
    mp = reports / "baseline_model.md"
    mp.write_text("\n".join(md), encoding="utf-8")
    return {"md": mp, "json": jp}


def write_predictions(res: BaselineResult, processed: Path) -> Path:
    """``predictions_baseline.parquet`` (pre-game only: no outcomes in this table)."""
    processed.mkdir(parents=True, exist_ok=True)
    p = processed / "predictions_baseline.parquet"
    res.predictions.to_parquet(p, index=False)
    return p
