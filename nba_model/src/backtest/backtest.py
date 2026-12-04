"""Phase 5: backtest against the market (research only: no orders anywhere).

Season roles (``model.splits``)
-------------------------------
* ``tune`` (2021-22 -> 2023-24): the rating hyperparameters and the adjustment coefficients are fitted here.
* ``validate`` (2024-25): model choices (which adjustments to keep) were made here.
* ``market_validate`` (2025-26): the first full season with Kalshi prices. The **strategy settings** (the
  edge threshold) are chosen here.
* ``holdout`` (2026-27): never evaluated unless ``final=True`` (``python -m src.build --stage backtest
  --final``), which is to be run **once**, at the end. Holdout outcomes are not read otherwise.

Predictions are **walk-forward**: for a season after the tune seasons, the adjustment coefficients and
``sigma`` are refitted on every earlier non-holdout season (the ratings are walk-forward by construction).
Tune-season predictions are in-sample. The total's spread ``total_sd`` is the RMSE of the training
totals.

What is measured
----------------
* model accuracy by split (margin MAE, log loss, Brier, calibration) and the overfitting gap
  (in-sample vs cross-validated vs later seasons);
* model vs Kalshi prices (24h, 6h, 1h before tip-off, close) and sportsbook closing lines on the same
  games, and a test of whether the model adds information to the 1h price;
* the threshold strategy (:mod:`src.backtest.strategy`) across thresholds: bets, ROI with a bootstrap
  interval, CLV. The threshold is chosen on ``market_validate`` (best ROI with at least ``min_bets``
  bets); choosing on one half of that season and scoring the other half measures the selection optimism.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..core.config import Config
from ..model import adjusted as A
from ..model import baseline as B
from . import strategy as S

log = logging.getLogger(__name__)

TRAINABLE = ("tune", "validate", "market_validate")
EVAL_SPLITS = ("tune", "validate", "market_validate")
SNAPSHOTS = ("t24h", "t6h", "t1h", "close")


# ----------------------------------------------------------------- predictions --
def _outcomes_for(f: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Attach outcomes, but only to trainable splits (never the holdout)."""
    d = B.attach_outcomes(f, games)
    d.loc[~d["split"].isin(TRAINABLE), ["margin", "total", "home_win"]] = np.nan
    return d


def walk_forward(cfg: Config, adj: A.AdjustedResult, games: pd.DataFrame) -> pd.DataFrame:
    """Pre-game model predictions for every scored or held-out season (see module docstring)."""
    method = cfg["model"]["win_prob"].get("sigma_method", "probit")
    mf, tf = adj.selection.margin_features, adj.selection.total_features
    f = _outcomes_for(adj.features, games)
    keep = ["game_id", "season", "split", "season_type", "game_date", "tipoff_utc", "home_team", "away_team"]
    out = []
    for season in sorted(f["season"].unique()):
        rows = f[f["season"].eq(season)]
        split = rows["split"].iloc[0]
        if split == "tune":
            train = f[f["split"].eq("tune")]
            fit_on = "tune (in-sample)"
        elif split in ("validate", "market_validate", "holdout"):
            train = f[f["split"].isin(TRAINABLE) & f["season"].lt(season)]
            fit_on = ", ".join(sorted(train["season"].unique()))
        else:
            continue
        model = A.fit(train, mf, tf, method)
        tr = model.predict(train).merge(train[["game_id", "total"]], on="game_id").dropna(subset=["total"])
        total_sd = float(np.sqrt(((tr["total"] - tr["pred_total"]) ** 2).mean()))
        p = model.predict(rows)
        p = rows[keep].merge(p[["game_id", "pred_margin", "pred_total", "p_home_win"]], on="game_id")
        # the part of the margin that comes from player availability (inferred from who played)
        coef = dict(zip(model.margin_features, model.beta))
        miss = [c for c in coef if c.startswith("miss_")]
        players = sum((coef[c] * rows[c].fillna(0.0).to_numpy(float) for c in miss), np.zeros(len(rows)))
        if "rapm_diff" in coef:                 # player ratings: only the who-is-in-or-out part
            players = players + coef["rapm_diff"] * rows["rapm_avail_diff"].fillna(0.0).to_numpy(float)
        p["players_margin"] = players
        p["p_home_win_no_players"] = B.win_prob(p["pred_margin"] - players, model.sigma)
        p["sigma"], p["total_sd"], p["fit_on"] = model.sigma, total_sd, fit_on
        out.append(p)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------- comparisons ----
def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logistic_fit(X: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray, float]:
    """Logistic regression (Newton). ``X`` includes the intercept column. Returns coef, SE, log-likelihood."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ b))
        w = p * (1 - p)
        h = X.T @ (X * w[:, None])
        step = np.linalg.solve(h, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = np.clip(1.0 / (1.0 + np.exp(-X @ b)), 1e-12, 1 - 1e-12)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))))
    return b, se, float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def information_test(p_model: np.ndarray, p_market: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Does the model add information to the market price? ``y ~ 1 + logit(market) + logit(model)``.

    A model coefficient > 0 (with the likelihood-ratio test vs the market-only fit) means the outcome
    still depends on the model's view after the market's is known.
    """
    def lg(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    one = np.ones(len(y))
    b1, _, ll1 = logistic_fit(np.column_stack([one, lg(p_market)]), y)
    b2, se2, ll2 = logistic_fit(np.column_stack([one, lg(p_market), lg(p_model)]), y)
    lr = 2 * (ll2 - ll1)
    return {"games": int(len(y)), "market_only_coef": float(b1[1]), "market_coef": float(b2[1]),
            "model_coef": float(b2[2]), "model_coef_se": float(se2[2]), "lr_stat": float(lr),
            "p_value": float(chi2.sf(max(lr, 0.0), 1))}


def late_move_check(d: pd.DataFrame) -> dict[str, Any]:
    """Where do price moves between the 1h snapshot and the close come from?

    ``close - 1h mid = a + b_players * (model - model without players) + b_rest * (model without players - 1h)``.
    Availability is inferred from who actually played, so if the late move follows ``b_players`` the market
    is learning late injury news that the backtest gave the model in advance (lookahead, not skill).
    ``b_rest`` mixes the model's own information with the part of an absence the 1h price had already
    priced, so the cleaner test is ``b_quiet``: the move on the model's whole disagreement, in games where
    availability changes the model by less than 1 point.
    """
    d = d.dropna(subset=["p_home_win", "p_home_win_no_players", "p_home_mid_t1h", "p_home_mid_close"])
    if len(d) < 50:
        return {"games": int(len(d))}
    y = (d["p_home_mid_close"] - d["p_home_mid_t1h"]).to_numpy(float)
    x1 = (d["p_home_win"] - d["p_home_win_no_players"]).to_numpy(float)
    x2 = (d["p_home_win_no_players"] - d["p_home_mid_t1h"]).to_numpy(float)
    has_players = float(np.std(x1)) > 1e-9          # the model may keep no player features at all
    X = np.column_stack([np.ones(len(y)), x1, x2] if has_players else [np.ones(len(y)), x2])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    se = np.sqrt(np.diag((r @ r) / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
    nan = float("nan")
    out = {"games": int(len(y)), "b_players": float(b[1]) if has_players else nan,
           "se_players": float(se[1]) if has_players else nan,
           "b_rest": float(b[-1]), "se_rest": float(se[-1]), "sd_move_cents": float(100 * y.std())}
    quiet = (d["players_margin"].abs() < 1.0).to_numpy()
    if quiet.sum() >= 50:
        xq = (d["p_home_win"] - d["p_home_mid_t1h"]).to_numpy(float)[quiet]
        Xq = np.column_stack([np.ones(quiet.sum()), xq])
        bq, *_ = np.linalg.lstsq(Xq, y[quiet], rcond=None)
        rq = y[quiet] - Xq @ bq
        seq = np.sqrt(np.diag((rq @ rq) / (quiet.sum() - 2) * np.linalg.inv(Xq.T @ Xq)))
        out.update({"quiet_games": int(quiet.sum()), "b_quiet": float(bq[1]), "se_quiet": float(seq[1])})
    return out


def market_games(pred: pd.DataFrame, games: pd.DataFrame, kalshi: pd.DataFrame, book: pd.DataFrame | None
                 ) -> pd.DataFrame:
    """Predictions + outcomes + Kalshi mids at each snapshot + sportsbook close, on games Kalshi priced."""
    cols = ["game_id"] + [f"p_home_mid_{s}" for s in SNAPSHOTS] + [f"total_line_{s}" for s in SNAPSHOTS]
    d = B.attach_outcomes(pred.drop(columns=["fit_on"], errors="ignore"), games).merge(kalshi[cols], on="game_id",
                                                                                     how="inner")
    if book is not None:
        b = book.drop_duplicates("game_id")[["game_id", "p_home_book", "total_close"]]
        d = d.merge(b.rename(columns={"total_close": "book_total_close"}), on="game_id", how="left")
    else:
        d["p_home_book"], d["book_total_close"] = np.nan, np.nan
    return d


def compare_winner(d: pd.DataFrame) -> dict[str, Any]:
    """Log loss / Brier of the model, each Kalshi snapshot and the sportsbook close on the same games."""
    d = d.dropna(subset=["home_win", "p_home_win", *[f"p_home_mid_{s}" for s in SNAPSHOTS]])
    if d.empty:
        return {"games": 0}
    y = d["home_win"].to_numpy(float)
    out: dict[str, Any] = {"games": int(len(d))}
    sources = {"model": d["p_home_win"], **{f"kalshi_{s}": d[f"p_home_mid_{s}"] for s in SNAPSHOTS}}
    for k, p in sources.items():
        out[f"logloss_{k}"] = _logloss(p.to_numpy(float), y)
        out[f"brier_{k}"] = float(np.mean((p.to_numpy(float) - y) ** 2))
    b = d.dropna(subset=["p_home_book"])
    out["book_games"] = int(len(b))
    if len(b):
        yb = b["home_win"].to_numpy(float)
        out["logloss_book_close_same"] = _logloss(b["p_home_book"].to_numpy(float), yb)
        out["logloss_model_same_as_book"] = _logloss(b["p_home_win"].to_numpy(float), yb)
        out["logloss_kalshi_close_same_as_book"] = _logloss(b["p_home_mid_close"].to_numpy(float), yb)
    diff = d["p_home_win"] - d["p_home_mid_t1h"]
    out["mean_abs_diff_t1h"] = float(diff.abs().mean())
    out["corr_t1h"] = float(np.corrcoef(d["p_home_win"], d["p_home_mid_t1h"])[0, 1])
    if len(d) >= 50:
        out["info_t1h"] = information_test(d["p_home_win"].to_numpy(float), d["p_home_mid_t1h"].to_numpy(float), y)
        out["info_close"] = information_test(d["p_home_win"].to_numpy(float),
                                             d["p_home_mid_close"].to_numpy(float), y)
    return out


def compare_totals(d: pd.DataFrame) -> dict[str, Any]:
    """MAE vs the actual total: model, Kalshi ladder line (1h, close), sportsbook close, same games."""
    d = d.dropna(subset=["total", "pred_total", "total_line_t1h", "total_line_close"])
    if d.empty:
        return {"games": 0}
    out: dict[str, Any] = {"games": int(len(d))}
    for k, c in (("model", "pred_total"), ("kalshi_t1h", "total_line_t1h"), ("kalshi_close", "total_line_close")):
        out[f"mae_{k}"] = float((d["total"] - d[c]).abs().mean())
    b = d.dropna(subset=["book_total_close"])
    out["book_games"] = int(len(b))
    if len(b):
        out["mae_book_close_same"] = float((b["total"] - b["book_total_close"]).abs().mean())
        out["mae_model_same_as_book"] = float((b["total"] - b["pred_total"]).abs().mean())
    return out


def ladder_logloss(pred: pd.DataFrame, games: pd.DataFrame, q: pd.DataFrame) -> dict[str, Any]:
    """P(total > strike) on every stored ladder contract: model (normal, ``total_sd``) vs Kalshi mid."""
    from scipy.stats import norm
    t = q[q["kind"].eq("total")].merge(pred[["game_id", "pred_total", "total_sd"]], on="game_id")
    t = t.merge(games.loc[games["status"].eq("final"), ["game_id", "total"]], on="game_id").dropna(subset=["mid"])
    if t.empty:
        return {"contracts": 0}
    y = (t["total"].astype(float) > t["strike"]).to_numpy(float)
    pm = 1 - norm.cdf((t["strike"] - t["pred_total"]) / t["total_sd"])
    return {"contracts": int(len(t)), "games": int(t["game_id"].nunique()),
            "logloss_model": _logloss(pm, y), "logloss_kalshi": _logloss(t["mid"].to_numpy(float), y)}


# ------------------------------------------------------------------ strategy --
def _halves(settled: pd.DataFrame, games: pd.DataFrame) -> pd.Series:
    """'H1' / 'H2' by game date (median split of the season's betting days)."""
    dates = settled[["game_id"]].merge(games[["game_id", "game_date"]], on="game_id")["game_date"]
    cut = np.sort(dates.unique())[len(dates.unique()) // 2]
    return pd.Series(np.where(dates.to_numpy() < cut, "H1", "H2"), index=settled.index)


def selection_check(settled: pd.DataFrame, games: pd.DataFrame, p: S.StrategyParams) -> list[dict[str, Any]]:
    """Choose the threshold on one half of the season, score it on the other (and the reverse)."""
    h = _halves(settled, games)
    rows = []
    for fit_h, test_h in (("H1", "H2"), ("H2", "H1")):
        a, b = settled[h.eq(fit_h)], settled[h.eq(test_h)]
        t = S.choose_threshold(S.by_threshold(a, p), max(p.min_bets // 2, 1))
        if t is None:
            rows.append({"chosen_on": fit_h, "scored_on": test_h, "threshold": None,
                         "note": "no threshold with positive ROI and enough bets: no bets"})
            continue
        ins, oos = S.summarize(a[a["edge"] >= t], p), S.summarize(b[b["edge"] >= t], p)
        rows.append({"chosen_on": fit_h, "scored_on": test_h, "threshold": t, "bets_in": ins["bets"],
                     "roi_in": ins.get("roi"), "bets_out": oos["bets"], "roi_out": oos.get("roi"),
                     "roi_out_lo": oos.get("roi_lo"), "roi_out_hi": oos.get("roi_hi"),
                     "clv_out_cents": oos.get("avg_clv_cents")})
    return rows


# ---------------------------------------------------------------------- run --
@dataclass
class BacktestResult:
    """Everything the report needs."""

    report: dict[str, Any]
    predictions: pd.DataFrame
    bets: pd.DataFrame            # settled candidates (every threshold), evaluated splits only
    market: pd.DataFrame          # market_games() rows, evaluated splits only


def run(cfg: Config, games: pd.DataFrame, kalshi_prices: pd.DataFrame, kalshi_snapshots: pd.DataFrame,
        book: pd.DataFrame | None, player_games: pd.DataFrame, team_games: pd.DataFrame | None = None,
        adj: A.AdjustedResult | None = None, final: bool = False, stints: pd.DataFrame | None = None
        ) -> BacktestResult:
    """Walk-forward predictions -> accuracy, market comparison, strategy. ``final`` also scores the holdout."""
    p = S.StrategyParams.from_config(cfg.get("backtest"), cfg["markets"]["kalshi"].get("fees"))
    adj = adj or A.run(cfg, games, player_games, team_games=team_games, stints=stints)
    pred = walk_forward(cfg, adj, games)
    splits = EVAL_SPLITS + (("holdout",) if final else ())
    ev = pred[pred["split"].isin(splits)]
    rep: dict[str, Any] = {"final": final, "splits": list(splits), "strategy": _params_dict(p),
                           "season_roles": {s: r for s, r in B.season_splits(cfg).items()}}

    # model accuracy + calibration + overfitting
    scored = B.attach_outcomes(ev, games).dropna(subset=["margin"])
    rep["accuracy"] = {s: B.metrics(scored[scored["split"].eq(s)]) for s in splits}
    rep["fit_on"] = {s: sorted(ev.loc[ev["split"].eq(s), "fit_on"].unique().tolist()) for s in splits}
    rep["calibration"] = {s: B.calibration_table(g["p_home_win"], g["home_win"], p.calibration_bins).to_dict("records")
                          for s, g in scored.groupby("split")}
    f = _outcomes_for(adj.features[adj.features["split"].isin(("tune", "validate"))], games)
    cv = A.evaluate_candidate(f, adj.selection.margin_features, adj.selection.total_features,
                              cfg["model"]["win_prob"].get("sigma_method", "probit"))
    rep["overfitting"] = [{"set": "tune, in-sample", **_pick(cv["in_sample"])},
                          {"set": "tune, leave-one-season-out CV", **_pick(cv["cv"])},
                          *[{"set": f"{s} (walk-forward)", **_pick(rep["accuracy"][s])}
                            for s in splits if s != "tune"]]

    # model vs market
    mk = market_games(ev, games, kalshi_prices, book)
    rep["winner_vs_market"] = {s: compare_winner(mk[mk["split"].eq(s)]) for s in splits}
    rep["totals_vs_market"] = {s: compare_totals(mk[mk["split"].eq(s)]) for s in splits}
    rep["late_move"] = {s: late_move_check(mk[mk["split"].eq(s)]) for s in splits}
    entry, close = S.quotes(kalshi_snapshots, p.snapshot), S.quotes(kalshi_snapshots, p.close_snapshot)
    rep["ladder"] = {s: ladder_logloss(ev[ev["split"].eq(s)], games, entry) for s in splits}

    # strategy
    cands = S.candidates(ev, entry, close, p).merge(ev[["game_id", "split", "season"]], on="game_id")
    settled = S.settle(cands, games, p)
    strat: dict[str, Any] = {}
    for m in p.markets:
        sm = settled[settled["market"].eq(m)]
        mv = sm[sm["split"].eq("market_validate")]
        rows = {s: S.by_threshold(sm[sm["split"].eq(s)], p) for s in splits}
        chosen = S.choose_threshold(rows["market_validate"], p.min_bets)
        strat[m] = {"by_threshold": rows, "chosen_threshold": chosen,
                    "selection_check": selection_check(mv, games, p) if len(mv) else []}
        if final and chosen is not None:
            hold = sm[sm["split"].eq("holdout") & (sm["edge"] >= chosen)]
            strat[m]["holdout_at_chosen"] = S.summarize(hold, p)
    rep["strategy_results"] = strat
    return BacktestResult(rep, pred, settled, mk)


def _pick(m: dict[str, Any]) -> dict[str, Any]:
    return {k: m.get(k) for k in ("games", "logloss", "brier", "margin_mae", "total_mae", "margin_slope")}


def _params_dict(p: S.StrategyParams) -> dict[str, Any]:
    d = {k: getattr(p, k) for k in p.__dataclass_fields__ if k != "fees"}
    d["fees"] = {"taker_coef": p.fees.taker_coef, "rounding": p.fees.rounding}
    return d


def write_outputs(res: BacktestResult, processed: Path, reports: Path) -> dict[str, Path]:
    """``backtest_bets.parquet`` + ``backtest_predictions.parquet`` and the report (md + json + charts)."""
    from .report import write_report
    tag = "_final" if res.report["final"] else ""
    res.bets.to_parquet(processed / f"backtest_bets{tag}.parquet", index=False)
    res.predictions.drop(columns=["fit_on"]).to_parquet(processed / f"backtest_predictions{tag}.parquet", index=False)
    jp = reports / f"backtest{tag}.json"
    reports.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(res.report, indent=2, default=str), encoding="utf-8")
    md = write_report(res, reports, tag)
    return {"json": jp, "md": md}
