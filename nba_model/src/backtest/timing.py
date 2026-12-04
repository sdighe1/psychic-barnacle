"""Does the model add anything to Kalshi's earlier prices? (Research only: no orders.)

The Phase 5 backtest priced every game as of tip-off and traded at the price an hour before. Here the
model is the **live** model (projected line-ups, :mod:`src.live.availability`), and its prediction for a
decision ``h`` hours before tip-off uses **only results public by then**: every result's publication
time is pushed back by ``h`` (:func:`shift_results`), so "public before tip-off" becomes "public
``h`` hours before tip-off". The coefficients are refitted the same way (walk-forward), so the model
that decides 24 hours out was trained on features computed 24 hours out.

For each snapshot (``t24h``, ``t6h``, ``t1h``) on ``market_validate``: winner log loss of the model and
of the Kalshi mid at that snapshot, the information test (does the model add to that price?), totals
error against the ladder's line, and the taker strategy of :mod:`src.backtest.strategy` with entry at
that snapshot (thresholds chosen by the Phase 5 rule, and the half-season check).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from ..core.config import Config
from . import backtest as BT
from . import strategy as S

SNAPSHOT_HOURS = {"t24h": 24.0, "t6h": 6.0, "t1h": 1.0}


def shift_results(hours: float, *frames: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Copies with ``result_available_utc`` pushed back by ``hours`` (frames without the column unchanged).

    With every result published ``hours`` later, anything computed "as of tip-off" uses exactly the results
    that were public ``hours`` before tip-off. Nothing else (tip-off times, dates, scores) changes.
    """
    dt = pd.Timedelta(hours=float(hours))
    return tuple(f.assign(result_available_utc=f["result_available_utc"] + dt)
                 if "result_available_utc" in f.columns else f for f in frames)


def decision_predictions(cfg: Config, lp: Any, games: pd.DataFrame, player_games: pd.DataFrame,
                         team_games: pd.DataFrame | None, stints: pd.DataFrame | None, hours: float
                         ) -> pd.DataFrame:
    """Walk-forward predictions of the live model as of ``hours`` before each tip-off."""
    from ..live.daily import live_predictions
    g, pg, *rest = shift_results(hours, games, player_games, *([team_games] if team_games is not None else []))
    tg = rest[0] if rest else None
    return live_predictions(cfg, lp, g, pg, tg, stints).assign(decision_hours=float(hours))


def totals_information_test(pred: pd.DataFrame, games: pd.DataFrame, entry: pd.DataFrame, p: S.StrategyParams,
                            usable_only: bool = True) -> dict[str, Any]:
    """Information test on totals, one contract per game (the strike priced nearest 50/50 at the snapshot).

    ``y = 1(total > strike) ~ logit(Kalshi mid) + logit(model P(over))``; one strike per game keeps the
    observations independent (strikes of the same game share the outcome).
    """
    from scipy.stats import norm
    q = entry[entry["kind"].eq("total")].dropna(subset=["mid"])
    if usable_only:
        q = q[S._usable(q, p)]
    t = q.merge(pred[["game_id", "pred_total", "total_sd"]], on="game_id").merge(
        games.loc[games["status"].eq("final"), ["game_id", "total"]], on="game_id")
    t = t.assign(_d=(t["mid"] - 0.5).abs()).sort_values(["game_id", "_d", "ticker"]).drop_duplicates("game_id")
    if len(t) < 50:
        return {"games": int(len(t))}
    y = (t["total"].astype(float) > t["strike"]).to_numpy(float)
    pm = 1.0 - norm.cdf(((t["strike"] - t["pred_total"]) / t["total_sd"]).to_numpy(float))
    info = BT.information_test(pm, t["mid"].clip(0.01, 0.99).to_numpy(float), y)
    return {k: info[k] for k in ("games", "model_coef", "model_coef_se", "market_coef", "p_value")}


def quote_coverage(entry: pd.DataFrame, game_ids: set[str], p: S.StrategyParams) -> dict[str, Any]:
    """How many contracts / games have a quote the strategy can use at the snapshot."""
    out: dict[str, Any] = {}
    for kind, q in entry[entry["game_id"].isin(game_ids)].groupby("kind"):
        ok = S._usable(q, p)
        out[str(kind)] = {"contracts": int(len(q)), "usable": int(ok.sum()),
                          "games_usable": int(q.loc[ok, "game_id"].nunique()), "games": int(len(game_ids)),
                          "one_sided_or_empty": int((~(q["bid"].gt(0) & q["ask"].lt(1))).sum()),
                          "too_wide": int(((q["ask"] - q["bid"]) > p.max_spread + 1e-9).sum())}
    return out


def compare_snapshot(pred: pd.DataFrame, games: pd.DataFrame, kalshi_prices: pd.DataFrame, snapshots: pd.DataFrame,
                     snapshot: str, p: S.StrategyParams, split: str = "market_validate") -> dict[str, Any]:
    """Model vs Kalshi at one snapshot and the taker strategy entering there (one split)."""
    mv = pred[pred["split"].eq(split)]
    mk = BT.market_games(mv, games, kalshi_prices, None)
    col = f"p_home_mid_{snapshot}"
    d = mk.dropna(subset=["home_win", "p_home_win", col])
    y = d["home_win"].to_numpy(float)
    out: dict[str, Any] = {"snapshot": snapshot, "games": int(len(d))}
    if len(d):
        out["logloss_model"] = BT._logloss(d["p_home_win"].to_numpy(float), y)
        out["logloss_kalshi"] = BT._logloss(d[col].to_numpy(float), y)
        if len(d) >= 50:
            info = BT.information_test(d["p_home_win"].to_numpy(float), d[col].to_numpy(float), y)
            out["info_model_coef"], out["info_model_se"] = info["model_coef"], info["model_coef_se"]
            out["info_p_value"] = info["p_value"]
    t = mk.dropna(subset=["total", "pred_total", f"total_line_{snapshot}"])
    if len(t):
        out["total_games"] = int(len(t))
        out["total_mae_model"] = float((t["total"] - t["pred_total"]).abs().mean())
        out["total_mae_kalshi"] = float((t["total"] - t[f"total_line_{snapshot}"]).abs().mean())
    entry, close = S.quotes(snapshots, snapshot), S.quotes(snapshots, p.close_snapshot)
    out["ladder"] = BT.ladder_logloss(mv, games, entry)
    out["totals_info_usable"] = totals_information_test(mv, games, entry, p, usable_only=True)
    out["totals_info_all_quoted"] = totals_information_test(mv, games, entry, p, usable_only=False)
    out["coverage"] = quote_coverage(entry, set(mv["game_id"]), p)
    settled = S.settle(S.candidates(mv, entry, close, p), games, p)
    strat: dict[str, Any] = {}
    for m in p.markets:
        sm = settled[settled["market"].eq(m)]
        rows = S.by_threshold(sm, p)
        strat[m] = {"by_threshold": rows, "chosen_threshold": S.choose_threshold(rows, p.min_bets),
                    "selection_check": BT.selection_check(sm, games, p) if len(sm) else []}
    out["strategy"] = strat
    return out


def run(cfg: Config, lp: Any, games: pd.DataFrame, player_games: pd.DataFrame, team_games: pd.DataFrame | None,
        stints: pd.DataFrame | None, kalshi_prices: pd.DataFrame, snapshots: pd.DataFrame,
        snapshot_hours: Mapping[str, float] | None = None) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Decision-time predictions for each snapshot and their comparison with Kalshi on ``market_validate``.

    Returns:
        The per-snapshot results and the predictions (snapshot -> frame) for the execution study.
    """
    p = S.StrategyParams.from_config(cfg.get("backtest"), cfg["markets"]["kalshi"].get("fees"))
    hours = dict(snapshot_hours or SNAPSHOT_HOURS)
    preds = {s: decision_predictions(cfg, lp, games, player_games, team_games, stints, h) for s, h in hours.items()}
    res = {s: compare_snapshot(preds[s], games, kalshi_prices, snapshots, s, p) for s in hours}
    return res, preds


def summary_rows(res: Mapping[str, Mapping[str, Any]], markets: Sequence[str] = S.MARKETS) -> list[dict[str, Any]]:
    """One row per snapshot: accuracy vs Kalshi, the information test, and the chosen taker threshold."""
    rows = []
    for s, r in res.items():
        row = {k: r.get(k) for k in ("snapshot", "games", "logloss_model", "logloss_kalshi", "info_model_coef",
                                     "info_model_se", "total_mae_model", "total_mae_kalshi")}
        ti = r.get("totals_info_usable", {})
        row["totals_info_coef"], row["totals_info_se"] = ti.get("model_coef"), ti.get("model_coef_se")
        row["totals_info_games"] = ti.get("games")
        cov = r.get("coverage", {}).get("total", {})
        row["total_games_quoted"] = cov.get("games_usable")
        lad = r.get("ladder", {})
        row["ladder_logloss_model"], row["ladder_logloss_kalshi"] = lad.get("logloss_model"), lad.get("logloss_kalshi")
        for m in markets:
            st = r["strategy"].get(m, {})
            t = st.get("chosen_threshold")
            row[f"{m}_threshold"] = t
            at = next((x for x in st.get("by_threshold", []) if t is not None and x["threshold"] == t), {})
            row[f"{m}_bets"], row[f"{m}_roi"] = at.get("bets"), at.get("roi")
            row[f"{m}_clv_net_cents"] = at.get("avg_clv_net_cents")
            all0 = next((x for x in st.get("by_threshold", []) if x["threshold"] == 0.0), {})
            row[f"{m}_roi_all_edges"] = all0.get("roi")
        rows.append(row)
    return rows

