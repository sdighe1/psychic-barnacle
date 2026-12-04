"""Pre-game availability: who is projected to play, from games already public at tip-off.

The backtests (Phases 4-5) used **who actually played** as the stand-in for the pre-game injury report.
Live, that is not known before tip-off and no free injury feed is reachable from this environment, so the
daily log projects it::

    projected(team, game) = players who appeared (minutes > 0) for ``team`` in any of its last
                            ``lookback`` games whose result was public before this game's tip-off,
                            and whose most recent public appearance was for ``team``

The second condition drops players who have since played for another team (trades, signings). A team
with no earlier public game gets no entry, and the features fall back as for any game without player
rows (``rapm_diff`` = the baseline's rating difference).

What this costs is measured, not assumed: :func:`evaluate_lookbacks` refits the selected adjustment
groups' coefficients on the projected features (tune seasons, walk-forward afterwards) and scores them
on the validate season (where ``lookback`` is chosen) and against Kalshi on ``market_validate``.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

Appear = dict[str, dict[str, frozenset[str]]]


def _played(player_games: pd.DataFrame) -> dict[str, dict[str, frozenset[str]]]:
    """``game_id -> team -> players with minutes > 0``."""
    pl = player_games[player_games["minutes"].fillna(0) > 0]
    out: dict[str, dict[str, frozenset[str]]] = defaultdict(dict)
    for (gid, team), g in pl.groupby(["game_id", "team"], sort=False):
        out[str(gid)][str(team)] = frozenset(g["player_id"].astype(str))
    return dict(out)


def projected_appearances(games: pd.DataFrame, player_games: pd.DataFrame, lookback: int = 1,
                          game_ids: Iterable[str] | None = None) -> Appear:
    """Projected players per game and team, using only results public before each tip-off.

    Args:
        games: Games table (``tipoff_utc``, ``result_available_utc``, ``status``, teams).
        player_games: Player rows. Only rows of final games public before a tip-off are used for it.
        lookback: Number of the team's most recent public games whose players are projected to play.
        game_ids: Restrict the output to these games (default: every game).
    Returns:
        ``game_id -> team -> frozenset(player_id)``; teams without an earlier public game are absent.
    """
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    played = _played(player_games)
    fin = games[games["status"].eq("final")].sort_values(["result_available_utc", "game_id"])
    res = list(fin[["game_id", "result_available_utc", "home_team", "away_team"]].itertuples(index=False))
    q = games.sort_values(["tipoff_utc", "game_id"])
    if game_ids is not None:
        q = q[q["game_id"].astype(str).isin({str(g) for g in game_ids})]
    recent: dict[str, deque[frozenset[str]]] = defaultdict(lambda: deque(maxlen=lookback))
    last_team: dict[str, str] = {}
    out: Appear = {}
    ri = 0
    for g in q[["game_id", "tipoff_utc", "home_team", "away_team"]].itertuples(index=False):
        while ri < len(res) and res[ri].result_available_utc < g.tipoff_utc:
            r = res[ri]
            for team, players in played.get(str(r.game_id), {}).items():
                recent[team].append(players)
                for pid in players:
                    last_team[pid] = team
            ri += 1
        rec: dict[str, frozenset[str]] = {}
        for team in (str(g.home_team), str(g.away_team)):
            if team in recent and recent[team]:
                pool = frozenset().union(*recent[team])
                rec[team] = frozenset(p for p in pool if last_team.get(p) == team)
        if rec:
            out[str(g.game_id)] = rec
    return out


def compare_to_actual(proj: Mapping[str, Mapping[str, frozenset[str]]],
                      actual: Mapping[str, Mapping[str, frozenset[str]]]) -> dict[str, float]:
    """How well the projection matches who played: per team-game, players projected but absent and vice versa."""
    fp, fn, n = [], [], 0
    for gid, teams in actual.items():
        for team, act in teams.items():
            pr = proj.get(gid, {}).get(team)
            if pr is None:
                continue
            n += 1
            fp.append(len(pr - act))
            fn.append(len(act - pr))
    if not n:
        return {"team_games": 0}
    return {"team_games": n, "projected_not_played": float(np.mean(fp)), "played_not_projected": float(np.mean(fn)),
            "exact_share": float(np.mean([a == 0 and b == 0 for a, b in zip(fp, fn)]))}


def evaluate_lookbacks(cfg: Any, games: pd.DataFrame, player_games: pd.DataFrame, base: Any,
                       team_games: pd.DataFrame | None, stints: pd.DataFrame | None, adj: Any,
                       kalshi_prices: pd.DataFrame | None, kalshi_snapshots: pd.DataFrame | None,
                       lookbacks: Iterable[int] = (1, 2, 3, 5)) -> dict[str, Any]:
    """Score the selected model with projected availability for each ``lookback`` (and actual, for reference).

    The adjustment groups are the ones the forward selection kept (``adj.selection``); their coefficients
    and ``sigma`` are refitted on each feature set, walk-forward as in the backtest. ``lookback`` is chosen
    by validate-season log loss (ties: total RMSE); ``market_validate`` is reported next to Kalshi.

    Returns:
        ``rows`` (one per feature set and split), ``chosen_lookback``, ``match`` (projection vs actual),
        the strategy table per feature set on ``market_validate`` and the features of the chosen projection.
    """
    from ..backtest import backtest as BT
    from ..backtest import strategy as S
    from ..features.players import appearances
    from ..model import adjusted as A
    from ..model import baseline as B

    actual = appearances(player_games)
    sets: dict[str, Appear] = {"actual": actual}
    match: dict[str, Any] = {}
    for k in lookbacks:
        sets[f"last_{k}"] = projected_appearances(games, player_games, lookback=k)
        match[f"last_{k}"] = compare_to_actual(sets[f"last_{k}"], actual)
    p = S.StrategyParams.from_config(cfg.get("backtest"), cfg["markets"]["kalshi"].get("fees"))
    rows, strat, feats = [], {}, {}
    for name, ap in sets.items():
        f = A.build_features(cfg, games, player_games, base.predictions, team_games, base.params, stints, appear=ap)
        feats[name] = f
        r = A.AdjustedResult(f, adj.selection, adj.model, adj.predictions)
        pred = BT.walk_forward(cfg, r, games)
        scored = B.attach_outcomes(pred, games).dropna(subset=["margin"])
        for split in ("tune", "validate", "market_validate"):
            m = B.metrics(scored[scored["split"].eq(split)])
            rows.append({"availability": name, "split": split, "games": m.get("games"),
                         "logloss": m.get("logloss"), "margin_mae": m.get("margin_mae"),
                         "total_rmse": m.get("total_rmse"), "total_mae": m.get("total_mae")})
        if kalshi_prices is not None and kalshi_snapshots is not None:
            mv = pred[pred["split"].eq("market_validate")]
            mk = BT.market_games(mv, games, kalshi_prices, None)
            cw = BT.compare_winner(mk)
            ct = BT.compare_totals(mk)
            info = cw.get("info_t1h", {})
            rows.append({"availability": name, "split": "market_validate vs Kalshi", "games": cw.get("games"),
                         "logloss": cw.get("logloss_model"), "kalshi_t1h_logloss": cw.get("logloss_kalshi_t1h"),
                         "info_model_coef": info.get("model_coef"), "info_model_se": info.get("model_coef_se"),
                         "total_mae": ct.get("mae_model"), "kalshi_t1h_total_mae": ct.get("mae_kalshi_t1h")})
            entry = S.quotes(kalshi_snapshots, p.snapshot)
            close = S.quotes(kalshi_snapshots, p.close_snapshot)
            c = S.candidates(mv, entry, close, p)
            settled = S.settle(c, games, p)
            strat[name] = {m: S.by_threshold(settled[settled["market"].eq(m)], p) for m in p.markets}
    val = [r for r in rows if r["split"] == "validate" and r["availability"] != "actual"]
    best = min(val, key=lambda r: (round(r["logloss"], 6), r["total_rmse"]))
    chosen = int(best["availability"].split("_")[1])
    return {"rows": rows, "chosen_lookback": chosen, "match": match, "strategy": strat,
            "features": feats[f"last_{chosen}"]}


def chosen_thresholds(strategy: Mapping[str, Mapping[str, list[dict[str, Any]]]], name: str, min_bets: int
                      ) -> dict[str, float | None]:
    """The threshold rule of Phase 5 (best ROI with ``min_bets`` bets, if positive) on ``market_validate``."""
    from ..backtest import strategy as S
    return {m: S.choose_threshold(rows, min_bets) for m, rows in strategy.get(name, {}).items()}


def write_report(res: Mapping[str, Any], reports: Any, min_bets: int) -> dict[str, Any]:
    """``live_availability.md`` + ``.json``: projection vs actual availability, and what it costs."""
    from pathlib import Path

    from ..model import baseline as B
    reports = Path(reports)
    reports.mkdir(parents=True, exist_ok=True)
    k = res["chosen_lookback"]
    chosen = f"last_{k}"
    thr = {name: chosen_thresholds(res["strategy"], name, min_bets) for name in res.get("strategy", {})}
    out = {"chosen_lookback": k, "rows": res["rows"], "match": res["match"], "strategy": res.get("strategy", {}),
           "chosen_thresholds": thr}
    jp = reports / "live_availability.json"
    jp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    rows = pd.DataFrame([r for r in res["rows"] if "Kalshi" not in r["split"]])
    rows = rows[["availability", "split", "games", "logloss", "margin_mae", "total_rmse", "total_mae"]]
    kal = pd.DataFrame([r for r in res["rows"] if "Kalshi" in r["split"]])
    match = pd.DataFrame([{"availability": n, **v} for n, v in res["match"].items()])
    md = ["# Live availability: projected line-ups (Phase 6)", "",
          "Generated by `python -m src.build --stage live_eval`. The backtests used who actually played as the "
          "pre-game availability input; live, that is unknown before tip-off and no free injury feed is "
          "reachable, so the daily log projects it: **players who appeared for the team in its last N games "
          "whose results were public before tip-off** (and have not since played for another team).", "",
          "The adjustment groups are the ones the forward selection kept; their coefficients and sigma are "
          "refitted on the projected features, walk-forward (tune in-sample, later seasons fitted on every "
          "earlier non-holdout season). N is chosen on **validate** log loss; the holdout is not read.", "",
          f"**Chosen: N = {k}.**", "",
          "## Projection vs who played (per team-game, all seasons)", "", B._md(match), "",
          "## Accuracy", "", B._md(rows), "",
          "## 2025-26 (market_validate) vs Kalshi, same games", "",
          "`info_model_coef`: coefficient of the model's logit in `y ~ logit(Kalshi 1h) + logit(model)` "
          "(0 = the model adds nothing to the price).", "", B._md(kal.drop(columns=["margin_mae", "total_rmse"],
                                                                         errors="ignore")), "",
          "## Threshold strategy on 2025-26", "",
          f"Thresholds by the Phase 5 rule (best ROI with at least {min_bets} bets, only if positive; "
          "`None` = no bets):", ""]
    md += [B._md(pd.DataFrame([{"availability": n, **{m: v for m, v in t.items()}} for n, t in thr.items()])), ""]
    for m in ("winner", "total"):
        st = res.get("strategy", {}).get(chosen, {}).get(m)
        if st:
            t = pd.DataFrame(st)[["threshold", "bets", "roi", "roi_lo", "roi_hi", "win_rate", "avg_edge",
                                  "avg_clv_cents", "avg_clv_net_cents"]]
            md += [f"### {m}, projected availability (N = {k})", "", B._md(t), ""]
    mp = reports / "live_availability.md"
    mp.write_text("\n".join(md), encoding="utf-8")
    return {"md": mp, "json": jp, "thresholds": thr.get(chosen, {})}
