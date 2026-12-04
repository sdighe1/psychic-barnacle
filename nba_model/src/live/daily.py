"""Phase 6: the daily paper-trading log. **Read-only: no orders are placed, ever.**

Run once a day (or more often; every step is idempotent)::

    python -m src.live.daily                      # update data, predict, read quotes, decide, settle, report
    python -m src.live.daily --no-update          # skip the data download / rebuild
    python -m src.live.daily --offline            # no network at all (cached quotes and results only)
    python -m src.live.daily --now 2026-12-04T22:30:00Z   # replay as of a past time (stored data only)

Steps:

1. **Update** game data and ratings through last night: the open season's raw files are re-downloaded when
   older than ``ingest.open_season_max_age_hours`` and the processed tables rebuilt (``src.build``).
   The run records ``data_through_utc`` (the last result in the data) and warns when the source lags.
2. **Predict** the upcoming games: the Phase 4 model (the groups the forward selection kept, listed in
   ``live``) with availability **projected** from recent games (:mod:`src.live.availability`), its
   coefficients, ``sigma`` and ``total_sd`` fitted on every season before the current one, exactly as the
   backtest's walk-forward prediction for that season. Only data public at the as-of time is used.
3. **Quotes**: the open Kalshi markets (:mod:`src.live.quotes`), stored raw, for the backtest's contracts.
4. **Decide**: for each game and market, at the first run inside the decision window before tip-off, the
   side with the largest edge after fees (:func:`src.backtest.strategy.candidates`); a **paper bet** if the
   edge reaches the market's threshold. Recorded with a timestamp; later runs never change it.
5. **Settle** games that are over: the closing quote (last 1-minute candle before tip-off, as in the
   backtest), the result (Kalshi's settlement of that contract; the games table if Kalshi has not
   settled yet), win, profit, CLV.
6. **Report**: running summary (bets, CLV, ROI with a bootstrap interval) in ``reports/paper_log.md`` /
   ``.json``, every decision in ``reports/paper_trades.csv``, and the whole log exported to
   ``reports/paper_log/`` (from which a missing database is restored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..backtest import backtest as BT
from ..backtest import strategy as S
from ..core.config import Config, load_config
from ..ingest import kalshi as K
from ..ingest import markets as MK
from ..ingest import tables
from ..model import adjusted as A
from ..model import baseline as B
from . import paperlog as L
from . import quotes as Q
from .availability import projected_appearances

log = logging.getLogger("nba_model.live")
KALSHI_END_OFFSET = pd.Timedelta(hours=3)        # occurrence_datetime - scheduled tip-off on Kalshi NBA markets


# ------------------------------------------------------------------ settings --
@dataclass(frozen=True)
class LiveParams:
    """``live`` in ``config.yaml``."""

    log_path: str = "data/live/paper_log.sqlite"
    export_dir: str = "reports/paper_log"
    lookback: int = 1
    margin_features: tuple[str, ...] = ()
    total_features: tuple[str, ...] = ()
    thresholds: Mapping[str, float | None] = field(default_factory=dict)
    decision_window_hours: tuple[float, float] = (0.1, 6.0)
    settle_delay_minutes: float = 15.0
    predict_hours_ahead: float = 36.0
    max_data_lag_hours: float = 36.0

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None) -> "LiveParams":
        """Build from config (missing keys keep their defaults; unknown keys are an error)."""
        d = dict(d or {})
        bad = set(d) - set(cls.__dataclass_fields__)
        if bad:
            raise ValueError(f"unknown live settings {sorted(bad)}")
        kw: dict[str, Any] = {}
        for k, v in d.items():
            if k in ("margin_features", "total_features"):
                kw[k] = tuple(str(x) for x in v or ())
            elif k == "thresholds":
                kw[k] = {str(m): (None if t is None else float(t)) for m, t in (v or {}).items()}
            elif k == "decision_window_hours":
                lo, hi = (float(x) for x in v)
                if not 0 <= lo < hi:
                    raise ValueError("decision_window_hours must be [min, max] with 0 <= min < max")
                kw[k] = (lo, hi)
            elif k == "lookback":
                kw[k] = int(v)
            elif k in ("log_path", "export_dir"):
                kw[k] = str(v)
            else:
                kw[k] = float(v)
        return cls(**kw)


def _iso(t: pd.Timestamp | None) -> str | None:
    return None if t is None or pd.isna(t) else pd.Timestamp(t).tz_convert("UTC").isoformat()


# ------------------------------------------------------------------- as of --
def as_of(games: pd.DataFrame, now: pd.Timestamp, *others: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """The data as it was public at ``now``: results published later are removed.

    Games whose result became public after ``now`` are turned back into scheduled games (no scores) and
    their rows in ``others`` (player rows, team rows, stints: anything with ``game_id``) are dropped. With
    the real current time this changes nothing; with ``--now`` in the past it replays a run honestly.
    """
    late = games["status"].eq("final") & ~(games["result_available_utc"] < now)
    g = games.copy()
    if late.any():
        cols = [c for c in ("home_pts", "away_pts", "home_win", "margin", "total", "n_ot", "possessions", "pace",
                            "game_minutes") if c in g.columns]
        g.loc[late, "status"] = "scheduled"
        for c in cols:
            g[c] = g[c].astype("float64") if c != "home_win" else g[c].astype("object")
            g.loc[late, c] = np.nan if c != "home_win" else None
        for c in ("has_team_box", "has_player_box"):
            if c in g.columns:
                g.loc[late, c] = False
    drop = set(games.loc[late, "game_id"].astype(str))
    return (g, *(o[~o["game_id"].astype(str).isin(drop)] for o in others))


def data_freshness(games: pd.DataFrame, now: pd.Timestamp) -> dict[str, Any]:
    """Last result in the data, and games that should be over but have no result yet."""
    fin = games[games["status"].eq("final")]
    through = fin["result_available_utc"].max() if len(fin) else pd.NaT
    overdue = games[games["status"].ne("final") & (games["tipoff_utc"] + pd.Timedelta(hours=4) < now)
                    & (games["tipoff_utc"] > now - pd.Timedelta(days=14))]
    return {"data_through_utc": through,
            "data_lag_hours": float((now - through).total_seconds() / 3600) if pd.notna(through) else None,
            "overdue_games": int(len(overdue)),
            "overdue_dates": sorted({str(d) for d in overdue["game_date"]})}


# ----------------------------------------------------------------- the model --
def live_predictions(cfg: Config, lp: LiveParams, games: pd.DataFrame, player_games: pd.DataFrame,
                     team_games: pd.DataFrame | None, stints: pd.DataFrame | None) -> pd.DataFrame:
    """Walk-forward predictions for every game (the current season's are the live ones).

    The adjustment features use projected availability (``lp.lookback``); the coefficients are refitted per
    season on earlier trainable seasons (:func:`src.backtest.backtest.walk_forward`).
    """
    if not lp.margin_features and not lp.total_features:
        raise ValueError("live.margin_features / live.total_features are empty (copy the kept groups)")
    base = B.run(cfg, games)
    appear = projected_appearances(games, player_games, lp.lookback)
    f = A.build_features(cfg, games, player_games, base.predictions, team_games, base.params, stints, appear=appear)
    sel = A.Selection(margin_features=lp.margin_features, total_features=lp.total_features)
    pred = BT.walk_forward(cfg, A.AdjustedResult(f, sel, None, None), games)  # type: ignore[arg-type]
    extra = f[["game_id", "pred_margin", "pred_total", "rapm_diff", "rapm_total_sum", "rapm_known"]].rename(
        columns={"pred_margin": "base_pred_margin", "pred_total": "base_pred_total"})
    n = pd.DataFrame([{"game_id": gid, "players_home": len(t.get(h, ())), "players_away": len(t.get(a, ()))}
                      for gid, h, a in games[["game_id", "home_team", "away_team"]].astype(str).itertuples(index=False)
                      for t in [appear.get(gid, {})]])
    return pred.merge(extra, on="game_id", how="left").merge(n, on="game_id", how="left")


# ---------------------------------------------------------------- decisions --
def decide(pred: pd.DataFrame, quotes: pd.DataFrame, decided: set[tuple[str, str]], lp: LiveParams,
           p: S.StrategyParams, now: pd.Timestamp) -> pd.DataFrame:
    """New decisions: games inside the decision window, markets not decided before, usable quotes only."""
    lo, hi = lp.decision_window_hours
    hours = (pred["tipoff_utc"] - now).dt.total_seconds() / 3600
    win = pred[(hours >= lo) & (hours <= hi)]
    if win.empty or quotes.empty:
        return pd.DataFrame()
    c = S.candidates(win, quotes, quotes.iloc[0:0], p)
    if c.empty:
        return c
    c = c[[(g, m) not in decided for g, m in zip(c["game_id"], c["market"])]].copy()
    c = c.merge(win[["game_id", "tipoff_utc"]], on="game_id")
    c["hours_to_tip"] = (c["tipoff_utc"] - now).dt.total_seconds() / 3600
    c["threshold"] = c["market"].map(lambda m: lp.thresholds.get(m))
    c["bet"] = [t is not None and not pd.isna(t) and e >= t - 1e-12 for e, t in zip(c["edge"], c["threshold"])]
    c["contracts"] = np.where(c["bet"], p.contracts, np.nan)
    c["stake"] = np.where(c["bet"], p.contracts * (c["price"] + c["fee"]), np.nan)
    c["decided_utc"] = now
    return c.drop(columns=["close_mid"])


# --------------------------------------------------------------- settlement --
def settle_row(d: Mapping[str, Any], yes_result: float | None, void: bool, close_yes_mid: float) -> dict[str, Any]:
    """Win, profit and CLV of one decision (profit only for paper bets)."""
    side_yes = d["side"] == "yes"
    out: dict[str, Any] = {"yes_result": yes_result, "void": int(void)}
    if void or yes_result is None:
        out.update(win=None, profit=0.0 if (void and d["bet"]) else None)
    else:
        win = float(yes_result) if side_yes else 1.0 - float(yes_result)
        out["win"] = win
        out["profit"] = d["contracts"] * win - d["stake"] if d["bet"] else None
    cm = close_yes_mid if side_yes else (1.0 - close_yes_mid)
    out["close_mid"] = cm
    if cm is not None and np.isfinite(cm):
        out.update(clv=cm - d["price"], clv_net=cm - d["price"] - d["fee"], move=cm - d["entry_mid"])
    return out


def kalshi_yes_result(m: Mapping[str, Any] | None) -> tuple[float | None, bool]:
    """``(1.0 / 0.0 / None, void)`` from a market record."""
    if not m:
        return None, False
    r = (m.get("result") or "").lower()
    if r in ("yes", "no"):
        return (1.0 if r == "yes" else 0.0), False
    if m.get("status") in ("finalized", "settled"):
        return None, True                                    # settled at a fair price: game not played
    return None, False


def games_yes_result(d: Mapping[str, Any], g: Mapping[str, Any] | None) -> float | None:
    """Result of the contract from the games table (None if the game is not final there)."""
    if g is None or g.get("status") != "final" or pd.isna(g.get("home_pts")):
        return None
    if d["market"] == "winner":
        return float(g["home_pts"] > g["away_pts"])
    return float(g["home_pts"] + g["away_pts"] > d["strike"])


# ------------------------------------------------------------------- summary --
def summary(con: Any, p: S.StrategyParams) -> dict[str, Any]:
    """Running summary of the log: bets, settled, ROI with CI, CLV; model vs market on decided games."""
    dec = L.read(con, "decisions")
    st = L.read(con, "settlements")
    runs = L.read(con, "runs")
    out: dict[str, Any] = {"runs": int(len(runs)), "decisions": int(len(dec)),
                           "first_run_utc": runs["started_utc"].min() if len(runs) else None,
                           "last_run_utc": runs["started_utc"].max() if len(runs) else None}
    if dec.empty:
        out["by_market"] = {}
        return out
    d = dec.merge(st.drop(columns=["run_id"]), on="decision_id", how="left")
    d["settled"] = d["settled_utc"].notna() & d["void"].fillna(0).eq(0) & d["win"].notna()
    rows: dict[str, Any] = {}
    for name, g in [*d.groupby("market"), ("all", d)]:
        bets = g[g["bet"].eq(1)]
        s = bets[bets["settled"]]
        r: dict[str, Any] = {"decisions": int(len(g)), "bets": int(len(bets)), "settled_bets": int(len(s)),
                             "pending_bets": int((bets["settled_utc"].isna()).sum()),
                             "void_bets": int(bets["void"].fillna(0).eq(1).sum())}
        if len(s):
            r.update({k: v for k, v in S.summarize(s, p).items() if k != "bets"})
        sd = g[g["settled"]]
        if len(sd):          # every decision, bet or not: does the market move toward the model's side?
            r["all_decisions_avg_clv_cents"] = float(100 * sd["clv"].mean())
            r["all_decisions_avg_move_cents"] = float(100 * sd["move"].mean())
        rows[str(name)] = r
    out["by_market"] = rows
    # every settled decision as if it had been a bet, at each backtest threshold (same rule, more thresholds)
    sd = d[d["settled"]].copy()
    if len(sd):
        sd["stake"] = p.contracts * (sd["price"] + sd["fee"])
        sd["profit"] = p.contracts * sd["win"] - sd["stake"]
        out["all_decisions_by_threshold"] = {str(m): S.by_threshold(g, p) for m, g in sd.groupby("market")}
    w = d[d["market"].eq("winner") & d["settled"]]
    if len(w):
        p_home = np.where(w["side"].eq("yes"), w["p_model"], 1 - w["p_model"])
        m_home = np.where(w["side"].eq("yes"), w["entry_mid"], 1 - w["entry_mid"])
        y = np.where(w["side"].eq("yes"), w["win"], 1 - w["win"])
        out["winner_logloss"] = {"games": int(len(w)), "model": BT._logloss(p_home, y),
                                 "kalshi_at_decision": BT._logloss(m_home, y)}
    return out


def _num(x: Any) -> float:
    return float("nan") if x is None else float(x)


def write_report(con: Any, summ: Mapping[str, Any], reports: Path, export_dir: Path, run: Mapping[str, Any],
                 today: pd.DataFrame) -> dict[str, Path]:
    """``paper_log.md`` / ``.json``, ``paper_trades.csv`` and the CSV export of the whole log."""
    reports.mkdir(parents=True, exist_ok=True)
    jp = reports / "paper_log.json"
    jp.write_text(json.dumps({"last_run": run, "summary": summ}, indent=2, default=str), encoding="utf-8")
    dec = L.read(con, "decisions").merge(L.read(con, "settlements").drop(columns=["run_id"]), on="decision_id",
                                         how="left")
    dec.sort_values(["decided_utc", "game_id", "market"]).to_csv(reports / "paper_trades.csv", index=False)
    L.export_csv(con, export_dir)
    md = ["# Paper-trading log (Phase 6)", "",
          "Generated by `python -m src.live.daily`. **Research only: no orders are placed.** Paper bets are what "
          "the threshold strategy would take at the quoted price; see the README (Phase 6) for the rules.", "",
          f"Last run: `{run['run_id']}` as of {run['as_of_utc']}. Game data through {run.get('data_through_utc')} "
          f"(lag {_num(run.get('data_lag_hours')):.1f} h). Model fitted on {run.get('fit_on')}; "
          f"availability projected from each team's last {run.get('lookback')} game(s).", ""]
    if run.get("notes"):
        md += [f"**Notes:** {run['notes']}", ""]
    md += ["## Running summary", ""]
    bm = summ.get("by_market", {})
    if bm:
        keys = ["decisions", "bets", "settled_bets", "pending_bets", "staked", "profit", "roi", "roi_lo", "roi_hi",
                "win_rate", "avg_edge", "avg_clv_cents", "avg_clv_net_cents", "clv_positive",
                "all_decisions_avg_clv_cents"]
        t = pd.DataFrame([{"market": m, **{k: v.get(k) for k in keys}} for m, v in bm.items()])
        md += [B._md(t), "",
               "`roi_lo` / `roi_hi`: 95% bootstrap interval (bets resampled). `avg_clv_cents`: closing mid minus "
               "price paid, per contract (`_net`: after the fee). `all_decisions_avg_clv_cents`: the same over "
               "every decision, bet or not.", ""]
    else:
        md += ["No decisions yet.", ""]
    if summ.get("winner_logloss"):
        wl = summ["winner_logloss"]
        md += [f"Winner markets, settled decisions ({wl['games']} games): log loss model {wl['model']:.4f}, "
               f"Kalshi mid at decision time {wl['kalshi_at_decision']:.4f}.", ""]
    if summ.get("all_decisions_by_threshold"):
        md += ["## Every decision at each threshold (as if it had been a bet)", "",
               "The same settled decisions, scored at the backtest's thresholds, so other thresholds can be "
               "judged without changing the log.", ""]
        for m, rows_ in summ["all_decisions_by_threshold"].items():
            t = pd.DataFrame(rows_)
            cols = [c for c in ("threshold", "bets", "roi", "roi_lo", "roi_hi", "avg_clv_cents", "avg_clv_net_cents")
                    if c in t.columns]
            md += [f"### {m}", "", B._md(t[cols]), ""]
    md += ["## This run", ""]
    if len(today):
        md += [B._md(today), ""]
    else:
        md += ["No games in the prediction window.", ""]
    mp = reports / "paper_log.md"
    mp.write_text("\n".join(md), encoding="utf-8")
    return {"md": mp, "json": jp}


# ----------------------------------------------------------------------- run --
def _git_sha(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def update_data(cfg: Config) -> None:
    """Re-download the open season if stale and rebuild the processed tables (the ``src.build`` steps)."""
    from .. import build
    seasons = build._seasons(cfg, None, None)
    build.ingest(cfg, seasons, cfg["ingest"].get("source", "sdv"), offline=False, refresh=False)
    build.process(cfg, seasons, cfg["ingest"].get("source", "sdv"))


def run(cfg: Config, now: pd.Timestamp | None = None, offline: bool = False, update: bool = True) -> dict[str, Any]:
    """One run of the daily log (see the module docstring). Returns the run record and the summary."""
    started = pd.Timestamp(datetime.now(timezone.utc))
    now = started if now is None else pd.Timestamp(now).tz_convert("UTC")
    replay = now < started - pd.Timedelta(minutes=5)
    lp = LiveParams.from_config(cfg.get("live"))
    p = S.StrategyParams.from_config(cfg.get("backtest"), cfg["markets"]["kalshi"].get("fees"))
    kc = cfg["markets"]["kalshi"]
    if update and not offline and not replay:
        update_data(cfg)
    processed = cfg.path("processed")
    t = tables.read_tables(processed)
    stints = pd.read_parquet(processed / "stints.parquet") if (processed / "stints.parquet").exists() else None
    others = [t["player_games"], t["team_games"]] + ([stints] if stints is not None else [])
    games, player_games, team_games, *rest = as_of(t["games"], now, *others)
    stints = rest[0] if rest else None
    fresh = data_freshness(games, now)
    notes = []
    if fresh["data_lag_hours"] is not None and fresh["data_lag_hours"] > lp.max_data_lag_hours:
        notes.append(f"game data lags: last result {fresh['data_lag_hours']:.0f} h before the run")
    if fresh["overdue_games"]:
        notes.append(f"{fresh['overdue_games']} game(s) played but not yet in the data "
                     f"({', '.join(fresh['overdue_dates'])}): ratings miss them; settled from Kalshi")
    for n in notes:
        log.warning(n)

    log_path = cfg.root / lp.log_path
    export_dir = cfg.root / lp.export_dir
    if L.restore_csv(log_path, export_dir):
        log.info("paper log restored from %s", export_dir)
    con = L.connect(log_path)
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + ("-replay" if replay else "")
    if run_id in set(L.read(con, "runs")["run_id"]):
        con.close()
        raise SystemExit(f"run {run_id} is already in the log")

    # predictions
    pred = live_predictions(cfg, lp, games, player_games, team_games, stints)
    hours = (pred["tipoff_utc"] - now).dt.total_seconds() / 3600
    upcoming = pred[(hours > 0) & (hours <= lp.predict_hours_ahead)].assign(hours_to_tip=hours)
    fit_on = ", ".join(sorted(upcoming["fit_on"].unique())) if len(upcoming) else None

    # quotes (read-only GETs)
    client = MK.kalshi_client(cfg, offline=offline or replay)
    series_kind = {s: k for k, s in kc["series"].items()}
    raw = {s: Q.fetch_open_markets(client, s, now) for s in kc["series"].values()}
    q = Q.live_quotes(raw, series_kind, games, now, int(kc["totals"]["strikes_per_game"]),
                      float(kc["totals"]["strike_offset_points"]), float(kc["totals"]["initial_batch_minutes"]),
                      int(cfg["markets"].get("match_max_day_shift", 1)))
    q = q[q["game_id"].isin(upcoming["game_id"])]
    # Kalshi's occurrence time is the expected end, tip-off + 3 h (674 of 680 past winner markets)
    tip_check = q.merge(upcoming[["game_id", "tipoff_utc"]], on="game_id").dropna(subset=["occurrence_utc"])
    off = (tip_check["occurrence_utc"] - KALSHI_END_OFFSET - tip_check["tipoff_utc"]).abs()
    moved = tip_check[off > pd.Timedelta(minutes=30)]
    if len(moved):
        notes.append(f"Kalshi's timing differs from the schedule by > 30 min for {moved['game_id'].nunique()} "
                     "game(s): check the tip-off time")

    # decisions
    decided = {(str(g), str(m)) for g, m in L.read(con, "decisions")[["game_id", "market"]].itertuples(index=False)}
    new = decide(upcoming, q, decided, lp, p, now)

    record = {"run_id": run_id, "started_utc": started, "as_of_utc": now,
              "data_through_utc": fresh["data_through_utc"], "data_lag_hours": fresh["data_lag_hours"],
              "git_sha": _git_sha(cfg.root),
              "config_sha256": hashlib.sha256((cfg.root / "config.yaml").read_bytes()).hexdigest()
              if (cfg.root / "config.yaml").exists() else None,
              "fit_on": fit_on, "lookback": lp.lookback, "thresholds": json.dumps(dict(lp.thresholds)),
              "decision_window": json.dumps(list(lp.decision_window_hours)), "offline": int(offline or replay),
              "notes": "; ".join(notes) or None}
    L.insert_frame(con, "predictions", upcoming.assign(game_date=upcoming["game_date"].astype(str)), run_id=run_id)
    L.insert_frame(con, "quotes", q, run_id=run_id)
    if len(new):
        L.insert_frame(con, "decisions", new, run_id=run_id)

    # settlement + outcomes
    n_settled = settle(con, client, games, kc, p, lp, now, run_id)
    record_outcomes(con, games, run_id, now)

    record["finished_utc"] = pd.Timestamp(datetime.now(timezone.utc))
    L.insert(con, "runs", [record])                          # last: a run that failed part-way has no row
    summ = summary(con, p)
    today = _this_run_table(upcoming, q, L.read(con, "decisions"), run_id)
    rec = {k: _iso(v) if isinstance(v, pd.Timestamp) else v for k, v in record.items()}
    rec.update(games_predicted=int(len(upcoming)), contracts_quoted=int(len(q)), new_decisions=int(len(new)),
               new_bets=int(new["bet"].sum()) if len(new) else 0, settled_now=n_settled)
    paths = write_report(con, summ, cfg.path("reports"), export_dir, rec, today)
    con.close()
    log.info("run %s: %d games, %d contracts quoted, %d new decisions (%d bets), %d settled; report %s",
             run_id, rec["games_predicted"], rec["contracts_quoted"], rec["new_decisions"], rec["new_bets"],
             n_settled, paths["md"])
    return {"run": rec, "summary": summ}


def settle(con: Any, client: K.KalshiClient, games: pd.DataFrame, kc: Mapping[str, Any], p: S.StrategyParams,
           lp: LiveParams, now: pd.Timestamp, run_id: str) -> int:
    """Settle every decision whose game is over (result known), recording close price and result."""
    dec = L.read(con, "decisions")
    done = set(L.read(con, "settlements")["decision_id"])
    dec = dec[~dec["decision_id"].isin(done)]
    if dec.empty:
        return 0
    dec["tipoff_utc"] = pd.to_datetime(dec["tipoff_utc"], utc=True)
    dec = dec[dec["tipoff_utc"] + pd.Timedelta(minutes=lp.settle_delay_minutes) < now]
    g_by_id = {str(r["game_id"]): r for r in games.to_dict("records")}
    series = dict(kc["series"])
    hours = {k: float(v) for k, v in kc["snapshots_hours_before"].items()}
    rows = []
    for d in dec.to_dict("records"):
        try:
            m = Q.fetch_market(client, d["ticker"])
        except Exception as exc:                              # network trouble: try again next run
            log.warning("market %s: %s", d["ticker"], exc)
            m = None
        k_res, void = kalshi_yes_result(m)
        g_res = games_yes_result(d, g_by_id.get(str(d["game_id"])))
        if k_res is not None:
            res, src = k_res, "kalshi"
            if g_res is not None and g_res != k_res:
                src = "kalshi (games table disagrees)"
                log.warning("decision %s: Kalshi result %s, games table %s", d["decision_id"], k_res, g_res)
        elif void:
            res, src = None, "kalshi (void)"
        elif g_res is not None:
            res, src = g_res, "games table"
        else:
            continue                                          # not over yet (or not reported): next run
        try:
            cq = Q.close_quote(client, d["ticker"], series[d["market"]], d["tipoff_utc"], hours,
                               float(kc["window_pad_minutes"]))
        except Exception as exc:
            log.warning("closing quote %s: %s", d["ticker"], exc)
            cq = {"close_mid": np.nan, "close_obs_utc": pd.NaT}
        r = settle_row(d, res, void, cq["close_mid"])
        rows.append({"decision_id": int(d["decision_id"]), "run_id": run_id, "settled_utc": now,
                     "result_source": src, "close_obs_utc": cq["close_obs_utc"], **r})
    return L.insert(con, "settlements", rows)


def record_outcomes(con: Any, games: pd.DataFrame, run_id: str, now: pd.Timestamp) -> int:
    """Final scores of logged games, once they are in the games table."""
    logged = set(L.read(con, "predictions")["game_id"].astype(str))
    have = set(L.read(con, "outcomes")["game_id"].astype(str))
    fin = games[games["status"].eq("final") & games["game_id"].astype(str).isin(logged - have)]
    rows = [{"game_id": str(r.game_id), "run_id": run_id, "recorded_utc": now, "home_pts": r.home_pts,
             "away_pts": r.away_pts, "margin": r.home_pts - r.away_pts, "total": r.home_pts + r.away_pts,
             "home_win": float(r.home_pts > r.away_pts), "source": "games table"} for r in fin.itertuples(index=False)]
    return L.insert(con, "outcomes", rows)


def _this_run_table(pred: pd.DataFrame, q: pd.DataFrame, dec: pd.DataFrame, run_id: str) -> pd.DataFrame:
    """Per game: model vs market and this run's decisions (for the report)."""
    if pred.empty:
        return pd.DataFrame()
    w = q[q["kind"].eq("winner")][["game_id", "mid"]].rename(columns={"mid": "kalshi_home_mid"})
    out = pred[["game_id", "tipoff_utc", "away_team", "home_team", "hours_to_tip", "p_home_win", "pred_margin",
                "pred_total"]].merge(w, on="game_id", how="left")
    d = dec[dec["run_id"].eq(run_id)]
    if len(d):
        d = d.assign(pick=lambda x: x["market"] + ":" + x["side"] + np.where(x["market"].eq("total"),
                     " " + x["strike"].map(lambda s: f"{s:g}"), "") + " @" + x["price"].map(lambda v: f"{v:.2f}")
                     + " edge " + x["edge"].map(lambda v: f"{v:+.3f}") + np.where(x["bet"].eq(1), " BET", ""))
        out = out.merge(d.groupby("game_id")["pick"].agg("; ".join).rename("decisions"), on="game_id", how="left")
    out["tipoff_utc"] = out["tipoff_utc"].dt.strftime("%Y-%m-%d %H:%M")
    return out.sort_values("tipoff_utc").reset_index(drop=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--now", default=None, help="as-of time (ISO, UTC); past times replay from stored data only")
    ap.add_argument("--offline", action="store_true", help="no network: cached quotes / results only")
    ap.add_argument("--no-update", action="store_true", help="skip the game-data download and rebuild")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    out = run(cfg, pd.Timestamp(args.now) if args.now else None, offline=args.offline, update=not args.no_update)
    print(json.dumps(out.get("summary", {}).get("by_market", {}), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
