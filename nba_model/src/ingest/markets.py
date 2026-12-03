"""Market-data stage: download (cached), match to games, write tables and a match report.

Outputs (``data/processed``):

* ``market_lines.parquet``       - SBR sportsbook closing lines, one row per matched game,
  with raw and vig-free moneyline probabilities.
* ``kalshi_markets.parquet``     - every Kalshi NBA winner/totals market seen, with ``game_id``.
* ``kalshi_snapshots.parquet``   - long: selected market x snapshot (24h/6h/1h/close) quotes.
* ``kalshi_game_prices.parquet`` - wide: per game home win prob + total line at each snapshot.

Reports (``reports``): ``market_data.md`` / ``.json`` (match rates, coverage,
market accuracy) and ``market_unmatched.csv`` (the review file).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.config import Config
from ..core.http import PoliteSession
from ..core.rawstore import RawStore
from ..core.seasons import Season, season_for_date
from . import kalshi, sbr
from .match import match_to_games

log = logging.getLogger(__name__)


@dataclass
class MarketTables:
    """Everything the market stage produces."""

    sbr_lines: pd.DataFrame
    kalshi_markets: pd.DataFrame
    kalshi_selected: pd.DataFrame
    kalshi_snapshots: pd.DataFrame
    kalshi_game_prices: pd.DataFrame
    unmatched: pd.DataFrame
    match_summary: pd.DataFrame
    fetch: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ helpers --
def _kcfg(cfg: Config) -> dict:
    return cfg["markets"]["kalshi"]


def snapshot_hours(cfg: Config) -> dict[str, float]:
    """Snapshot name -> hours before tip-off (config ``markets.kalshi.snapshots_hours_before``)."""
    return {k: float(v) for k, v in _kcfg(cfg)["snapshots_hours_before"].items()}


def kalshi_client(cfg: Config, offline: bool) -> kalshi.KalshiClient:
    """Client with its own polite session (Kalshi's limits are per IP)."""
    k = _kcfg(cfg)
    http = None
    if not offline:
        h = dict(cfg["ingest"]["http"])
        h["min_interval_seconds"] = k.get("min_interval_seconds", h.get("min_interval_seconds", 1.0))
        http = PoliteSession.from_config(h)
    return kalshi.KalshiClient(k, RawStore(cfg.path("raw")), http, offline=offline)


def _series_kind(cfg: Config) -> dict[str, str]:
    return {series: kind for kind, series in _kcfg(cfg)["series"].items()}


def kalshi_matched_markets(cfg: Config, client: kalshi.KalshiClient, games: pd.DataFrame,
                           refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inventory -> markets with ``game_id`` / ``match_type`` + unmatched events (with reasons).

    Events are matched per series, so a game's winner and totals events both match.
    Void (postponed / cancelled) events are not matched and go to the review file.
    """
    raw = {(series, tier): client.inventory(series, tier, refresh=refresh)
           for series in _kcfg(cfg)["series"].values() for tier in kalshi.TIERS}
    markets = kalshi.markets_frame(raw, _series_kind(cfg))
    events = kalshi.events_frame(markets)
    shift = int(cfg["markets"].get("match_max_day_shift", 1))
    matched, unmatched = [], []
    for _series, ev in events.groupby("series"):
        void = ev[ev["void"]]
        ok = ev[~ev["void"] & ev["game_date"].notna()]
        res = match_to_games(ok, games, max_day_shift=shift)
        matched.append(res.matched)
        unmatched.append(res.unmatched)
        if len(void):
            unmatched.append(void.assign(reason="void_market"))
    m = pd.concat(matched, ignore_index=True) if matched else pd.DataFrame()
    um = pd.concat(unmatched, ignore_index=True) if unmatched else pd.DataFrame()
    keep = m[m["match_type"] != "duplicate_of_game"] if len(m) else m
    cols = ["event_ticker", "game_id", "match_type"]
    out = markets.merge(keep[cols] if len(keep) else pd.DataFrame(columns=cols), on="event_ticker", how="left")
    out["game_id"] = out["game_id"].astype("string")
    out["match_type"] = out["match_type"].astype("string")
    if len(m):
        dups = m[m["match_type"] == "duplicate_of_game"].assign(reason="duplicate_of_game")
        um = pd.concat([um, dups], ignore_index=True)
    return out, um


# ----------------------------------------------------------------- download --
def download(cfg: Config, seasons: list[Season], games: pd.DataFrame, offline: bool = False,
             refresh: bool = False, budget_minutes: float | None = None,
             skip_kalshi_prices: bool = False, now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Fetch (or confirm cached) SBR pages, Kalshi inventory and Kalshi candle windows."""
    now = now or pd.Timestamp.now(tz="UTC")
    store = RawStore(cfg.path("raw"))
    http = None if offline else PoliteSession.from_config(cfg["ingest"]["http"])
    sbr_paths = sbr.download(cfg, seasons, store, http, offline=offline, refresh=refresh)
    out: dict[str, Any] = {"sbr_files": len(sbr_paths)}
    client = kalshi_client(cfg, offline)
    if not offline:
        out["kalshi_cutoff"] = client.cutoff()
    markets, _ = kalshi_matched_markets(cfg, client, games, refresh=refresh)
    k = _kcfg(cfg)
    sel = kalshi.select_markets(markets, games, now, k.get("settle_delay_minutes", 5),
                                k["totals"]["strikes_per_game"], k["totals"]["strike_offset_points"],
                                k["totals"]["initial_batch_minutes"])
    if skip_kalshi_prices:
        out["kalshi_selected"] = len(sel)
        return out
    budget = None if budget_minutes is None else 60.0 * budget_minutes
    st = kalshi.fetch_prices(client, sel, snapshot_hours(cfg), k["window_pad_minutes"], budget,
                             k.get("max_consecutive_failures", 20))
    out["kalshi_fetch"] = {k2: v for k2, v in st.__dict__.items() if k2 != "failures"}
    out["kalshi_fetch"]["first_failures"] = st.failures[:10]
    log.info("kalshi prices: %s", out["kalshi_fetch"])
    return out


# ------------------------------------------------------------------ process --
def _sbr(cfg: Config, seasons: list[Season], games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lines = sbr.load(cfg, seasons, RawStore(cfg.path("raw")))
    if lines.empty:
        return lines, pd.DataFrame()
    res = match_to_games(lines, games, max_day_shift=int(cfg["markets"].get("match_max_day_shift", 1)))
    m = res.matched
    m = m[m["match_type"] != "duplicate_of_game"].copy()
    g = games.set_index("game_id")
    sw = m["match_type"].eq("swapped").to_numpy()
    hp = g.loc[m["game_id"], "home_pts"].to_numpy(dtype=float)
    ap = g.loc[m["game_id"], "away_pts"].to_numpy(dtype=float)
    hf, af = m["home_final"].to_numpy(dtype=float), m["away_final"].to_numpy(dtype=float)
    m["score_agrees"] = np.where(sw, (hf == ap) & (af == hp), (hf == hp) & (af == ap))
    # Put swapped rows in the games table's home/away orientation.
    if sw.any():
        swap = {"ml_home": "ml_away", "p_home_raw": "p_away_raw", "p_home_novig": "p_away_novig",
                "home_final": "away_final", "home": "away"}
        for a, b in swap.items():
            m.loc[sw, [a, b]] = m.loc[sw, [b, a]].to_numpy()
        for c in ("spread_open_home", "spread_close_home"):
            m.loc[sw, c] = -m.loc[sw, c]
    fav_ml = m["p_home_novig"] > 0.5
    fav_sp = m["spread_close_home"] < 0
    m["ml_spread_conflict"] = (m["spread_close_home"].abs() >= 2.5) & (fav_ml != fav_sp)
    um = res.unmatched.assign(source="sbr")
    dups = res.matched[res.matched["match_type"] == "duplicate_of_game"]
    if len(dups):
        um = pd.concat([um, dups.assign(source="sbr", reason="duplicate_of_game")], ignore_index=True)
    return m.reset_index(drop=True), um


def build(cfg: Config, seasons: list[Season], games: pd.DataFrame,
          now: pd.Timestamp | None = None) -> MarketTables:
    """Build all market tables from cached raw files only (no network)."""
    now = now or pd.Timestamp.now(tz="UTC")
    sbr_lines, sbr_um = _sbr(cfg, seasons, games)
    client = kalshi_client(cfg, offline=True)
    markets, k_um = kalshi_matched_markets(cfg, client, games)
    k = _kcfg(cfg)
    hours = snapshot_hours(cfg)
    sel = kalshi.select_markets(markets, games, now, k.get("settle_delay_minutes", 5),
                                k["totals"]["strikes_per_game"], k["totals"]["strike_offset_points"],
                                k["totals"]["initial_batch_minutes"])
    snaps = kalshi.build_snapshots(client, sel, hours, k["window_pad_minutes"])
    gp = kalshi.game_prices(snaps, float(k["totals"]["line_sd"]), hours.keys())
    if len(gp):
        gp = games[["game_id", "season", "season_type", "game_date", "tipoff_utc", "home_team", "away_team"]].merge(
            gp, on="game_id", how="inner")
    k_um = k_um.assign(source="kalshi") if len(k_um) else k_um
    unmatched = pd.concat([d for d in (sbr_um, k_um) if len(d)], ignore_index=True) if len(sbr_um) or len(k_um) \
        else pd.DataFrame(columns=["source", "reason"])
    summary = match_summary(sbr_lines, sbr_um, markets, k_um)
    return MarketTables(sbr_lines, markets, sel, snaps, gp, unmatched, summary)


def match_summary(sbr_lines: pd.DataFrame, sbr_um: pd.DataFrame, markets: pd.DataFrame,
                  k_um: pd.DataFrame) -> pd.DataFrame:
    """Rows matched / unmatched per source x season."""
    recs = []
    if len(sbr_lines) or len(sbr_um):
        a = sbr_lines.assign(ok=True)[["season", "ok"]] if len(sbr_lines) else pd.DataFrame(columns=["season", "ok"])
        b = sbr_um.assign(ok=False)[["season", "ok"]] if len(sbr_um) else pd.DataFrame(columns=["season", "ok"])
        for s, g in pd.concat([a, b]).groupby("season"):
            recs.append({"source": "sbr", "season": s, "rows": len(g), "matched": int(g["ok"].sum())})
    if len(markets):
        ev = markets.groupby(["series", "event_ticker"], as_index=False).agg(
            game_date=("game_date", "first"), game_id=("game_id", "first"), void=("void", "any"))
        ev["season"] = ev["game_date"].map(lambda d: season_for_date(d).label if d is not None else "?")
        for (series, s), g in ev.groupby(["series", "season"]):
            recs.append({"source": f"kalshi:{series}", "season": s, "rows": len(g),
                         "matched": int(g["game_id"].notna().sum()), "void": int(g["void"].sum())})
    df = pd.DataFrame(recs)
    if len(df):
        df["void"] = df.get("void", pd.Series(0, index=df.index)).fillna(0).astype(int)
        df["unmatched"] = df["rows"] - df["matched"] - df["void"]
        df["match_rate"] = df["matched"] / (df["rows"] - df["void"]).where(lambda x: x > 0)
    return df


# -------------------------------------------------------------------- write --
def write(mt: MarketTables, processed: Path) -> dict[str, int]:
    """Write the market parquet tables."""
    processed.mkdir(parents=True, exist_ok=True)
    tables = {"market_lines": mt.sbr_lines, "kalshi_markets": mt.kalshi_markets,
              "kalshi_snapshots": mt.kalshi_snapshots, "kalshi_game_prices": mt.kalshi_game_prices}
    for name, df in tables.items():
        df.to_parquet(processed / f"{name}.parquet", index=False)
    return {k: len(v) for k, v in tables.items()}


# ------------------------------------------------------------------- report --
def _logloss(p: pd.Series, y: pd.Series) -> float:
    p = p.astype(float).clip(1e-6, 1 - 1e-6)
    y = y.astype(float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _brier(p: pd.Series, y: pd.Series) -> float:
    return float(((p.astype(float) - y.astype(float)) ** 2).mean())


def accuracy(mt: MarketTables, games: pd.DataFrame, snapshot_names: list[str]) -> dict[str, Any]:
    """Market accuracy on final games: log loss / Brier of win probs, MAE of total lines."""
    out: dict[str, Any] = {}
    fin = games[games["status"].eq("final")][["game_id", "home_win", "total", "season"]]
    if len(mt.sbr_lines):
        d = mt.sbr_lines.merge(fin, on="game_id", suffixes=("", "_g")).dropna(subset=["p_home_novig", "home_win"])
        tot = d.dropna(subset=["total_close"])
        out["sbr"] = {"games": len(d), "logloss_close_novig": _logloss(d["p_home_novig"], d["home_win"]),
                      "brier_close_novig": _brier(d["p_home_novig"], d["home_win"]),
                      "total_close_mae": float((tot["total_close"] - tot["total"].astype(float)).abs().mean()),
                      "mean_overround": float(d["overround"].mean())}
    gp = mt.kalshi_game_prices
    if len(gp):
        d = gp.merge(fin.drop(columns="season"), on="game_id").dropna(subset=["home_win"])
        k: dict[str, Any] = {}
        cols = [f"p_home_mid_{s}" for s in snapshot_names]
        common = d.dropna(subset=cols)
        k["games_all_winner_snapshots"] = len(common)
        for s in snapshot_names:
            c = f"p_home_mid_{s}"
            if len(common):
                k[f"logloss_mid_{s}"] = _logloss(common[c], common["home_win"])
                k[f"brier_mid_{s}"] = _brier(common[c], common["home_win"])
            spread = (d[f"home_ask_{s}"] - d[f"home_bid_{s}"]).dropna()
            k[f"median_bid_ask_{s}"] = float(spread.median()) if len(spread) else None
            k[f"coverage_winner_{s}"] = int(d[c].notna().sum())
            tl = d.dropna(subset=[f"total_line_{s}", "total"])
            k[f"coverage_total_{s}"] = len(tl)
            if len(tl):
                k[f"total_line_mae_{s}"] = float((tl[f"total_line_{s}"] - tl["total"].astype(float)).abs().mean())
        lc = d.dropna(subset=["p_home_last_close"])
        if len(lc):
            k["logloss_last_trade_close"] = _logloss(lc["p_home_last_close"], lc["home_win"])
            k["games_last_trade_close"] = len(lc)
        out["kalshi"] = k
    return out


def write_report(mt: MarketTables, games: pd.DataFrame, reports: Path, cfg: Config,
                 fetch: dict[str, Any] | None = None) -> dict[str, Path]:
    """``market_data.md`` + ``.json`` + ``market_unmatched.csv``."""
    reports.mkdir(parents=True, exist_ok=True)
    names = list(snapshot_hours(cfg))
    acc = accuracy(mt, games, names)
    ms = mt.match_summary
    um = mt.unmatched
    reasons = (um.groupby(["source", "reason"]).size().rename("rows").reset_index()
               if len(um) else pd.DataFrame(columns=["source", "reason", "rows"]))
    sel = mt.kalshi_selected
    snaps = mt.kalshi_snapshots
    priced = snaps["ticker"].nunique() if len(snaps) else 0
    payload = {"match_summary": ms.to_dict("records"), "unmatched_reasons": reasons.to_dict("records"),
               "kalshi_selected_markets": len(sel), "kalshi_markets_with_prices": int(priced),
               "kalshi_games_with_prices": len(mt.kalshi_game_prices), "accuracy": acc, "fetch": fetch or {},
               "vig_method": cfg["markets"]["vig_method"]}
    jpath = reports / "market_data.json"
    jpath.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    cols = ["source", "reason", "event_ticker", "series", "season", "game_date", "home", "away"]
    um_out = um.reindex(columns=[c for c in cols if c in um.columns] +
                        [c for c in ("ml_home", "ml_away", "home_final", "away_final") if c in um.columns])
    cpath = reports / "market_unmatched.csv"
    order = [c for c in ("source", "reason", "game_date") if c in um_out.columns]
    (um_out.sort_values(order) if order else um_out).to_csv(cpath, index=False)

    def tbl(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
        if df.empty:
            return "_none_\n"
        d = df.copy()
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
        head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
        return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in d.itertuples(index=False))

    lines = ["# Market data report", "",
             "Generated by `python -m src.build --stage markets`. Review file: `market_unmatched.csv`.", "",
             "## Match rates (market rows -> games table)", "",
             "Kalshi rows are *events* (one per game per series); void = postponed/cancelled (scalar settlement).",
             "", tbl(ms), "## Unmatched rows by reason", "", tbl(reasons),
             "Reasons: `non_nba_team` (exhibitions vs. non-NBA clubs), `before_season_start` (preseason), "
             "`outside_range` (outside the games table's dates), `void_market`, `no_game_found`.", ""]
    if len(mt.sbr_lines):
        s = mt.sbr_lines
        by = s.groupby("season").agg(games=("game_id", "size"), first=("game_date", "min"), last=("game_date", "max"),
                                     score_agrees=("score_agrees", "mean"), ml_missing=("ml_home", lambda x: int(x.isna().sum())),
                                     total_missing=("total_close", lambda x: int(x.isna().sum())),
                                     overround=("overround", "mean"),
                                     ml_spread_conflicts=("ml_spread_conflict", "sum")).reset_index()
        lines += ["## Sportsbook closing lines (SportsbookReviewsOnline)", "",
                  "Closing moneyline, spread and total (book consensus as published). The archive ends "
                  "on **2023-01-16**; later seasons are not available from this source.", "", tbl(by),
                  "`score_agrees` = final score in the odds file equals the games table. "
                  "`ml_spread_conflicts` = |spread| >= 2.5 but the moneyline favours the other team (data errors in the source; kept, flagged).", ""]
    k = acc.get("kalshi", {})
    lines += ["## Kalshi price snapshots", "",
              f"* markets selected for price history: **{len(sel)}** "
              f"({int((sel['kind'] == 'winner').sum()) if len(sel) else 0} winner, "
              f"{int((sel['kind'] == 'total').sum()) if len(sel) else 0} totals strikes)",
              f"* markets with cached prices: **{priced}**; games with a price table row: **{len(mt.kalshi_game_prices)}**",
              ""]
    if k:
        rows = [{"snapshot": s, "winner_games": k.get(f"coverage_winner_{s}"),
                 "median_bid_ask": k.get(f"median_bid_ask_{s}"),
                 "logloss_mid": k.get(f"logloss_mid_{s}"), "brier_mid": k.get(f"brier_mid_{s}"),
                 "total_games": k.get(f"coverage_total_{s}"), "total_line_MAE": k.get(f"total_line_mae_{s}")}
                for s in names]
        lines += [tbl(pd.DataFrame(rows).astype({"median_bid_ask": float, "logloss_mid": float, "brier_mid": float,
                                                 "total_line_MAE": float})),
                  f"Log loss / Brier use the {k.get('games_all_winner_snapshots')} final games with a winner "
                  "mid at every snapshot (home-win probability = mid of the home team's YES book).", ""]
    if "sbr" in acc:
        a = acc["sbr"]
        lines += ["## Sportsbook accuracy (reference)", "",
                  f"* {a['games']} games: no-vig closing moneyline log loss **{a['logloss_close_novig']:.4f}**, "
                  f"Brier {a['brier_close_novig']:.4f}; mean overround {a['mean_overround']:.3%}; "
                  f"closing total MAE {a['total_close_mae']:.2f} pts.", ""]
    lines += ["## Methods", "",
              f"* Sportsbook vig removed with the **{cfg['markets']['vig_method']}** method "
              "(p_i / (p_home + p_away)); `power` and `additive` are available (`src/ingest/odds.py`).",
              "* Kalshi implied probability = mid of best YES bid/ask; buying YES costs the ask, buying NO costs 1 - bid.",
              "* Snapshot quotes use only 1-minute candles that **end at or before** the snapshot time; "
              "close = scheduled tip-off from the games table.",
              f"* Total line = normal-ladder estimate (sd {_kcfg(cfg)['totals']['line_sd']} pts) from 3 strikes "
              "around the centre of the initial ladder.", ""]
    mpath = reports / "market_data.md"
    mpath.write_text("\n".join(lines), encoding="utf-8")
    return {"md": mpath, "json": jpath, "csv": cpath}
