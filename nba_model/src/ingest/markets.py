"""Market-data stage: download (cached), match to games, write tables and a match report.

Outputs (``data/processed``):

* ``market_lines.parquet``       - sportsbook closing lines, one row per matched game: SBR (to Jan 16,
  2023) then the Kaggle dataset (ESPN / SBR-median eras), with no-vig moneyline, spread-implied and
  best-available home win probabilities.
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
from . import kaggle_lines, kalshi, sbr
from .match import match_to_games

log = logging.getLogger(__name__)


@dataclass
class MarketTables:
    """Everything the market stage produces."""

    book_lines: pd.DataFrame
    kalshi_markets: pd.DataFrame
    kalshi_selected: pd.DataFrame
    kalshi_snapshots: pd.DataFrame
    kalshi_game_prices: pd.DataFrame
    unmatched: pd.DataFrame
    match_summary: pd.DataFrame
    fetch: dict[str, Any] = field(default_factory=dict)
    book_fit: dict[str, float] | None = None
    kaggle_overlap: dict[str, Any] = field(default_factory=dict)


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
    kpath = kaggle_lines.download(cfg, store, None if offline else kaggle_lines.session(cfg),
                                  offline=offline, refresh=refresh)
    out["kaggle_file"] = kpath.name if kpath else None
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
def _orient(res_matched: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Matched line rows -> games-table orientation, plus ``score_agrees`` and ``ml_spread_conflict``.

    Drops ``duplicate_of_game`` rows. Swapped rows get home/away columns exchanged and spreads negated.
    """
    m = res_matched[res_matched["match_type"] != "duplicate_of_game"].copy()
    if m.empty:
        return m.assign(score_agrees=pd.Series(dtype=bool), ml_spread_conflict=pd.Series(dtype=bool))
    g = games.set_index("game_id")
    sw = m["match_type"].eq("swapped").to_numpy()
    hp = g.loc[m["game_id"], "home_pts"].to_numpy(dtype=float)
    ap = g.loc[m["game_id"], "away_pts"].to_numpy(dtype=float)
    hf, af = m["home_final"].to_numpy(dtype=float), m["away_final"].to_numpy(dtype=float)
    m["score_agrees"] = np.where(sw, (hf == ap) & (af == hp), (hf == hp) & (af == ap))
    if sw.any():
        swap = {"ml_home": "ml_away", "p_home_raw": "p_away_raw", "p_home_novig": "p_away_novig",
                "home_final": "away_final", "home": "away"}
        for a, b in swap.items():
            m.loc[sw, [a, b]] = m.loc[sw, [b, a]].to_numpy()
        for c in ("spread_open_home", "spread_close_home"):
            m.loc[sw, c] = -m.loc[sw, c]
    fav_ml = m["p_home_novig"] > 0.5
    fav_sp = m["spread_close_home"] < 0
    m["ml_spread_conflict"] = (m["spread_close_home"].abs() >= 2.5) & m["p_home_novig"].notna() & (fav_ml != fav_sp)
    return m.reset_index(drop=True)


def _unmatched(res, source: str) -> pd.DataFrame:
    um = res.unmatched.assign(source=source)
    dups = res.matched[res.matched["match_type"] == "duplicate_of_game"]
    if len(dups):
        um = pd.concat([um, dups.assign(source=source, reason="duplicate_of_game")], ignore_index=True)
    return um


def _sbr(cfg: Config, seasons: list[Season], games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lines = sbr.load(cfg, seasons, RawStore(cfg.path("raw")))
    if lines.empty:
        return lines, pd.DataFrame()
    res = match_to_games(lines, games, max_day_shift=int(cfg["markets"].get("match_max_day_shift", 1)))
    m = _orient(res.matched, games).assign(era=kaggle_lines.ERA_SBR)
    return m, _unmatched(res, "sbr")


def _kaggle(cfg: Config, seasons: list[Season], games: pd.DataFrame, sbr_lines: pd.DataFrame
            ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, float] | None]:
    """Kaggle lines -> (rows for games SBR lacks, unmatched, all matched rows, SBR-overlap check, sigma fit).

    Games already covered by our direct SBR download keep the SBR row; there the Kaggle row is only used
    to check that the two sources agree.
    """
    lines, fit = kaggle_lines.load(cfg, seasons, RawStore(cfg.path("raw")))
    if lines.empty:
        return lines, pd.DataFrame(), lines, {}, fit
    res = match_to_games(lines, games, max_day_shift=int(cfg["markets"].get("match_max_day_shift", 1)))
    m = _orient(res.matched, games)
    covered = set(sbr_lines["game_id"]) if len(sbr_lines) else set()
    new = m[~m["game_id"].isin(covered)].reset_index(drop=True)
    check: dict[str, Any] = {}
    if covered:
        both = m[m["game_id"].isin(covered)].merge(
            sbr_lines[["game_id", "spread_close_home", "total_close", "ml_home", "ml_away"]],
            on="game_id", suffixes=("", "_sbr"))
        check = {"games": len(both)}
        for c in ("spread_close_home", "total_close", "ml_home", "ml_away"):
            a, b = both[c].astype(float), both[f"{c}_sbr"].astype(float)
            ok = a.notna() & b.notna()
            check[f"{c}_agree"] = float(np.isclose(a[ok], b[ok]).mean()) if ok.any() else None
    return new, _unmatched(res, "kaggle"), m, check, fit


def book_lines(parts: list[pd.DataFrame], fit: dict[str, float] | None) -> pd.DataFrame:
    """Combine sportsbook line sources and add win probabilities.

    * ``p_home_spread`` = ``Phi(-spread_close_home / sigma)`` (NaN when sigma could not be fitted);
    * ``p_home_book`` = no-vig moneyline probability where there is a moneyline, else ``p_home_spread``;
      ``p_home_book_method`` says which (``moneyline_novig`` / ``spread_normal``).
    """
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame()
    b = pd.concat(parts, ignore_index=True)
    sigma = fit["sigma"] if fit else np.nan
    b["p_home_spread"] = kaggle_lines.spread_prob(b["spread_close_home"], sigma) if fit else np.nan
    has_ml = b["p_home_novig"].notna()
    b["p_home_book"] = b["p_home_novig"].where(has_ml, b["p_home_spread"])
    b["p_home_book_method"] = np.where(has_ml, "moneyline_novig",
                                       np.where(b["p_home_spread"].notna(), "spread_normal", None))
    b["spread_sigma"] = sigma
    return b.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def build(cfg: Config, seasons: list[Season], games: pd.DataFrame,
          now: pd.Timestamp | None = None) -> MarketTables:
    """Build all market tables from cached raw files only (no network)."""
    now = now or pd.Timestamp.now(tz="UTC")
    sbr_lines, sbr_um = _sbr(cfg, seasons, games)
    kag_new, kag_um, kag_all, overlap, fit = _kaggle(cfg, seasons, games, sbr_lines)
    books = book_lines([sbr_lines, kag_new], fit)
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
    ums = [d for d in (sbr_um, kag_um, k_um) if len(d)]
    unmatched = pd.concat(ums, ignore_index=True) if ums else pd.DataFrame(columns=["source", "reason"])
    summary = match_summary({"sbr": (sbr_lines, sbr_um), "kaggle": (kag_all, kag_um)}, markets, k_um)
    return MarketTables(books, markets, sel, snaps, gp, unmatched, summary, book_fit=fit, kaggle_overlap=overlap)


def match_summary(books: dict[str, tuple[pd.DataFrame, pd.DataFrame]], markets: pd.DataFrame,
                  k_um: pd.DataFrame) -> pd.DataFrame:
    """Rows matched / unmatched per source x season.

    Args:
        books: Sportsbook source -> (matched rows, unmatched rows).
        markets: Kalshi markets with ``game_id``.
        k_um: Kalshi unmatched events.
    """
    recs = []
    for source, (matched, um) in books.items():
        if not (len(matched) or len(um)):
            continue
        a = matched.assign(ok=True)[["season", "ok"]] if len(matched) else pd.DataFrame(columns=["season", "ok"])
        b = um.assign(ok=False)[["season", "ok"]] if len(um) else pd.DataFrame(columns=["season", "ok"])
        for s, g in pd.concat([a, b]).groupby("season"):
            recs.append({"source": source, "season": s, "rows": len(g), "matched": int(g["ok"].sum())})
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
    tables = {"market_lines": mt.book_lines, "kalshi_markets": mt.kalshi_markets,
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
    fin = games[games["status"].eq("final")][["game_id", "home_win", "total", "season", "home_pts", "away_pts"]]
    b = mt.book_lines
    if len(b):
        d = b.merge(fin.drop(columns="season"), on="game_id").dropna(subset=["home_win"])
        eras = []
        for (src, era), g in d.groupby(["source", "era"], sort=False):
            ml, sp, tot = (g.dropna(subset=[c]) for c in ("p_home_novig", "p_home_spread", "total_close"))
            eras.append({
                "source": src, "era": era, "games": len(g), "first": str(g["game_date"].min()),
                "last": str(g["game_date"].max()),
                "moneyline_games": len(ml),
                "logloss_novig": _logloss(ml["p_home_novig"], ml["home_win"]) if len(ml) else None,
                "logloss_spread": _logloss(sp["p_home_spread"], sp["home_win"]) if len(sp) else None,
                "brier_book": _brier(g["p_home_book"].dropna(), g.loc[g["p_home_book"].notna(), "home_win"])
                if g["p_home_book"].notna().any() else None,
                "spread_mae": float((-g["spread_close_home"] - (g["home_pts"] - g["away_pts"]).astype(float))
                                    .abs().mean()),
                "total_mae": float((tot["total_close"] - tot["total"].astype(float)).abs().mean()) if len(tot) else None,
                "mean_overround": float(ml["overround"].mean()) if len(ml) else None})
        out["book"] = {"by_era": eras, "spread_fit": mt.book_fit, "kaggle_vs_sbr": mt.kaggle_overlap}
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
    if len(b) and len(gp):
        cols = [f"p_home_mid_{s}" for s in snapshot_names]
        j = (gp.merge(b[["game_id", "p_home_book", "p_home_book_method", "era"]], on="game_id")
             .merge(fin.drop(columns="season"), on="game_id").dropna(subset=["home_win", "p_home_book", *cols]))
        if len(j):
            kb: dict[str, Any] = {"games": len(j), "eras": sorted(j["era"].unique().tolist()),
                                  "book_methods": j["p_home_book_method"].value_counts().to_dict(),
                                  "logloss_book": _logloss(j["p_home_book"], j["home_win"])}
            for s in snapshot_names:
                kb[f"logloss_kalshi_{s}"] = _logloss(j[f"p_home_mid_{s}"], j["home_win"])
                kb[f"mean_abs_diff_{s}"] = float((j["p_home_book"] - j[f"p_home_mid_{s}"]).abs().mean())
            out["kalshi_vs_book"] = kb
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
    if len(mt.book_lines):
        s = mt.book_lines
        by = s.groupby(["source", "era", "season"], sort=False).agg(
            games=("game_id", "size"), first=("game_date", "min"), last=("game_date", "max"),
            score_agrees=("score_agrees", "mean"), moneyline=("ml_home", lambda x: int(x.notna().sum())),
            spread_missing=("spread_close_home", lambda x: int(x.isna().sum())),
            total_missing=("total_close", lambda x: int(x.isna().sum())),
            overround=("overround", "mean"), ml_spread_conflicts=("ml_spread_conflict", "sum")).reset_index()
        lines += ["## Sportsbook closing lines", "",
                  "Closing moneyline (when published), spread and total, one row per game. "
                  "SportsbookReviewsOnline (`sbr`) up to **2023-01-16**, where its archive ends; after that the "
                  "Kaggle dataset: `espn` era (Jan 17, 2023 to Jun 2025) and `sbr_median` era (from Oct 21, 2025), "
                  "which have **spread and total but no moneyline**.", "", tbl(by),
                  "`score_agrees` = final score in the odds file equals the games table. "
                  "`ml_spread_conflicts` = |spread| >= 2.5 but the moneyline favours the other team (data errors in the source; kept, flagged).", ""]
        ov = mt.kaggle_overlap
        if ov:
            agree = ", ".join(f"{c.replace('_agree', '')} {v:.1%}" for c, v in ov.items() if c.endswith("_agree") and v is not None)
            lines += [f"Kaggle vs our SBR download on the {ov['games']} games both cover: identical {agree} "
                      "(so Kaggle's SBR-era values are SBR's closing lines; the SBR rows are kept).", ""]
        fit = mt.book_fit
        if fit:
            lines += [f"Spread -> win probability: `p_home = Phi(-spread_home / sigma)`, **sigma = {fit['sigma']:.2f}** pts, "
                      f"fitted to the no-vig moneyline probability on {fit['n']} games with both (Kaggle, 2007-08 to "
                      f"Jan 2023; prices only, no results); RMSE vs the moneyline probability {fit['rmse']:.4f}.", ""]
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
    if "book" in acc:
        eras = pd.DataFrame(acc["book"]["by_era"])
        lines += ["## Sportsbook accuracy (reference)", "",
                  "Final games. `logloss_novig` uses the no-vig moneyline (only where there is one); "
                  "`logloss_spread` uses the spread-implied probability; `brier_book` uses the best available "
                  "(moneyline, else spread). MAEs are against the final margin / total.", "",
                  tbl(eras.astype({c: float for c in ("logloss_novig", "logloss_spread", "brier_book", "spread_mae",
                                                      "total_mae", "mean_overround")})), ""]
    kb = acc.get("kalshi_vs_book")
    if kb:
        rows = [{"snapshot": s, "logloss_kalshi": kb[f"logloss_kalshi_{s}"],
                 "mean_abs_diff_vs_book": kb[f"mean_abs_diff_{s}"]} for s in names]
        lines += ["## Kalshi vs sportsbook (same games)", "",
                  f"{kb['games']} final games with a sportsbook line ({', '.join(kb['eras'])}; "
                  f"{', '.join(f'{k}: {v}' for k, v in kb['book_methods'].items())}) and a Kalshi mid at every snapshot. "
                  f"Sportsbook log loss **{kb['logloss_book']:.4f}**. The snapshot where the two prices are closest "
                  "hints at when the sportsbook line was taken.", "",
                  tbl(pd.DataFrame(rows).astype({"logloss_kalshi": float, "mean_abs_diff_vs_book": float}), "{:.4f}"), ""]
    lines += ["## Methods", "",
              f"* Sportsbook vig removed with the **{cfg['markets']['vig_method']}** method "
              "(p_i / (p_home + p_away)); `power` and `additive` are available (`src/ingest/odds.py`).",
              "* Where a sportsbook line has no moneyline (Kaggle `espn` / `sbr_median` eras), the win probability is "
              "`Phi(-spread_home / sigma)` with sigma fitted as above (`src/ingest/kaggle_lines.py`).",
              "* Kalshi implied probability = mid of best YES bid/ask; buying YES costs the ask, buying NO costs 1 - bid.",
              "* Snapshot quotes use only 1-minute candles that **end at or before** the snapshot time; "
              "close = scheduled tip-off from the games table.",
              f"* Total line = normal-ladder estimate (sd {_kcfg(cfg)['totals']['line_sd']} pts) from 3 strikes "
              "around the centre of the initial ladder.", ""]
    mpath = reports / "market_data.md"
    mpath.write_text("\n".join(lines), encoding="utf-8")
    return {"md": mpath, "json": jpath, "csv": cpath}
