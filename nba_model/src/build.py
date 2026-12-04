"""One-command rebuild: raw downloads (cached) -> processed parquet -> quality report.

Usage (from the ``nba_model/`` directory)::

    python -m src.build                 # everything; downloads only what is missing/stale
    python -m src.build --offline       # rebuild purely from data/raw (no network)
    python -m src.build --refresh       # force re-download of raw files
    python -m src.build --stage process # just raw -> processed (+ report)
    python -m src.build --source nba_api  # use stats.nba.com (residential IP needed)
    python -m src.build --stage markets --kalshi-budget-minutes 110   # market data (resumable)
    python -m src.build --stage model   # baseline ratings -> predictions + report (no network)
    python -m src.build --stage tune    # grid-search rating hyperparameters on the tune seasons
    python -m src.build --stage tune_rapm   # Phase 4c: tune the player-rating settings on the tune seasons
    python -m src.build --stage adjust  # Phase 4 adjustments: forward selection -> predictions + report
    python -m src.build --stage backtest          # Phase 5: backtest vs Kalshi (holdout not read)
    python -m src.build --stage backtest --final  # ONCE, at the end: also score the holdout season
    python -m src.build --stage live_eval   # Phase 6: projected availability vs actual (~25 min)
    python -m src.build --stage research    # Phase 6 follow-up: earlier prices, resting orders (~6 min)
    python -m src.live.daily                # Phase 6: the daily paper-trading log (see src/live/daily.py)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .core.config import Config, load_config
from .core.http import PoliteSession
from .core.rawstore import RawStore
from .core.seasons import Season, season_range
from .ingest import markets, nba_stats, pbp, quality, sdv, tables
from .ingest.schema import SourceTables
from .backtest import backtest
from .features import minutes, player_ratings
from .features.players import appearances
from .model import adjusted, baseline

log = logging.getLogger("nba_model.build")
STAGES = ("ingest", "process", "report", "markets", "model", "adjust", "backtest", "tune", "tune_rapm", "live_eval", "research")


def _seasons(cfg: Config, first: str | None, last: str | None) -> list[Season]:
    return season_range(first or cfg["seasons"]["first"], last or cfg["seasons"]["last"])


def ingest(cfg: Config, seasons: list[Season], source: str, offline: bool, refresh: bool) -> None:
    """Download (or verify cached) raw files for ``source``."""
    store = RawStore(cfg.path("raw"))
    today = datetime.now(timezone.utc).date()
    if source == "sdv":
        http = None if offline else PoliteSession.from_config(cfg["ingest"]["http"])
        paths = sdv.download(cfg, seasons, store, http, today, offline=offline, refresh=refresh)
        pb = pbp.download(cfg, seasons, store, http, today, offline=offline, refresh=refresh)
        log.info("sdv: %d raw files + %d play-by-play files ready (%d HTTP requests)", len(paths), len(pb),
                 http.request_count if http else 0)
    elif source == "nba_api":
        paths = nba_stats.download(cfg, seasons, store, today, offline=offline, refresh=refresh)
        log.info("nba_api: %d raw files ready", len(paths))
    else:
        raise ValueError(f"unknown source {source!r}")


def load_source(cfg: Config, seasons: list[Season], source: str) -> SourceTables:
    """Normalize cached raw files of ``source`` to the common schema."""
    store = RawStore(cfg.path("raw"))
    mod = {"sdv": sdv, "nba_api": nba_stats}[source]
    return mod.load(cfg, seasons, store)


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def process(cfg: Config, seasons: list[Season], source: str) -> tables.ProcessedTables:
    """Raw -> processed parquet tables (+ a build manifest)."""
    src = load_source(cfg, seasons, source)
    pt = tables.build_tables(src, cfg)
    out = cfg.path("processed")
    counts = tables.write_tables(pt, out)
    store = RawStore(cfg.path("raw"))
    if source == "sdv":
        used = [store.path_for(sdv.SOURCE, sdv.raw_name(k, s)) for s in seasons for k in sdv.KINDS]
    else:
        used = [store.path_for(nba_stats.SOURCE, nba_stats.raw_name(s, t, k))
                for s in seasons for t in nba_stats.SEASON_TYPES for k in nba_stats.KINDS]
    manifest = {
        "built_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "source": source,
        "seasons": [s.label for s in seasons],
        "row_counts": counts,
        "cleaning": pt.cleaning,
        "config_sha256": _file_sha(cfg.root / "config.yaml") if (cfg.root / "config.yaml").exists() else None,
        "raw_files": {p.name: _file_sha(p) for p in used if p.exists()},
    }
    if source == "sdv":
        manifest["stints"] = stints_step(cfg, seasons, store, pt.player_games)
        for s in seasons:
            p = store.path_for(sdv.SOURCE, sdv.raw_name(pbp.KIND, s))
            if p.exists():
                manifest["raw_files"][p.name] = pbp._sha256(p)
    (out / "_build.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("processed tables written to %s: %s", out, counts)
    return pt


def stints_step(cfg: Config, seasons: list[Season], store: RawStore, player_games: pd.DataFrame) -> dict:
    """Play-by-play -> ``stints.parquet`` + ``stints_qa.parquet`` (per-season cache; ~40 s per new season)."""
    out = cfg.path("processed")
    st, qa = pbp.load_stints(cfg, seasons, store, player_games, cache_dir=out / "_cache" / "stints")
    st.to_parquet(out / "stints.parquet", index=False)
    qa.to_parquet(out / "stints_qa.parquet", index=False)
    summary = pbp.qa_summary(qa)
    log.info("stints: %d rows; %s", len(st), summary.get("overall", {}))
    return summary


def report(cfg: Config, source: str, pt: tables.ProcessedTables | None = None) -> Path:
    """Write the data-quality report from the processed tables."""
    if pt is None:
        t = tables.read_tables(cfg.path("processed"))
        build = json.loads((cfg.path("processed") / "_build.json").read_text(encoding="utf-8"))
        games, team_games, player_games, dropped = t["games"], t["team_games"], t["player_games"], t["dropped"]
        cleaning = build.get("cleaning", {})
    else:
        games, team_games, player_games, dropped = pt.games, pt.team_games, pt.player_games, pt.dropped
        cleaning = pt.cleaning
    rep = quality.run_checks(games, team_games, player_games, dropped, cfg.get("quality") or {},
                             cleaning=cleaning)
    paths = quality.write_report(rep, cfg.path("reports"), source)
    log.info("data-quality report: %s (%d games flagged)", paths["md"], rep.summary["games_with_issues"])
    return paths["md"]


def market_stage(cfg: Config, seasons: list[Season], offline: bool, refresh: bool,
                 budget_minutes: float | None, skip_prices: bool) -> Path:
    """Market prices: download (cached, resumable) -> match -> tables -> report."""
    games = tables.read_tables(cfg.path("processed"))["games"]
    fetch: dict = {}
    if not offline:
        fetch = markets.download(cfg, seasons, games, refresh=refresh, budget_minutes=budget_minutes,
                                 skip_kalshi_prices=skip_prices)
    mt = markets.build(cfg, seasons, games)
    counts = markets.write(mt, cfg.path("processed"))
    log.info("market tables written: %s", counts)
    paths = markets.write_report(mt, games, cfg.path("reports"), cfg, fetch)
    log.info("market report: %s", paths["md"])
    return paths["md"]


def model_stage(cfg: Config) -> Path | None:
    """Baseline ratings: pre-game predictions for every game, evaluation report (tune/validate only)."""
    processed = cfg.path("processed")
    games = tables.read_tables(processed)["games"]
    book_path = processed / "market_lines.parquet"
    book = pd.read_parquet(book_path) if book_path.exists() else None
    try:
        res = baseline.run(cfg, games)
    except baseline.NotEnoughData as exc:
        log.warning("model stage skipped: %s (seasons in model.splits.tune)", exc)
        return None
    baseline.write_predictions(res, processed)
    paths = baseline.write_report(baseline.evaluate(res, games, book), cfg.path("reports"))
    log.info("baseline model: sigma %.2f; report %s", res.sigma, paths["md"])
    return paths["md"]


def _stints(processed: Path) -> pd.DataFrame | None:
    p = processed / "stints.parquet"
    if not p.exists():
        log.warning("no stints.parquet (run --stage process): player ratings off")
        return None
    return pd.read_parquet(p)


def adjust_stage(cfg: Config) -> Path | None:
    """Phase 4/4b/4c: rest, travel, player ratings, missing players, postseason, shooting luck, altitude; kept only if out-of-sample error drops."""
    processed = cfg.path("processed")
    t = tables.read_tables(processed)
    book_path = processed / "market_lines.parquet"
    book = pd.read_parquet(book_path) if book_path.exists() else None
    try:
        res = adjusted.run(cfg, t["games"], t["player_games"], team_games=t["team_games"], stints=_stints(processed))
    except baseline.NotEnoughData as exc:
        log.warning("adjust stage skipped: %s", exc)
        return None
    adjusted.write_predictions(res, processed)
    paths = adjusted.write_report(adjusted.evaluate(res, t["games"], book), cfg.path("reports"))
    log.info("adjustments kept: %s; report %s", res.selection.kept_groups, paths["md"])
    return paths["md"]


def backtest_stage(cfg: Config, final: bool = False) -> Path | None:
    """Phase 5: walk-forward predictions vs Kalshi, threshold strategy, report. Research only."""
    processed = cfg.path("processed")
    t = tables.read_tables(processed)
    need = [processed / f for f in ("kalshi_game_prices.parquet", "kalshi_snapshots.parquet")]
    if not all(f.exists() for f in need):
        log.warning("backtest stage skipped: Kalshi tables missing (run --stage markets)")
        return None
    book_path = processed / "market_lines.parquet"
    try:
        res = backtest.run(cfg, t["games"], pd.read_parquet(need[0]), pd.read_parquet(need[1]),
                           pd.read_parquet(book_path) if book_path.exists() else None,
                           t["player_games"], t["team_games"], final=final, stints=_stints(processed))
    except baseline.NotEnoughData as exc:
        log.warning("backtest stage skipped: %s", exc)
        return None
    paths = backtest.write_outputs(res, processed, cfg.path("reports"))
    log.info("backtest%s report: %s", " (FINAL, holdout scored)" if final else "", paths["md"])
    return paths["md"]


def live_eval_stage(cfg: Config) -> Path:
    """Phase 6: the cost of projecting availability from recent games (not part of ``all``)."""
    from .live import availability
    processed = cfg.path("processed")
    t = tables.read_tables(processed)
    st = _stints(processed)
    base = baseline.run(cfg, t["games"])
    adj = adjusted.run(cfg, t["games"], t["player_games"], base=base, team_games=t["team_games"], stints=st)
    need = [processed / f for f in ("kalshi_game_prices.parquet", "kalshi_snapshots.parquet")]
    kp, ks = (pd.read_parquet(need[0]), pd.read_parquet(need[1])) if all(f.exists() for f in need) else (None, None)
    res = availability.evaluate_lookbacks(cfg, t["games"], t["player_games"], base, t["team_games"], st, adj, kp, ks)
    min_bets = int((cfg.get("backtest") or {}).get("min_bets", 100))
    out = availability.write_report(res, cfg.path("reports"), min_bets)
    log.info("live availability: last %d game(s); thresholds %s; report %s", res["chosen_lookback"],
             out["thresholds"], out["md"])
    return out["md"]


def research_stage(cfg: Config) -> Path | None:
    """Timing and execution study on market_validate (not part of ``all``; research only)."""
    from .backtest import study
    processed = cfg.path("processed")
    need = [processed / f for f in ("kalshi_game_prices.parquet", "kalshi_snapshots.parquet")]
    if not all(f.exists() for f in need):
        log.warning("research stage skipped: Kalshi tables missing (run --stage markets)")
        return None
    t = tables.read_tables(processed)
    res = study.run(cfg, t["games"], t["player_games"], t["team_games"], _stints(processed),
                    pd.read_parquet(need[0]), pd.read_parquet(need[1]))
    paths = study.write_report(res, cfg.path("reports"))
    log.info("timing / execution study: report %s", paths["md"])
    return paths["md"]


def tune_stage(cfg: Config) -> Path:
    """Grid search of the rating hyperparameters on the tune seasons (not part of ``all``)."""
    games = tables.read_tables(cfg.path("processed"))["games"]
    res = baseline.tune(cfg, games)
    p = baseline.write_tuning_report(res, cfg.path("reports"), baseline.rating_params(cfg))
    log.info("tuning: best %s; report %s", res["best"], p)
    return p


def tune_rapm_stage(cfg: Config) -> Path:
    """Coordinate search of the player-rating settings on the tune seasons (not part of ``all``)."""
    processed = cfg.path("processed")
    t = tables.read_tables(processed)
    stints = _stints(processed)
    if stints is None:
        raise SystemExit("tune_rapm needs data/processed/stints.parquet (run --stage process)")
    base_pred = pd.read_parquet(processed / "predictions_baseline.parquet")
    acfg = cfg["model"]["adjustments"]
    current = player_ratings.RapmParams.from_config(acfg.get("player_ratings"))
    grid = cfg["model"]["tuning"]["player_ratings_grid"]
    tune_seasons = list(cfg["model"]["splits"]["tune"])
    minutes_map = None
    if current.minutes_model or any(grid.get("minutes_model", [])):
        g = t["games"][t["games"]["season"].astype(str) <= max(tune_seasons)]
        pg = t["player_games"][t["player_games"]["game_id"].astype(str).isin(set(g["game_id"].astype(str)))]
        minutes_map, mm = minutes.expected_minutes(g, pg, appearances(pg), tune_seasons,
                                                   minutes.MinutesParams.from_config(acfg.get("minutes")))
        log.info("minutes model: %d tune player-games, in-sample MAE %.2f", mm.n_train, mm.mae_train)
    res = player_ratings.tune(t["games"], stints, t["player_games"], base_pred, grid, tune_seasons,
                              start=current, processes=max(1, min(4, os.cpu_count() or 1)), minutes=minutes_map)
    reports = cfg.path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "tuning_player_ratings.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    ev = pd.DataFrame(res["evaluated"])
    md = ["# Player-rating tuning (tune seasons only)", "",
          "Generated by `python -m src.build --stage tune_rapm`. Coordinate search starting from "
          "`model.adjustments.player_ratings`; criterion `cv_rmse_blend` = leave-one-season-out RMSE of "
          "`margin ~ baseline margin + rapm_diff + home site` across the tune seasons; for the scoring-rating "
          f"settings ({', '.join(player_ratings.TOTAL_PARAMS)}) `cv_rmse_total` = the same for the baseline's "
          "total error on `rapm_total_sum + rating_total_dev_pts + total_bias_recent`.", "",
          f"Best: `{res['best']}` (cv_rmse_blend {res['best_cv_rmse_blend']:.4f}, cv_rmse_total "
          f"{res['best_cv_rmse_total']:.4f}); current config: `{current.__dict__}`.",
          "", baseline._md(ev.head(30), "{:.6g}")]
    p = reports / "tuning_player_ratings.md"
    p.write_text("\n".join(md), encoding="utf-8")
    log.info("player-rating tuning: best %s; report %s", res["best"], p)
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--source", choices=["sdv", "nba_api"], default=None, help="override ingest.source")
    ap.add_argument("--stage", choices=["all", *STAGES], default="all")
    ap.add_argument("--first", default=None, help="first season, e.g. 2020-21 (overrides config)")
    ap.add_argument("--last", default=None, help="last season, e.g. 2026-27 (overrides config)")
    ap.add_argument("--offline", action="store_true", help="never touch the network")
    ap.add_argument("--refresh", action="store_true", help="force re-download of raw files")
    ap.add_argument("--kalshi-budget-minutes", type=float, default=None,
                    help="stop Kalshi price downloads after this many minutes (re-run to resume)")
    ap.add_argument("--skip-kalshi-prices", action="store_true",
                    help="refresh market lists only; build tables from already-cached prices")
    ap.add_argument("--final", action="store_true",
                    help="backtest stage only: also score the holdout season (run once, at the very end)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.final and args.stage != "backtest":
        ap.error("--final only applies to --stage backtest")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    source = args.source or cfg["ingest"].get("source", "sdv")
    seasons = _seasons(cfg, args.first, args.last)
    log.info("source=%s seasons=%s..%s", source, seasons[0].label, seasons[-1].label)

    pt = None
    if args.stage in ("all", "ingest"):
        ingest(cfg, seasons, source, args.offline, args.refresh)
    if args.stage in ("all", "process"):
        pt = process(cfg, seasons, source)
    if args.stage in ("all", "process", "report"):
        report(cfg, source, pt)
    if args.stage in ("all", "markets"):
        market_stage(cfg, seasons, args.offline, args.refresh, args.kalshi_budget_minutes,
                     args.skip_kalshi_prices)
    if args.stage in ("all", "model"):
        model_stage(cfg)
    if args.stage in ("all", "adjust"):
        adjust_stage(cfg)
    if args.stage in ("all", "backtest"):
        backtest_stage(cfg, final=args.final and args.stage == "backtest")
    if args.stage == "tune":
        tune_stage(cfg)
    if args.stage == "tune_rapm":
        tune_rapm_stage(cfg)
    if args.stage == "live_eval":
        live_eval_stage(cfg)
    if args.stage == "research":
        research_stage(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
