"""Data-quality checks and the one-command build (offline, synthetic raw files)."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import pandas as pd

from src import build
from src.core.rawstore import RawStore
from src.core.seasons import Season
from src.ingest import quality, sdv, tables

from conftest import game_spec, sdv_raw, standard_specs

S2425 = Season.parse("2024-25")
NOW = datetime(2026, 12, 3, tzinfo=timezone.utc)


def _report(cfg, raw, skip=None):
    pt = tables.build_tables(sdv.normalize_season(raw, S2425), cfg)
    return quality.run_checks(pt.games, pt.team_games, pt.player_games, pt.dropped,
                              cfg["quality"], today=NOW, cleaning=pt.cleaning)


def test_clean_data_has_no_issues(cfg):
    rep = _report(cfg, sdv_raw(standard_specs()))
    assert rep.issues.empty, rep.issues
    cov = rep.coverage.set_index("season")
    assert cov.loc["2024-25", "regular_final"] == 7 and cov.loc["2024-25", "cup_final"] == 1
    assert cov.loc["2024-25", "regular_missing"] == "1223"      # tiny synthetic season
    assert rep.summary["dropped_counts"] == {"non_nba_teams": 1, "season_type": 1, "status": 1}


def test_injected_problems_are_flagged(cfg):
    specs = [
        game_spec(1, "2024-11-01T23:30Z", 2, 18, 100, 100),          # tie
        game_spec(2, "2024-11-02T23:30Z", 9, 13, 210, 100),          # odd score + huge margin
        game_spec(3, "2024-11-03T23:30Z", 2, 9, 110, 100),           # box score will be missing
        game_spec(4, "2024-11-04T23:30Z", 13, 18, 110, 100),         # minutes / points mismatch
        game_spec(5, "2024-11-04T23:30Z", 13, 18, 112, 101),         # duplicate matchup same day
    ]
    raw = sdv_raw(specs, skip_box={3})
    pb = raw["player_box"]
    i = pb[(pb["game_id"] == 4) & ~pb["did_not_play"]].index[0]
    pb.loc[i, "minutes"] = pb.loc[i, "minutes"] - 20
    pb.loc[i, "points"] = pb.loc[i, "points"] + 5
    tb = raw["team_box"]
    tb.loc[(tb["game_id"] == 2) & (tb["team_home_away"] == "home"), "team_score"] = 205   # box != final
    rep = _report(cfg, raw)
    by_check = rep.issues.groupby("check")["game_id"].apply(set).to_dict()
    assert by_check["tie_score"] == {"1"}
    assert by_check["odd_score"] == {"2"} and by_check["huge_margin"] == {"2"}
    assert by_check["box_vs_final_score"] == {"2"}
    assert by_check["missing_team_box"] == {"3"}
    assert by_check["player_minutes_sum"] == {"4"} and "4" in by_check["player_points_sum"]
    assert by_check["duplicate_matchup"] == {"4", "5"}


def test_write_report(cfg, tmp_path):
    rep = _report(cfg, sdv_raw(standard_specs()))
    paths = quality.write_report(rep, tmp_path, "sdv")
    md = paths["md"].read_text()
    assert "Coverage by season" in md and "Las Vegas" in md
    assert json.loads(paths["json"].read_text())["games_final"] == 10
    assert pd.read_csv(paths["csv"]).empty


def _seed_raw(cfg):
    store = RawStore(cfg.path("raw"))
    raw = sdv_raw(standard_specs())
    for kind, df in raw.items():
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        store.write("sdv", sdv.raw_name(kind, S2425), f"https://example/{kind}", buf.getvalue())


def test_build_offline_end_to_end_and_reproducible(cfg):
    _seed_raw(cfg)
    args = ["--config", str(cfg.root / "config.yaml"), "--offline"]
    assert build.main(args) == 0
    out = cfg.path("processed")
    first = {n: pd.read_parquet(out / f"{n}.parquet") for n in ("games", "team_games", "player_games")}
    manifest = json.loads((out / "_build.json").read_text())
    assert manifest["row_counts"]["games"] == 11 and len(manifest["raw_files"]) == 3
    assert (cfg.path("reports") / "data_quality.md").exists()
    assert build.main(args) == 0                                    # rebuild -> identical tables
    for n, df in first.items():
        pd.testing.assert_frame_equal(df, pd.read_parquet(out / f"{n}.parquet"))
    assert build.main(args[:2] + ["--stage", "report"]) == 0        # report-only from processed files
