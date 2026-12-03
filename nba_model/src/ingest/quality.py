"""Data-quality report for the processed game tables.

Produces ``reports/data_quality.md`` (human-readable), ``data_quality.json``
(machine-readable summary) and ``data_quality_issues.csv`` (one row per flagged
game, for review). Checks:

* coverage: games per season/type vs. expected regular-season counts, and
  per-team regular-season game counts;
* duplicates (by id and by date + matchup);
* missing team / player box scores;
* odd scores (ties, out-of-range points, box score vs. final score mismatch);
* pace outside a plausible range and disagreement between the two teams'
  possession estimates;
* player minutes that don't add up to 5 x game minutes, player points that
  don't add up to team points;
* games away from the home team's usual arena (for manual review);
* rows dropped during ingest and rows changed by cleaning rules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ..core.seasons import Season


@dataclass
class QualityReport:
    """Results of all checks."""

    summary: dict[str, Any]
    coverage: pd.DataFrame
    team_counts: pd.DataFrame
    issues: pd.DataFrame
    dropped: pd.DataFrame
    non_home_venues: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def _issue(df: pd.DataFrame, check: str, detail: pd.Series | str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["game_id", "season", "game_date", "matchup", "check", "detail"])
    return pd.DataFrame({
        "game_id": df["game_id"].to_numpy(),
        "season": df["season"].to_numpy(),
        "game_date": df["game_date"].astype(str).to_numpy(),
        "matchup": (df["away_team"].astype(str) + "@" + df["home_team"].astype(str)).to_numpy(),
        "check": check,
        "detail": detail.to_numpy() if isinstance(detail, pd.Series) else detail,
    })


def run_checks(
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    player_games: pd.DataFrame,
    dropped: pd.DataFrame,
    cfg_quality: dict[str, Any],
    today: datetime | None = None,
    cleaning: dict[str, int] | None = None,
) -> QualityReport:
    """Run every check and collect the results."""
    today = today or datetime.now(timezone.utc)
    lo_pts, hi_pts = cfg_quality.get("score_bounds", [70, 175])
    lo_pace, hi_pace = cfg_quality.get("pace_bounds", [85.0, 120.0])
    min_tol = float(cfg_quality.get("team_minutes_tolerance", 5))
    expected_cfg = cfg_quality.get("expected_regular_season_games", {}) or {}
    default_expected = int(expected_cfg.get("default", 1230))

    final = games[games["status"].eq("final")].copy()
    issues: list[pd.DataFrame] = []

    # ---- coverage ---------------------------------------------------------
    rows = []
    for season, gs in games.groupby("season", sort=True):
        fs = gs[gs["status"].eq("final")]
        reg = fs[fs["season_type"].eq("regular") & ~fs["is_cup_final"]]
        open_season = Season.parse(season).is_open(today.date())
        expected = int(expected_cfg.get(season, default_expected))
        rows.append({
            "season": season,
            "regular_final": len(reg),
            "regular_expected": expected,
            "regular_missing": "" if open_season else str(expected - len(reg)),
            "cup_final": int(fs["is_cup_final"].sum()),
            "play_in": int(fs["season_type"].eq("play_in").sum()),
            "playoff": int(fs["season_type"].eq("playoff").sum()),
            "scheduled": int(gs["status"].eq("scheduled").sum()),
            "in_progress": bool(open_season),
            "season_flags": ", ".join(sorted(gs["season_flag"].unique())),
        })
    coverage = pd.DataFrame(rows)

    reg_final = final[final["season_type"].eq("regular") & ~final["is_cup_final"]]
    per_team = pd.concat([
        reg_final[["season", "home_team"]].rename(columns={"home_team": "team"}),
        reg_final[["season", "away_team"]].rename(columns={"away_team": "team"}),
    ]).groupby(["season", "team"]).size().rename("games").reset_index()
    team_counts = per_team.pivot(index="team", columns="season", values="games").fillna(0).astype(int)

    # ---- duplicates -------------------------------------------------------
    dup_id = games[games["game_id"].duplicated(keep=False)]
    issues.append(_issue(dup_id, "duplicate_game_id", "game_id appears more than once"))
    dup_match = games[games.duplicated(["game_date", "home_team", "away_team"], keep=False)]
    issues.append(_issue(dup_match, "duplicate_matchup", "same date + teams appears more than once"))

    # ---- missing box scores ----------------------------------------------
    issues.append(_issue(final[~final["has_team_box"]], "missing_team_box", "no team box score"))
    issues.append(_issue(final[final["has_team_box"] & ~final["has_player_box"]], "missing_player_stats",
                         "player rows missing or zero-filled for at least one team"))

    # ---- scores -----------------------------------------------------------
    tie = final[final["home_pts"] == final["away_pts"]]
    issues.append(_issue(tie, "tie_score", "final score is a tie"))
    odd = final[(final[["home_pts", "away_pts"]].min(axis=1) < lo_pts) | (final[["home_pts", "away_pts"]].max(axis=1) > hi_pts)]
    issues.append(_issue(odd, "odd_score", odd["away_pts"].astype(str) + "-" + odd["home_pts"].astype(str)))
    big = final[final["margin"].abs() > 55]
    issues.append(_issue(big, "huge_margin", "margin " + big["margin"].astype(str)))

    tg = team_games.merge(final[["game_id", "home_team", "home_pts", "away_pts"]], on="game_id", how="inner")
    tg["final_pts"] = tg["home_pts"].where(tg["team"] == tg["home_team"], tg["away_pts"])
    mism = tg[tg["pts"] != tg["final_pts"]]
    mism_g = final[final["game_id"].isin(mism["game_id"])]
    issues.append(_issue(mism_g, "box_vs_final_score", "team box points differ from final score"))

    # ---- pace / possessions ----------------------------------------------
    pace_bad = final[final["pace"].notna() & ((final["pace"] < lo_pace) | (final["pace"] > hi_pace))]
    issues.append(_issue(pace_bad, "odd_pace", "pace " + pace_bad["pace"].round(1).astype(str)))
    spread = team_games.groupby("game_id")["poss_est"].agg(lambda s: s.max() - s.min())
    wide = final[final["game_id"].map(spread).gt(8)]
    issues.append(_issue(wide, "possession_disagreement",
                         "team estimates differ by " + wide["game_id"].map(spread).round(1).astype(str)))

    # ---- player minutes / points -----------------------------------------
    pg = player_games[player_games["stats_available"]]
    sums = pg.groupby(["game_id", "team"]).agg(min_sum=("minutes", "sum"), pts_sum=("pts", "sum")).reset_index()
    sums = sums.merge(team_games[["game_id", "team", "pts", "game_minutes"]], on=["game_id", "team"], how="inner")
    sums["min_diff"] = sums["min_sum"] - 5 * sums["game_minutes"].astype(float)
    bad_min = sums[sums["min_diff"].abs() > min_tol]
    for (gid, grp) in bad_min.groupby("game_id"):
        detail = "; ".join(f"{r.team} {r.min_diff:+.0f} min" for r in grp.itertuples())
        issues.append(_issue(final[final["game_id"] == gid], "player_minutes_sum", detail))
    bad_pts = sums[sums["pts_sum"] != sums["pts"]]
    for (gid, grp) in bad_pts.groupby("game_id"):
        detail = "; ".join(f"{r.team} players {r.pts_sum:.0f} vs team {r.pts}" for r in grp.itertuples())
        issues.append(_issue(final[final["game_id"] == gid], "player_points_sum", detail))

    # ---- venues -----------------------------------------------------------
    non_home = games[games["venue_type"].ne("home") & games["season_flag"].ne("bubble")][
        ["season", "game_date", "away_team", "home_team", "venue_name", "venue_city", "venue_type", "notes"]
    ]

    issues_df = pd.concat([i for i in issues if not i.empty], ignore_index=True) if any(
        not i.empty for i in issues) else _issue(pd.DataFrame(), "", "")
    issues_df = issues_df.sort_values(["season", "game_date", "check"]).reset_index(drop=True)

    summary: dict[str, Any] = {
        "generated_utc": today.replace(microsecond=0).isoformat(),
        "games_total": int(len(games)),
        "games_final": int(len(final)),
        "games_scheduled": int(games["status"].eq("scheduled").sum()),
        "team_game_rows": int(len(team_games)),
        "player_game_rows": int(len(player_games)),
        "player_dnp_rows": int(player_games["did_not_play"].sum()),
        "seasons": coverage["season"].tolist(),
        "issue_counts": issues_df["check"].value_counts().sort_index().to_dict(),
        "games_with_issues": int(issues_df["game_id"].nunique()),
        "dropped_counts": dropped.groupby("reason").size().to_dict() if not dropped.empty else {},
        "cleaning": cleaning or {},
        "tipoff_time_unknown": int((~games["tipoff_time_known"]).sum()),
        "mean_pace_by_season": final.groupby("season")["pace"].mean().round(1).to_dict(),
        "home_win_pct_by_season": final[~final["neutral_site"]].groupby("season")["home_win"]
        .mean().astype(float).round(3).to_dict(),
    }
    return QualityReport(summary, coverage, team_counts, issues_df, dropped, non_home)


def _md_table(df: pd.DataFrame, index: bool = False) -> str:
    if df.empty:
        return "_none_\n"
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_report(rep: QualityReport, out_dir: Path, source: str) -> dict[str, Path]:
    """Write markdown, JSON and CSV outputs; returns their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    s = rep.summary
    md: list[str] = [
        "# Data-quality report — games, team box scores, player minutes\n",
        f"Generated {s['generated_utc']} from source `{source}`. Regenerate with `python -m src.build`.\n",
        "## Summary\n",
        f"- Games: **{s['games_total']:,}** ({s['games_final']:,} final, {s['games_scheduled']:,} scheduled)",
        f"- Team-game rows: {s['team_game_rows']:,} · player-game rows: {s['player_game_rows']:,} "
        f"(of which DNP: {s['player_dnp_rows']:,})",
        f"- Games with at least one flagged issue: **{s['games_with_issues']}** "
        f"(details in `data_quality_issues.csv`)",
        f"- Games with unknown tip-off time: {s['tipoff_time_unknown']}",
        "",
        "## Coverage by season\n",
        "`regular_final` excludes the NBA Cup final (it does not count in the standings). "
        "`regular_missing` is blank for the season in progress.\n",
        _md_table(rep.coverage),
        "## Issues by check\n",
        _md_table(pd.DataFrame(sorted(s["issue_counts"].items()), columns=["check", "games"])),
        "## Rows excluded during ingest\n",
        _md_table(rep.dropped.groupby(["season", "reason"]).size().rename("rows").reset_index()
                  if not rep.dropped.empty else pd.DataFrame()),
        "Examples of excluded non-NBA games: "
        + ", ".join(rep.dropped.loc[rep.dropped["reason"].eq("non_nba_teams"), "detail"].head(4).astype(str))
        + "\n" if not rep.dropped.empty else "",
        "## Cleaning rules applied\n",
        _md_table(pd.DataFrame(sorted(s["cleaning"].items()), columns=["rule", "rows"])),
        "- `player_rows_without_id_dropped`: source rows with no athlete id (placeholder entries).",
        "- `player_rows_zero_filled_stats_nulled`: team-games where the source lists players but every "
        "stat is 0 / minutes missing; stats are set to null and `stats_available = False` so absences "
        "are treated as *unknown*, not as DNPs.\n",
        "## Sanity statistics\n",
        _md_table(pd.DataFrame({"mean_pace": s["mean_pace_by_season"],
                                "home_win_pct (non-neutral)": s["home_win_pct_by_season"]})
                  .rename_axis("season"), index=True),
        "## Games away from the home team's usual arena\n",
        "`neutral` = different state/country (or flagged neutral by the source); `alt_home` = same state, "
        "different arena. Bubble games are all neutral and omitted here. Review these by eye.\n",
        _md_table(rep.non_home_venues),
        "## Regular-season games per team\n",
        _md_table(rep.team_counts, index=True),
        "## Flagged games\n",
        _md_table(rep.issues.head(80)),
        f"\n_{len(rep.issues)} flagged rows in total; see `data_quality_issues.csv`._\n",
    ]
    paths = {
        "md": out_dir / "data_quality.md",
        "json": out_dir / "data_quality.json",
        "csv": out_dir / "data_quality_issues.csv",
    }
    paths["md"].write_text("\n".join(md), encoding="utf-8")
    paths["json"].write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    rep.issues.to_csv(paths["csv"], index=False)
    return paths
