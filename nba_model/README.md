# nba_model — NBA game pricing & paper-trading research

Research pipeline to price NBA games (win probability, point margin, point
total), compare those prices with prediction markets (Kalshi) and sportsbook
closing lines, and measure closing-line value with **paper trades only**.

> **Read-only by design.** Nothing in this project places orders, holds API
> trading keys, or writes to any exchange. Market data is read from public,
> unauthenticated endpoints.

## Status

| Phase | Scope | Status |
|---|---|---|
| 1 | Game data: games, team box scores, player minutes, data-quality report | **done** |
| 2 | Market prices: Kalshi (live + historical), sportsbook closing lines, matcher | next |
| 3 | Baseline rating model (opponent-adjusted ORtg/DRtg, HCA, margin → win prob) | — |
| 4 | Adjustments: rest/back-to-backs, travel, missing players | — |
| 5 | Backtest vs. market (log loss, calibration, CLV, ROI with bootstrap CI) | — |
| 6 | Daily paper-trading log | — |

## Setup

```bash
cd nba_model
python -m pip install -r requirements-dev.txt     # pandas, numpy, pyarrow, pyyaml, requests, pytest
# optional, only for --source nba_api:
python -m pip install -r requirements-optional.txt
```

Tested with Python 3.13, pandas 3.0, numpy 2.5, pyarrow 26.

## Rebuild everything (one command)

```bash
python -m src.build            # download missing/stale raw files, rebuild tables + report
python -m src.build --offline  # rebuild purely from data/raw (no network)
python -m src.build --refresh  # force re-download of all raw files
python -m src.build --stage ingest|process|report
python -m src.build --first 2019-20 --last 2026-27   # override the season range
```

A full rebuild takes ~1 minute on first run (21 files, ~10 MB) and ~2 seconds
afterwards. Raw downloads are cached in `data/raw/` and are never re-fetched for
completed seasons; files for the season in progress are refreshed when older
than `ingest.open_season_max_age_hours` (12 h).

Run tests with `pytest` (from `nba_model/`).

## Configuration (`config.yaml`)

| Key | Meaning |
|---|---|
| `seasons.first` / `seasons.last` | Inclusive season range. Default `2020-21` … `2026-27` (last 6 complete seasons + current). |
| `season_types` | Kept game types: `regular`, `play_in`, `playoff`. |
| `ingest.source` | `sdv` (default) or `nba_api`. |
| `ingest.http.*` | Politeness: ≥1 s between requests per host, 4 retries with exponential backoff, honours `Retry-After`. |
| `asof.result_delay_hours` | A game's result is treated as public this many hours after tip-off (4). |
| `season_flags` | Bubble (2019-20 from 2020-07-30) and limited-fans (2020-21) definitions. |
| `quality.*` | Thresholds for the data-quality report. |

## Data sources

### Game data (Phase 1)

| Source | Used for | Notes |
|---|---|---|
| **sportsdataverse mirror of ESPN data** (default) — [sportsdataverse-data releases](https://github.com/sportsdataverse/sportsdataverse-data/releases) | schedule with tip-off times and venues, team box scores, player box scores incl. DNP rows + reasons | Per-season parquet files on GitHub, updated nightly. Open-source project; underlying data is ESPN's. Downloaded 3 files/season. |
| **stats.nba.com via `nba_api`** (optional) | team & player game logs | `LeagueGameLog`, 2 calls per season × game type. **stats.nba.com blocks most cloud/datacenter IPs** (requests hang or return "Access Denied"), so run `python -m src.build --source nba_api` from a home connection. Dates only (no tip-off times), no venues, no DNP rows. |

Both sources are normalized to the same schema (`src/ingest/schema.py`), so
everything downstream is source-agnostic.

## Processed tables (`data/processed/*.parquet`)

**`games`** — one row per game (final and scheduled).

| column | notes |
|---|---|
| `game_id`, `game_key` | source id; `game_key` = `YYYY-MM-DD_AWAY@HOME` (ET date) for joining market data |
| `season`, `season_end_year`, `season_type` | `regular` / `play_in` / `playoff` |
| `status` | `final` / `scheduled` / `in_progress` |
| `game_date`, `tipoff_utc`, `tipoff_time_known` | local (ET) date; UTC tip-off |
| `result_available_utc` | when the result counts as public (tip-off + 4 h; date-only sources: 03:00 ET next day) |
| `home_team`, `away_team` | NBA tricodes (`GSW`, `NYK`, `UTA`, …) |
| `home_pts`, `away_pts`, `home_win`, `margin`, `total`, `n_ot`, `game_minutes` | `margin` = home − away |
| `possessions`, `pace` | possessions = mean of both teams' FGA − OREB + TOV + 0.44·FTA; pace per 48 min |
| `season_flag` | `normal` / `bubble` / `limited_fans` |
| `venue_type`, `neutral_site` | `home` / `alt_home` (same state, other arena, e.g. Spurs in Austin) / `neutral` (Las Vegas Cup games, international games, bubble) |
| `is_cup_final` | NBA Cup championship (doesn't count in standings) |
| `venue_*`, `attendance`, `source_neutral`, `notes` | raw venue info |
| `has_team_box`, `has_player_box` | box-score completeness |

**`team_games`** — two rows per completed game: box score (`pts fgm fga fg3m fg3a
ftm fta oreb dreb ast stl blk tov pf`), `opp_pts`, `poss_est` (own estimate),
`possessions`, `pace`, and the game context columns (season, timestamps,
flags, venue).

**`player_games`** — one row per player per game, **including DNP rows**:
`minutes`, box stats, `plus_minus`, `starter`, `did_not_play`, `dnp_reason`
(e.g. "RIGHT ANKLE SPRAIN", "REST", "COACH'S DECISION"), `played`,
`stats_available`, plus game context.

**`dropped`** — games excluded during ingest, with reason (preseason, All-Star /
Rising Stars, postponed placeholders — the replayed game has its own id —
and unresolved Cup bracket slots).

## No-lookahead design

* Every row carries `tipoff_utc` and `result_available_utc`; the build enforces
  `result_available_utc > tipoff_utc`.
* Features must be computed from `Tables.at(t)` (`src/core/asof.py`), which
  exposes results only for games with `result_available_utc < t` and masks
  all post-game columns in the schedule. Predicting a game = view at its
  tip-off (or at the market-price timestamp).
* `src/core/leakcheck.py::assert_no_lookahead` re-computes a feature after
  scrambling every post-`t` score, box score and DNP flag and fails if the
  feature changes. Tests prove it catches deliberately leaky features; every
  feature added in later phases gets a test through it.

## Data quality

`reports/data_quality.md` (+ `.json`, `data_quality_issues.csv`) is regenerated
by every build. Current snapshot (2020-21 → 2026-27 to Dec 2, 2026):

* every completed season has exactly the expected regular-season games
  (1,080 in 2020-21, 1,230 otherwise) — 82 (72) per team — plus 6 play-in
  games and 82–87 playoff games;
* 8,087 final + 915 scheduled games; 212,645 player rows (39,476 DNP);
* 6 completed games have no box score in the source (all 2020-21 play-in /
  late-season); flagged and kept with scores only;
* 94 games carry at least one soft flag (mostly team possession estimates
  differing by > 8, a few real blowouts, small minutes/points sum mismatches);
* cleaning: 33 placeholder player rows without an id dropped; 136 player rows
  with zero-filled stats set to "unknown".

Known source quirk: ESPN lists one 2020-21 Raptors "home" game in Toronto (they
played that season in Tampa); it is classified `neutral` and listed in the
report for review.

## Project layout

```
nba_model/
  config.yaml
  data/raw/            untouched downloads + manifest.jsonl (sha256, url, time)  [git-ignored]
  data/processed/      parquet tables + _build.json                              [git-ignored]
  reports/             data-quality report (committed)
  src/build.py         one-command rebuild
  src/core/            config, seasons, teams, polite HTTP, raw cache, as-of view, leak checker
  src/ingest/          schema, sdv (ESPN mirror), nba_stats (nba_api), tables, quality
  src/features/        (phase 3-4)
  src/model/           (phase 3)
  src/backtest/        (phase 5)
  src/live/            (phase 6)
  notebooks/           exploration only
  tests/               pytest (synthetic fixtures; no network)
```
