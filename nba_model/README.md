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
| 2 | Market prices: Kalshi (live + historical), sportsbook closing lines (SBR + Kaggle), matcher | **done** |
| 3 | Baseline rating model (opponent-adjusted ORtg/DRtg, HCA, margin → win prob) | **done** |
| 4 | Adjustments: rest/back-to-backs, travel, missing players; 4b: postseason, shooting luck, altitude | **done** |
| 5 | Backtest vs. market (log loss, calibration, CLV, ROI with bootstrap CI) | **done** |
| 4c | Player ratings from play-by-play (RAPM); team strength from who plays | **done** |
| 4d | Minutes model, scoring ratings for totals, shooting-luck adjustment in the ratings, totals drift | **done** |
| — | Final holdout run (`--stage backtest --final`, once) | **done** 2026-12-04 (311 games) |
| 6 | Daily paper-trading log (read-only): projected line-ups, live Kalshi quotes, SQLite log, settlement, running summary | **done** |
| 6b | Timing and execution study: the model against earlier prices (24 h / 6 h / 1 h), resting orders instead of paying the ask | **done** |

## Setup

```bash
cd nba_model
python -m pip install -r requirements-dev.txt     # pandas, numpy, pyarrow, pyyaml, requests, scipy, lxml, matplotlib, pytest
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
python -m src.build --stage markets                  # market prices only (Phase 2)
python -m src.build --stage markets --kalshi-budget-minutes 110   # stop after 110 min; re-run resumes
python -m src.build --stage markets --skip-kalshi-prices          # refresh market lists only
python -m src.build --stage markets --offline        # rebuild market tables from cache
python -m src.build --stage model                    # baseline ratings -> predictions + report (Phase 3)
python -m src.build --stage adjust                   # adjustments incl. player ratings (Phase 4/4c, ~40 s)
python -m src.build --stage backtest                 # backtest vs Kalshi + report (Phase 5, ~45 s; holdout not read)
python -m src.build --stage backtest --final         # ONCE, at the very end: also score the holdout season
python -m src.build --stage tune                     # grid-search rating hyperparameters (~5 min)
python -m src.build --stage tune_rapm                # coordinate search of player-rating settings (Phase 4c/4d, ~15 min)
python -m src.build --stage live_eval                # Phase 6: cost of projected line-ups, live thresholds (~25 min)
python -m src.live.daily                             # Phase 6: the daily paper-trading log (read-only)
python -m src.build --stage research                 # Phase 6b: earlier prices and resting orders (~8 min, offline)
```

`--stage all` (the default) runs ingest → process → report → markets → model → adjust → backtest
(never `--final`).
`tune`, `tune_rapm` and `live_eval` are run on their own; their results are copied into `config.yaml`.
`research` is run on its own and changes nothing in `config.yaml`.

Game data takes ~1 minute on first run (21 files, ~10 MB) and ~2 seconds
afterwards. Play-by-play adds 7 files (~125 MB); turning it into stints takes ~10 s per
season the first time and is cached per season after that (`data/processed/_cache/stints/`). The first Kalshi price backfill is ~6,700 requests at ≤1 request/s
(~2.5 h; run it in chunks with `--kalshi-budget-minutes`); afterwards only new
games are fetched (a few dozen requests a day). Market tables rebuild from cache
in ~1 minute. Raw downloads are cached in `data/raw/` and are never re-fetched for
completed seasons; files for the season in progress are refreshed when older
than `ingest.open_season_max_age_hours` (12 h).

Run tests with `pytest` (from `nba_model/`).

## Configuration (`config.yaml`)

| Key | Meaning |
|---|---|
| `seasons.first` / `seasons.last` | Inclusive season range. Default `2020-21` … `2026-27` (last 6 complete seasons + current). |
| `season_types` | Kept game types: `regular`, `play_in`, `playoff`. |
| `ingest.source` | `sdv` (default) or `nba_api`. |
| `ingest.sdv.files.play_by_play` | ESPN play-by-play file pattern (Phase 4c); remove the key to skip play-by-play. |
| `ingest.http.*` | Politeness: ≥1 s between requests per host, 4 retries with exponential backoff, honours `Retry-After`. |
| `asof.result_delay_hours` | A game's result is treated as public this many hours after tip-off (4). |
| `season_flags` | Bubble (2019-20 from 2020-07-30) and limited-fans (2020-21) definitions. |
| `quality.*` | Thresholds for the data-quality report. |
| `markets.vig_method` | Sportsbook margin removal: `multiplicative` (default), `power`, `additive`. |
| `markets.sbr.*` | Odds-archive URL and last covered season (`2022-23`). |
| `markets.kaggle.*` | Kaggle dataset ref, **pinned version** (4), CSV member, era start dates; `enabled: false` turns the source off. |
| `markets.kalshi.*` | API base, request spacing, series, snapshot times (24h/6h/1h/close), totals strike choice, ladder sd, fee parameters. |
| `model.splits` | Seasons by role: `burn_in` 2020-21, `tune` 2021-22 → 2023-24, `validate` 2024-25, `market_validate` 2025-26 (strategy settings), `holdout` 2026-27 (sealed). |
| `model.ratings.*` | Rating hyperparameters: `half_life_days` (decay), `prior_games` (preseason blend weight), `carryover`, the same three for pace, prior weights for the home edge / league average, first-season priors. |
| `model.win_prob.sigma_method` | `probit` (default) or `residual`: how σ in `Φ(margin/σ)` is fitted on the tune seasons. |
| `model.adjustments.order` | Order in which feature groups are tried: `rest`, `travel`, `player_ratings` (alone / blended with the team ratings), `player_totals` (Phase 4d; alone / blended), `players` (box / plus-minus / both variants), `postseason`, `shot_luck` (one / split offense-defense variants), `totals_drift` (Phase 4d), `altitude`, `scale`. |
| `model.adjustments.min_logloss_gain` / `min_total_rmse_gain` | A group is kept only if it improves both CV and validate log loss by ≥ 0.0005 (totals: both total RMSEs by ≥ 0.01). |
| `model.adjustments.schedule.*` | `rest_cap` (days of rest counted, 3), `travel_window_days` (a trip counts only if the previous game was this recent, 3). |
| `model.adjustments.shot_luck.*` | League 3P% / FT% used to measure shooting luck: season to date plus `prior_attempts` (2000) at last season's rate; first-season priors. |
| `model.adjustments.players.*` | Rotation threshold (12 expected min), half-lives for a player's share of games (60 d), minutes (30 d) and value (365 d), value shrinkage (300 prior minutes). |
| `model.adjustments.player_ratings.*` | Phase 4c RAPM: stint decay (`half_life_days`), `ridge` (in full games), box-score prior (`box_prior_scale`, `box_prior_minutes`, `box_half_life_days`), rotation cut, expected-minutes half-life, `replacement_rating` for uncovered minutes, usual-lineup share half-life. Phase 4d: `luck_weight` / `luck_weight_total` (share of 3P / FT shooting luck taken out of each stint's margin / total), `ridge_total` (scoring ratings), `half_life_total_days` (their own stint decay), `league_prior_attempts`, `minutes_model` (1 = expected minutes from the minutes model). |
| `model.adjustments.minutes.*` | Phase 4d minutes model: half-lives of the long / short minutes averages, start rate and team share; `usual_min_minutes` for "usual rotation player". |
| `model.adjustments.totals_drift.*` | Phase 4d recent totals bias: `half_life_days` (7), `prior_games` (20) of zero error it is shrunk toward. |
| `model.tuning.*` | Grids for `--stage tune`; `player_ratings_grid` for `--stage tune_rapm`. |
| `backtest.*` | Phase 5: decision snapshot (`t1h`), markets, contracts per bet, edge thresholds, quote filters (spread, age, price range), `min_bets` for choosing a threshold, bootstrap draws, seed. Phase 6 uses the same contracts, quote filters, fees and bootstrap. |
| `live.*` | Phase 6: log path and CSV export folder, `lookback` (line-up projection), the kept feature lists, `thresholds` per market (`null` = no bets), `decision_window_hours`, `settle_delay_minutes`, `predict_hours_ahead`, `max_data_lag_hours`. |

## Data sources

### Game data (Phase 1)

| Source | Used for | Notes |
|---|---|---|
| **sportsdataverse mirror of ESPN data** (default) — [sportsdataverse-data releases](https://github.com/sportsdataverse/sportsdataverse-data/releases) | schedule with tip-off times and venues, team box scores, player box scores incl. DNP rows + reasons; play-by-play (Phase 4c) | Per-season parquet files on GitHub, updated nightly. Open-source project; underlying data is ESPN's. Downloaded 4 files/season (play-by-play is ~20 MB/season). |
| **stats.nba.com via `nba_api`** (optional) | team & player game logs | `LeagueGameLog`, 2 calls per season × game type. **stats.nba.com blocks most cloud/datacenter IPs** (requests hang or return "Access Denied"), so run `python -m src.build --source nba_api` from a home connection. Dates only (no tip-off times), no venues, no DNP rows. |

Both sources are normalized to the same schema (`src/ingest/schema.py`), so
everything downstream is source-agnostic.

### Market prices (Phase 2)

| Source | Used for | Coverage | Notes |
|---|---|---|---|
| **Kalshi public market data** — `api.elections.kalshi.com/trade-api/v2` (no auth, GET only) | `KXNBAGAME` winner and `KXNBATOTAL` totals markets: inventory, 1-minute candlesticks (bid/ask/last/volume) | winner: 2024-25 playoffs (from Apr 15 2025), all of 2025-26, 2026-27 to date; totals: from Oct 21 2025 | Kalshi splits data at `GET /historical/cutoff`: markets settled before `market_settled_ts` are served by `/historical/markets…`, newer ones by `/markets` and `/series/{s}/markets/{t}/candlesticks`. We pull inventory from both tiers and fetch candles from the market's tier, falling back to the other one. ≤1 request/s with exponential backoff on 429. |
| **SportsbookReviewsOnline NBA odds archive** — `sportsbookreviewsonline.com/scoresoddsarchives/nba-odds-{season}/` | closing moneyline, opening/closing spread and total (consensus) | 2020-21 and 2021-22 full; **2022-23 only to Jan 16 2023; nothing later** | Static HTML, robots.txt allows it; one request per season, cached forever. |
| **Kaggle "NBA Betting Data"** by `cviaxmiwnptr` — [dataset page](https://www.kaggle.com/datasets/cviaxmiwnptr/nba-betting-data-october-2007-to-june-2024), CC0 | closing spread and total (+ moneyline before 2023) for the games after SBR ends | `espn` era Jan 17 2023 → Jun 22 2025; `sbr_median` era Oct 21 2025 → Jun 13 2026 (version 4); **no moneylines after Jan 2023** | Kaggle API, one zip download of a pinned version, cached forever. Needs a Kaggle API key (see below). |

**Filling the 2023–2025 gap: Kaggle.** SBR's archive stops on Jan 16, 2023, so
the games after that come from the Kaggle dataset (`src/ingest/kaggle_lines.py`).
On the 3,158 games both sources cover, Kaggle's spread, total and moneylines are
identical to our SBR download, so Kaggle's SBR-era rows are SBR's closing lines.
We keep our own SBR rows there and use Kaggle only for games SBR lacks. The
dataset says its later lines come from ESPN game pages (Jan 2023 → Jun 2025) and
from the median of the books on sportsbookreview.com (2025-26), with no
moneyline. They behave like closing lines: on the 1,377 games that also have
Kalshi prices, they're closest to Kalshi's price at tip-off (mean abs
difference 0.025, against 0.046 at 24 h before).

*Kaggle credentials.* The Kaggle API needs an account API key. In the cloud
environment, the key is a network secret that the proxy adds to requests for
`www.kaggle.com`. It isn't stored in the repository or in any environment
variable. Locally, set `KAGGLE_USERNAME`/`KAGGLE_KEY` or put `kaggle.json` in
`~/.kaggle/`. Without a key, the market stage logs a warning and runs without
this source.

**Kalshi snapshot method.** For each game we fetch one request per selected
market: 1-minute candles over `[tip − 24 h − 30 min, tip]`, where tip is the
scheduled tip-off from the games table. A candle ending at `e` covers
`(e − 60 s, e]`, and a snapshot at time `t` uses only candles with `e ≤ t`
(tested by scrambling later candles). Snapshots: `t24h`, `t6h`, `t1h`, `close`
(= tip-off; `p_home_last_close` is the last trade before tip-off). Selected
markets: the home team's winner market (YES on home; if absent, the away
market is inverted) and three totals strikes nearest centre −3/0/+3 points of
the ladder *as first listed* (later-added strikes are ignored, so the choice
never uses later information).

Notes: totals ladders are usually listed only ~22–23 h before tip-off (median
lead time in the regular season), so `total_line_t24h` is missing for most games.
That reflects when the market exists, not a data gap. The two
candlestick tiers use different field names (historical: `close`, `volume`,
`open_interest`; live: `close_dollars`, `volume_fp`, `open_interest_fp`), and the
parser accepts both.

**Implied probabilities.**
* Sportsbooks: American odds → raw probability (`+150` → 0.40, `−150` → 0.60).
  The two sides sum to 1 + overround (≈3.6% here). Default vig removal is
  **multiplicative**: `p_i / (p_home + p_away)`. `power` (find `k` with
  `p_home^k + p_away^k = 1`, which shifts more margin onto the longshot) and
  `additive` are implemented for comparison (`src/ingest/odds.py`).
* Kalshi: prices are probabilities already (contract pays $1). Implied
  probability = mid of best YES bid/ask; there's no vig, but **buying** YES costs
  the ask and buying NO costs `1 − bid`, plus fees.
* Totals: P(over k) at several strikes → line via `k + sd·Φ⁻¹(p)` (normal, sd 18),
  weighted by `p(1−p)`.
* Spread-only sportsbook lines (Kaggle `espn` / `sbr_median` eras): `p_home =
  Φ(−spread_home / σ)`. σ is fitted by least squares to the no-vig moneyline
  probability on the 19,807 dataset games that have both (2007-08 → Jan 2023):
  **σ = 11.55 pts**, RMSE 0.021. This fit uses prices only, never results, and only
  games from before the rows it's applied to. On the SBR seasons the
  spread-implied probability scores the same log loss as the moneyline (0.618 for both),
  so little is lost. `p_home_book` = no-vig moneyline where there is one, else the
  spread-implied probability.

**Kalshi fees** (used by the Phase 5 backtest): NBA series use fee type
`quadratic_with_maker_fees`: taker fee = `0.07 × contracts × P × (1 − P)` rounded
up to the cent; makers pay 0.25× that. The 0.07 coefficient is **verified** against
the worked example in Kalshi's fee-rounding docs (docs.kalshi.com, "Fee Rounding"): a
1-contract buy at $0.055 has a model fee of $0.00363825 = 0.07 × 0.055 × 0.945.
Current rounding is up to $0.000001 per trade, with balances rounded to $0.0001 for
direct members and $0.01 for accounts through a broker (FCM). The backtest rounds each 100-contract
order's fee up to the cent, which is slightly conservative. The values are in config (`markets.kalshi.fees`).

**Matcher** (`src/ingest/match.py`). Rows carry an ET date + home/away tricodes
and are matched to `games` exactly, then with home/away swapped, then ±1 day.
Unmatched rows go to `reports/market_unmatched.csv` with a reason
(`non_nba_team`, `before_season_start` = preseason, `void_market` =
postponed, `outside_range`, `no_game_found`, `duplicate_of_game`).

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

**Market tables** (Phase 2):

* **`market_lines`** — sportsbook closing lines, one row per matched game:
  `source` (`sbr` / `kaggle`), `era` (`sbr` / `espn` / `sbr_median`), `game_id`,
  `match_type`, `ml_home/ml_away`, `spread_open_home/spread_close_home` (negative =
  home favoured; open only from SBR), `total_open/total_close`,
  `p_home_raw/p_away_raw`, `overround`, `p_home_novig/p_away_novig` (moneyline
  only), `p_home_spread`, `p_home_book` + `p_home_book_method`, `spread_sigma`,
  `score_agrees`, `ml_spread_conflict`.
* **`kalshi_markets`** — every winner/totals market seen: ticker, event, tier,
  `yes_team` / `strike`, created/open/close times, status, result, `void`,
  lifetime volume, `game_id` + `match_type`.
* **`kalshi_snapshots`** — long: selected market × snapshot with `target_utc`,
  `obs_utc` (candle used), `yes_bid`, `yes_ask`, `mid`, `last_price`,
  `last_trade_utc`, `open_interest`, `volume_24h_pre_tip`.
* **`kalshi_game_prices`** — wide, one row per game: `p_home_mid_{s}`,
  `home_bid_{s}`, `home_ask_{s}`, `p_home_last_{s}`, `winner_age_min_{s}`,
  `total_line_{s}`, `total_strikes_{s}` for s in t24h/t6h/t1h/close, and 24 h volumes.

**`stints`** (Phase 4c, from play-by-play; `src/ingest/pbp.py`) — one row per stretch with the
same ten players on the court: `game_id`, `period`, `start_s`/`end_s`/`seconds` (game clock),
`home_pts`, `away_pts`, home players `h1`–`h5`, away players `a1`–`a5` (ESPN athlete ids, as in
`player_games`), and (Phase 4d) each side's 3-point and free-throw attempts and makes `h_fg3a` … `a_ftm`. ESPN logs substitutions but not who starts a period, so period 1 uses the box-score
starters and later periods are inferred from who appears in the period before being subbed in
(technical fouls and coach's challenges ignored), topped up from the previous period's lineup.
Events are ordered by the game clock (ESPN's sequence numbers are not always chronological). A period
whose lineup can't be tracked is dropped. **`stints_qa`**: per game, the share of game time with a
valid 5-on-5 lineup and the mean gap between each player's stint minutes and his box-score minutes.
On 2020-21 → 2026-27 (8,086 games, 490k stints): 99.86% of game time is covered, the median
minutes gap is 0.25 min, and in full games the stint points reproduce the final score in 99.8%.
Shot counts: free-throw attempts match the box score in 99%+ of fully tracked games. ESPN fills
`points_attempted` only from 2024-25 on (3PA then match in 98%). Earlier, made threes are exact
(3 points scored) and missed ones are read from the text ("26-foot") or the shot location, which
puts a game's 3PA within 2 of the box score in 85–94% of games. From 2025-26 the box score books
end-of-quarter heaves as team attempts, so the play-by-play has about one more 3PA per game than
the players' rows.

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
* Ratings (`src/features/ratings.py`) replay results in the order they became
  public, so a prediction made at tip-off uses only results with
  `result_available_utc < tipoff_utc`. Tests check this four ways:
  * `ratings_asof` passes the leak checker;
  * the bulk predictions don't change when later results are scrambled;
  * a game's own result never affects its prediction;
  * an afternoon result does feed that evening's games.
* Schedule features (rest, back-to-backs, travel, time zones) read only the
  schedule (dates, teams, venues), which is known in advance; they pass the
  leak checker on an as-of view.
* Missing-player features learn each player's minutes, share of games and value
  from player rows of games public before tip-off. The one same-game input is
  **who appears**. In backtests it is taken from who actually played, as a
  stand-in for the pre-game injury report; it is passed in separately and is the
  documented exception. A test scrambles everything after tip-off (including the
  game's own box score) and checks that the features don't change.
* Shooting-luck features replay a second rating engine on luck-adjusted points.
  A game's luck uses league shooting rates from results public no later than its
  own, and the engine reads a result only once it is public. A test scrambles every
  score and box score from a cut-off on and checks that earlier features don't
  change. The postseason and altitude flags come from the schedule.
* Player ratings (Phase 4c) are re-solved before every tip-off from the stints of games
  whose result was public by then; expected minutes, usual lineups and the box-score prior
  read player rows of those games only. The same-game input is again **who appears**. A test
  scrambles every stint (scores and lineups), minute and box score from a cut-off on and
  checks that all earlier features are unchanged (and later ones do change); the tuning stage
  never computes seasons after the last tune season, and a test checks that scrambling a later
  season leaves its score unchanged.
* Phase 4d: the league 3P% / FT% used for the luck adjustment of a game's stints come from games
  whose results were public no later than its own (a test scrambles later shooting). The minutes
  model's inputs come from earlier games plus who appears today (a test scrambles later minutes and
  starts); its coefficients are fitted on the tune seasons only. The recent totals bias reads final
  scores of regular-season games public before tip-off, never the `total` outcome column the model
  is fitted on (tests scramble later scores and playoff scores).
* Holdout seasons are predicted but never evaluated. A test changes every
  holdout outcome and checks that σ, the tuning result and the report are
  unchanged. Phase 4 blanks holdout outcomes before any fitting, and a test checks
  that the selected adjustments, their coefficients and the report are unchanged
  when holdout outcomes (and holdout play-by-play) change.
* The Phase 5 backtest is walk-forward: each season's adjustment coefficients and σ
  are refitted on earlier seasons only. A test changes one season's outcomes and checks
  that its own predictions don't move but the next season's do. Another changes every
  holdout outcome and checks that the whole backtest report and bet list are
  identical. Only `--stage backtest --final` scores the holdout.
* Phase 6 (live): the one same-game input, **who appears**, is no longer taken from who played. It is
  projected from the team's last game public before tip-off (tests scramble the game's own and later
  player rows, and delay a result past the next tip-off). Every run first cuts the data to what was
  public at its as-of time (`as_of`). A test swaps the scores of every later game and checks that the
  live predictions are identical. A decision is written once, at the first run inside the window, and is
  never changed; its closing price comes from candles ending at or before tip-off.
* Phase 6b (timing study): a decision `h` hours before tip-off uses only results public `h` hours before
  it. Every publication time is pushed back by `h` and the live model is run as usual. A test scrambles
  every score, player row, box score and stint published after that point and checks that the
  prediction is unchanged (and that later games' predictions do change). A simulated resting order
  can only be filled by candles that end after the decision and at or before tip-off.

## Baseline rating model (Phase 3)

**Ratings** (`src/features/ratings.py`). For every team-game,
`100 · pts / possessions = μ + η·s + o_team − d_opponent + noise`:
* `s` = +1 home, −1 away, 0 neutral;
* `o` and `d` are opponent-adjusted offensive and defensive ratings per 100
  possessions;
* μ is the league average and 2η the home edge.

The coefficients are estimated by weighted least squares over the current
season's games public before `t`:
* **decay:** a game's weight halves every `half_life_days`;
* **preseason blend:** a ridge prior centred on `carryover` × last season's
  final rating (i.e. regressed toward the league average), worth `prior_games`
  games. It dominates early in the season and fades as games accumulate.

Pace (possessions per 48) is an additive model, `μ_p + p_home + p_away`, built
the same way. The running sums of the normal equations are updated as each
result becomes public, so all ~9,000 pre-game predictions take under a second.

**Predictions** (points):
* `possessions = pace × mean game minutes / 48`, so expected overtime is included;
* `rating_diff = ((o_H − d_A) − (o_A − d_H)) · possessions / 100`;
* `hca = 2η · possessions / 100`. It is **estimated as of each game**, not
  hard-coded, with last season's value as a prior;
* `margin = rating_diff + hca`;
* `total = (2μ + o_H + o_A − d_A − d_H) · possessions / 100`;
* `P(home win) = Φ(margin / σ)`, with σ fitted on the tune seasons. The probit
  fit, σ = 12.04, beat the residual RMS fit (13.86) on tune-season log loss.

**Tuning** (`--stage tune`, `reports/rating_tuning.md`). A grid search on the
tune seasons only. Margin RMSE forms a smooth bowl with its minimum at half-life
60 days, blend 10 games and carryover 0.7. For pace, totals favour a fast-moving
estimate: half-life 14 days and blend 1 game.

**Results** (`reports/baseline_model.md`; tune 2021-22 → 2023-24, validate 2024-25):

| split | games | margin MAE | log loss | Brier | accuracy | total MAE | book log loss | book margin MAE | book total MAE |
|---|---|---|---|---|---|---|---|---|---|
| tune | 3,962 | 10.87 | 0.6319 | 0.2209 | 65.0% | 14.67 | 0.6060 | 10.39 | 14.15 |
| validate | 1,321 | 11.14 | 0.6090 | 0.2111 | 65.7% | 14.53 | 0.5856 | 10.64 | 14.14 |

"Book" means the sportsbook closing lines on the same games. The baseline is
well calibrated on validation. Its home edge, averaged over 2021-22 → 2024-25, was
1.5 / 2.6 / 2.2 / 1.9 pts against actual home margins of 1.9 / 2.6 / 2.3 / 1.9.
2021-22 starts from the low home edge of 2020-21, a season with limited fans, and
catches up during the season.

Two weaknesses remain:
* **The ratings are slightly under-confident:** the OLS slope of the actual on the
  predicted margin is 1.05 on tune and 1.15 on validate.
* **There's a clear gap to the closing line,** about 0.025 log loss.

Phase 4's adjustments (rest, travel and especially missing players) target that
gap (see below). The holdout seasons are not evaluated yet.

**`predictions_baseline`** (`data/processed/`): one row per game, pre-game only
(no outcomes): `split`, team `off/def` ratings, `league_eff`, `hca_eff`,
`pace_hat`, `poss_hat`, `rating_diff_pts`, `hca_pts`, `pred_margin`,
`pred_total`, `p_home_win`, `sigma`, and games played by each team this season.

## Adjustments (Phase 4 and 4b)

*Phase 4c added the `player_ratings` group, which replaced the missing-player margin features; Phase 4d
added scoring ratings for totals, which replaced the missing-player totals features; see
[Phase 4d](#minutes-scoring-ratings-and-shooting-luck-phase-4d) for the current selection. This section
records Phase 4 and 4b as they were run.*

Feature groups are added **one at a time** on top of the baseline. Each is kept
only if it improves out-of-sample error. Phase 4 tried rest, travel and missing
players; Phase 4b added postseason, shooting luck and altitude. Code:
`src/features/schedule.py`, `src/features/players.py`, `src/features/shot_luck.py`,
`src/model/adjusted.py`; venues and elevations in `src/core/venues.py`.

**Features** (per team, then home − away for margin and home + away for totals):
* **Rest:** days since the last game (capped at 3), back-to-back flags for each
  side (a road back-to-back is the away flag), three games in four nights.
* **Travel:** km flown since the last game and time zones crossed east or west
  (DST-aware). These count only if the previous game was within 3 days. Venues come
  from a 38-city table covering every home arena plus the neutral and temporary
  sites in the data (Las Vegas, Mexico City, Paris, London, Berlin, Austin, Tampa, …).
* **Missing players:** for each rotation player (≥ 12 expected minutes),
  `d = share of the team's recent games − appears today`. Then
  `miss_min = Σ d · expected minutes` and `miss_value = Σ d · minutes · value per minute`.
  Value comes from earlier games only and is shrunk toward average:
  * `box`: Hollinger Game Score per minute minus the league rate;
  * `pm`: plus-minus minus the team's margin × minutes/48 (on-court impact relative
    to the team).

  Only the *change* from the usual lineup counts, because the team rating already
  reflects the lineups it was estimated on. A long absence fades out as the share
  decays, and a returning star counts negative.
  **Availability is inferred from who actually played** (see No-lookahead);
  live use (Phase 6) will need pre-game injury reports.
* **Postseason (4b):** a playoff or play-in flag, for margin (extra home edge) and totals.
  The ratings are built on regular-season play, and on the tune seasons playoff
  totals came in 7.6 pts under the prediction.
* **Shooting luck (4b):** `luck = 3·(3PM − 3PA·league 3P%) + (FTM − FTA·league FT%)`
  per team-game. A second rating engine is replayed on `points − luck`, and the
  features are how much that moves each prediction: the rating-difference part of
  the margin (excluding home edge, since teams really do shoot better at home), split
  into offense and defense, and the total. The fitted coefficient says how much of the
  correction to trust. The split variant lets 3-point shooting be partly skill on
  offense and mostly luck on defense.
* **Altitude (4b):** the home team plays in its own arena above 1,000 m (Denver,
  Salt Lake City). Neutral games in Mexico City don't count.

**Method.**
* **Fit:** OLS with no intercept of the baseline's margin (or total) error on the
  features, on the tune seasons. Then `P(home win) = Φ(adjusted margin / σ)`, with σ
  refitted by probit on the tune seasons (12.44).
* **Scoring:** each candidate is scored by leave-one-season-out CV within the tune
  seasons and on the validate season (fitted on all tune seasons).
* **Selection:** a group's margin part is kept only if **both** CV and validate log
  loss improve by ≥ 0.0005; its totals part only if both total RMSEs improve by ≥ 0.01.
  For players and shooting luck, the variant with the best CV log loss is the candidate.

**Steps** (`reports/adjustments.md`):

| step | CV log loss | validate log loss | CV total RMSE | validate total RMSE | result |
|---|---|---|---|---|---|
| baseline | 0.6320 | 0.6090 | 18.55 | 18.22 | |
| + rest | 0.6292 | 0.6044 | 18.54 | 18.27 | margin kept; totals not |
| + travel | 0.6295 | 0.6044 | 18.55 | 18.22 | dropped (CV worse) |
| + players (box only) | 0.6185 | 0.5961 | 18.51 | 18.17 | |
| + players (plus-minus only) | 0.6202 | 0.5970 | 18.58 | 18.24 | |
| + players (both) | 0.6177 | 0.5950 | 18.51 | 18.15 | **kept**, margin and totals |
| + postseason (4b) | 0.6178 | 0.5955 | 18.39 | 18.09 | **totals kept**; margin part dropped (worse) |
| + shooting luck, one coefficient (4b) | 0.6177 | 0.5947 | 18.38 | 18.08 | |
| + shooting luck, offense/defense (4b) | 0.6175 | 0.5941 | 18.38 | 18.08 | dropped: CV gain 0.0003 < 0.0005; totals gain 0.0095 < 0.01 |
| + altitude (4b) | 0.6177 | 0.5956 | 18.39 | 18.09 | dropped (validate worse) |
| + scale (rating_diff) | 0.6176 | 0.5950 | 18.39 | 18.09 | dropped (gain < threshold) |

**Coefficients** (tune seasons; points per unit of the feature; SE in brackets):
* **Rest (margin):** home back-to-back −1.76 (0.76), away back-to-back +1.41 (0.71),
  rest-day difference +0.28 (0.35).
* **Players (margin):** `miss_box_diff` −0.27 (0.05), `miss_pm_diff` −0.23 (0.11),
  `miss_min_diff` −0.036 (0.006) per missing minute.
* **Players (total):** `miss_box_sum` −0.38 (0.07), `miss_pm_sum` +0.06 (0.14),
  `miss_min_sum` +0.017 (0.007).
* **Postseason (total):** −8.1 (1.1) points.

Missing value lowers the team's margin. Missing scorers lower the total.

**Phase 4b findings.**
* **Shooting luck is mostly already averaged out** by the 60-day rating window.
  The fit trusts little of the correction for margin, more for totals. It helps on
  validate (−0.0009 log loss) but not enough in CV, so it is left out under the
  rule set in advance.
* **Altitude:** Denver and Utah's home edge isn't reliably bigger than the league's
  on these seasons.
* **Totals bias:** the remaining totals error is a regular-season bias. Totals come
  in about 1.5 pts above the prediction on tune and 1.1 on validate, probably because league
  scoring rises during the season faster than the league average in the ratings
  adapts. This is a rating-hyperparameter question (`league_prior_games`), not a
  feature.

**Results** (vs Phase 3 baseline, same games):

| split | model | log loss | Brier | accuracy | margin MAE | margin slope | total MAE | book log loss | book margin MAE | book total MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| tune | baseline | 0.6319 | 0.2209 | 65.0% | 10.87 | 1.05 | 14.67 | 0.6060 | 10.39 | 14.15 |
| tune | adjusted | 0.6166 | 0.2140 | 65.9% | 10.62 | 1.00 | 14.50 | 0.6060 | 10.39 | 14.15 |
| validate | baseline | 0.6090 | 0.2111 | 65.7% | 11.14 | 1.15 | 14.53 | 0.5856 | 10.64 | 14.14 |
| validate | adjusted | 0.5950 | 0.2048 | 67.4% | 10.87 | 1.11 | 14.45 | 0.5856 | 10.64 | 14.14 |

On validation, the gap to the closing line falls from 0.023 to 0.009 in log loss.
Missing players account for most of the gain. The overfitting gap is small:
in-sample 0.6166 vs CV 0.6177 on tune.

**Settings sensitivity.** The player hyperparameters were varied on tune-season
CV only: half-lives 30–120 d, rotation 8–18 min, shrinkage 100–1000 min. CV log
loss stayed within 0.6172–0.6177, so the defaults were kept and validate was not used
to choose them.

**Caveat:** the closing line has access to the injury report at tip-off, and so
does this backtest (through actual appearances). A live model only sees the
report as of the time it prices, so Phase 6 results may be weaker.

**`predictions_adjusted`** (`data/processed/`): one row per game, pre-game only
(no outcomes): `split`, the candidate features (`*_home`, `*_away`, `*_diff`,
`*_sum`, `n_missing_*`, `postseason`, `altitude_home`, `luck_*_shift`), `players_known`, the baseline predictions
(`base_pred_margin`, `base_pred_total`, `base_p_home_win`, `base_rating_diff_pts`),
the adjustments `adj_margin` / `adj_total`, and the adjusted `pred_margin`,
`pred_total`, `p_home_win` and `sigma`.

## Player ratings from play-by-play (Phase 4c)

Code: `src/ingest/pbp.py` (stints), `src/features/player_ratings.py` (ratings, team strength,
tuning), group `player_ratings` in `src/model/adjusted.py`. Tuning report:
`reports/tuning_player_ratings.md`.

**Ratings (RAPM).** Every stint is one observation:
`home pts − away pts ≈ (seconds/2880) · (home edge + Σ home player ratings − Σ away player ratings)`,
weighted by its length (a full game = 1). A player's rating is his margin per 48 minutes relative to
an average player. The fit is ridge regression: each player is pulled toward a **box-score prior**
(0.5 × his Game Score value per 48 minutes, shrunk toward average by 250 minutes) with a weight of 25
full games. Older stints count half after 365 days, so last season still counts. The ratings are
re-solved before every tip-off from games already public (~30 s for all seven seasons).

**Team strength from who plays.** Each player who appears and is expected to play ≥ 14 minutes
(decayed average when playing) contributes `rating × expected minutes`. Minutes are scaled to the
team's 240, and minutes nobody known covers (depleted rosters, call-ups, debuts) are played at a
replacement rating of −3. `rapm_diff` = home − away strength. Players expected under 14 minutes
are left out because they mostly appear in blowouts, so counting them would leak the result. The
tuning agrees: counting everyone who appears does worse, not better. The same formula over the team's
usual lineup gives `rapm_usual_diff`; the difference, `rapm_avail_diff`, is the part that comes
from who is in or out today.

**Tuning** (tune seasons only, `--stage tune_rapm`): coordinate search over half-life, ridge,
rotation cut, replacement rating and the box-score prior. The criterion is leave-one-season-out
RMSE of `margin ~ baseline margin + rapm_diff + home site`; seasons after 2023-24 are never computed.

Tuning criterion (lower is better): the Phase 3 baseline alone scores 13.86. Adding RAPM with
the first settings tried (730-day half-life, ridge 12, no box prior, games with too few known
minutes left blank) gives 13.51. Covering missing minutes at replacement level gives 13.50, the
box-score prior 13.48, and the final settings 13.47. The top settings differ by under 0.01, so
the results are not sensitive to them.

**Selection** (`reports/adjustments.md`; same rules as Phase 4, `player_ratings` tried after travel):

| step | CV log loss | validate log loss | CV / validate total RMSE | result |
|---|---|---|---|---|
| baseline | 0.6320 | 0.6090 | 18.55 / 18.22 | |
| + rest | 0.6292 | 0.6044 | 18.54 / 18.27 | margin kept |
| + travel | 0.6295 | 0.6044 | 18.55 / 18.22 | dropped |
| + player ratings, added to the baseline | 0.6175 | 0.5954 | — | |
| + player ratings, blended with the team ratings | 0.6108 | 0.5931 | — | **kept** |
| + missing players (box) | 0.6107 | 0.5932 | 18.51 / 18.17 | margin dropped (validate worse); **totals kept** |
| + postseason | 0.6108 | 0.5934 | 18.39 / 18.09 | **totals kept** |
| + shooting luck | 0.6107 | 0.5918 | 18.38 / 18.08 | dropped (CV gain < 0.0005) |
| + altitude, + scale | 0.6109, 0.6108 | 0.5934, 0.5931 | — | dropped |

* **Coefficients:** `rapm_diff` 0.62 (0.04) and `rating_diff_pts` −0.65 (0.06). The margin is
  therefore about 0.35 × the team-rating difference + 0.62 × the player-rating difference + home
  edge + rest. The players carry most of the weight.
* **Missing players.** The player ratings already price who is out, so the Phase 4 missing-player
  margin features no longer add anything. Their totals part (missing scorers lower the total) stays.

**Results** (Phase 4b model → Phase 4c model):

| | log loss | margin RMSE | total RMSE |
|---|---|---|---|
| tune, leave-one-season-out CV | 0.6177 → **0.6108** | 13.56 → 13.45 | 18.39 → 18.39 |
| validate 2024-25 | 0.5950 → **0.5931** | 14.03 → 13.97 | 18.09 → 18.09 |
| 2025-26, walk-forward (log loss on the 1,308 Kalshi-priced games) | 0.5878 → **0.5855** | 14.32 → 14.22 | — |

On 2025-26 the paired difference is −0.0023 ± 0.0023 (2024-25: −0.0020 ± 0.0026). The validate gap
to the sportsbook close falls from 0.009 to 0.0075. Against Kalshi on 2025-26 the model now beats
the price 24 hours out (0.5872) but still trails it at 6h (0.5808), 1h (0.5771) and close (0.5766),
and trails the sportsbook close (0.5786).

* **Still no information beyond the price.** Model coefficient given the 1h price: 0.03 ± 0.24
  (given the close: −0.05 ± 0.25).
* **No strategy.** With the 4c model, the threshold rule fixed in Phase 5 (best ROI on 2025-26
  with ≥ 100 bets, only if positive) chooses **no bets** for winners and totals. Every threshold with
  ≥ 100 bets loses (winners at edge ≥ 0: 967 bets, −3.9%, 95% CI −10.6% … +2.6%, net CLV −1.5c;
  totals: 1,035 bets, −6.4%). The half-season check again turns the best in-sample threshold into a
  loss out of sample (winners +3.9% → −12.0%; totals +37.7% → −17.8%).
* **Late moves.** The availability part now includes the player ratings' who-is-in-or-out term
  (`rapm_avail_diff`). The 1h→close move tracks it at 0.12 ± 0.01 per unit of probability, the
  same lookahead signal as in Phase 5. In quiet games (392) the market drifts toward the model by
  0.036 ± 0.012 per unit of disagreement (Phase 5: 0.02 ± 0.01): real, but far below the cost of
  trading.

**Compressed probabilities: checked, not worth fixing.** Out of sample the margin is still
stretched (slope 1.07 on 2024-25, 1.11 on 2025-26). But σ compensates: the best possible stretch
of `margin/σ`, chosen with hindsight on each season itself, would lower log loss by only 0.0001
(2024-25) and 0.0004 (2025-26), and the in-season slope varies across tune seasons (0.86 to 1.06).
No fix was added. The model's bets lean to underdogs because it disagrees with the market, not
because of the scale.

## Minutes, scoring ratings and shooting luck (Phase 4d)

Code: `src/features/minutes.py` (minutes model), `src/features/player_ratings.py` (luck adjustment,
scoring ratings), `src/features/drift.py` (recent totals bias), groups `player_totals` and
`totals_drift` in `src/model/adjusted.py`. All choices were made on the tune and validate seasons.

**Shooting luck in the player ratings** (`luck_weight`). The parser now counts each side's 3-point and
free-throw attempts and makes per stint. A side's luck is `3 × (3PM − 3PA × league 3P%) + (FTM − FTA ×
league FT%)`, with league rates from games already public. A stint's margin is reduced by `luck_weight ×
(home luck − away luck)` before the ratings are fitted. Tuning criterion (lower is better; Phase 4c: 13.473):
weight 0 → 13.473, 0.25 → 13.460, **0.5 → 13.456**, 0.75 → 13.462, 1 → 13.480. Taking out half of the
luck works best; some of the 3-point "luck" is skill (good shooters, open looks).

**Scoring ratings for totals** (`rapm_total_sum`). A second ridge fit on the same stints: the stint's
total points per 48 minutes on all ten players (+1 each) plus a league level. A player's scoring
rating is the points per 48 he adds to the game total, offense and defense together. That is the
sum of the usual offensive / defensive split (the margin ratings are their difference). The ratings
are per 48 minutes, not per 100 possessions, so a fast team's players carry its pace. Team scoring
uses the same 240-minute formula as the margin ratings (uncovered minutes at 0); `rapm_total_sum` = home + away.
Its own settings are tuned on the baseline's total error, with the recent totals bias as a control,
so the league level does not swamp the team part across seasons:

| setting | values tried | chosen | tune CV total RMSE |
|---|---|---|---|
| luck taken out of the totals (`luck_weight_total`) | 0, 0.25, 0.5, 0.75, 1 | **1** | 18.39 (0) → 18.18 |
| half-life (`half_life_total_days`) | 45, 60, 90, 120, 240, 730 | **90 days** | 18.35 (730), 18.19 (45) → 18.18 |
| ridge (`ridge_total`) | 3, 5, 10, 25, 50 (1 and 2 checked by hand: 18.20, 18.18) | **3** | 18.32 (50) → 18.18 |

Recent drift alone scores 18.40 on the same criterion. Scoring levels move faster than team quality,
so the scoring ratings forget faster (90 days vs 730), and shooting luck is pure noise for totals.

**Minutes model** (`minutes_model`, not used). A linear model of a player's minutes from his long and short
averages, last game, start rate, games missed (players coming back play less), first game for a new
team, and minutes of usual rotation players not appearing today, which go mostly to bench players
(coefficients fitted on the tune seasons). It predicts minutes better than the decayed average:

| mean absolute error, minutes | all player-games | returning from an absence |
|---|---|---|
| decayed average (Phase 4c), 2024-25 | 5.10 | 5.38 |
| minutes model, 2024-25 | **4.72** | **4.91** |

It does **not** improve the team strength: margin criterion 13.490 vs 13.456 at the same settings, and
the best of seven rotation-cut / replacement variants is 13.473. Better minutes for every player
who plays do not make a better rating of the team. The decayed average of minutes **when playing**
already weights players the right way, and the replacement fill covers the missing minutes. It
stays in the code, switched off.

**Totals drift** (`total_bias_recent`, not kept). The decayed recent error of the baseline's total
(7-day half-life, shrunk by 20 games of zero error; regular season only). It fixes the in-season
swings on the tune seasons (CV total RMSE 18.55 → 18.40) but not 2024-25 (18.22 → 18.21, short of the
0.01 rule). The scoring ratings, with their 90-day memory, now carry part of that level shift.

**Selection** (`reports/adjustments.md`; `totals_drift` tried before the player groups so the
level correction is judged first):

| step | CV log loss | validate log loss | CV / validate total RMSE | result |
|---|---|---|---|---|
| baseline | 0.6320 | 0.6090 | 18.55 / 18.22 | |
| + rest | 0.6292 | 0.6044 | 18.54 / 18.27 | margin kept |
| + totals drift | — | — | 18.40 / 18.21 | dropped (validate gain < 0.01) |
| + player ratings, blended | 0.6101 | 0.5924 | — | **kept** |
| + scoring ratings, added | — | — | 18.50 / 18.15 | variant not chosen |
| + scoring ratings, blended with the team ratings' total | — | — | 18.31 / 17.94 | **totals kept** |
| + missing players (box) | 0.6098 | 0.5925 | 18.32 / 17.93 | dropped |
| + postseason | 0.6102 | 0.5927 | 18.17 / 17.90 | **totals kept** |
| + shooting luck (team level), altitude, scale | | | | dropped |

* **Coefficients:** margin `rapm_diff` 0.66 (0.04), `rating_diff_pts` −0.58 (0.06). Totals:
  `rapm_total_sum` 0.64 (0.06), the team ratings' part of the total −0.60 (0.06), so the total's
  team part is now mostly the players'; postseason −8.3.
* The missing-player totals features (kept in 4c) are no longer needed: the scoring ratings of
  who plays already price missing scorers.

**Results** (Phase 4c model → Phase 4d model):

| | log loss | margin RMSE | total RMSE |
|---|---|---|---|
| tune, leave-one-season-out CV | 0.6108 → **0.6101** | 13.45 → 13.44 | 18.39 → **18.17** |
| validate 2024-25 | 0.5931 → **0.5924** | 13.97 → 13.94 | 18.09 → **17.90** |
| 2025-26, walk-forward | 0.5855 → **0.5826** (1,308 Kalshi-priced games) | 14.22 → 14.14 | 18.66 → **18.48** |

On 2025-26 against the market (`reports/backtest.md`):

* **Winners.** Model 0.5826 vs Kalshi 24h 0.5872, 6h 0.5808, 1h 0.5771, close 0.5766; sportsbook
  close 0.5786. The gap to the 1h price narrows from 0.0084 to 0.0055. Information test (model given
  the 1h price): 0.24 ± 0.22, up from 0.03 ± 0.24 but still not significant.
* **Totals.** Mean absolute error: model 14.72 (4c: 14.81), Kalshi 1h 14.50, sportsbook close 14.50.
* **Threshold rule** (fixed in Phase 5): it now picks thresholds. Winners: edge ≥ 0.075, 140 bets,
  ROI +0.5% (95% CI −21% … +21%), closing-line value after fees −0.9c per contract. Totals: edge ≥
  0.075, 313 bets, +8.0% (−3.6% … +19.6%), CLV after fees −1.6c. Neither interval excludes zero, and
  the prices did not move toward the bets by more than the fee. The half-season check still turns
  every in-sample best into a loss on the other half: winners +0.3% → −6.1% and +10.9% → −9.6%;
  totals no bets, and +43% → −17%.
* **Late moves.** The 1h→close move tracks the who-is-in-or-out part at 0.118 ± 0.008, unchanged.
  In quiet games (382) the market drifts toward the model by 0.042 ± 0.012 per unit of disagreement
  (4c: 0.036).

## Backtest against the market (Phase 5)

Code: `src/backtest/strategy.py` (bets, fees, CLV, ROI interval), `src/backtest/backtest.py`
(walk-forward predictions, comparisons, tests), `src/backtest/report.py` (report and charts).
Report: `reports/backtest.md`, with charts in `reports/figures/`. **Research only: paper bets
computed from stored prices. Nothing places orders.**

**Season roles.** Kalshi's NBA game markets start in April 2025, so only 86 Kalshi-priced
games fall before 2025-26. 2025-26 (1,322 games) is therefore **market_validate**, where
strategy settings are chosen, and 2026-27 is the sealed **holdout**. The model itself is
still fitted on 2021-22 → 2023-24, with its choices made on 2024-25.

**Method.**
* **Walk-forward predictions:** for 2025-26, the adjustment coefficients and σ are refitted
  on 2021-22 → 2024-25.
* **Decision snapshot:** the price 1h before tip-off. YES (home / over) is bought at the ask,
  NO (away / under) at `1 − bid`, plus the taker fee. A quote is used only if it is two-sided,
  at most 5c wide, at most 30 min old and priced 0.05–0.95.
* **Edge:** model probability − price − fee per contract. One bet per game per market
  (winner; totals ladder, three strikes near the line), on the side or strike with the
  largest edge, if the edge is at least the threshold. 100 contracts per bet.
* **Totals probability:** `P(total > k)` uses a normal distribution with the model's total
  and the training RMSE.
* **CLV:** closing mid − price paid. It equals the market's move toward the bet minus the
  half-spread; net CLV also subtracts the fee.
* **ROI:** profit / stake, with a 95% interval from resampling bets (10,000 draws).
* **Threshold rule:** the best ROI on 2025-26 with at least 100 bets, and only if that ROI is
  positive. A half-season check chooses on one half and scores the other.

**Results, 2025-26, Phase 5 model** (before Phase 4c; the current numbers are in the Phase 4d
section and `reports/backtest.md`):

| home win, 1,308 games | log loss | Brier |
|---|---|---|
| model | 0.5878 | 0.2018 |
| Kalshi 24h before | 0.5872 | 0.2019 |
| Kalshi 6h before | 0.5808 | 0.1992 |
| Kalshi 1h before | 0.5771 | 0.1978 |
| Kalshi close | 0.5766 | 0.1975 |
| sportsbook close | 0.5786 | — |

* **The market is better than the model at every snapshot from 6h out.** Kalshi 24h before
  tip-off is about as good as the model, even though the model is given actual availability
  (see below).
* **The model adds no information to the price.** In a logistic regression of the result on
  logit(1h price) and logit(model), the model's coefficient is 0.006 ± 0.22 (p = 0.98); with
  the closing price it is −0.05 ± 0.23.
* **Calibration:** both are well calibrated, but the model's probabilities are compressed
  (margin slope 1.14). In the chart the model is less extreme than the market at both ends, and
  70% of its winner bets (edge ≥ 0) are on the side priced under 0.5.
* **Totals:** MAE of the line is 14.81 for the model, 14.50 for Kalshi at 1h and 14.50 for the
  sportsbook close. Ladder log loss is 0.692 for the model vs 0.679 for Kalshi.

| strategy, 2025-26 | min edge | bets | ROI | 95% CI | CLV (c) | net CLV (c) | bets beating close |
|---|---|---|---|---|---|---|---|
| winner | 0 | 987 | −3.5% | −9.9% … +3.3% | −0.20 | −1.57 | 32% |
| winner | 3c | 535 | −11.2% | −21.0% … −1.3% | −0.06 | −1.46 | 35% |
| winner | 10c (chosen) | 100 | +11.0% | −19.0% … +40.9% | +0.32 | −0.97 | 35% |
| totals | 0 | 1,043 | −5.9% | −12.2% … +0.5% | −0.36 | −2.08 | 32% |
| totals | 7.5c (chosen) | 276 | +1.2% | −11.5% … +13.2% | −0.22 | −1.94 | 35% |

* **Costs are large next to any edge.** The taker fee averages 1.4c per contract on winners and
  1.7c on totals, plus about 0.5c of half-spread, so a bet needs about 2c of real edge to break
  even.
* **No threshold shows a reliable edge.** Every interval includes zero or is negative. Net CLV
  is −1 to −2c at every threshold.
* **The positive ROI at the highest thresholds doesn't survive the half-season check.**
  Choosing on one half and scoring the other gives +6% and +17% for winners, with intervals
  about ±30%. For totals the two halves give "no bets" and −19%.
* **The small late move toward the bets is mostly lookahead.** The market moves toward the
  bets by +0.3c on average between the 1h price and the close, but that move tracks the
  player-availability part of the model: 0.10 ± 0.008 per unit of probability. Availability
  comes from who actually played, so the model is being handed late injury news the market
  is still absorbing. Where availability barely changes the model (under 1 pt, 425 games),
  the market drifts toward the model by only 0.02 ± 0.01 per unit of disagreement, far below
  the cost of trading.

**Conclusion (Phase 5).** The Phase 5 model did not beat the Kalshi price an hour before tip-off,
and nothing here would survive fees. Phase 4c then improved the model (better player values) and
checked the compressed probabilities (not a real loss). The threshold rule, applied to the new
model, chose no bets at all. Phase 4d (scoring ratings for totals, the luck adjustment) improved it
again, and the rule now picks edge ≥ 0.075 for winners and for totals, with intervals that include
zero, negative closing-line value after fees and a half-season check that loses. The final holdout run scores the model against
Kalshi on 2026-27 and paper-trades those two thresholds; see
[Final holdout result](#final-holdout-result-2026-27): the bets lost 3.9% with negative CLV after fees.
What could still help is real pre-game injury reports, which would also remove the lookahead
advantage. Phase 6 has no injury feed; it projects availability from recent games, and on 2025-26
that costs about 0.012 in log loss ([Daily paper-trading log](#daily-paper-trading-log-phase-6)).

**`backtest_predictions`** / **`backtest_bets`** (`data/processed/`):
* `backtest_predictions`: walk-forward pre-game predictions per game, with `players_margin`
  and `p_home_win_no_players`.
* `backtest_bets`: every candidate bet in the scored splits (one per game and market) with
  price, fee, edge, entry and closing mid, win, stake, profit, CLV and move. Thresholds
  filter it by `edge`.

## Final holdout result (2026-27)

Run once on 2026-12-04 with `python -m src.build --stage backtest --final`, after Phase 4d and
with every setting fixed beforehand (`reports/backtest_final.md`, `data/processed/*_final.parquet`).
The holdout is the **311 games from 2026-10-20 to 2026-12-01**. The ESPN mirror had no later results
that day; a refresh just before the run re-downloaded identical files. Re-running the non-final
backtest after the refresh reproduced the 2025-26 numbers and the chosen thresholds exactly.
Coefficients and σ were refitted on 2021-22 … 2025-26.

| | holdout 2026-27 | 2025-26 (for comparison) |
|---|---|---|
| log loss, model (Kalshi-priced games) | 0.6136 (308) | 0.5826 (1,308) |
| log loss, Kalshi 24h / 1h / close | 0.5949 / 0.5930 / 0.5914 | 0.5872 / 0.5771 / 0.5766 |
| margin RMSE / slope | 14.09 / 0.91 | 14.14 / 1.10 |
| total MAE: model / Kalshi 1h / Kalshi close | 14.46 / 14.35 / 14.29 | 14.72 / 14.50 / 14.51 |
| model given the 1h price (information test) | −0.95 ± 0.49 | 0.24 ± 0.22 |

**Paper trades at the thresholds chosen on 2025-26** (edge ≥ 0.075, 100 contracts, Kalshi fees):

| market | bets | ROI (95% CI) | profit | CLV / after fees (c per contract) |
|---|---|---|---|---|
| winners | 25 | −21.4% (−64.5% … +25.1%) | −$245 | +1.24 / −0.36 |
| totals | 80 | +1.4% (−21.7% … +24.6%) | +$53 | +0.29 / −1.43 |
| together | 105 | −3.9% | −$192 on $4,892 staked | |

**What it shows.**

* **The model trails the market more on the holdout than on 2025-26.** The holdout is all early
  season, where the model is weakest: its ratings start from last season and roster changes take
  weeks to show. In the same six weeks of 2025-26 the model trailed the 1h price by 0.013 ± 0.007
  in log loss (by 0.023 in the first 40 days), and by 0.004 for the rest of the season. On the
  holdout the gap is 0.021 ± 0.007. That is in line with the early-season pattern, not a sign that
  the model broke.
* **Where the model disagreed with the market, the market was right.** Given the 1h price the
  model's coefficient is −0.95 ± 0.49 (given the close −1.26 ± 0.52). On 308 early-season games
  this is noisy, but it is the opposite of an edge.
* **Totals held up better.** Model MAE 14.46 vs 14.35 for the 1h price, a smaller gap than on
  2025-26 (0.22).
* **No profitable strategy.** The 105 paper bets lost 3.9%. Both intervals are wide, and closing-line
  value after fees is negative for both markets, as it was on 2025-26. The prices moved toward the
  winner bets (+1.8c) but by less than the fee.
* **Late moves** behave as before: the 1h→close move tracks the who-is-in-or-out part at
  0.115 ± 0.018. That part uses who actually played, information the 1h price does not fully have.

**Conclusion.** Across 2025-26 and the holdout the model is a reasonable pricer that comes within
about 0.005–0.02 log loss of Kalshi. It does not beat the price an hour before tip-off, and nothing
here survives Kalshi's taker fee. The holdout is now used: any further model change must be judged
on new games (Phase 6), not on 2026-27 so far.

## Daily paper-trading log (Phase 6)

**Read-only.** The daily script reads public market data with `GET` requests and writes to a local
SQLite file. There is no code that can place, amend or cancel an order (a test scans `src/` for
non-GET requests and trading endpoints).

```bash
python -m src.live.daily                 # update data, predict, read quotes, decide, settle, report
python -m src.live.daily --no-update     # skip the game-data download and rebuild (~2 min saved)
python -m src.live.daily --offline       # no network: stored quotes and results only
python -m src.live.daily --now 2026-12-04T22:30:00Z   # replay a past time from stored data only
```

Each run:

1. **Updates game data and ratings through last night.** The open season's raw files are
   re-downloaded when older than 12 h and the processed tables rebuilt (the `src.build` steps). The
   ratings are recomputed as of each tip-off as always. The run records `data_through_utc` (the newest
   result in the data) and notes games that were played but are not in the data yet.
2. **Predicts today's and tomorrow's games** (tip-off within `predict_hours_ahead`, 36 h). The model is the
   Phase 4 model with the groups the forward selection kept (`live.margin_features` /
   `live.total_features`). Its coefficients, σ and `total_sd` are fitted on 2021-22 … 2025-26, the
   backtest's walk-forward fit for the current season. Line-ups are **projected** (below).
3. **Reads the current Kalshi quotes**: `GET /markets?series_ticker=…&status=open` for both series. Each
   response is stored untouched under `data/raw/kalshi_live/<series>/<UTC time>.json.gz`. The contracts
   are the backtest's: the home team's winner market, and the three totals strikes around the centre
   of the ladder as first listed.
4. **Records decisions and paper trades, with a timestamp.** A game and market is decided at the
   **first run inside the decision window** (`decision_window_hours`, default 6 h to 6 min before
   tip-off) that has a usable quote (two-sided, spread ≤ 5c, price 5c–95c). The side with the largest
   edge after the taker fee is recorded. It is a **paper bet** (100 contracts at the ask, or at
   `1 − bid` for NO) if the edge reaches the market's threshold. Later runs never change a decision,
   so running the script several times a day is safe.
5. **After games finish, records the closing price and the result.** The closing quote is the last
   1-minute candle before the scheduled tip-off, the same candle file and rule as the backtest. The
   result is Kalshi's settlement of that contract; when Kalshi has not settled yet, the games table is
   used, and the source is recorded. Each decision gets win, profit, CLV (closing mid of the side minus
   the price paid), CLV after the fee, and the move since the decision.
6. **Writes the running summary.** `reports/paper_log.md` / `.json` hold, per market and overall: bets,
   settled and pending bets, staked, profit, **ROI with a 95% bootstrap interval**, win rate, average
   edge, **CLV** before and after fees, and the share of bets the market moved toward. They also
   score the model against the Kalshi mid on settled winner decisions (log loss), and every settled
   decision at each backtest threshold as if it had been a bet. `reports/paper_trades.csv` lists every
   decision.

**The log** (`data/live/paper_log.sqlite`, `live.log_path`) has six tables. Rows are only ever inserted,
never updated or deleted:

| table | one row per | holds |
|---|---|---|
| `runs` | run | as-of time, data freshness, git commit, config hash, training seasons, thresholds, decision window, notes |
| `predictions` | run × game | margin, total, home win probability, σ, `total_sd`, hours to tip-off, projected line-up sizes |
| `quotes` | run × contract | bid, ask, mid, last price, volume, open interest |
| `decisions` | game × market (unique) | side, model probability, price, fee, edge, threshold, bet (0/1), stake, hours to tip-off |
| `settlements` | decision | result and its source, void flag, win, profit, closing mid, CLV, CLV after fees, move |
| `outcomes` | game | final score once it reaches the games table |

**Persistence.** Every run also exports each table to `reports/paper_log/*.csv`, which is committed.
If the SQLite file is missing (a fresh clone or a new cloud container), the next run rebuilds it from
that export first, so the log survives as long as the CSVs are committed after each run.

**Scheduling.** The thresholds were chosen on prices about 1 h before tip-off. With one run a day, run
it in the late afternoon Eastern time, before the first tip-off: the evening's games are then decided
1–5 h ahead. A morning run logs predictions and quotes but decides nothing, since tip-off is more than
6 h away. An example crontab line (17:30 New York time, UTC machine clock in winter):

```
30 22 * * *  cd /path/to/nba_model && python -m src.live.daily >> data/live/daily.log 2>&1
```

To decide closer to tip-off, run it hourly and narrow `decision_window_hours` (e.g. `[0.1, 1.5]`).
Each decision records `hours_to_tip`, so the two timings can be compared later.

### Projected line-ups (no injury feed)

The backtests used **who actually played** as pre-game availability. Live, that is not known before
tip-off. The free injury sources (ESPN's API, the NBA's injury-report PDFs) are not reachable from
this environment, and adding one is your call. So the daily log projects line-ups from games already
public at tip-off: **the players who appeared for the team in its last N games and have not since
played for another team** (`src/live/availability.py`, `live.lookback`).

`python -m src.build --stage live_eval` measures the cost (`reports/live_availability.md`). The kept
groups are refitted on the projected features, walk-forward. N is chosen on **validate**, and the holdout
is not read:

| availability | validate log loss | 2025-26 log loss (Kalshi 1h: 0.5771) | model given the 1h price | 2025-26 total MAE (Kalshi 1h: 14.50) |
|---|---|---|---|---|
| who actually played (backtests) | 0.5924 | 0.5826 | +0.24 ± 0.22 | 14.72 |
| **last game (N = 1, chosen)** | **0.6003** | **0.5948** | **+0.00 ± 0.17** | **14.81** |
| last 2 / 3 / 5 games | 0.6010 / 0.6036 / 0.6045 | 0.5979 / 0.5989 / 0.5987 | −0.13 / −0.16 / −0.11 | 14.81 / 14.84 / 14.84 |

Projection from the last game misses about 1.5 players per team-game each way (in, but projected out;
out, but projected in). It costs about 0.012 in log loss on 2025-26. With it, the model adds
nothing to the 1h price.

**Thresholds for the live log** follow the Phase 5 rule (best ROI with ≥ 100 bets on 2025-26, only
if positive), applied to the model that runs live:

* **winners: edge ≥ 0.10.** On 2025-26: 181 bets, +6.5% ROI (95% CI −13% … +26%), CLV −0.54c before
  fees and −1.94c after.
* **totals: no bets** (`null`). No threshold had a positive ROI on 2025-26. Decisions are still
  recorded and settled, so the summary's all-decisions table shows how any threshold would have done.

The backtest gives no reason to expect a profit: the interval for winners spans zero and CLV is negative.
The log measures this on new games, at prices the model did not see.

**Limits.**

* The game data comes from the ESPN mirror, which lags. On 2026-12-04 its last result was from
  Dec 1, so the Dec 2–3 games were missing. Ratings and line-ups then miss those games; the run
  notes it, and settlement falls back to Kalshi's result.
* Tip-off times come from the schedule. Kalshi's `occurrence_datetime` is tip-off + 3 h on 674 of 680
  past winner markets, so a run notes any game where the two disagree by more than 30 minutes.
* A game postponed beyond Kalshi's 48 h rule settles at a "fair price". The log marks it void and
  refunds the stake, which approximates that.

## Timing and execution study (Phase 6b)

Two ways the model might do better than in Phase 5 without a new data source: **decide earlier**, when
the market may know less, and **rest an order at the bid** instead of paying the ask and the taker fee.
`python -m src.build --stage research` (~8 min, offline, from the cached candles) writes
`reports/timing_execution.md` / `.json`. **Research only: no orders**; it replays stored prices. Season
2025-26 (`market_validate`); the holdout is not read. Nothing in `config.yaml` changes.

**The model** is the live one (line-ups projected from each team's last game). For a decision `h` hours
before tip-off it uses only results public `h` hours before tip-off, and its coefficients are refitted
walk-forward on features computed the same way (`src/backtest/timing.py`).

### Model vs Kalshi at each decision time

| decision | winner log loss model / Kalshi | model given the price (winners) | totals MAE model / Kalshi | totals ladder log loss model / Kalshi | model given the price (totals) | games with a usable totals quote |
|---|---|---|---|---|---|---|
| 24 h before | 0.5967 / 0.5872 | +0.21 ± 0.17 | 14.77 / 14.77 | **0.6919 / 0.6958** | +0.43 ± 0.37 | 320 of 1322 |
| 6 h before | 0.5944 / 0.5801 | +0.08 ± 0.17 | 14.78 / 14.55 | 0.6904 / 0.6821 | +0.23 ± 0.18 | 1304 |
| 1 h before | 0.5944 / 0.5764 | −0.00 ± 0.17 | 14.81 / 14.50 | 0.6907 / 0.6787 | −0.01 ± 0.17 | 1318 |

"Model given the price" is the model's coefficient in `y ~ logit(Kalshi) + logit(model)`; 0 means it
adds nothing. On totals it uses one contract per game (the strike priced nearest 50/50), so the
observations are independent. Kalshi learns between 24 h and 1 h before tip-off. The model barely does: its only new inputs in that
window are the previous night's results for teams on a back-to-back.

* **Winners:** the market is ahead of the model at every decision time.
* **Totals 24 h out:** the model is as good as the market's line and better on the ladder. It is the
  only place where it plausibly adds information: +0.43 ± 0.37 on usable quotes, +0.58 ± 0.30
  (p = 0.05) on every quoted game (425). But only 320 games have a usable quote then: 2,902 of the
  3,963 stored contracts are one-sided or empty 24 h before tip-off.

### Taking the price earlier

Phase 5's strategy (pay the ask, taker fee, 100 contracts) with entry at each decision time; the
closing price is still the last quote before tip-off. Edge ≥ 0 unless stated.

| decision | market | bets | ROI (95% CI) | CLV before / after fee | half-season check (out-of-sample ROI) |
|---|---|---|---|---|---|
| 24 h | totals | 236 | +6.6% (−6.0% … +19.2%) | **+1.58c / −0.16c** | +5.1%, +2.3% |
| 24 h | totals, edge ≥ 0.05 | 101 | −0.5% (−20% … +19%) | +2.81c / **+1.07c** | |
| 24 h | winners | 939 | +2.0% (−4.3% … +8.2%) | −0.14c / −1.53c | −7.7%, +4.6% |
| 6 h | totals | 1030 | −2.4% (−8.5% … +3.8%) | −0.02c / −1.75c | |
| 6 h | winners, edge ≥ 0.10 | 162 | +10.7% (−9% … +31%) | −0.57c / −1.98c | +1.1%, +19.4% |
| 1 h | totals | 1080 | −4.0% (−10.1% … +2.3%) | −0.26c / −1.98c | |
| 1 h | winners | 1049 | −5.6% (−11.9% … +0.7%) | −0.49c / −1.87c | |

Totals bought 24 h out are the one place where the price moved toward the model by tip-off: +2.7c on
average, rising with the edge (+3.9c at edge ≥ 0.05, +4.7c at ≥ 0.075). Net of the fee, CLV is
positive from edge ≥ 0.01. The ROI interval still spans zero. Winners have negative CLV after fees
at every decision time and threshold.

### Resting orders instead of paying the ask

`src/backtest/execution.py`: one resting order per game and market at the decision time, at the best bid
(`join`) or one cent better (`improve`), on the side with the largest edge at that price. It pays the maker
fee (0.25 × taker) and is cancelled at tip-off. It is replayed on the stored 1-minute candles:

* **through** (conservative, the main rule): filled only if a later trade printed strictly through the
  order's price;
* **touch** (optimistic): filled if a trade printed at the price, which assumes the front of the queue.

Results under **through**, edge ≥ 0:

| decision | market | price | orders | filled | ROI of fills (95% CI) | CLV of fills, before / after fee | CLV of all orders, before fee |
|---|---|---|---|---|---|---|---|
| 24 h | totals | join | 320 | 61% | +6.5% (−9.3% … +22.3%) | +0.45c / +0.02c | +3.11c |
| 24 h | totals | improve | 320 | 75% | +10.6% (−2.9% … +24.1%) | +0.65c / +0.22c | +2.40c |
| 24 h | winners | join | 1268 | 67% | +0.7% (−6.6% … +7.7%) | −0.03c / −0.39c | +1.41c |
| 6 h | winners | join | 1311 | 59% | −1.6% (−9.2% … +6.1%) | −0.44c / −0.81c | +0.72c |
| 1 h | winners | join | 1311 | 39% | −5.1% (−14.0% … +3.8%) | −0.50c / −0.87c | +0.56c |
| 1 h | totals | join | 1318 | 35% | +1.6% (−8.8% … +12.0%) | +0.22c / −0.21c | +1.47c |

**Fills are adversely selected.** A resting order fills when the price moves against it. Across all
orders CLV is positive, but on the orders that fill it is 1–3c lower: negative or near zero. The maker fee saves
about 1.1c a bet against the taker fee, and buying at the bid saves the half-spread, but the fills give
most of that back. Under **touch**, 76–98% of orders fill and CLV after fees turns positive everywhere
(+0.1c to +1.3c). That is an upper bound: it assumes the order is first in the queue at its price.

### What it shows

* **At 1 h before tip-off, neither timing nor execution helps.** The model adds nothing to the price,
  and resting orders lose about what taking does once adverse selection is counted.
* **Totals about 24 h before tip-off are the first positive signal.** The model is as accurate as the
  market's line, adds information to the price, and the market moves toward it by tip-off. CLV
  after fees is about 0 to +1c depending on the threshold, and resting orders keep it just above zero
  (+0.0c to +0.2c) under the conservative rule.
* **It is not established.** No ROI interval excludes zero and the information test is p ≈ 0.05–0.24.
  About 30 variants (3 decision times × 2 markets × taker plus 4 resting-order rules) were tried on one
  season, so the best of them is expected to look good by chance. The market is thin then: 320
  of 1322 games had a usable quote. Live, the model would also face the injury news it cannot see,
  which arrives mostly in the last day.
* **The live log is unchanged** (winners at edge ≥ 0.10 within 6 h of tip-off; totals not bet). To
  test the 24-hour totals signal on new games, the daily log would need a second decision about 24 h
  before tip-off.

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

## Market data report

`reports/market_data.md` (+ `.json`) and `reports/market_unmatched.csv` are
regenerated by the markets stage: match rates per source × season, unmatched
reasons, SBR coverage and score agreement, Kalshi snapshot coverage, bid/ask
widths, and how accurate the market prices themselves are (log loss / Brier of
the home-win probability, MAE of the total line).

Current snapshot (built Dec 3, 2026; all 6,654 selected Kalshi markets cached):

* **Match rates:**
  * SBR: 3,158/3,158 games, with final scores agreeing 100%.
  * Kaggle: 7,776/7,776 rows (2020-21 → 2025-26). It adds 4,618 games after SBR ends:
    3,296 ESPN era and 1,322 SBR-median era. Scores agree except for 3 games in 2025-26,
    where Kaggle has typos; those rows are kept and flagged with `score_agrees`.
  * Kalshi winner events: 2024-25 86/86, 2025-26 1,317/1,363, 2026-27 340/407.
  * Kalshi totals events: 2025-26 1,321/1,324, 2026-27 329/396.
  * The 183 rows that don't match are 174 preseason, 3 exhibitions against non-NBA clubs, and 6 void (postponed) markets.
    None is unexplained.
* **Kalshi winner prices:** 1,714 of 1,719 final games have a price at close.
  The other 5 (the 2025 NBA Cup final and four May 2026 playoff games) have no
  `KXNBAGAME` event in Kalshi's inventory. The median bid/ask spread is 1¢.
  Quote age at t24h is p50 0 min and p95 8 min; at t1h and close it is 0 min.
* **Market accuracy** (home-win mid, the 1,685 games priced at every snapshot):

  | snapshot | log loss | Brier |
  |---|---|---|
  | t24h | 0.592 | 0.204 |
  | t6h | 0.587 | 0.202 |
  | t1h | 0.584 | 0.201 |
  | close | 0.583 | 0.200 |

  At close, 2025-26 regular season is 0.570 (1,222 games) and 2026-27 to date is
  0.591 (308).
* **Sportsbook closing lines** (final games):

  | era | games | log loss | Brier | spread MAE | total MAE |
  |---|---|---|---|---|---|
  | SBR 2020-21 → Jan 2023 (moneyline) | 3,158 | 0.618 | 0.215 | 10.53 | 14.15 |
  | ESPN Jan 2023 → Jun 2025 (spread) | 3,296 | 0.591 | 0.203 | 10.49 | 14.26 |
  | SBR median 2025-26 (spread) | 1,322 | 0.578 | 0.198 | 10.96 | 14.50 |

* **Kalshi vs sportsbook on the same 1,377 games** (Apr 2025 → Jun 2026): the sportsbook
  close scores 0.5836. Kalshi scores 0.5915 at t24h, 0.5851 at t6h, 0.5818 at t1h and 0.5813 at close.
* **Total line from the Kalshi ladder:** MAE vs the actual total is 14.47 pts at
  close (1,632 games), against 14.15 for SBR closing totals.

## Project layout

```
nba_model/
  config.yaml
  data/raw/            untouched downloads + manifest.jsonl (sha256, url, time)  [git-ignored]
  data/processed/      parquet tables + _build.json                              [git-ignored]
  reports/             data-quality, market-data, baseline-model, tuning, adjustment and backtest
                       reports; figures/ holds the backtest charts; paper_log.* and paper_log/ hold the
                       daily log's summary and its CSV copy (committed)
  src/build.py         one-command rebuild
  src/core/            config, seasons, teams, venues, polite HTTP, raw cache, as-of view, leak checker
  src/ingest/          schema, sdv (ESPN mirror), pbp (play-by-play -> stints), nba_stats (nba_api), tables, quality,
                       odds (conversions, vig, fees), match, sbr, kaggle_lines, kalshi,
                       markets (stage)
  src/features/        ratings (opponent-adjusted ratings + pace, as of any instant),
                       schedule (rest, back-to-backs, travel, postseason, altitude),
                       players (missing-player impact), shot_luck (luck-adjusted rating shifts),
                       player_ratings (RAPM and scoring ratings from stints, luck adjustment, team strength
                       from who plays, tuning), minutes (minutes model), drift (recent totals bias)
  src/model/           baseline (win prob, tuning, evaluation, report),
                       adjusted (one-group-at-a-time selection, fit, report)
  src/backtest/        strategy (bets, fees, CLV, ROI CI), backtest (walk-forward, comparisons), report,
                       timing (the model as of 24 h / 6 h / 1 h before tip-off vs Kalshi then),
                       execution (resting orders replayed on 1-minute candles), study (the research stage)
  src/live/            availability (projected line-ups + their evaluation), quotes (live Kalshi, read-only),
                       paperlog (SQLite log, CSV export / restore), daily (the daily run and its report)
  data/live/           paper_log.sqlite (the working log)                       [git-ignored]
  notebooks/           exploration only
  tests/               pytest (synthetic fixtures; no network)
```
