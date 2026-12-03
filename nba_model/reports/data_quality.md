# Data-quality report — games, team box scores, player minutes

Generated 2026-12-03T22:53:23+00:00 from source `sdv`. Regenerate with `python -m src.build`.

## Summary

- Games: **9,002** (8,087 final, 915 scheduled)
- Team-game rows: 16,162 · player-game rows: 212,645 (of which DNP: 39,476)
- Games with at least one flagged issue: **94** (details in `data_quality_issues.csv`)
- Games with unknown tip-off time: 0

## Coverage by season

`regular_final` excludes the NBA Cup final (it does not count in the standings). `regular_missing` is blank for the season in progress.

| season | regular_final | regular_expected | regular_missing | cup_final | play_in | playoff | scheduled | in_progress | season_flags |
|---|---|---|---|---|---|---|---|---|---|
| 2020-21 | 1080 | 1080 | 0 | 0 | 6 | 85 | 0 | False | limited_fans |
| 2021-22 | 1230 | 1230 | 0 | 0 | 6 | 87 | 0 | False | normal |
| 2022-23 | 1230 | 1230 | 0 | 0 | 6 | 84 | 0 | False | normal |
| 2023-24 | 1230 | 1230 | 0 | 1 | 6 | 82 | 0 | False | normal |
| 2024-25 | 1230 | 1230 | 0 | 1 | 6 | 84 | 0 | False | normal |
| 2025-26 | 1230 | 1230 | 0 | 1 | 6 | 85 | 0 | False | normal |
| 2026-27 | 311 | 1230 |  | 0 | 0 | 0 | 915 | True | normal |

## Issues by check

| check | games |
|---|---|
| huge_margin | 6 |
| missing_team_box | 6 |
| odd_pace | 3 |
| odd_score | 3 |
| player_minutes_sum | 10 |
| player_points_sum | 8 |
| possession_disagreement | 66 |

## Rows excluded during ingest

| season | reason | rows |
|---|---|---|
| 2020-21 | non_nba_teams | 1 |
| 2020-21 | status | 32 |
| 2021-22 | non_nba_teams | 1 |
| 2021-22 | status | 11 |
| 2022-23 | non_nba_teams | 1 |
| 2022-23 | status | 1 |
| 2023-24 | non_nba_teams | 1 |
| 2023-24 | status | 2 |
| 2024-25 | non_nba_teams | 3 |
| 2024-25 | status | 5 |
| 2025-26 | non_nba_teams | 4 |
| 2025-26 | status | 4 |
| 2026-27 | non_nba_teams | 3 |

Examples of excluded non-NBA games: DUR vs LEB | NBA All-Star Game, LEB vs DUR | NBA All-Star Game First team to 163 wins. 4th quarter untimed., LEB vs GIA | NBA All-Star Game First team to 182 wins. 4th quarter untimed., EAST vs WEST | NBA All-Star Game

## Cleaning rules applied

| rule | rows |
|---|---|
| player_rows_without_id_dropped | 33 |
| player_rows_zero_filled_stats_nulled | 136 |

- `player_rows_without_id_dropped`: source rows with no athlete id (placeholder entries).
- `player_rows_zero_filled_stats_nulled`: team-games where the source lists players but every stat is 0 / minutes missing; stats are set to null and `stats_available = False` so absences are treated as *unknown*, not as DNPs.

## Sanity statistics

| season | mean_pace | home_win_pct (non-neutral) |
|---|---|---|
| 2020-21 | 101.2 | 0.547 |
| 2021-22 | 100.4 | 0.548 |
| 2022-23 | 101.4 | 0.582 |
| 2023-24 | 100.6 | 0.547 |
| 2024-25 | 101.2 | 0.546 |
| 2025-26 | 101.8 | 0.555 |
| 2026-27 | 101.0 | 0.516 |

## Games away from the home team's usual arena

`neutral` = different state/country (or flagged neutral by the source); `alt_home` = same state, different arena. Bubble games are all neutral and omitted here. Review these by eye.

| season | game_date | away_team | home_team | venue_name | venue_city | venue_type | notes |
|---|---|---|---|---|---|---|---|
| 2020-21 | 2021-04-08 | CHI | TOR | Scotiabank Arena | Toronto | neutral |  |
| 2022-23 | 2022-12-17 | MIA | SAS | Arena Ciudad de Mexico | Mexico City | neutral | NBA Mexico City Game 2022 |
| 2022-23 | 2023-01-13 | GSW | SAS | Alamodome | San Antonio | alt_home |  |
| 2022-23 | 2023-01-19 | CHI | DET | Bercy Arena | Paris | neutral | NBA Paris Game 2023 |
| 2022-23 | 2023-04-06 | POR | SAS | Moody Center | Austin | alt_home |  |
| 2022-23 | 2023-04-08 | MIN | SAS | Moody Center | Austin | alt_home |  |
| 2023-24 | 2023-11-09 | ATL | ORL | Mexico City Arena | Mexico City | neutral | NBA Mexico City Game |
| 2023-24 | 2023-12-07 | IND | MIL | T-Mobile Arena | Las Vegas | neutral | NBA In-Season Tournament - Semifinals |
| 2023-24 | 2023-12-07 | NOP | LAL | T-Mobile Arena | Las Vegas | neutral | NBA In-Season Tournament - Semifinals |
| 2023-24 | 2023-12-09 | IND | LAL | T-Mobile Arena | Las Vegas | neutral | NBA In-Season Tournament Championship |
| 2023-24 | 2024-01-11 | BKN | CLE | Bercy Arena | Paris | neutral | NBA Paris Game |
| 2023-24 | 2024-03-15 | DEN | SAS | Moody Center | Austin | alt_home |  |
| 2023-24 | 2024-03-17 | BKN | SAS | Moody Center | Austin | alt_home |  |
| 2024-25 | 2024-11-02 | MIA | WAS | Arena CDMX | Mexico City | neutral | NBA Mexico City Game 2024 |
| 2024-25 | 2024-12-14 | ATL | MIL | T-Mobile Arena | Las Vegas | neutral | NBA Cup - Semifinals |
| 2024-25 | 2024-12-14 | HOU | OKC | T-Mobile Arena | Las Vegas | neutral | NBA Cup - Semifinals |
| 2024-25 | 2024-12-17 | MIL | OKC | T-Mobile Arena | Las Vegas | neutral | NBA Cup Championship |
| 2024-25 | 2025-01-23 | SAS | IND | Accor Arena | Paris | neutral | NBA Paris Games 2025 |
| 2024-25 | 2025-01-25 | IND | SAS | Accor Arena | Paris | neutral | NBA Paris Games 2025 |
| 2024-25 | 2025-02-20 | PHX | SAS | Moody Center | Austin | alt_home |  |
| 2024-25 | 2025-02-21 | DET | SAS | Moody Center | Austin | alt_home |  |
| 2025-26 | 2025-11-01 | DAL | DET | Arena CDMX | Mexico City | neutral | NBA Mexico City Game 2025 |
| 2025-26 | 2025-12-13 | NYK | ORL | T-Mobile Arena | Las Vegas | neutral | NBA Cup - Semifinals |
| 2025-26 | 2025-12-13 | SAS | OKC | T-Mobile Arena | Las Vegas | neutral | NBA Cup - Semifinals |
| 2025-26 | 2025-12-16 | SAS | NYK | T-Mobile Arena | Las Vegas | neutral | NBA Cup Championship |
| 2025-26 | 2026-01-15 | MEM | ORL | Uber Arena | Berlin | neutral | NBA Berlin Game 2026 |
| 2025-26 | 2026-01-18 | ORL | MEM | The O2 | London | neutral | NBA London Game 2026 |
| 2025-26 | 2026-02-19 | PHX | SAS | Moody Center | Austin | alt_home |  |
| 2025-26 | 2026-02-21 | SAC | SAS | Moody Center | Austin | alt_home |  |
| 2026-27 | 2026-10-23 | HOU | SAS | Moody Center | Austin | alt_home |  |
| 2026-27 | 2026-11-07 | DEN | IND | Arena CDMX | Mexico City | neutral | NBA Mexico City Game |
| 2026-27 | 2027-01-14 | NOP | SAS | Accor Arena | Paris | neutral | NBA Paris Game |
| 2026-27 | 2027-01-17 | SAS | NOP | Co-op Live | Manchester | neutral | NBA Manchester Game |
| 2026-27 | 2027-02-26 | MEM | SAS | Moody Center | Austin | alt_home |  |
| 2026-27 | 2027-02-28 | DEN | SAS | Moody Center | Austin | alt_home |  |

## Regular-season games per team

| team | 2020-21 | 2021-22 | 2022-23 | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
|---|---|---|---|---|---|---|---|
| ATL | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| BKN | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| BOS | 72 | 82 | 82 | 82 | 82 | 82 | 21 |
| CHA | 72 | 82 | 82 | 82 | 82 | 82 | 19 |
| CHI | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| CLE | 72 | 82 | 82 | 82 | 82 | 82 | 21 |
| DAL | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| DEN | 72 | 82 | 82 | 82 | 82 | 82 | 19 |
| DET | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| GSW | 72 | 82 | 82 | 82 | 82 | 82 | 21 |
| HOU | 72 | 82 | 82 | 82 | 82 | 82 | 22 |
| IND | 72 | 82 | 82 | 82 | 82 | 82 | 21 |
| LAC | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| LAL | 72 | 82 | 82 | 82 | 82 | 82 | 21 |
| MEM | 72 | 82 | 82 | 82 | 82 | 82 | 22 |
| MIA | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| MIL | 72 | 82 | 82 | 82 | 82 | 82 | 22 |
| MIN | 72 | 82 | 82 | 82 | 82 | 82 | 22 |
| NOP | 72 | 82 | 82 | 82 | 82 | 82 | 22 |
| NYK | 72 | 82 | 82 | 82 | 82 | 82 | 21 |
| OKC | 72 | 82 | 82 | 82 | 82 | 82 | 21 |
| ORL | 72 | 82 | 82 | 82 | 82 | 82 | 19 |
| PHI | 72 | 82 | 82 | 82 | 82 | 82 | 22 |
| PHX | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| POR | 72 | 82 | 82 | 82 | 82 | 82 | 21 |
| SAC | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| SAS | 72 | 82 | 82 | 82 | 82 | 82 | 22 |
| TOR | 72 | 82 | 82 | 82 | 82 | 82 | 20 |
| UTA | 72 | 82 | 82 | 82 | 82 | 82 | 22 |
| WAS | 72 | 82 | 82 | 82 | 82 | 82 | 21 |

## Flagged games

| game_id | season | game_date | matchup | check | detail |
|---|---|---|---|---|---|
| 401267189 | 2020-21 | 2020-12-26 | HOU@POR | possession_disagreement | team estimates differ by 8.0 |
| 401267209 | 2020-21 | 2020-12-29 | TOR@PHI | player_minutes_sum | PHI -9 min |
| 401267209 | 2020-21 | 2020-12-29 | TOR@PHI | player_points_sum | PHI players 97 vs team 100 |
| 401267216 | 2020-21 | 2020-12-30 | MEM@BOS | possession_disagreement | team estimates differ by 8.8 |
| 401267325 | 2020-21 | 2021-01-13 | MIL@DET | possession_disagreement | team estimates differ by 9.5 |
| 401307479 | 2020-21 | 2021-03-26 | IND@DAL | possession_disagreement | team estimates differ by 8.2 |
| 401307609 | 2020-21 | 2021-04-12 | LAL@NYK | possession_disagreement | team estimates differ by 8.0 |
| 401307766 | 2020-21 | 2021-05-01 | IND@OKC | huge_margin | margin -57 |
| 401307779 | 2020-21 | 2021-05-03 | IND@WAS | odd_pace | pace 121.3 |
| 401307822 | 2020-21 | 2021-05-08 | BKN@DEN | possession_disagreement | team estimates differ by 8.6 |
| 401307848 | 2020-21 | 2021-05-11 | PHX@GSW | possession_disagreement | team estimates differ by 9.0 |
| 401326988 | 2020-21 | 2021-05-18 | CHA@IND | missing_team_box | no team box score |
| 401326989 | 2020-21 | 2021-05-18 | WAS@BOS | missing_team_box | no team box score |
| 401326990 | 2020-21 | 2021-05-19 | SAS@MEM | missing_team_box | no team box score |
| 401326991 | 2020-21 | 2021-05-19 | GSW@LAL | missing_team_box | no team box score |
| 401326993 | 2020-21 | 2021-05-20 | IND@WAS | missing_team_box | no team box score |
| 401326994 | 2020-21 | 2021-05-21 | MEM@GSW | missing_team_box | no team box score |
| 401359946 | 2021-22 | 2021-11-04 | HOU@PHX | possession_disagreement | team estimates differ by 10.2 |
| 401360154 | 2021-22 | 2021-12-02 | OKC@MEM | huge_margin | margin 73 |
| 401360658 | 2021-22 | 2022-02-11 | CLE@IND | possession_disagreement | team estimates differ by 8.8 |
| 401360690 | 2021-22 | 2022-02-15 | CHA@MIN | possession_disagreement | team estimates differ by 8.6 |
| 401360696 | 2021-22 | 2022-02-16 | BKN@NYK | possession_disagreement | team estimates differ by 8.2 |
| 401360765 | 2021-22 | 2022-03-04 | IND@DET | possession_disagreement | team estimates differ by 9.4 |
| 401360773 | 2021-22 | 2022-03-05 | SAC@DAL | possession_disagreement | team estimates differ by 12.0 |
| 401360812 | 2021-22 | 2022-03-10 | BKN@PHI | possession_disagreement | team estimates differ by 8.7 |
| 401360889 | 2021-22 | 2022-03-20 | SAS@GSW | possession_disagreement | team estimates differ by 8.8 |
| 401360892 | 2021-22 | 2022-03-21 | POR@DET | possession_disagreement | team estimates differ by 9.5 |
| 401430217 | 2021-22 | 2022-04-22 | MIA@ATL | possession_disagreement | team estimates differ by 9.2 |
| 401430230 | 2021-22 | 2022-04-23 | MEM@MIN | possession_disagreement | team estimates differ by 8.4 |
| 401468253 | 2022-23 | 2022-10-31 | IND@BKN | possession_disagreement | team estimates differ by 8.3 |
| 401468616 | 2022-23 | 2022-12-20 | UTA@DET | possession_disagreement | team estimates differ by 17.5 |
| 401468663 | 2022-23 | 2022-12-27 | ATL@IND | possession_disagreement | team estimates differ by 8.1 |
| 401468798 | 2022-23 | 2023-01-14 | MEM@IND | possession_disagreement | team estimates differ by 11.0 |
| 401468904 | 2022-23 | 2023-01-28 | LAL@BOS | possession_disagreement | team estimates differ by 8.6 |
| 401468974 | 2022-23 | 2023-02-07 | CHI@MEM | possession_disagreement | team estimates differ by 8.6 |
| 401469013 | 2022-23 | 2023-02-13 | SAS@CLE | possession_disagreement | team estimates differ by 8.8 |
| 401469016 | 2022-23 | 2023-02-13 | DEN@MIA | possession_disagreement | team estimates differ by 8.2 |
| 401469057 | 2022-23 | 2023-02-24 | SAC@LAC | odd_score | 176-175 |
| 401469229 | 2022-23 | 2023-03-20 | GSW@HOU | possession_disagreement | team estimates differ by 8.2 |
| 401469385 | 2022-23 | 2023-04-09 | GSW@POR | huge_margin | margin -56 |
| 401584748 | 2023-24 | 2023-11-01 | CLE@NYK | possession_disagreement | team estimates differ by 8.4 |
| 401584827 | 2023-24 | 2023-11-15 | CLE@POR | possession_disagreement | team estimates differ by 8.8 |
| 401584828 | 2023-24 | 2023-11-16 | BKN@MIA | possession_disagreement | team estimates differ by 8.3 |
| 401585029 | 2023-24 | 2023-12-25 | MIL@NYK | possession_disagreement | team estimates differ by 8.9 |
| 401585157 | 2023-24 | 2024-01-11 | POR@OKC | huge_margin | margin 62 |
| 401585218 | 2023-24 | 2024-01-19 | IND@POR | possession_disagreement | team estimates differ by 8.6 |
| 401585380 | 2023-24 | 2024-02-10 | CHI@ORL | possession_disagreement | team estimates differ by 8.3 |
| 401585430 | 2023-24 | 2024-02-22 | LAL@GSW | possession_disagreement | team estimates differ by 8.9 |
| 401585497 | 2023-24 | 2024-03-02 | DEN@LAL | possession_disagreement | team estimates differ by 8.8 |
| 401585508 | 2023-24 | 2024-03-04 | LAC@MIL | possession_disagreement | team estimates differ by 8.7 |
| 401585596 | 2023-24 | 2024-03-16 | BKN@IND | possession_disagreement | team estimates differ by 8.4 |
| 401585696 | 2023-24 | 2024-03-29 | POR@MIA | huge_margin | margin 60 |
| 401585806 | 2023-24 | 2024-04-12 | ATL@MIN | possession_disagreement | team estimates differ by 8.2 |
| 401704732 | 2024-25 | 2024-11-04 | TOR@DEN | possession_disagreement | team estimates differ by 8.2 |
| 401704771 | 2024-25 | 2024-11-10 | CHA@PHI | possession_disagreement | team estimates differ by 9.2 |
| 401704860 | 2024-25 | 2024-11-27 | SAC@MIN | possession_disagreement | team estimates differ by 8.7 |
| 401704911 | 2024-25 | 2024-12-07 | MEM@BOS | possession_disagreement | team estimates differ by 9.2 |
| 401704937 | 2024-25 | 2024-12-19 | DEN@POR | possession_disagreement | team estimates differ by 14.3 |
| 401704941 | 2024-25 | 2024-12-20 | OKC@MIA | possession_disagreement | team estimates differ by 8.3 |
| 401705025 | 2024-25 | 2025-01-01 | BKN@TOR | possession_disagreement | team estimates differ by 8.1 |
| 401705026 | 2024-25 | 2025-01-01 | DAL@HOU | possession_disagreement | team estimates differ by 13.1 |
| 401705058 | 2024-25 | 2025-01-05 | SAC@GSW | possession_disagreement | team estimates differ by 22.8 |
| 401705137 | 2024-25 | 2025-01-15 | BKN@LAC | huge_margin | margin 59 |
| 401705137 | 2024-25 | 2025-01-15 | BKN@LAC | odd_score | 67-126 |
| 401705180 | 2024-25 | 2025-01-22 | MIN@DAL | possession_disagreement | team estimates differ by 8.4 |
| 401705297 | 2024-25 | 2025-02-06 | GSW@LAL | possession_disagreement | team estimates differ by 11.0 |
| 401705513 | 2024-25 | 2025-03-12 | PHI@TOR | possession_disagreement | team estimates differ by 8.2 |
| 401705635 | 2024-25 | 2025-03-28 | CHA@TOR | possession_disagreement | team estimates differ by 11.0 |
| 401769741 | 2024-25 | 2025-05-09 | CLE@IND | possession_disagreement | team estimates differ by 8.3 |
| 401809942 | 2025-26 | 2025-10-22 | MIN@POR | possession_disagreement | team estimates differ by 8.8 |
| 401809962 | 2025-26 | 2025-10-26 | MIL@CLE | possession_disagreement | team estimates differ by 9.1 |
| 401810150 | 2025-26 | 2025-11-29 | CHI@IND | player_minutes_sum | CHI -11 min |
| 401810150 | 2025-26 | 2025-11-29 | CHI@IND | player_points_sum | CHI players 99 vs team 101 |
| 401810169 | 2025-26 | 2025-12-01 | CHI@ORL | player_minutes_sum | CHI -10 min |
| 401810184 | 2025-26 | 2025-12-03 | BKN@CHI | player_minutes_sum | CHI -8 min |
| 401810186 | 2025-26 | 2025-12-03 | DET@MIL | possession_disagreement | team estimates differ by 8.3 |
| 401809837 | 2025-26 | 2025-12-13 | NYK@ORL | possession_disagreement | team estimates differ by 8.4 |
| 401810329 | 2025-26 | 2026-01-01 | BOS@SAC | possession_disagreement | team estimates differ by 10.3 |
| 401810340 | 2025-26 | 2026-01-02 | MEM@LAL | possession_disagreement | team estimates differ by 8.5 |
| 401810349 | 2025-26 | 2026-01-04 | DET@CLE | possession_disagreement | team estimates differ by 8.0 |


_102 flagged rows in total; see `data_quality_issues.csv`._
