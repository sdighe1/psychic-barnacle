"""Shooting-luck features: how much the predictions move when the ratings ignore 3-point and FT luck.

A team's points in a game include shooting variance that does not repeat, mostly on 3-pointers and free
throws. For each team-game::

    luck = 3 * (fg3m - fg3a * p3) + (ftm - fta * pft)

where ``p3`` / ``pft`` are **league** rates as of that result (season to date, plus a prior of
``prior_attempts`` attempts at last season's final rate). A second rating engine is replayed on
``points - luck`` with the same hyperparameters, and the features are the differences between its
pre-game predictions and the baseline's (points of margin / total):

* ``luck_margin_shift``: change in the rating difference (``rating_diff_pts``), i.e. in the predicted
  margin **excluding the home edge**. Teams shoot better at home, so removing luck also shrinks the
  league home edge; that part is treated as real and left to the baseline's estimate;
* ``luck_off_shift``: the part from the two offensive ratings, ``(d o_H - d o_A) * poss / 100``;
* ``luck_def_shift``: the part from the two defensive ratings, ``(d d_H - d d_A) * poss / 100``;
* ``luck_total_shift``: change in the predicted total.

The adjustment model fits a coefficient on each shift, i.e. how much of the luck correction to trust.
Separate offense and defense coefficients allow for 3-point shooting being partly a skill on offense
but mostly luck on defense.

No lookahead: a game's luck uses league rates from results public no later than its own, and the
engine only reads a result once it is public, so a pre-game prediction uses earlier games only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .ratings import RatingParams, pregame_predictions

FEATURES = ("luck_margin_shift", "luck_off_shift", "luck_def_shift", "luck_total_shift")


@dataclass(frozen=True)
class ShotLuckParams:
    """``model.adjustments.shot_luck`` in ``config.yaml``."""

    prior_attempts: float = 2000.0       # weight of last season's league rate in this season's rate
    initial_fg3_pct: float = 0.36        # prior before any data (first season only)
    initial_ft_pct: float = 0.78

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None) -> "ShotLuckParams":
        """Build from config (missing keys keep their defaults)."""
        return cls(**{k: float(v) for k, v in (d or {}).items()})


def luck_points(team_games: pd.DataFrame, params: ShotLuckParams | None = None) -> pd.DataFrame:
    """``game_id, team, luck_pts, p3, pft``: shooting luck of each team-game, from public data only.

    League rates are cumulative over the season's results public no later than this one (ordered by
    ``result_available_utc``), shrunk toward the previous season's final rate.
    """
    p = params or ShotLuckParams()
    cols = ["fg3m", "fg3a", "ftm", "fta"]
    tg = team_games[["game_id", "team", "season", "result_available_utc", *cols]].copy()
    tg[cols] = tg[cols].astype(float)
    tg = tg.sort_values(["result_available_utc", "game_id", "team"]).reset_index(drop=True)
    ok = tg[cols].notna().all(axis=1)
    x = tg[cols].where(ok, 0.0)
    prev3, prevft = p.initial_fg3_pct, p.initial_ft_pct
    p3 = np.full(len(tg), np.nan)
    pft = np.full(len(tg), np.nan)
    for season in sorted(tg["season"].unique()):
        idx = np.flatnonzero(tg["season"].to_numpy() == season)
        cs = x.iloc[idx].cumsum()
        k = p.prior_attempts
        p3[idx] = (cs["fg3m"] + k * prev3) / (cs["fg3a"] + k)
        pft[idx] = (cs["ftm"] + k * prevft) / (cs["fta"] + k)
        tot = x.iloc[idx].sum()
        if tot["fg3a"] > 0:
            prev3 = float(tot["fg3m"] / tot["fg3a"])
        if tot["fta"] > 0:
            prevft = float(tot["ftm"] / tot["fta"])
    tg["p3"], tg["pft"] = p3, pft
    tg["luck_pts"] = np.where(ok, 3.0 * (tg["fg3m"] - tg["fg3a"] * p3) + (tg["ftm"] - tg["fta"] * pft), 0.0)
    return tg[["game_id", "team", "luck_pts", "p3", "pft"]]


def luck_adjusted_games(games: pd.DataFrame, team_games: pd.DataFrame,
                        params: ShotLuckParams | None = None) -> pd.DataFrame:
    """``games`` with ``home_pts`` / ``away_pts`` replaced by points minus shooting luck (0 if no box score)."""
    lk = luck_points(team_games, params).set_index(["game_id", "team"])["luck_pts"]
    g = games.copy()
    for side in ("home", "away"):
        key = pd.MultiIndex.from_arrays([g["game_id"], g[f"{side}_team"]])
        g[f"{side}_pts"] = g[f"{side}_pts"].astype(float) - lk.reindex(key).fillna(0.0).to_numpy()
    return g


def shot_luck_features(games: pd.DataFrame, team_games: pd.DataFrame, rating_params: RatingParams,
                       base_pred: pd.DataFrame, params: ShotLuckParams | None = None) -> pd.DataFrame:
    """Prediction shifts from luck-adjusted ratings vs ``base_pred`` (:func:`pregame_predictions`)."""
    alt = pregame_predictions(luck_adjusted_games(games, team_games, params), rating_params)
    cols = ["game_id", "home_off", "away_off", "home_def", "away_def", "poss_hat", "pred_total"]
    d = base_pred[cols].merge(alt[cols], on="game_id", suffixes=("", "_l"))

    def delta(c: str) -> pd.Series:
        return d[f"{c}_l"] - d[c]

    out = pd.DataFrame({"game_id": d["game_id"]})
    out["luck_off_shift"] = (delta("home_off") - delta("away_off")) * d["poss_hat"] / 100.0
    out["luck_def_shift"] = (delta("home_def") - delta("away_def")) * d["poss_hat"] / 100.0
    out["luck_margin_shift"] = out["luck_off_shift"] + out["luck_def_shift"]
    out["luck_total_shift"] = delta("pred_total")
    return out[["game_id", *FEATURES]]
