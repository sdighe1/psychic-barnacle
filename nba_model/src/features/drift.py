"""Recent totals bias (Phase 4d): how far totals have recently landed above the baseline's prediction.

League scoring moves during a season (rule and officiating changes, the post-All-Star drop) faster than the
team ratings' league average follows it. The feature is the decayed average of ``final points - baseline predicted
total`` over **regular-season** games whose result was public before tip-off (``half_life_days``), shrunk
toward 0 by ``prior_games`` games of zero error, so it fades over the off-season and starts each season near 0.
Postseason games are left out (their totals run lower; the postseason flag handles that).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import pandas as pd

_DAY = 86400.0


@dataclass(frozen=True)
class DriftParams:
    """``model.adjustments.totals_drift`` in ``config.yaml``."""

    half_life_days: float = 7.0
    prior_games: float = 20.0

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None) -> "DriftParams":
        """Build from config (unknown keys are an error)."""
        bad = set(d or {}) - {f.name for f in fields(cls)}
        if bad:
            raise ValueError(f"unknown totals_drift settings {sorted(bad)}")
        return cls(**{k: float(v) for k, v in (d or {}).items()})


def recent_total_bias(games: pd.DataFrame, base_pred: pd.DataFrame, params: DriftParams | None = None) -> pd.DataFrame:
    """``game_id, total_bias_recent`` for every game, from results public before its tip-off.

    Args:
        games: Games table (final games' totals are read once public).
        base_pred: Baseline pre-game predictions with ``game_id, pred_total``.
        params: Half-life and shrinkage.
    """
    p = params or DriftParams()
    lam = math.log(2.0) / p.half_life_days
    g = games.merge(base_pred[["game_id", "pred_total"]], on="game_id", how="left")
    # the final score (as the ratings read it), not the ``total`` outcome column the model fits on
    g = g.assign(_pts=g["home_pts"].astype(float) + g["away_pts"].astype(float))
    fin = g[g["status"].eq("final") & g["season_type"].eq("regular") & g["pred_total"].notna()
            & g["_pts"].notna()].sort_values(["result_available_utc", "game_id"])
    res = list(zip(fin["result_available_utc"].map(lambda x: x.timestamp() / _DAY),
                   fin["tipoff_utc"].map(lambda x: x.timestamp() / _DAY),
                   (fin["_pts"] - fin["pred_total"]).to_numpy(float)))
    q = g.sort_values(["tipoff_utc", "game_id"])
    t0 = float(q["tipoff_utc"].iloc[0].timestamp() / _DAY) if len(q) else 0.0
    s = w = 0.0
    i, out = 0, []
    for gid, tip_ts in zip(q["game_id"], q["tipoff_utc"]):
        tip = tip_ts.timestamp() / _DAY
        while i < len(res) and res[i][0] < tip:
            _, tt, r = res[i]
            if lam * (tt - t0) > 30:                       # rebase the scaled sums
                f = math.exp(-lam * (tt - t0))
                s, w, t0 = s * f, w * f, tt
            e = math.exp(lam * (tt - t0))
            s += e * r
            w += e
            i += 1
        d = math.exp(-lam * (tip - t0))
        out.append((gid, s * d / (w * d + p.prior_games) if w > 0 else 0.0))
    return pd.DataFrame(out, columns=["game_id", "total_bias_recent"]).astype({"total_bias_recent": np.float64})
