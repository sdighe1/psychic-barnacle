"""Reusable lookahead detector for feature functions.

Idea: a feature computed for time ``t`` must not change if we tamper with
anything that only became known at or after ``t``. :func:`assert_no_lookahead`
computes the feature on the real tables, then again after scrambling every
post-game value (scores, box scores, who played) for games whose result is
not public before ``t``, and asserts the outputs are identical.

Feature functions take an :class:`~src.core.asof.AsOfView` and return a
DataFrame, Series or scalar. Any later phase (ratings, rest, injuries) should
add a test that runs its features through this checker.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from ..ingest.schema import BOX_STATS
from .asof import AsOfView, Tables, to_utc

FeatureFn = Callable[[AsOfView], Any]


class LookaheadError(AssertionError):
    """A feature's value depends on information from the future."""


def scramble_future(tables: Tables, cutoff: pd.Timestamp, seed: int = 0) -> Tables:
    """Copy of ``tables`` with all post-game info at/after ``cutoff`` randomized.

    Rows whose ``result_available_utc >= cutoff`` get random scores, box-score
    stats, minutes, plus-minus and DNP flags. Pre-game info is untouched.
    """
    cutoff = to_utc(cutoff)
    rng = np.random.default_rng(seed)

    g = tables.games.copy()
    fut = g["result_available_utc"] >= cutoff
    n = int(fut.sum())
    if n:
        g.loc[fut, "home_pts"] = rng.integers(60, 180, n)
        g.loc[fut, "away_pts"] = rng.integers(60, 180, n)
        for col in ("possessions", "pace"):
            if col in g.columns:
                g.loc[fut, col] = rng.uniform(70, 130, n)
        for col, lo, hi in (("n_ot", 0, 4), ("attendance", 0, 25000)):
            if col in g.columns:
                g.loc[fut, col] = rng.integers(lo, hi, n)
        if "margin" in g.columns:
            g.loc[fut, "margin"] = g.loc[fut, "home_pts"] - g.loc[fut, "away_pts"]
            g.loc[fut, "total"] = g.loc[fut, "home_pts"] + g.loc[fut, "away_pts"]
            g.loc[fut, "home_win"] = g.loc[fut, "margin"] > 0

    tg = tables.team_games.copy()
    fut_t = tg["result_available_utc"] >= cutoff
    m = int(fut_t.sum())
    if m:
        for col in [c for c in BOX_STATS if c in tg.columns] + ["opp_pts"]:
            if col in tg.columns:
                tg.loc[fut_t, col] = rng.integers(0, 150, m)

    pg = tables.player_games.copy()
    fut_p = pg["result_available_utc"] >= cutoff
    k = int(fut_p.sum())
    if k:
        pg.loc[fut_p, "minutes"] = rng.uniform(0, 48, k)
        pg.loc[fut_p, "did_not_play"] = rng.random(k) < 0.5
        if "played" in pg.columns:
            pg.loc[fut_p, "played"] = ~pg.loc[fut_p, "did_not_play"].astype(bool)
        for col in [c for c in BOX_STATS if c in pg.columns] + ["plus_minus"]:
            pg.loc[fut_p, col] = rng.integers(-20, 40, k)
    return Tables(g, tg, pg)


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)
            return True
        except AssertionError:
            return False
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        try:
            pd.testing.assert_series_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)
            return True
        except AssertionError:
            return False
    if isinstance(a, float) and isinstance(b, float):
        return (np.isnan(a) and np.isnan(b)) or a == b
    return bool(a == b)


def assert_no_lookahead(
    feature_fn: FeatureFn,
    tables: Tables,
    as_of_times: Iterable[pd.Timestamp | str],
    seeds: Iterable[int] = (0, 1),
) -> None:
    """Raise :class:`LookaheadError` if ``feature_fn`` reads future information.

    Args:
        feature_fn: Feature computed from a point-in-time view.
        tables: Processed tables.
        as_of_times: Instants to test (include ones mid-season and on game days).
        seeds: Random seeds for independent scrambles.
    """
    for t in as_of_times:
        t = to_utc(t)
        expected = feature_fn(tables.at(t))
        for seed in seeds:
            got = feature_fn(scramble_future(tables, t, seed).at(t))
            if not _equal(expected, got):
                raise LookaheadError(f"feature {getattr(feature_fn, '__name__', feature_fn)!r} "
                                     f"changed when post-{t.isoformat()} data was scrambled (seed={seed})")
