"""Paper threshold strategy on Kalshi prices: candidate bets, settlement, CLV, ROI and its bootstrap CI.

**Research only: nothing here places, routes or simulates sending an order.** It reads stored price
snapshots and computes what a bet *would* have cost and paid.

For each game and market type, at the decision snapshot (``t1h`` = about an hour before tip-off):

* **winner**: the home-win contract. Buying YES (home) costs the ask; buying NO (away) costs ``1 - bid``.
* **total**: the stored ladder strikes ("over k" contracts). YES = over at the ask, NO = under at ``1 - bid``.

A side's **edge** is the expected profit per contract after the taker fee::

    edge = p_model(side) - price - fee(price) / contracts

The candidate for a game is the side (and strike) with the largest edge; it becomes a bet if
``edge >= threshold``. One bet per game per market type, ``contracts`` contracts each.

* ``stake = contracts * price + fee``; ``profit = contracts * win - stake``; ``ROI = sum(profit) / sum(stake)``.
* ``CLV`` (closing-line value) = the side's closing mid minus the price paid, per contract. It is the
  market's move toward the bet (``move`` = closing mid minus the mid at entry) minus the half-spread paid.
  ``clv_net`` also subtracts the fee per contract.
* The ROI interval resamples bets (games) with replacement.

Quotes are used only if both sides are quoted, ``ask - bid <= max_spread``, the quote is at most
``max_quote_age_minutes`` old, and the price is within ``[min_price, max_price]``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..ingest.odds import kalshi_fee

MARKETS = ("winner", "total")


@dataclass(frozen=True)
class FeeParams:
    """``markets.kalshi.fees`` in ``config.yaml``."""

    taker_coef: float = 0.07
    rounding: str = "cent"

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None) -> "FeeParams":
        d = d or {}
        return cls(float(d.get("taker_coef", 0.07)), str(d.get("rounding", "cent")))

    def fee(self, price: float, contracts: float) -> float:
        """Taker fee in dollars for one order."""
        return kalshi_fee(price, contracts, maker=False, coef=self.taker_coef, rounding=self.rounding)


@dataclass(frozen=True)
class StrategyParams:
    """``backtest`` in ``config.yaml``."""

    snapshot: str = "t1h"
    close_snapshot: str = "close"
    markets: tuple[str, ...] = MARKETS
    contracts: float = 100.0
    thresholds: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10)
    max_spread: float = 0.05
    max_quote_age_minutes: float = 30.0
    min_price: float = 0.05
    max_price: float = 0.95
    min_bets: int = 100
    bootstrap_reps: int = 10000
    seed: int = 0
    calibration_bins: int = 10
    fees: FeeParams = field(default_factory=FeeParams)

    @classmethod
    def from_config(cls, d: Mapping[str, Any] | None, fees: Mapping[str, Any] | None = None) -> "StrategyParams":
        """Build from ``backtest`` and ``markets.kalshi.fees`` (missing keys keep their defaults)."""
        d = dict(d or {})
        kw: dict[str, Any] = {}
        for k, v in d.items():
            if k not in cls.__dataclass_fields__ or k == "fees":
                raise ValueError(f"unknown backtest setting {k!r}")
            if k in ("markets", "thresholds"):
                kw[k] = tuple(str(x) for x in v) if k == "markets" else tuple(float(x) for x in v)
            elif k in ("snapshot", "close_snapshot"):
                kw[k] = str(v)
            elif k in ("min_bets", "bootstrap_reps", "seed", "calibration_bins"):
                kw[k] = int(v)
            else:
                kw[k] = float(v)
        bad = set(kw.get("markets", ())) - set(MARKETS)
        if bad:
            raise ValueError(f"unknown markets {sorted(bad)}")
        return cls(**kw, fees=FeeParams.from_config(fees))


# ------------------------------------------------------------------ quotes --
def quotes(snapshots: pd.DataFrame, snapshot: str) -> pd.DataFrame:
    """One row per contract at ``snapshot``: ``game_id, kind, ticker, strike, bid, ask, mid, age_min``."""
    s = snapshots[snapshots["snapshot"].eq(snapshot)]
    age = (s["target_utc"] - s["obs_utc"]).dt.total_seconds() / 60.0
    return pd.DataFrame({"game_id": s["game_id"].to_numpy(), "kind": s["kind"].to_numpy(),
                         "ticker": s["ticker"].to_numpy(), "strike": s["strike"].to_numpy(float),
                         "bid": s["yes_bid"].to_numpy(float), "ask": s["yes_ask"].to_numpy(float),
                         "mid": s["mid"].to_numpy(float), "age_min": age.to_numpy(float)})


def _usable(q: pd.DataFrame, p: StrategyParams) -> pd.Series:
    return (q["bid"].gt(0) & q["ask"].lt(1) & q["ask"].gt(q["bid"]) & (q["ask"] - q["bid"]).le(p.max_spread + 1e-9)
            & q["age_min"].le(p.max_quote_age_minutes))


# -------------------------------------------------------------------- bets --
def _fee_per_contract(prices: np.ndarray, p: StrategyParams) -> np.ndarray:
    return np.array([p.fees.fee(float(x), p.contracts) / p.contracts for x in prices])


def candidates(pred: pd.DataFrame, entry: pd.DataFrame, close: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Best side per game and market type, with its edge (no threshold applied yet).

    Args:
        pred: ``game_id, p_home_win, pred_total, total_sd`` (model, pre-game).
        entry: :func:`quotes` at the decision snapshot.
        close: :func:`quotes` at the closing snapshot (for CLV only).
        p: Strategy settings.
    Returns:
        ``game_id, market, ticker, strike, side, p_model, price, fee, edge, entry_mid, close_mid, spread``
        where ``close_mid`` is the side's closing mid (NaN if not quoted at close).
    """
    q = entry[_usable(entry, p) & entry["kind"].isin(p.markets)].merge(
        pred[["game_id", "p_home_win", "pred_total", "total_sd"]], on="game_id", how="inner")
    q = q.merge(close[["ticker", "mid"]].rename(columns={"mid": "close_yes_mid"}), on="ticker", how="left")
    if q.empty:
        return pd.DataFrame(columns=["game_id", "market", "ticker", "strike", "side", "p_model", "price", "fee",
                                     "edge", "entry_mid", "close_mid", "spread"])
    p_yes = np.where(q["kind"].eq("winner"), q["p_home_win"],
                     1.0 - norm.cdf((q["strike"] - q["pred_total"]) / q["total_sd"]))
    sides = []
    for side, pm, price, emid, cmid in (
            ("yes", p_yes, q["ask"].to_numpy(), q["mid"].to_numpy(), q["close_yes_mid"].to_numpy()),
            ("no", 1.0 - p_yes, 1.0 - q["bid"].to_numpy(), 1.0 - q["mid"].to_numpy(), 1.0 - q["close_yes_mid"].to_numpy())):
        d = q[["game_id", "kind", "ticker", "strike"]].rename(columns={"kind": "market"}).copy()
        d["side"], d["p_model"], d["price"], d["entry_mid"], d["close_mid"] = side, pm, price, emid, cmid
        d["spread"] = (q["ask"] - q["bid"]).to_numpy()
        sides.append(d)
    c = pd.concat(sides, ignore_index=True)
    c = c[c["price"].between(p.min_price, p.max_price)].copy()
    c["fee"] = _fee_per_contract(c["price"].to_numpy(), p)
    c["edge"] = c["p_model"] - c["price"] - c["fee"]
    c = c.sort_values(["game_id", "market", "edge", "ticker", "side"], ascending=[True, True, False, True, True])
    return c.groupby(["game_id", "market"], sort=False).head(1).reset_index(drop=True)


def settle(bets: pd.DataFrame, games: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Attach the result of each bet (final games only; others are dropped)."""
    fin = games.loc[games["status"].eq("final"), ["game_id", "home_win", "total"]]
    d = bets.merge(fin, on="game_id", how="inner")
    yes_wins = np.where(d["market"].eq("winner"), d["home_win"].astype(float),
                        (d["total"].astype(float) > d["strike"]).astype(float))
    d["win"] = np.where(d["side"].eq("yes"), yes_wins, 1.0 - yes_wins)
    d["stake"] = p.contracts * (d["price"] + d["fee"])
    d["profit"] = p.contracts * d["win"] - d["stake"]
    d["clv"] = d["close_mid"] - d["price"]
    d["clv_net"] = d["clv"] - d["fee"]
    d["move"] = d["close_mid"] - d["entry_mid"]
    return d.drop(columns=["home_win", "total"])


# ------------------------------------------------------------------- stats --
def bootstrap_roi(profit: np.ndarray, stake: np.ndarray, reps: int, seed: int, level: float = 0.95
                  ) -> tuple[float, float]:
    """Percentile interval for ``sum(profit) / sum(stake)`` resampling bets with replacement."""
    n = len(profit)
    if n < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    out = []
    for k in range(0, reps, 500):                      # chunks keep memory small
        idx = rng.integers(0, n, size=(min(500, reps - k), n))
        out.append(profit[idx].sum(axis=1) / stake[idx].sum(axis=1))
    roi = np.concatenate(out)
    a = (1.0 - level) / 2.0
    return float(np.quantile(roi, a)), float(np.quantile(roi, 1.0 - a))


def summarize(settled: pd.DataFrame, p: StrategyParams) -> dict[str, Any]:
    """Bets, staked, profit, ROI with CI, hit rate, average edge and CLV for a set of settled bets."""
    n = len(settled)
    if n == 0:
        return {"bets": 0}
    profit, stake = settled["profit"].to_numpy(float), settled["stake"].to_numpy(float)
    lo, hi = bootstrap_roi(profit, stake, p.bootstrap_reps, p.seed)
    clv = settled["clv"].dropna()
    return {"bets": int(n), "staked": float(stake.sum()), "profit": float(profit.sum()),
            "roi": float(profit.sum() / stake.sum()), "roi_lo": lo, "roi_hi": hi,
            "win_rate": float(settled["win"].mean()), "avg_price": float(settled["price"].mean()),
            "avg_edge": float(settled["edge"].mean()), "avg_fee_cents": float(100 * settled["fee"].mean()),
            "avg_clv_cents": float(100 * clv.mean()) if len(clv) else float("nan"),
            "avg_clv_net_cents": float(100 * settled["clv_net"].dropna().mean()) if len(clv) else float("nan"),
            "avg_move_cents": float(100 * settled["move"].dropna().mean()) if len(clv) else float("nan"),
            "clv_positive": float((clv > 0).mean()) if len(clv) else float("nan")}


def by_threshold(cands: pd.DataFrame, p: StrategyParams, thresholds: Sequence[float] | None = None
                 ) -> list[dict[str, Any]]:
    """:func:`summarize` for every threshold (``cands`` already settled)."""
    return [{"threshold": float(t), **summarize(cands[cands["edge"] >= t], p)} for t in (thresholds or p.thresholds)]


def choose_threshold(rows: Sequence[Mapping[str, Any]], min_bets: int) -> float | None:
    """The threshold with the highest ROI among those with at least ``min_bets`` bets (ties: the lower one).

    ``None`` (= don't bet) if no threshold has enough bets or the best ROI is not positive.
    """
    ok = [r for r in rows if r.get("bets", 0) >= min_bets]
    if not ok:
        return None
    best = max(ok, key=lambda r: (round(r["roi"], 12), -r["threshold"]))
    return float(best["threshold"]) if best["roi"] > 0 else None
