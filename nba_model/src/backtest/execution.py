"""Resting (maker) orders instead of taking the price: a simulation from stored 1-minute candles.

**Research only: nothing here places, routes or simulates sending an order to anyone.** It replays stored
price history to ask what a resting limit order *would* have done.

At the decision snapshot (``t24h`` / ``t6h`` / ``t1h``) each game and market gets one resting order on the side
and strike with the largest edge **at the maker price**:

* ``join``: buy YES at the best YES bid, or buy NO at ``1 - best YES ask`` (the best NO bid);
* ``improve``: one cent better than that, if the spread is wider than one cent.

``edge = p_model(side) - price - maker_fee(price) / contracts``, maker fee = ``maker_multiplier`` (0.25) x
the taker formula, rounded up to the cent per order as the taker fee is. The order rests until the
scheduled tip-off and is then cancelled.

**Fills** use only candles that end after the decision and at or before tip-off:

* ``through`` (conservative, the main rule): a trade printed strictly through the order's price (YES
  traded below a YES bid; above ``1 - price`` for a NO bid). Under price-time priority every order at our
  price is filled before a trade can print through it, so the order would have been filled wherever it
  sat in the queue.
* ``touch`` (optimistic): a trade at the order's price, or the opposite quote reaching it.

Either rule ignores that a real order changes the book. Fills happen when the price moves against the
order, so the filled orders are an adversely selected set; the report shows how much (closing-line value
of filled orders vs all orders).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..ingest import kalshi as K
from ..ingest.odds import kalshi_fee
from . import strategy as S

PRICE_RULES = ("join", "improve")
FILL_RULES = ("through", "touch")


@dataclass(frozen=True)
class MakerParams:
    """How the resting order is priced and when it counts as filled."""

    price_rule: str = "join"
    fill_rule: str = "through"
    maker_multiplier: float = 0.25

    def __post_init__(self) -> None:
        if self.price_rule not in PRICE_RULES or self.fill_rule not in FILL_RULES:
            raise ValueError(f"unknown rule {self.price_rule!r} / {self.fill_rule!r}")


def maker_fee(price: float, p: S.StrategyParams, m: MakerParams) -> float:
    """Maker fee per contract (one order of ``p.contracts``)."""
    return kalshi_fee(price, p.contracts, maker=True, coef=p.fees.taker_coef, maker_multiplier=m.maker_multiplier,
                      rounding=p.fees.rounding) / p.contracts


# ------------------------------------------------------------------ candles --
def candle_extremes(candles: list[dict]) -> pd.DataFrame:
    """``end_ts, volume, trade_low, trade_high, ask_low, bid_high`` per 1-minute candle (either API schema)."""
    def f(d: dict | None, key: str) -> float:
        v = K._field(d, key, "_dollars")
        return K._f(v)

    rows = [(int(c["end_period_ts"]), float(K._field(c, "volume", "_fp") or 0.0), f(c.get("price"), "low"),
             f(c.get("price"), "high"), f(c.get("yes_ask"), "low"), f(c.get("yes_bid"), "high")) for c in candles]
    return pd.DataFrame(rows, columns=["end_ts", "volume", "trade_low", "trade_high", "ask_low", "bid_high"])


def load_candles(client: K.KalshiClient, tickers: pd.DataFrame, hours_before: Mapping[str, float],
                 pad_minutes: float) -> dict[str, pd.DataFrame]:
    """Cached candle windows of ``tickers`` (``ticker, tipoff_utc``): ticker -> :func:`candle_extremes`."""
    out = {}
    for r in tickers.drop_duplicates("ticker").itertuples(index=False):
        tip = int(pd.Timestamp(r.tipoff_utc).timestamp())
        start, end = K.window(tip, dict(hours_before), pad_minutes)
        path = client.store.path_for(K.SOURCE, client.candle_name(r.ticker, start, end, 1))
        if path.exists():
            out[r.ticker] = candle_extremes(K.read_gz_json(path).get("candlesticks") or [])
    return out


def filled(c: pd.DataFrame, side: str, price: float, after_ts: int, until_ts: int, rule: str
           ) -> tuple[bool, int | None]:
    """Would a resting order (``side`` = yes / no, at ``price``) placed at ``after_ts`` fill by ``until_ts``?"""
    w = c[(c["end_ts"] > after_ts) & (c["end_ts"] <= until_ts)]
    traded = w["volume"].to_numpy() > 0
    eps = 1e-9
    if side == "yes":
        hit = traded & (w["trade_low"].to_numpy() < price - eps) if rule == "through" else \
            (traded & (w["trade_low"].to_numpy() <= price + eps)) | (w["ask_low"].to_numpy() <= price + eps)
    else:
        a = 1.0 - price                                  # a NO bid at ``price`` = a YES offer at ``1 - price``
        hit = traded & (w["trade_high"].to_numpy() > a + eps) if rule == "through" else \
            (traded & (w["trade_high"].to_numpy() >= a - eps)) | (w["bid_high"].to_numpy() >= a - eps)
    idx = np.flatnonzero(hit)
    return (True, int(w["end_ts"].to_numpy()[idx[0]])) if idx.size else (False, None)


# ---------------------------------------------------------------- the orders --
def maker_candidates(pred: pd.DataFrame, entry: pd.DataFrame, close: pd.DataFrame, p: S.StrategyParams,
                     m: MakerParams) -> pd.DataFrame:
    """Best resting order per game and market at the maker price (no threshold applied yet).

    ``entry`` is :func:`src.backtest.strategy.quotes` at the decision snapshot plus ``target_utc``.
    Returns the columns of :func:`src.backtest.strategy.candidates` plus ``decision_utc``.
    """
    cols = ["game_id", "market", "ticker", "strike", "side", "p_model", "price", "fee", "edge", "entry_mid",
            "close_mid", "spread", "decision_utc"]
    q = entry[S._usable(entry, p) & entry["kind"].isin(p.markets)].merge(
        pred[["game_id", "p_home_win", "pred_total", "total_sd"]], on="game_id", how="inner")
    q = q.merge(close[["ticker", "mid"]].rename(columns={"mid": "close_yes_mid"}), on="ticker", how="left")
    if q.empty:
        return pd.DataFrame(columns=cols)
    p_yes = np.where(q["kind"].eq("winner"), q["p_home_win"],
                     1.0 - norm.cdf((q["strike"] - q["pred_total"]) / q["total_sd"]))
    bid, ask = q["bid"].to_numpy(float), q["ask"].to_numpy(float)
    step = 0.01 if m.price_rule == "improve" else 0.0
    better = (ask - bid) > 0.01 + 1e-9
    yes_price = np.where(better, bid + step, bid)
    no_price = np.where(better, 1.0 - ask + step, 1.0 - ask)
    sides = []
    for side, pm, price, emid, cmid in (("yes", p_yes, yes_price, q["mid"], q["close_yes_mid"]),
                                        ("no", 1.0 - p_yes, no_price, 1.0 - q["mid"], 1.0 - q["close_yes_mid"])):
        d = q[["game_id", "kind", "ticker", "strike", "target_utc"]].rename(
            columns={"kind": "market", "target_utc": "decision_utc"}).copy()
        d["side"], d["p_model"], d["price"] = side, pm, np.round(price, 4)
        d["entry_mid"], d["close_mid"] = np.asarray(emid, float), np.asarray(cmid, float)
        d["spread"] = ask - bid
        sides.append(d)
    c = pd.concat(sides, ignore_index=True)
    c = c[c["price"].between(p.min_price, p.max_price)].copy()
    c["fee"] = [maker_fee(float(x), p, m) for x in c["price"]]
    c["edge"] = c["p_model"] - c["price"] - c["fee"]
    c = c.sort_values(["game_id", "market", "edge", "ticker", "side"], ascending=[True, True, False, True, True])
    return c.groupby(["game_id", "market"], sort=False).head(1).reset_index(drop=True)[cols]


def simulate(cands: pd.DataFrame, candles: Mapping[str, pd.DataFrame], tips: Mapping[str, pd.Timestamp],
             rule: str) -> pd.DataFrame:
    """Attach ``filled`` / ``fill_utc`` to each resting order (orders without candles are not filled)."""
    f, t = [], []
    for r in cands.itertuples(index=False):
        c = candles.get(r.ticker)
        if c is None:
            f.append(False)
            t.append(pd.NaT)
            continue
        ok, ts = filled(c, r.side, float(r.price), int(pd.Timestamp(r.decision_utc).timestamp()),
                        int(pd.Timestamp(tips[r.game_id]).timestamp()), rule)
        f.append(ok)
        t.append(pd.Timestamp(ts, unit="s", tz="UTC") if ok else pd.NaT)
    return cands.assign(filled=f, fill_utc=t)


def summarize_orders(orders: pd.DataFrame, p: S.StrategyParams) -> list[dict[str, Any]]:
    """Per threshold: orders placed, filled, fill rate, and the filled orders' ROI / CLV (settled)."""
    rows = []
    for th in p.thresholds:
        o = orders[orders["edge"] >= th]
        fl = o[o["filled"]]
        r: dict[str, Any] = {"threshold": float(th), "orders": int(len(o)), "fills": int(len(fl)),
                             "fill_rate": float(len(fl) / len(o)) if len(o) else float("nan")}
        if len(o):
            r["clv_all_orders_cents"] = float(100 * o["clv"].mean())
        s = S.summarize(fl, p)
        r.update({k: v for k, v in s.items() if k != "bets"})
        rows.append(r)
    return rows


def run(pred: pd.DataFrame, snapshots: pd.DataFrame, games: pd.DataFrame, candles: Mapping[str, pd.DataFrame],
        snapshot: str, p: S.StrategyParams, m: MakerParams, split: str = "market_validate") -> dict[str, Any]:
    """Resting orders at one snapshot on one split: per market, the threshold table and the chosen threshold."""
    mv = pred[pred["split"].eq(split)]
    s = snapshots[snapshots["snapshot"].eq(snapshot)]
    entry = S.quotes(snapshots, snapshot).assign(target_utc=s["target_utc"].to_numpy())
    close = S.quotes(snapshots, p.close_snapshot)
    cands = maker_candidates(mv, entry, close, p, m)
    tips = dict(zip(games["game_id"], games["tipoff_utc"]))
    orders = S.settle(simulate(cands, candles, tips, m.fill_rule), games, p)
    out: dict[str, Any] = {"snapshot": snapshot, "price_rule": m.price_rule, "fill_rule": m.fill_rule}
    for mk in p.markets:
        om = orders[orders["market"].eq(mk)]
        rows = summarize_orders(om, p)
        ok = [dict(r, bets=r["fills"]) for r in rows]
        chosen = S.choose_threshold(ok, p.min_bets)
        fl = om[om["filled"]]
        out[mk] = {"by_threshold": rows, "chosen_threshold": chosen,
                   "selection_check": _halves_check(fl, games, p) if len(fl) else []}
    out["orders"] = orders
    return out


def _halves_check(fl: pd.DataFrame, games: pd.DataFrame, p: S.StrategyParams) -> list[dict[str, Any]]:
    from .backtest import selection_check
    return selection_check(fl, games, p)
