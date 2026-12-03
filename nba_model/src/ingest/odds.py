"""Price conversions: American odds, vig removal, Kalshi quotes, totals ladders, Kalshi fees.

Vig (bookmaker margin) removal
------------------------------
A two-way sportsbook market quotes odds whose raw implied probabilities sum
to more than 1 (the *overround*). Methods implemented:

* ``multiplicative`` (default) - divide each raw probability by their sum.
  Simple and standard; spreads the margin proportionally.
* ``power`` - find k with p_a**k + p_b**k = 1 and use p**k. Puts relatively
  more of the margin on the longshot, which matches the favourite-longshot
  bias usually seen in betting markets.
* ``additive`` - subtract half the overround from each side.

Kalshi
------
A Kalshi binary contract pays $1 if YES. Its price *is* an implied
probability, so there is no vig to remove; the bid/ask spread plays that role.
The market's implied probability is the mid ``(yes_bid + yes_ask) / 2``; the
price to *buy* YES is ``yes_ask`` and to buy NO is ``1 - yes_bid``.

Kalshi fees (``quadratic`` family, per the API docs' FeeType description)
--------------------------------------------------------------------------
Taker fee = ``coef * fee_multiplier * C * P * (1 - P)`` (C = contracts, P = price
in dollars). Series with ``quadratic_with_maker_fees`` also charge makers
``maker_multiplier`` (0.25) times that. ``coef`` (0.07, Kalshi's General
Trading Fees table) is a config parameter because the fee-schedule PDF could
not be fetched from this environment; verify before relying on it. Rounding:
``"cent"`` rounds each order's fee up to the next $0.01 (conservative, the
historical rule); ``"micro"`` rounds up to $0.000001 as in the current docs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm


# ------------------------------------------------------------ sportsbook ----
def american_to_prob(odds: float | int | None) -> float:
    """Raw implied probability of American odds (+150 -> 0.40, -150 -> 0.60)."""
    if odds is None or (isinstance(odds, float) and math.isnan(odds)):
        return float("nan")
    o = float(odds)
    if -100 < o < 100:
        raise ValueError(f"invalid American odds {odds!r}")
    return 100.0 / (o + 100.0) if o > 0 else -o / (-o + 100.0)


def prob_to_american(p: float) -> float:
    """American odds for a probability (fair, no vig)."""
    if not 0 < p < 1:
        raise ValueError(f"probability must be in (0, 1), got {p}")
    return -100.0 * p / (1 - p) if p >= 0.5 else 100.0 * (1 - p) / p


def remove_vig(p_a: float, p_b: float, method: str = "multiplicative") -> tuple[float, float]:
    """Remove the overround from a two-way market's raw implied probabilities.

    Args:
        p_a, p_b: Raw implied probabilities (sum usually > 1).
        method: ``multiplicative``, ``power`` or ``additive``.

    Returns:
        Fair probabilities summing to 1 (NaNs propagate).
    """
    if any(map(lambda x: x is None or math.isnan(x), (p_a, p_b))):
        return float("nan"), float("nan")
    total = p_a + p_b
    if method == "multiplicative":
        return p_a / total, p_b / total
    if method == "additive":
        half = (total - 1.0) / 2.0
        return p_a - half, p_b - half
    if method == "power":
        lo, hi = 0.01, 100.0
        for _ in range(200):          # bisection on f(k) = p_a^k + p_b^k - 1 (decreasing in k)
            k = 0.5 * (lo + hi)
            if p_a**k + p_b**k > 1.0:
                lo = k
            else:
                hi = k
        k = 0.5 * (lo + hi)
        qa, qb = p_a**k, p_b**k
        return qa / (qa + qb), qb / (qa + qb)
    raise ValueError(f"unknown vig method {method!r}")


def remove_vig_frame(p_a: pd.Series, p_b: pd.Series, method: str) -> tuple[pd.Series, pd.Series]:
    """Vectorized :func:`remove_vig` over two aligned Series."""
    out = [remove_vig(a, b, method) for a, b in zip(p_a.astype(float), p_b.astype(float))]
    qa = pd.Series([o[0] for o in out], index=p_a.index, dtype=float)
    qb = pd.Series([o[1] for o in out], index=p_a.index, dtype=float)
    return qa, qb


# ---------------------------------------------------------------- kalshi ----
def parse_price(x: object) -> float:
    """Kalshi price -> dollars in [0, 1]. Accepts dollar strings ("0.3900") or legacy cents ints."""
    if x is None:
        return float("nan")
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")
    if math.isnan(v):
        return v
    return v / 100.0 if v > 1.0 else v


def kalshi_mid(bid: float, ask: float) -> float:
    """Mid-price implied probability; NaN when either side is missing or the book is empty."""
    if any(map(lambda v: v is None or math.isnan(v), (bid, ask))):
        return float("nan")
    if bid <= 0.0 and ask >= 1.0:        # no resting orders on either side
        return float("nan")
    return 0.5 * (bid + ask)


def total_line_from_ladder(strikes: Sequence[float], p_over: Sequence[float], sd: float) -> float:
    """Market-implied median total from P(total > strike) at one or more strikes.

    Assumes total ~ Normal(mu, sd): each strike gives ``mu_k = k + sd * Phi^-1(p_k)``;
    estimates are averaged with weights ``p(1-p)`` (most informative near 50%).
    Probabilities are clipped to [0.02, 0.98]. Returns NaN if no usable strike.
    """
    k = np.asarray(strikes, dtype=float)
    p = np.asarray(p_over, dtype=float)
    ok = ~np.isnan(k) & ~np.isnan(p)
    if not ok.any():
        return float("nan")
    k, p = k[ok], np.clip(p[ok], 0.02, 0.98)
    mu = k + sd * norm.ppf(p)
    w = p * (1 - p)
    return float(np.sum(w * mu) / np.sum(w))


def kalshi_fee(
    price: float,
    contracts: float = 1.0,
    maker: bool = False,
    coef: float = 0.07,
    fee_multiplier: float = 1.0,
    maker_multiplier: float = 0.25,
    rounding: str = "cent",
) -> float:
    """Kalshi trading fee in dollars for one order (see module docstring)."""
    if not 0.0 <= price <= 1.0:
        raise ValueError(f"price must be in dollars [0, 1], got {price}")
    raw = coef * fee_multiplier * contracts * price * (1.0 - price)
    if maker:
        raw *= maker_multiplier
    if rounding == "cent":
        return math.ceil(round(raw * 100, 9)) / 100.0
    if rounding == "micro":
        return math.ceil(round(raw * 1e6, 6)) / 1e6
    if rounding == "none":
        return raw
    raise ValueError(f"unknown rounding {rounding!r}")
