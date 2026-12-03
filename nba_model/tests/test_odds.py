"""Price conversions: American odds, vig removal, Kalshi quotes, ladder -> total line, fees."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.ingest.odds import (
    american_to_prob,
    kalshi_fee,
    kalshi_mid,
    parse_price,
    prob_to_american,
    remove_vig,
    remove_vig_frame,
    total_line_from_ladder,
)


@pytest.mark.parametrize("odds,p", [(150, 0.4), (-150, 0.6), (100, 0.5), (-100, 0.5), (-310, 310 / 410)])
def test_american_to_prob(odds, p):
    assert american_to_prob(odds) == pytest.approx(p)


def test_american_to_prob_rejects_invalid_and_passes_nan():
    with pytest.raises(ValueError):
        american_to_prob(50)
    assert math.isnan(american_to_prob(float("nan")))
    assert math.isnan(american_to_prob(None))


@pytest.mark.parametrize("p", [0.2, 0.5, 0.65, 0.9])
def test_prob_to_american_round_trip(p):
    assert american_to_prob(prob_to_american(p)) == pytest.approx(p)


@pytest.mark.parametrize("method", ["multiplicative", "power", "additive"])
def test_remove_vig_sums_to_one_and_keeps_order(method):
    pa, pb = american_to_prob(-155), american_to_prob(135)  # overround ~3.3%
    qa, qb = remove_vig(pa, pb, method)
    assert qa + qb == pytest.approx(1.0)
    assert qa > qb and qa < pa and qb < pb


def test_remove_vig_methods_differ_as_documented():
    pa, pb = american_to_prob(-400), american_to_prob(300)
    mult = remove_vig(pa, pb, "multiplicative")
    power = remove_vig(pa, pb, "power")
    assert mult[0] == pytest.approx(pa / (pa + pb))
    # power puts more of the margin on the longshot -> favourite keeps more probability
    assert power[0] > mult[0]
    add = remove_vig(pa, pb, "additive")
    assert pa - add[0] == pytest.approx(pb - add[1])


def test_remove_vig_no_overround_is_identity_and_nan_propagates():
    assert remove_vig(0.3, 0.7, "power") == pytest.approx((0.3, 0.7))
    assert all(math.isnan(x) for x in remove_vig(float("nan"), 0.5))
    with pytest.raises(ValueError):
        remove_vig(0.5, 0.55, "bogus")


def test_remove_vig_frame():
    a, b = pd.Series([0.6, np.nan]), pd.Series([0.45, 0.5])
    qa, qb = remove_vig_frame(a, b, "multiplicative")
    assert qa.iloc[0] == pytest.approx(0.6 / 1.05) and np.isnan(qa.iloc[1])


def test_parse_price_and_mid():
    assert parse_price("0.3900") == pytest.approx(0.39)
    assert parse_price(39) == pytest.approx(0.39)          # legacy cents
    assert math.isnan(parse_price(None)) and math.isnan(parse_price("x"))
    assert kalshi_mid(0.38, 0.40) == pytest.approx(0.39)
    assert math.isnan(kalshi_mid(0.0, 1.0))                # empty book
    assert math.isnan(kalshi_mid(float("nan"), 0.4))


def test_total_line_recovers_normal_median():
    mu, sd = 228.3, 18.0
    strikes = [221.5, 224.5, 227.5, 230.5, 233.5]
    p_over = [1 - norm.cdf(k, mu, sd) for k in strikes]
    assert total_line_from_ladder(strikes, p_over, sd) == pytest.approx(mu, abs=1e-6)
    assert total_line_from_ladder([230.5], [0.5], sd) == pytest.approx(230.5)
    assert math.isnan(total_line_from_ladder([230.5], [float("nan")], sd))


def test_kalshi_fee():
    # 0.07 * 1 * 0.5 * 0.5 = 0.0175 -> rounded up to the cent
    assert kalshi_fee(0.5) == pytest.approx(0.02)
    assert kalshi_fee(0.5, contracts=100) == pytest.approx(1.75)
    assert kalshi_fee(0.5, contracts=100, maker=True) == pytest.approx(0.44)   # 0.4375 -> 0.44
    assert kalshi_fee(0.5, rounding="micro") == pytest.approx(0.0175)
    assert kalshi_fee(0.3, contracts=10, rounding="none") == pytest.approx(0.07 * 10 * 0.21)
    assert kalshi_fee(0.0) == 0.0
    with pytest.raises(ValueError):
        kalshi_fee(39)
