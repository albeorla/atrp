"""Tests for trading cost models (backtest.costs).

Plain English: these tests prove the cost model is honest and pessimistic - the
thing that lets the platform reject strategies that only look good because they
ignored the cost of trading. We verify the charter market-impact law on
hand-computed numbers (impact grows with volatility, with the square root of
order size, and with 1/sqrt of liquidity), prove that doubling the order size
does NOT double the impact (the square-root law that makes big orders punishing
but not linearly so), check the total cost equals commission + half-spread +
impact on a worked example, and confirm the two unforgivable shortcuts are
guarded: a non-positive average daily volume (which would fabricate free,
infinite liquidity) raises, and costs are never negative.

We also pin the documented contract of the flat-basis-point model: it equals a
trivial bps-of-notional charge and is a FLOOR sanity check only - never the
evidence a strategy survives realistic costs.

Offline + deterministic: prices come either from hand-chosen constants (so the
arithmetic is checkable by hand) or from the Stage 1 synthetic adapter with a
fixed seed. No network, no credentials, no wall-clock reads.

Run via:
    cd <repo> && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_costs.py
"""

from __future__ import annotations

import math

import pytest

from backtest.costs import CostModel, FlatBpsCostModel, RealisticCostModel


# ---------------------------------------------------------------------------
# Exact-formula checks on hand-computed numbers.
# ---------------------------------------------------------------------------

def test_realistic_total_cost_hand_computed():
    """Total cost equals commission + half-spread + impact on a worked example.

    Numbers chosen so every term is exact in floating point:
      commission_per_share = 0.01, half_spread_bps = 2.0, impact_coef = 0.5
      price = 100.0, quantity = 100, sigma = 0.2, adv = 10_000
    Then:
      commission_cash  = 0.01 * 100              = 1.0
      half_spread_cash = (2/1e4) * 100 * 100     = 2.0
      participation    = 100 / 10_000            = 0.01
      impact_fraction  = 0.5 * 0.2 * sqrt(0.01)  = 0.5 * 0.2 * 0.1 = 0.01
      impact_cash      = 0.01 * 100 * 100        = 100.0
      total            = 1.0 + 2.0 + 100.0       = 103.0
    """
    m = RealisticCostModel(commission_per_share=0.01, half_spread_bps=2.0, impact_coef=0.5)
    c = m.cost(price=100.0, quantity=100, sigma=0.2, adv=10_000)
    commission = 0.01 * 100
    half_spread = (2.0 / 1e4) * 100.0 * 100
    impact_frac = 0.5 * 0.2 * math.sqrt(100 / 10_000)
    impact_cash = impact_frac * 100.0 * 100
    expected = commission + half_spread + impact_cash
    assert c == pytest.approx(expected)
    assert c == pytest.approx(103.0)
    # The exposed impact_fraction matches the law independently.
    assert m.impact_fraction(quantity=100, sigma=0.2, adv=10_000) == pytest.approx(0.01)


def test_impact_fraction_scales_linearly_with_sigma():
    """Impact fraction is linear in volatility: triple sigma -> triple impact."""
    m = RealisticCostModel(commission_per_share=0.0, half_spread_bps=0.0, impact_coef=0.3)
    base = m.impact_fraction(quantity=400, sigma=0.1, adv=5_000)
    tripled = m.impact_fraction(quantity=400, sigma=0.3, adv=5_000)
    assert tripled == pytest.approx(3.0 * base)


def test_impact_fraction_scales_as_sqrt_quantity_not_linear():
    """Doubling quantity multiplies impact by sqrt(2), NOT by 2 (square-root law).

    This is the load-bearing anti-fantasy property: a strategy cannot assume its
    big orders cost only proportionally more. Bigger orders hurt - but with
    diminishing marginal damage, so we prove the ratio is sqrt(2), not 2.
    """
    m = RealisticCostModel(commission_per_share=0.0, half_spread_bps=0.0, impact_coef=0.2)
    f1 = m.impact_fraction(quantity=1_000, sigma=0.25, adv=20_000)
    f2 = m.impact_fraction(quantity=2_000, sigma=0.25, adv=20_000)
    assert f2 / f1 == pytest.approx(math.sqrt(2.0))
    # Explicitly NOT linear.
    assert f2 / f1 != pytest.approx(2.0)
    # Quadrupling quantity exactly doubles the impact fraction (sqrt(4) == 2).
    f4 = m.impact_fraction(quantity=4_000, sigma=0.25, adv=20_000)
    assert f4 / f1 == pytest.approx(2.0)


def test_impact_fraction_scales_as_inverse_sqrt_adv():
    """Impact fraction scales as 1/sqrt(adv): less liquid -> more impact.

    Quartering ADV (4x less liquid) doubles the impact fraction, because
    sqrt(1/adv) doubles when adv is divided by 4.
    """
    m = RealisticCostModel(commission_per_share=0.0, half_spread_bps=0.0, impact_coef=0.4)
    liquid = m.impact_fraction(quantity=500, sigma=0.15, adv=40_000)
    illiquid = m.impact_fraction(quantity=500, sigma=0.15, adv=10_000)
    assert illiquid == pytest.approx(2.0 * liquid)


def test_impact_cash_scales_with_quantity_as_quantity_to_the_three_halves():
    """Impact CASH grows as quantity**1.5 (sqrt law fraction times linear notional).

    impact_cash = impact_coef*sigma*sqrt(q/adv) * price * q, so it grows like
    q * sqrt(q) = q**1.5. Doubling q multiplies impact cash by 2*sqrt(2).
    """
    m = RealisticCostModel(commission_per_share=0.0, half_spread_bps=0.0, impact_coef=0.2)
    c1 = m.cost(price=50.0, quantity=1_000, sigma=0.2, adv=30_000)
    c2 = m.cost(price=50.0, quantity=2_000, sigma=0.2, adv=30_000)
    assert c2 / c1 == pytest.approx(2.0 * math.sqrt(2.0))


# ---------------------------------------------------------------------------
# Sign handling, zero quantity, sells.
# ---------------------------------------------------------------------------

def test_sell_costs_same_as_buy_same_magnitude():
    """A sell (negative quantity) costs the same as a buy of equal magnitude.

    Cost uses abs(quantity): direction does not make trading free or cheaper.
    """
    m = RealisticCostModel(commission_per_share=0.01, half_spread_bps=3.0, impact_coef=0.3)
    buy = m.cost(price=80.0, quantity=250, sigma=0.18, adv=12_000)
    sell = m.cost(price=80.0, quantity=-250, sigma=0.18, adv=12_000)
    assert buy == pytest.approx(sell)
    assert buy > 0.0


def test_zero_quantity_costs_zero_realistic_and_flat():
    """Trading nothing costs nothing, for both models."""
    rm = RealisticCostModel(commission_per_share=0.01, half_spread_bps=5.0, impact_coef=0.5)
    fm = FlatBpsCostModel(bps=10.0)
    assert rm.cost(price=100.0, quantity=0, sigma=0.3, adv=10_000) == 0.0
    assert fm.cost(price=100.0, quantity=0, sigma=0.3, adv=10_000) == 0.0


def test_cost_is_never_negative_realistic_and_flat():
    """Cost is always >= 0 across a range of sizes, prices, sigmas, and signs."""
    rm = RealisticCostModel(commission_per_share=0.005, half_spread_bps=1.5, impact_coef=0.25)
    fm = FlatBpsCostModel(bps=4.0)
    for qty in (-5_000, -1, 0, 1, 100, 9_999):
        for price in (1.0, 50.0, 250.0):
            for sigma in (0.0, 0.05, 0.4):
                assert rm.cost(price=price, quantity=qty, sigma=sigma, adv=8_000) >= 0.0
                assert fm.cost(price=price, quantity=qty, sigma=sigma, adv=8_000) >= 0.0


# ---------------------------------------------------------------------------
# Guards: no free liquidity, bad inputs raise (not assert).
# ---------------------------------------------------------------------------

def test_nonpositive_adv_raises_realistic():
    """adv <= 0 raises ValueError: no fabricated free, infinite liquidity."""
    m = RealisticCostModel()
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=0.2, adv=0.0)
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=0.2, adv=-5.0)


def test_nonpositive_adv_raises_flat():
    """The flat-bps floor model also refuses to fabricate liquidity (adv<=0 raises)."""
    m = FlatBpsCostModel(bps=5.0)
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=0.2, adv=0.0)


def test_negative_sigma_and_price_raise():
    """A negative volatility or price is nonsensical and raises (not assert)."""
    m = RealisticCostModel()
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=-0.1, adv=10_000)
    with pytest.raises(ValueError):
        m.cost(price=-1.0, quantity=100, sigma=0.2, adv=10_000)


def test_nonfinite_inputs_raise():
    """NaN/inf inputs raise rather than silently producing a poisoned cost."""
    m = RealisticCostModel()
    with pytest.raises(ValueError):
        m.cost(price=math.nan, quantity=100, sigma=0.2, adv=10_000)
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=math.inf, adv=10_000)
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=0.2, adv=math.inf)


def test_negative_constructor_params_raise():
    """Negative commission/spread/impact/bps are rejected at construction."""
    with pytest.raises(ValueError):
        RealisticCostModel(commission_per_share=-0.01)
    with pytest.raises(ValueError):
        RealisticCostModel(half_spread_bps=-1.0)
    with pytest.raises(ValueError):
        RealisticCostModel(impact_coef=-0.1)
    with pytest.raises(ValueError):
        FlatBpsCostModel(bps=-1.0)


# ---------------------------------------------------------------------------
# Flat-bps model: matches bps*price*qty, is a floor only.
# ---------------------------------------------------------------------------

def test_flat_bps_matches_bps_times_price_times_qty():
    """FlatBpsCostModel charges exactly (bps/1e4)*price*abs(qty)."""
    m = FlatBpsCostModel(bps=8.0)
    c = m.cost(price=120.0, quantity=-300, sigma=0.5, adv=9_000)
    expected = (8.0 / 1e4) * 120.0 * 300
    assert c == pytest.approx(expected)


def test_flat_bps_ignores_sigma_and_size_unlike_realistic():
    """The flat model is size/vol-blind: per-share cost is constant regardless of size.

    This is exactly why it is a FLOOR sanity check only and never promotion
    evidence - it cannot show a strategy survives market impact, because it does
    not model impact at all. The realistic model's per-share cost grows with size;
    the flat model's does not.
    """
    fm = FlatBpsCostModel(bps=5.0)
    small_per_share = fm.cost(price=100.0, quantity=10, sigma=0.3, adv=10_000) / 10
    big_per_share = fm.cost(price=100.0, quantity=10_000, sigma=0.3, adv=10_000) / 10_000
    assert small_per_share == pytest.approx(big_per_share)

    rm = RealisticCostModel(commission_per_share=0.0, half_spread_bps=0.0, impact_coef=0.3)
    rm_small_ps = rm.cost(price=100.0, quantity=10, sigma=0.3, adv=10_000) / 10
    rm_big_ps = rm.cost(price=100.0, quantity=10_000, sigma=0.3, adv=10_000) / 10_000
    assert rm_big_ps > rm_small_ps


def test_flat_bps_docstring_marks_floor_only():
    """The flat model documents itself as a floor sanity check, never promotion evidence."""
    doc = FlatBpsCostModel.__doc__ or ""
    lowered = doc.lower()
    assert "floor" in lowered
    # It must explicitly disclaim being the evidence a strategy survives costs.
    assert "never the evidence" in lowered


# ---------------------------------------------------------------------------
# ABC contract.
# ---------------------------------------------------------------------------

def test_cost_model_is_abstract():
    """CostModel cannot be instantiated directly; it is an ABC."""
    with pytest.raises(TypeError):
        CostModel()  # type: ignore[abstract]


def test_both_models_are_cost_models():
    """Both concrete models satisfy the shared CostModel contract."""
    assert isinstance(RealisticCostModel(), CostModel)
    assert isinstance(FlatBpsCostModel(), CostModel)
