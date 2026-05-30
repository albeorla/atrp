"""Tests for the capacity / market-impact estimator (execution.capacity).

Plain English: these tests prove the capacity check is honest and pessimistic -
the thing that stops a strategy from being promoted on a paper edge that only
exists at a tiny account size. We prove three behaviors the platform relies on:

  1. The capacity ceiling (how much money you can deploy before your orders move
     the market past a tolerance) SHRINKS as the traded universe gets less liquid.
     Less liquidity means a smaller account before you start shoving the price.

  2. The impact-adjusted edge (gross edge minus the impact your own orders cause)
     SHRINKS as you deploy more money. Bigger orders, more impact, less surviving
     edge - and eventually the edge goes to zero or negative.

  3. A strategy whose order size at a given deployment causes more impact than the
     tolerance allows is FLAGGED as capacity-constrained. The flag actually trips
     here (non-vacuous), and the ceiling is a finite, positive dollar figure.

The estimator shares the charter market-impact law with the cost model, so the
numbers in these tests line up with the cost-model tests by construction.

Offline + deterministic: all inputs are hand-chosen constants so the ceiling and
the flag are exactly predictable. No network, no credentials, no wall-clock.

Run via:
    cd <repo> && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_capacity.py
"""

from __future__ import annotations

import math

import pytest

from execution.capacity import CapacityEstimate, estimate_capacity, impact_adjusted_edge


# ---------------------------------------------------------------------------
# 1. Ceiling shrinks as liquidity (ADV) shrinks.
# ---------------------------------------------------------------------------

def test_capacity_ceiling_decreases_as_adv_decreases():
    """Less liquid universe -> smaller capacity ceiling (monotone in ADV)."""
    common = dict(
        turnover=0.2, price=100.0, sigma=0.2, impact_coef=0.3, impact_tolerance=0.02
    )
    liquid = estimate_capacity(adv=1_000_000, **common)
    medium = estimate_capacity(adv=100_000, **common)
    illiquid = estimate_capacity(adv=10_000, **common)
    assert liquid.capacity_ceiling > medium.capacity_ceiling > illiquid.capacity_ceiling
    # Ceiling is linear in ADV (participation cap is fixed by the tolerance), so a
    # 10x more liquid universe holds ~10x more money.
    assert liquid.capacity_ceiling == pytest.approx(10.0 * medium.capacity_ceiling)


def test_capacity_ceiling_is_finite_and_positive_nonvacuous():
    """The ceiling is a finite, positive dollar figure for sane inputs (non-vacuous).

    Hand-computed:
      participation_at_ceiling = (tol / (impact_coef*sigma))**2
                               = (0.02 / (0.3*0.2))**2 = (0.02/0.06)**2 = (1/3)**2
                               = 0.111111...
      order_shares_at_ceiling  = 0.1111... * 50_000 = 5555.55...
      capacity_ceiling         = 5555.55... * 100 / 0.25 = 2_222_222.22...
    """
    est = estimate_capacity(
        turnover=0.25, adv=50_000, price=100.0, sigma=0.2, impact_coef=0.3,
        impact_tolerance=0.02,
    )
    assert math.isfinite(est.capacity_ceiling)
    assert est.capacity_ceiling > 0.0
    participation = (0.02 / (0.3 * 0.2)) ** 2
    expected = participation * 50_000 * 100.0 / 0.25
    assert est.participation_at_ceiling == pytest.approx(participation)
    assert est.capacity_ceiling == pytest.approx(expected)


def test_ceiling_decreases_as_volatility_rises():
    """Bouncier universe -> smaller ceiling (impact rises with sigma)."""
    common = dict(turnover=0.2, adv=200_000, price=80.0, impact_coef=0.3, impact_tolerance=0.02)
    calm = estimate_capacity(sigma=0.1, **common)
    wild = estimate_capacity(sigma=0.4, **common)
    assert wild.capacity_ceiling < calm.capacity_ceiling


# ---------------------------------------------------------------------------
# 2. Impact-adjusted edge decreases as deployed size increases.
# ---------------------------------------------------------------------------

def test_impact_adjusted_edge_decreases_with_deployed_size():
    """Deploy more money -> less of the gross edge survives (monotone decreasing)."""
    common = dict(
        gross_edge=0.01, turnover=0.2, adv=100_000, price=100.0, sigma=0.2, impact_coef=0.3
    )
    small = impact_adjusted_edge(deployed_capital=1_000_000, **common)
    medium = impact_adjusted_edge(deployed_capital=10_000_000, **common)
    large = impact_adjusted_edge(deployed_capital=50_000_000, **common)
    assert small > medium > large


def test_impact_adjusted_edge_can_go_negative_at_large_size():
    """At a large enough size the impact exceeds the gross edge: net edge < 0.

    A 1% gross edge cannot survive arbitrarily large orders. We deploy enough that
    the modeled impact fraction exceeds 0.01, driving the net edge negative - the
    honest verdict that the strategy trades its edge away at that size.
    """
    net = impact_adjusted_edge(
        gross_edge=0.01, deployed_capital=500_000_000, turnover=0.5,
        adv=50_000, price=100.0, sigma=0.3, impact_coef=0.3,
    )
    assert net < 0.0


def test_impact_adjusted_edge_matches_gross_minus_impact_hand_computed():
    """net_edge == gross_edge - impact_fraction at the deployed size (worked example).

    deployed=1_000_000, turnover=0.2 -> traded notional 200_000, at price 100 ->
    order_shares = 2_000. adv=100_000 -> participation 0.02.
    impact_fraction = 0.3 * 0.2 * sqrt(0.02) = 0.06 * 0.14142... = 0.0084852...
    net = 0.01 - 0.0084852... = 0.0015147...
    """
    impact_frac = 0.3 * 0.2 * math.sqrt(2_000 / 100_000)
    expected = 0.01 - impact_frac
    net = impact_adjusted_edge(
        gross_edge=0.01, deployed_capital=1_000_000, turnover=0.2,
        adv=100_000, price=100.0, sigma=0.2, impact_coef=0.3,
    )
    assert net == pytest.approx(expected)


# ---------------------------------------------------------------------------
# 3. Capacity-constrained flag trips when impact at size exceeds tolerance.
# ---------------------------------------------------------------------------

def test_capacity_constrained_flag_trips_above_ceiling():
    """A size whose impact exceeds the tolerance is flagged capacity-constrained.

    We first find the ceiling, then deploy comfortably more than it and assert the
    flag trips and the modeled impact exceeds the tolerance. Non-vacuous: the same
    inputs at a size below the ceiling are NOT flagged.
    """
    common = dict(
        turnover=0.25, adv=50_000, price=100.0, sigma=0.2, impact_coef=0.3,
        impact_tolerance=0.02,
    )
    ceiling = estimate_capacity(**common).capacity_ceiling

    over = estimate_capacity(deployed_capital=ceiling * 4.0, **common)
    assert over.capacity_constrained is True
    assert over.impact_fraction_at_deployed > 0.02

    under = estimate_capacity(deployed_capital=ceiling * 0.25, **common)
    assert under.capacity_constrained is False
    assert under.impact_fraction_at_deployed < 0.02


def test_at_ceiling_impact_equals_tolerance():
    """Deploying exactly the ceiling puts the impact fraction right at the tolerance."""
    common = dict(
        turnover=0.25, adv=50_000, price=100.0, sigma=0.2, impact_coef=0.3,
        impact_tolerance=0.02,
    )
    ceiling = estimate_capacity(**common).capacity_ceiling
    at = estimate_capacity(deployed_capital=ceiling, **common)
    assert at.impact_fraction_at_deployed == pytest.approx(0.02)
    # At exactly the tolerance it is not yet over (strict inequality defines breach).
    assert at.capacity_constrained is False


# ---------------------------------------------------------------------------
# Degenerate / honesty guards.
# ---------------------------------------------------------------------------

def test_zero_impact_model_is_flagged_not_waved_through():
    """A model with no modeled impact (impact_coef or sigma == 0) is NOT waved through.

    An unbounded ceiling looks like infinite capacity - exactly the optimistic
    fantasy we refuse to manufacture. We surface it as capacity_constrained=True
    with an infinite ceiling, so the promotion path cannot read it as 'fine'.
    """
    est = estimate_capacity(
        turnover=0.2, adv=100_000, price=100.0, sigma=0.0, impact_coef=0.3,
        impact_tolerance=0.02,
    )
    assert math.isinf(est.capacity_ceiling)
    assert est.capacity_constrained is True


def test_nonpositive_adv_raises():
    """adv <= 0 raises: no fabricated infinite liquidity / infinite ceiling."""
    with pytest.raises(ValueError):
        estimate_capacity(
            turnover=0.2, adv=0.0, price=100.0, sigma=0.2, impact_coef=0.3
        )
    with pytest.raises(ValueError):
        estimate_capacity(
            turnover=0.2, adv=-1.0, price=100.0, sigma=0.2, impact_coef=0.3
        )


def test_nonpositive_turnover_and_price_raise():
    """A non-trading strategy or a bad price raises rather than silently passing."""
    with pytest.raises(ValueError):
        estimate_capacity(turnover=0.0, adv=100_000, price=100.0, sigma=0.2, impact_coef=0.3)
    with pytest.raises(ValueError):
        estimate_capacity(turnover=0.2, adv=100_000, price=0.0, sigma=0.2, impact_coef=0.3)


def test_nonpositive_tolerance_raises():
    """A non-positive impact tolerance is nonsensical and raises."""
    with pytest.raises(ValueError):
        estimate_capacity(
            turnover=0.2, adv=100_000, price=100.0, sigma=0.2, impact_coef=0.3,
            impact_tolerance=0.0,
        )


def test_capacity_estimate_is_frozen_dataclass():
    """The result is an immutable record (frozen dataclass)."""
    est = estimate_capacity(
        turnover=0.2, adv=100_000, price=100.0, sigma=0.2, impact_coef=0.3
    )
    assert isinstance(est, CapacityEstimate)
    with pytest.raises(Exception):
        est.capacity_ceiling = 1.0  # type: ignore[misc]
