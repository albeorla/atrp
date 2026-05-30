"""Capacity and market-impact estimation: how much money before you move the market.

Plain English: a strategy can look wonderful on a tiny account and be worthless
on a large one, because the bigger your orders are relative to how much the stock
normally trades, the more you shove the price against yourself. This module
answers two honest questions:

  1. Capacity ceiling: how much money (assets under management) can this strategy
     deploy before its required order size starts moving the market beyond a
     tolerance we are willing to accept? Above that dollar figure, the strategy is
     "capacity-constrained" - its paper edge is a fantasy at that size.

  2. Impact-adjusted edge: at a given deployed size, how much of the strategy's
     gross paper edge actually survives after we subtract the market impact its
     own orders cause? An edge that evaporates at realistic size is not an edge.

Why this is load-bearing: capacity is a HARD CONSTRAINT on promotion (charter
section 7, module_interfaces "execution" invariant). A strategy whose edge dies
at realistic size, or whose orders would move the market, does NOT pass on raw
backtest numbers alone. This module exposes that honestly and PESSIMISTICALLY; it
must never fabricate optimistic capacity. The default posture is to flag, not to
wave through.

It shares the charter market-impact law with the cost model (the impact FRACTION
is ``impact_coef * sigma * sqrt(participation)``) by reusing
``backtest.costs.RealisticCostModel.impact_fraction`` directly, so capacity and
costs cannot drift apart.

Guards RAISE (``ValueError``), never bare ``assert`` (stripped under ``python -O``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from backtest.costs import RealisticCostModel

__all__ = [
    "CapacityEstimate",
    "estimate_capacity",
    "impact_adjusted_edge",
]


@dataclass(frozen=True)
class CapacityEstimate:
    """Result of a capacity analysis for one strategy on one universe's liquidity.

    Fields (all cash figures in the same currency as ``price``):
      - ``capacity_ceiling``: the largest AUM (dollars deployed) at which the
        per-bar order size still keeps the modeled impact fraction at or below the
        tolerance. Deploy more than this and you breach the tolerance. Finite and
        > 0 for sane inputs.
      - ``impact_tolerance``: the impact-fraction threshold used (e.g. 0.02 = the
        order may move the price at most 2% against itself).
      - ``participation_at_ceiling``: the order's share of average daily volume
        (``order_shares / adv``) right at the ceiling - the participation rate the
        tolerance pins down.
      - ``deployed_capital``: the AUM the impact-adjusted edge was evaluated at
        (the size the caller asked about), or ``None`` if only the ceiling was
        requested.
      - ``impact_fraction_at_deployed``: modeled impact fraction at
        ``deployed_capital`` (``None`` if not evaluated).
      - ``gross_edge``: the strategy's gross per-trade edge as a fraction of
        notional, as supplied by the caller (``None`` if not evaluated).
      - ``net_edge_at_deployed``: gross edge minus the impact fraction at
        ``deployed_capital`` (``None`` if not evaluated). This is the honest
        edge that survives the strategy's own footprint at that size.
      - ``capacity_constrained``: True if the deployed size breaches the tolerance
        OR (when no size was supplied) is a documented overall flag - see
        ``estimate_capacity``. When True, the strategy does NOT pass on raw numbers.
    """

    capacity_ceiling: float
    impact_tolerance: float
    participation_at_ceiling: float
    deployed_capital: float | None
    impact_fraction_at_deployed: float | None
    gross_edge: float | None
    net_edge_at_deployed: float | None
    capacity_constrained: bool


def _order_shares(*, deployed_capital: float, turnover: float, price: float) -> float:
    """Per-bar order size in shares implied by AUM, turnover, and price.

    Plain English: if you deploy ``deployed_capital`` dollars and the strategy
    trades a fraction ``turnover`` of the book each bar, the traded notional per
    bar is ``deployed_capital * turnover`` dollars, which at ``price`` per share is
    that many dollars divided by the price. This is the order the market actually
    has to absorb.
    """
    traded_notional = deployed_capital * turnover
    return traded_notional / price


def estimate_capacity(
    *,
    turnover: float,
    adv: float,
    price: float,
    sigma: float,
    impact_coef: float,
    impact_tolerance: float = 0.02,
    deployed_capital: float | None = None,
    gross_edge: float | None = None,
) -> CapacityEstimate:
    """Estimate a strategy's capacity ceiling and (optionally) its edge at a size.

    Plain English of the model: each bar the strategy turns over a fraction
    ``turnover`` of whatever capital is deployed. The traded notional per bar is
    ``deployed_capital * turnover``; in shares that is ``traded_notional / price``.
    The market impact that order causes follows the charter square-root law (shared
    with the cost model): ``impact_fraction = impact_coef * sigma * sqrt(order_shares / adv)``.

    Capacity ceiling: we solve for the largest deployed capital whose order size
    keeps ``impact_fraction <= impact_tolerance``. Setting impact_fraction equal to
    the tolerance and inverting the square-root law:

        participation_at_ceiling = (impact_tolerance / (impact_coef * sigma)) ** 2
        order_shares_at_ceiling  = participation_at_ceiling * adv
        capacity_ceiling         = order_shares_at_ceiling * price / turnover

    Because impact grows with the square root of participation, the ceiling falls
    as liquidity (``adv``) falls and as volatility (``sigma``) rises - less liquid
    or bouncier names hold less money. This is intentionally pessimistic.

    Impact-adjusted edge (only if ``deployed_capital`` and ``gross_edge`` given):
    at the requested size we compute the impact fraction the strategy's own orders
    cause and subtract it from the gross edge. ``net_edge = gross_edge - impact``.
    A net edge at or below zero means the strategy trades its edge away at that
    size.

    ``capacity_constrained`` is True when a requested ``deployed_capital`` produces
    an impact fraction strictly above ``impact_tolerance`` (the size moves the
    market past what we accept). When no size is requested, it is True iff the
    ceiling is not finite-and-positive (a degenerate, unconstrained-looking model
    we refuse to wave through) - by default for sane inputs it is False there, and
    the caller is expected to compare a real deployed size against the ceiling.

    Raises ``ValueError`` on non-positive ``adv``/``price``/``turnover``, negative
    ``sigma``/``impact_coef``, or non-positive ``impact_tolerance`` - we never
    fabricate liquidity or a free, infinite ceiling.
    """
    if not math.isfinite(adv) or adv <= 0.0:
        raise ValueError(
            f"adv must be finite and > 0, got {adv!r}: a non-positive ADV would "
            "fabricate infinite free liquidity and an infinite capacity ceiling."
        )
    if not math.isfinite(price) or price <= 0.0:
        raise ValueError(f"price must be finite and > 0, got {price!r}")
    if not math.isfinite(turnover) or turnover <= 0.0:
        raise ValueError(
            f"turnover must be finite and > 0, got {turnover!r}: a strategy that "
            "never trades has no capacity question to answer."
        )
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
    if not math.isfinite(impact_coef) or impact_coef < 0.0:
        raise ValueError(f"impact_coef must be finite and >= 0, got {impact_coef!r}")
    if not math.isfinite(impact_tolerance) or impact_tolerance <= 0.0:
        raise ValueError(
            f"impact_tolerance must be finite and > 0, got {impact_tolerance!r}"
        )

    model = RealisticCostModel(
        commission_per_share=0.0, half_spread_bps=0.0, impact_coef=impact_coef
    )

    # Solve impact_fraction = impact_coef * sigma * sqrt(participation) = tolerance.
    # When impact_coef*sigma == 0 the strategy causes no modeled impact at any size,
    # so the impact-based ceiling is unbounded; we surface that as a degenerate,
    # NOT-promotable result (capacity_constrained=True) rather than fabricating an
    # infinite optimistic number to wave through.
    denom = impact_coef * sigma
    if denom <= 0.0:
        return CapacityEstimate(
            capacity_ceiling=math.inf,
            impact_tolerance=impact_tolerance,
            participation_at_ceiling=math.inf,
            deployed_capital=deployed_capital,
            impact_fraction_at_deployed=0.0 if deployed_capital is not None else None,
            gross_edge=gross_edge,
            net_edge_at_deployed=(
                gross_edge if (deployed_capital is not None and gross_edge is not None) else None
            ),
            capacity_constrained=True,
        )

    participation_at_ceiling = (impact_tolerance / denom) ** 2
    order_shares_at_ceiling = participation_at_ceiling * adv
    capacity_ceiling = order_shares_at_ceiling * price / turnover

    impact_fraction_at_deployed: float | None = None
    net_edge_at_deployed: float | None = None
    capacity_constrained = False

    if deployed_capital is not None:
        if not math.isfinite(deployed_capital) or deployed_capital < 0.0:
            raise ValueError(
                f"deployed_capital must be finite and >= 0, got {deployed_capital!r}"
            )
        order_shares = _order_shares(
            deployed_capital=deployed_capital, turnover=turnover, price=price
        )
        impact_fraction_at_deployed = model.impact_fraction(
            quantity=order_shares, sigma=sigma, adv=adv
        )
        # Past the tolerance, the order moves the market more than we accept:
        # the strategy is capacity-constrained at this size.
        capacity_constrained = impact_fraction_at_deployed > impact_tolerance
        if gross_edge is not None:
            if not math.isfinite(gross_edge):
                raise ValueError(f"gross_edge must be finite, got {gross_edge!r}")
            net_edge_at_deployed = gross_edge - impact_fraction_at_deployed

    return CapacityEstimate(
        capacity_ceiling=capacity_ceiling,
        impact_tolerance=impact_tolerance,
        participation_at_ceiling=participation_at_ceiling,
        deployed_capital=deployed_capital,
        impact_fraction_at_deployed=impact_fraction_at_deployed,
        gross_edge=gross_edge,
        net_edge_at_deployed=net_edge_at_deployed,
        capacity_constrained=capacity_constrained,
    )


def impact_adjusted_edge(
    *,
    gross_edge: float,
    deployed_capital: float,
    turnover: float,
    adv: float,
    price: float,
    sigma: float,
    impact_coef: float,
) -> float:
    """Gross edge minus modeled market impact at a deployed size (a fraction).

    Plain English: take the strategy's gross per-trade edge (as a fraction of
    notional) and subtract the impact fraction its own orders cause at this size.
    The result is the edge that actually survives the strategy's footprint. It
    DECREASES monotonically as ``deployed_capital`` rises (bigger orders, more
    impact), which is the whole point - it strips the size-blind fantasy out of a
    paper edge. Reuses the charter impact law via ``RealisticCostModel`` so it can
    never diverge from what the cost model charges.

    Raises ``ValueError`` on the same degenerate inputs as ``estimate_capacity``.
    """
    if not math.isfinite(gross_edge):
        raise ValueError(f"gross_edge must be finite, got {gross_edge!r}")
    est = estimate_capacity(
        turnover=turnover,
        adv=adv,
        price=price,
        sigma=sigma,
        impact_coef=impact_coef,
        deployed_capital=deployed_capital,
        gross_edge=gross_edge,
    )
    # net_edge_at_deployed is non-None because we passed both deployed_capital and
    # gross_edge.
    return float(est.net_edge_at_deployed)
