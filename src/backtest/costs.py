"""Trading cost models: the price of actually trading, charged in cash.

Plain English: this module answers a single honest question for every order the
backtest tries to fill - "what does it cost, in dollars, to trade this many
shares right now?" That cost has three parts: the broker's per-share commission,
the bid/ask spread you cross to get filled, and the market impact you cause by
pushing your own order through a limited pool of liquidity. The bigger your
order relative to how much the stock normally trades, the more you move the
price against yourself - so impact grows with order size and with how bouncy
(volatile) the stock is.

Why this module is load-bearing: this platform exists to REJECT strategies, not
to flatter them. One of the two unforgivable ways a backtest lies is by pretending
trading is free or cheap. A strategy that only looks good because it ignored the
cost of getting in and out is exactly what we are built to catch. So the realistic
cost model here is deliberately PESSIMISTIC and is the only cost evidence a
strategy may survive on. The flat fixed-basis-point model is a floor sanity check
only - it is never the evidence a strategy survives costs (charter section 7,
module_interfaces "backtest" invariant).

Shared Stage 4 contract (all builders conform so the pieces compose):
``CostModel`` is an ABC with ``cost(self, *, price, quantity, sigma, adv) -> float``
returning the TOTAL trading cost in CASH (always >= 0) to fill ``quantity`` shares
(negative for a sell) at ``price``, given the bar's trailing volatility ``sigma``
and trailing average volume ``adv``.

Discipline guards RAISE (``ValueError``), never bare ``assert`` (stripped under
``python -O``), so the "no free liquidity" guard cannot silently vanish.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

__all__ = [
    "CostModel",
    "RealisticCostModel",
    "FlatBpsCostModel",
]


def _validate_inputs(*, price: float, sigma: float, adv: float) -> None:
    """Reject inputs that would let a cost model fabricate free or cheap trading.

    Plain English: a negative or non-finite price, a negative or non-finite
    volatility, or a non-positive average daily volume all mean we cannot honestly
    price a trade - and ``adv <= 0`` in particular would mean "infinite free
    liquidity", which is exactly the fantasy this platform exists to reject. We
    raise rather than assert so the guard survives ``python -O``.
    """
    if not math.isfinite(price) or price < 0.0:
        raise ValueError(f"price must be finite and >= 0, got {price!r}")
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"sigma (trailing volatility) must be finite and >= 0, got {sigma!r}")
    if not math.isfinite(adv) or adv <= 0.0:
        # adv <= 0 would divide by zero / fabricate free liquidity - never allowed.
        raise ValueError(
            f"adv (trailing average volume) must be finite and > 0, got {adv!r}: "
            "a non-positive ADV would fabricate free, infinite liquidity, which is "
            "exactly the fantasy the cost model exists to prevent."
        )


class CostModel(ABC):
    """Abstract trading cost model. Subclasses charge cash to fill an order.

    The single method every model implements:

        cost(*, price, quantity, sigma, adv) -> float

    Returns the TOTAL trading cost in CASH (>= 0) to fill ``quantity`` shares
    (``quantity`` may be negative for a sell) at ``price``, given the bar's
    trailing volatility ``sigma`` and trailing average volume ``adv``. A zero
    quantity costs zero. All concrete models guard ``adv <= 0`` (raise
    ``ValueError``) so we never divide by zero or invent free liquidity.
    """

    @abstractmethod
    def cost(self, *, price: float, quantity: float, sigma: float, adv: float) -> float:
        """Cash cost (>= 0) to fill ``quantity`` shares at ``price``. Keyword-only."""
        raise NotImplementedError


class RealisticCostModel(CostModel):
    """Pessimistic, charter-faithful cost model: commission + half-spread + impact.

    Plain English: this is the model a strategy must actually survive. It charges
    three honest costs for every fill:

      - Commission: a flat fee per share traded.
      - Half-spread: the cost of crossing half the bid/ask spread to get filled,
        expressed in basis points of notional (1 bp = 0.01%).
      - Market impact: the price you push against yourself by demanding liquidity.
        Per the charter, the impact FRACTION (impact as a fraction of price) is

            impact_fraction = impact_coef * sigma * sqrt(abs(quantity) / adv)

        and the impact in cash is

            impact_cash = impact_fraction * price * abs(quantity)

        Two properties make this honest and hard to game: impact grows with
        volatility ``sigma`` (a bouncier stock punishes you more) and with the
        square root of your participation rate ``abs(quantity)/adv`` (the bigger
        your order relative to normal volume, the worse - but with diminishing
        marginal damage, the classic square-root law). Because it is a square-root
        law, DOUBLING the order size does NOT double the impact fraction; it
        multiplies it by sqrt(2) ~= 1.414.

    Parameters (all in their natural units, all >= 0):
      - ``commission_per_share``: cash per share.
      - ``half_spread_bps``: half the bid/ask spread, in basis points of notional.
      - ``impact_coef``: dimensionless coefficient scaling the impact term.

    Total cash cost for a fill:

        commission_cash = commission_per_share * abs(quantity)
        half_spread_cash = (half_spread_bps / 1e4) * price * abs(quantity)
        impact_cash      = impact_coef * sigma * sqrt(abs(quantity)/adv)
                           * price * abs(quantity)
        cost = commission_cash + half_spread_cash + impact_cash

    The result is always >= 0. ``quantity == 0`` returns exactly 0.0. ``adv <= 0``
    raises ``ValueError`` (no free liquidity).
    """

    def __init__(
        self,
        commission_per_share: float = 0.005,
        half_spread_bps: float = 1.0,
        impact_coef: float = 0.1,
    ) -> None:
        if not math.isfinite(commission_per_share) or commission_per_share < 0.0:
            raise ValueError(
                f"commission_per_share must be finite and >= 0, got {commission_per_share!r}"
            )
        if not math.isfinite(half_spread_bps) or half_spread_bps < 0.0:
            raise ValueError(
                f"half_spread_bps must be finite and >= 0, got {half_spread_bps!r}"
            )
        if not math.isfinite(impact_coef) or impact_coef < 0.0:
            raise ValueError(f"impact_coef must be finite and >= 0, got {impact_coef!r}")
        self.commission_per_share = float(commission_per_share)
        self.half_spread_bps = float(half_spread_bps)
        self.impact_coef = float(impact_coef)

    def impact_fraction(self, *, quantity: float, sigma: float, adv: float) -> float:
        """The market-impact fraction (impact as a fraction of price).

        Plain English: how far, as a fraction of the share price, your own order
        is expected to move the market against you. Follows the charter square-root
        law: ``impact_coef * sigma * sqrt(abs(quantity)/adv)``. Exposed separately
        so the capacity estimator can ask "at what size does my impact exceed a
        tolerance?" without re-deriving the formula. ``adv <= 0`` raises.
        """
        # price is irrelevant to the fraction; pass a benign finite value to the
        # shared input guard so adv/sigma are validated identically everywhere.
        _validate_inputs(price=0.0, sigma=sigma, adv=adv)
        q = abs(float(quantity))
        if q == 0.0:
            return 0.0
        return self.impact_coef * sigma * math.sqrt(q / adv)

    def cost(self, *, price: float, quantity: float, sigma: float, adv: float) -> float:
        _validate_inputs(price=price, sigma=sigma, adv=adv)
        q = abs(float(quantity))
        if q == 0.0:
            return 0.0
        commission_cash = self.commission_per_share * q
        half_spread_cash = (self.half_spread_bps / 1e4) * price * q
        impact_cash = self.impact_fraction(quantity=quantity, sigma=sigma, adv=adv) * price * q
        total = commission_cash + half_spread_cash + impact_cash
        # Each term is a product of non-negative factors, so total is >= 0 by
        # construction; clamp defensively against float underflow noise.
        return total if total > 0.0 else 0.0


class FlatBpsCostModel(CostModel):
    """FLOOR SANITY CHECK ONLY - never the evidence a strategy survives costs.

    Plain English: this charges a single flat cost of ``bps`` basis points of the
    traded notional, ignoring volatility, liquidity, and order size entirely. It
    is deliberately naive. Use it ONLY as a floor sanity check: "does the strategy
    fall apart even under a trivially cheap, size-blind cost?" If a strategy fails
    even this, it is hopeless. But PASSING this proves nothing - it does NOT model
    market impact, so it cannot show a strategy survives realistic costs. The only
    cost evidence a strategy may be promoted on is ``RealisticCostModel`` (charter
    section 7, module_interfaces "backtest" invariant). A backtest that looks great
    only under a flat-bps cost is exactly the kind of overclaim this platform
    exists to catch.

    cost = (bps / 1e4) * price * abs(quantity)

    ``quantity == 0`` returns 0.0. ``adv <= 0`` still raises (the shared contract
    forbids fabricating liquidity, even for a model that does not use ADV).
    """

    def __init__(self, bps: float = 5.0) -> None:
        if not math.isfinite(bps) or bps < 0.0:
            raise ValueError(f"bps must be finite and >= 0, got {bps!r}")
        self.bps = float(bps)

    def cost(self, *, price: float, quantity: float, sigma: float, adv: float) -> float:
        _validate_inputs(price=price, sigma=sigma, adv=adv)
        q = abs(float(quantity))
        if q == 0.0:
            return 0.0
        total = (self.bps / 1e4) * price * q
        return total if total > 0.0 else 0.0
