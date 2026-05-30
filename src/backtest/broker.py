"""SimpleBroker: turns a desired target weight into shares and fills them honestly.

Plain English: this is the part of the backtest that pretends to be a broker. The
strategy says "I want to hold this fraction of my money in this stock"; the broker
works out how many shares that is, and -- crucially -- it fills the order at the
NEXT bar's opening price, never at the price of the bar the decision was made on.
That gap between deciding and filling is the single most important honesty rule in
the whole engine: acting on a bar at that same bar's idealized price is look-ahead,
and a backtest that does it is lying. The broker also charges the trade a realistic
cost (commission, half the bid/ask spread, and the market impact of the order's own
size) by asking a cost model, and it deducts that cash from the account. It tracks
cash and share positions and hands back a record of every fill.

This module owns NO timing logic about which bar is "next" -- the engine decides
that and tells the broker the exact fill price (the next bar's open) plus the
point-in-time volatility and liquidity to feed the cost model. The broker's only
promises are: (a) it never invents a fill price (the engine supplies it), and
(b) cost is always deducted and is always >= 0. See the Stage 4 shared contract in
the task brief and docs/module_interfaces.md ("backtest").
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from backtest.result import Trade

if TYPE_CHECKING:  # type-only import; the real cost model is passed in at runtime
    from backtest.costs import CostModel


class SimpleBroker:
    """A cash-and-shares broker that fills at a supplied reference price with cost.

    Plain English: holds the account's cash and how many shares of each symbol it
    owns. When the engine wants to move a symbol to a new target weight, it calls
    :meth:`fill_to_target`, handing over the price to fill at (the NEXT bar's open,
    so there is no same-bar fantasy fill), the total account value used to size the
    position, and the point-in-time volatility and liquidity the cost model needs.
    The broker computes the share delta, charges the realistic cost, updates cash
    and the position, and returns a :class:`Trade` (or ``None`` if nothing traded).

    Long-only and research-only: targets are weights in [0, 1] (the reference
    strategies emit 0.0 or 1.0). A negative target would mean a short, which is
    blocked upstream on the promotion path; the broker refuses one defensively too.
    """

    def __init__(self, initial_capital: float, cost_model: "CostModel") -> None:
        """Open the account with starting cash and the cost model to charge with.

        Raises:
            ValueError: if ``initial_capital`` is not strictly positive (a backtest
                cannot start with zero or negative money).
        """
        if initial_capital <= 0:
            raise ValueError(
                f"initial_capital must be > 0, got {initial_capital!r}."
            )
        if cost_model is None:
            raise ValueError("SimpleBroker requires a cost_model (never None).")
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.cost_model = cost_model
        # symbol -> shares currently held (always >= 0 in this long-only build).
        self.positions: dict[str, float] = {}

    # ------------------------------------------------------------------ helpers

    def position(self, symbol: str) -> float:
        """Shares currently held in ``symbol`` (0.0 if none)."""
        return self.positions.get(symbol, 0.0)

    def market_value(self, prices: dict[str, float]) -> float:
        """Total account value = cash + shares marked at the supplied prices.

        Plain English: what the account is worth right now if every held position
        were valued at the prices given (the engine passes each bar's close to mark
        the equity curve). A symbol with no supplied price contributes nothing,
        which never happens in normal use because the engine prices every bar.
        """
        equity = self.cash
        for symbol, shares in self.positions.items():
            price = prices.get(symbol)
            if price is not None:
                equity += shares * price
        return equity

    # ------------------------------------------------------------------- fills

    def fill_to_target(
        self,
        *,
        symbol: str,
        target_weight: float,
        fill_price: float,
        account_value: float,
        sigma: float,
        adv: float,
        timestamp: object,
    ) -> Trade | None:
        """Move ``symbol`` toward ``target_weight`` by filling at ``fill_price``.

        Plain English: size the desired position from the target fraction of the
        account, work out how many shares to buy or sell to get there, charge the
        realistic cost of that trade, deduct cash, and update the holding. The
        ``fill_price`` is supplied by the engine and is the NEXT bar's open price,
        so there is never a same-bar fantasy fill. Returns the resulting
        :class:`Trade`, or ``None`` if the position is already at target (no trade).

        Args:
            symbol: instrument to trade.
            target_weight: desired fraction of ``account_value`` to hold in the
                symbol. Must be in [0, 1]; a negative weight is a short and is
                refused (shorting is blocked on the promotion path).
            fill_price: price per share to fill at (the next bar's open). Must be
                strictly positive.
            account_value: total account value used to size the target position
                (cash + marked positions, as the engine computed it).
            sigma: point-in-time trailing volatility for the fill bar, fed to the
                cost model's market-impact term. Must be >= 0.
            adv: point-in-time trailing average volume for the fill bar, fed to the
                cost model. The cost model itself guards adv <= 0.
            timestamp: the bar the fill occurs on (the next bar, not the decision
                bar) -- recorded on the returned :class:`Trade`.

        Raises:
            ValueError: if ``target_weight`` is negative, ``fill_price`` is not
                strictly positive, or ``sigma`` is negative.
        """
        if target_weight < 0:
            raise ValueError(
                f"target_weight must be >= 0 (long-only); got {target_weight!r} "
                f"for symbol {symbol!r}. Shorting is blocked on the promotion path."
            )
        if fill_price <= 0:
            raise ValueError(
                f"fill_price must be > 0, got {fill_price!r} for symbol {symbol!r}."
            )
        if sigma < 0:
            raise ValueError(
                f"sigma must be >= 0, got {sigma!r} for symbol {symbol!r}."
            )

        desired_shares = (target_weight * account_value) / fill_price
        current_shares = self.position(symbol)
        delta = desired_shares - current_shares

        # Nothing to do: already at target (within exact float equality). The
        # engine calls this every bar a target exists, so a no-op is common.
        if delta == 0.0:
            return None

        cost = self.cost_model.cost(
            price=fill_price,
            quantity=delta,
            sigma=sigma,
            adv=adv,
        )
        if cost < 0:
            # Defensive: the cost contract promises cost >= 0. A negative cost
            # would be a free-money bug exactly of the kind this platform exists
            # to catch, so refuse it rather than book a phantom profit.
            raise ValueError(
                f"cost model returned a negative cost {cost!r}; trading cost must "
                "always be >= 0."
            )

        # Buying spends cash (delta * price) plus cost; selling returns cash
        # (delta is negative, so -delta*price is added back) minus cost. Cost is
        # always a cash outflow regardless of side.
        self.cash -= delta * fill_price
        self.cash -= cost
        new_shares = current_shares + delta
        if new_shares == 0.0:
            self.positions.pop(symbol, None)
        else:
            self.positions[symbol] = new_shares

        side = "buy" if delta > 0 else "sell"
        return Trade(
            timestamp=timestamp,
            symbol=symbol,
            quantity=delta,
            fill_price=fill_price,
            cost=cost,
            side=side,
        )
