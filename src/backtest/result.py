"""Backtest result objects: one filled order, and one whole-run summary.

Plain English: when the engine replays a strategy over history, it produces two
kinds of thing. First, a list of the actual trades it pretended to make - each
one says "on this day I bought/sold this many shares of this symbol at this price
and it cost me this much in fees and slippage." Second, an overall summary of how
the money grew or shrank over time (the equity curve), plus the headline
performance numbers a reviewer judges the strategy by. This module defines the
shape of both so the engine, the cost model, and the metrics layer all agree on
field names and can be wired together (the shared Stage 4 contract).

Honesty note: a ``BacktestResult`` is just a carrier. It does not compute the
metrics itself and it does not flatter anything - the engine fills it after
already deducting realistic trading costs from the equity curve, and the metrics
bundle is computed by ``backtest.metrics.compute_metrics``. The primary ranking
number the platform cares about (a Sharpe ratio that has been deflated for how
many strategies were tried) is deliberately left as ``None`` here until the
deflation estimator arrives in a later stage; see ``backtest.metrics``.

Import note: unlike the foundation modules (``core``, ``config``, ``registry``),
the backtest layer is a Stage 4 component that runs on real market data, so
pandas is a hard dependency here and it is imported at module top level. The
``equity_curve`` is a ``pandas.Series`` indexed by timestamp; pandas is only used
in type hints and is not constructed by this module, but importing it at the top
keeps the annotations honest and matches the rest of the backtest package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # type-only; avoids a hard import when merely type-checking
    import pandas as pd


@dataclass
class Trade:
    """One filled order recorded by the backtest engine.

    Plain English: a single buy or sell the simulated broker actually executed -
    when it happened, what symbol, how many shares, the price it filled at, what
    the trade cost in cash (fees + half-spread + market impact), and which side
    it was. ``quantity`` is signed by convention (positive = bought shares,
    negative = sold shares) so the engine can reconstruct position changes, while
    ``side`` carries the human-readable direction.

    Fields:
        timestamp: the bar at which the fill occurred. Under the no-fantasy-fill
            rule an order DECIDED from bar T's data fills at the NEXT tradeable
            bar (T+1) at that bar's reference price, so this is the fill bar, not
            the decision bar.
        symbol: instrument identifier that was traded.
        quantity: signed share count. Positive = shares bought, negative = shares
            sold. (The metrics layer uses ``abs(quantity)`` for traded notional.)
        fill_price: the price per share the order filled at (the next bar's open
            under the engine's reference-price rule).
        cost: total trading cost in CASH for this fill, always >= 0. Comes from a
            ``CostModel`` (commission + half-spread + market impact).
        side: "buy" or "sell" - the human-readable direction of ``quantity``.
    """

    timestamp: object
    symbol: str
    quantity: float
    fill_price: float
    cost: float
    side: str


@dataclass
class BacktestResult:
    """The full result of one backtest run (the shared Stage 4 carrier).

    Plain English: everything a reviewer needs to judge one replay of a strategy:
    the running account value over time (the equity curve), the list of trades it
    made, the headline performance numbers, and the cash it started and ended
    with. Every backtest run is also logged as one ``kind="backtest"`` trial in
    the global trial registry; this object is what the engine produces and what
    the registry's result payload is built from.

    The equity curve is already NET OF COSTS - the engine subtracts each trade's
    cash cost as it goes, so the returns derived from this curve already reflect
    what trading actually ate. The metrics bundle is computed separately by
    ``backtest.metrics.compute_metrics(equity_curve, trades)``.

    Fields:
        equity_curve: ``pandas.Series`` of total account value indexed by
            timestamp (one point per bar). Net of trading costs.
        trades: the fills that happened. Either a ``list[Trade]`` or a pandas
            ``DataFrame`` carrying columns ``timestamp, symbol, quantity, price,
            cost, side`` (the metrics layer accepts both shapes).
        metrics: the metric bundle from ``compute_metrics`` - a dict of metric
            name to a float (or ``None`` for a metric not yet computable, e.g. the
            deflated Sharpe ratio which lands in a later stage).
        initial_capital: starting cash before any trade.
        final_equity: the last value of the equity curve (ending account value).
    """

    equity_curve: "pd.Series"
    trades: object  # list[Trade] | pandas.DataFrame (see field docstring above)
    metrics: dict[str, float | None] = field(default_factory=dict)
    initial_capital: float = 0.0
    final_equity: float = 0.0
