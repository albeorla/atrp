"""Streaming paper-trading engine: run an approved strategy on SIMULATED money.

Plain English: paper trading is the CEILING of this whole build. An approved
strategy is allowed to run "live-like" -- one bar at a time, deciding only from
the price history seen so far -- but it trades pretend money, never a real dollar.
The point of running it this way is to prove the strategy behaves the SAME bar by
bar as it did in the whole-frame backtest: if the streaming path ever decides
something different, either the paper code drifted or the strategy was secretly
peeking at the future. Both are NO-GO. That match is checked by the signal-parity
step in the sibling module; THIS module just produces the streaming run and the
per-bar decisions it consumes.

What makes this a GENUINELY DISTINCT execution path (and not a trivial wrapper):
at every decision bar ``i`` the engine asks the strategy for its target weights
using ONLY the data prefix up to and including that bar's timestamp -- it slices
the frame by ``timestamp <= bars[i]`` (see ``_prefix_through``), NOT by a
positional ``iloc`` cut. The canonical frame is sorted by ``(symbol, timestamp)``,
so a positional slice would cut across symbols and is wrong for a multi-symbol
book; the timestamp mask is the correct look-ahead-free prefix. The engine NEVER
calls the whole-frame ``BacktestEngine``. If it did, the parity check would be
trivially true and would prove nothing. Because the engine streams the prefix, the
parity check is non-vacuous: it genuinely compares a bar-by-bar decision against
the whole-frame decision.

The honesty rules the backtest enforces are mirrored here so the two paths are
comparable:

  * No same-bar fantasy fill. A target DECIDED from bar ``i``'s data is filled at
    bar ``i + 1``'s OPEN price, never bar ``i``'s own price. A target that first
    appears on the very last bar never fills -- there is no next bar.
  * No free liquidity during warmup. A symbol is not traded on a fill bar whose
    trailing average volume is not yet estimable (the cost model cannot honestly
    price impact without it), exactly as in the backtest.
  * Every fill is charged a realistic cost, deducted from the simulated account.

Safety (the load-bearing invariant): this engine fills ONLY through the simulated
``SimpleBroker``. There is no code path to a real-money submission. When a
pre-trade risk gate is supplied, EVERY paper order is routed through it first via
``submit_order``; an order the gate rejects is NOT filled. After a paper run,
``assert_live_disabled()`` still raises -- no live path was ever opened.

Stdlib + numpy + pandas only. Deterministic and offline: identical inputs produce
an identical equity curve and identical per-bar target weights. Discipline guards
RAISE ``ValueError`` (never a bare ``assert``, which ``python -O`` strips).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from backtest.broker import SimpleBroker
from backtest.metrics import compute_metrics
from data.validation import adv as _adv
from features.indicators import realized_volatility
from risk.pre_trade_gate import (
    AccountState,
    Order,
    PreTradeRiskGate,
    submit_order,
)

if TYPE_CHECKING:
    from backtest.costs import CostModel
    from strategies.base import Strategy

__all__ = [
    "PaperRunResult",
    "run_paper_session",
]

# Trailing-window lengths for the point-in-time volatility and liquidity the cost
# model needs, matched to the backtest engine so a fill on a given bar is priced
# the same way in both paths.
_VOL_WINDOW = 20
_ADV_WINDOW = 20


@dataclass(frozen=True)
class PaperRunResult:
    """The outcome of one streaming paper-trading session (SIMULATED money only).

    Plain English: everything the parity check and a reviewer need to judge a
    paper run. The headline artifact is ``target_weights`` -- a table of the
    target weight the strategy decided for each symbol on each decision bar, built
    purely from the data seen up to that bar. The signal-parity step compares this
    table against the whole-frame backtest's targets to prove the streaming path
    decided identically (no drift, no look-ahead).

    Fields:
        equity_curve: account value over the run, a ``pandas.Series`` indexed by
            timestamp (one point per bar that was streamed). Net of trading costs.
        target_weights: the per-bar decisions, a ``pandas.DataFrame`` indexed by
            decision-bar timestamp with one column per symbol. Cell ``(t, s)`` is
            the target weight the strategy chose for symbol ``s`` using only data
            at/<= ``t``. This is the artifact the parity check consumes.
        trades: the simulated fills (a list of ``Trade``), each charged a cost.
        metrics: the metric bundle from ``compute_metrics(equity_curve, trades)``.
        n_decision_bars: how many bars the engine actually decided on (the number
            of rows in ``target_weights``).
        n_gate_rejections: how many proposed orders the risk gate rejected (0 when
            no gate was supplied). A rejected order was never filled.
        initial_capital: starting simulated cash.
        seed: the seed recorded for reproducibility (the replay is deterministic).
    """

    equity_curve: "pd.Series"
    target_weights: "pd.DataFrame"
    trades: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    n_decision_bars: int = 0
    n_gate_rejections: int = 0
    initial_capital: float = 0.0
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the paper run (for the trial log).

        Plain English: flatten the run into JSON-friendly primitives so the
        registry can serialize it. The equity curve and per-bar targets are
        rendered as timestamp-keyed maps (ISO-8601 strings), trades as plain
        dicts, and the metric bundle is copied through (``None`` is preserved for
        any metric not yet computable, e.g. the deflated Sharpe ratio).
        """
        equity = {
            _ts_key(ts): float(v) for ts, v in self.equity_curve.items()
        }
        weights: dict[str, dict[str, float]] = {}
        for ts, row in self.target_weights.iterrows():
            weights[_ts_key(ts)] = {
                str(sym): float(w) for sym, w in row.items()
            }
        trades = [
            {
                "timestamp": _ts_key(t.timestamp),
                "symbol": str(t.symbol),
                "quantity": float(t.quantity),
                "fill_price": float(t.fill_price),
                "cost": float(t.cost),
                "side": str(t.side),
            }
            for t in self.trades
        ]
        return {
            "equity_curve": equity,
            "target_weights": weights,
            "trades": trades,
            "metrics": dict(self.metrics),
            "n_decision_bars": int(self.n_decision_bars),
            "n_gate_rejections": int(self.n_gate_rejections),
            "initial_capital": float(self.initial_capital),
            "seed": int(self.seed),
        }


def _ts_key(ts: Any) -> str:
    """Render a timestamp as a stable string key for the JSON-safe dict."""
    if isinstance(ts, pd.Timestamp):
        return ts.isoformat()
    return str(ts)


def _build_per_symbol_views(
    data: "pd.DataFrame", symbols: list[str]
) -> dict[str, dict[str, "pd.Series"]]:
    """Build per-symbol open/close plus trailing sigma and adv (point-in-time).

    Plain English: for each symbol, lay out its open and close price by bar, plus
    the trailing volatility and trailing average volume the cost model needs. All
    four are right-aligned (past-only), so the value at bar ``k`` uses only bars
    at/<= ``k``. This mirrors the backtest engine's own per-symbol views so a fill
    on a given bar is sized and priced identically in both paths.
    """
    views: dict[str, dict[str, pd.Series]] = {}
    for sym in symbols:
        sub = data[data["symbol"] == sym].sort_index()
        close = sub["close"].astype("float64")
        close.index = pd.DatetimeIndex(close.index)
        open_ = sub["open"].astype("float64")
        open_.index = pd.DatetimeIndex(open_.index)

        returns = close.pct_change()
        sigma = realized_volatility(returns, _VOL_WINDOW)
        sigma.index = close.index

        adv_series = _adv(sub, _ADV_WINDOW)
        adv_series.index = pd.DatetimeIndex(sub.index)

        views[sym] = {
            "open": open_,
            "close": close,
            "sigma": sigma,
            "adv": adv_series,
        }
    return views


def run_paper_session(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    *,
    risk_gate: Optional[PreTradeRiskGate] = None,
    initial_capital: float = 100_000.0,
    cost_model: Optional["CostModel"] = None,
    seed: int = 0,
    warmup: int = 20,
) -> PaperRunResult:
    """Stream a strategy bar by bar on SIMULATED money and return the run.

    Plain English: walk forward through the price history one bar at a time. On
    each decision bar (from ``warmup`` onward, as long as there is a next bar to
    fill on), ask the strategy for its target weights using ONLY the data up to
    and including that bar, and record those targets. Then move the simulated
    book toward each target by filling at the NEXT bar's OPEN price -- never the
    decision bar's own price. If a risk gate is supplied, every desired move is
    routed through it first and only filled when approved (rejections are counted
    and never reach the broker). The account is marked to each bar's close to
    build the equity curve.

    This is a GENUINELY DISTINCT execution path from the whole-frame backtest:
    it decides from data prefixes and NEVER calls ``BacktestEngine``. The per-bar
    ``target_weights`` it records are what the signal-parity check compares against
    the whole-frame backtest decisions to prove the streaming path did not drift
    or peek at the future.

    Safety: fills route ONLY through the simulated ``SimpleBroker``; there is no
    real-order path. When a gate is supplied, ``submit_order`` is the only door an
    order goes through, so a rejected order causes no fill and no position change.

    Args:
        strategy: the strategy to stream (its ``generate_signals`` must be
            point-in-time so the prefix decision matches the whole-frame one).
        params: the single parameter set to run.
        data: a canonical long-format OHLCV frame (UTC ``timestamp`` index, with
            columns including ``symbol, open, close, volume``).
        risk_gate: an optional pre-trade risk gate. When supplied EVERY order is
            routed through it; a rejected order is not filled and is counted.
        initial_capital: starting simulated cash (default 100,000).
        cost_model: the cost model charged on each fill. When ``None`` (default),
            the pessimistic ``RealisticCostModel`` is used so a paper run can never
            accidentally trade cost-free, matching the backtest's default posture.
        seed: recorded for reproducibility; the replay itself is deterministic.
        warmup: the first bar index the engine is allowed to decide on (default
            20, matching the trailing-window warmup). Must be >= 0.

    Returns:
        A :class:`PaperRunResult` carrying the equity curve, the per-bar target
        weights (the parity artifact), the simulated trades, the metric bundle,
        and the decision-bar / gate-rejection counts.

    Raises:
        ValueError: if ``warmup`` is negative, the data is missing a required
            column, or the frame has too few bars to stream (fewer than
            ``warmup + 2`` distinct bars, so no decision bar has a next bar).
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}.")
    if not isinstance(data, pd.DataFrame):
        raise ValueError(
            f"data must be a pandas DataFrame, got {type(data).__name__}."
        )
    for col in ("symbol", "open", "close", "volume"):
        if col not in data.columns:
            raise ValueError(
                f"paper-session data is missing required column {col!r}; got "
                f"{list(data.columns)}. A canonical OHLCV frame is required."
            )

    bars = pd.DatetimeIndex(data.index).unique().sort_values()
    n = len(bars)
    # A decision at bar i fills at bar i+1, so the last decision bar is n-2. The
    # first allowed decision bar is `warmup`. We need at least one such bar.
    if n < warmup + 2:
        raise ValueError(
            f"data has only {n} distinct bars; the paper session needs at least "
            f"warmup + 2 = {warmup + 2} so at least one decision bar (>= warmup) "
            "has a next bar to fill on."
        )

    if cost_model is None:
        from backtest.costs import RealisticCostModel

        cost_model = RealisticCostModel()

    symbols = sorted(str(s) for s in data["symbol"].unique())
    per_symbol = _build_per_symbol_views(data, symbols)

    broker = SimpleBroker(initial_capital=initial_capital, cost_model=cost_model)
    trades: list = []
    n_gate_rejections = 0

    # The per-bar decisions, recorded as the run streams. decision_index keeps the
    # decided target weight per (decision_bar_timestamp, symbol).
    decision_index: list = []
    decision_rows: list[dict[str, float]] = []

    # Equity is marked at the close of every bar from the first decision bar
    # onward, so the curve covers exactly the streamed portion of the run.
    equity_index: list = []
    equity_values: list[float] = []

    # The most recent decision (target per symbol) waiting to be filled at the
    # NEXT bar's open. Starts empty: nothing fills before the first decision bar.
    pending_targets: dict[str, float] = {}

    first_bar = warmup
    for k in range(first_bar, n):
        bar = bars[k]

        # --- Execute the PREVIOUS bar's decision at THIS bar's open. ----------
        # A decision recorded at bar k-1 fills at bar k's open price (no same-bar
        # fantasy fill). On the very first streamed bar there is no pending
        # decision yet, so nothing fills.
        if pending_targets:
            open_prices = {
                sym: float(v["open"].loc[bar])
                for sym, v in per_symbol.items()
                if bar in v["open"].index
            }
            account_value = broker.market_value(open_prices)

            for sym in symbols:
                view = per_symbol[sym]
                if bar not in view["open"].index:
                    continue
                target = float(pending_targets.get(sym, 0.0))
                fill_price = float(view["open"].loc[bar])
                sigma = view["sigma"].get(bar)
                adv_val = view["adv"].get(bar)
                if sigma is None or pd.isna(sigma):
                    sigma = 0.0
                if adv_val is None or pd.isna(adv_val):
                    # Liquidity not yet estimable: do not trade this symbol rather
                    # than fabricate free liquidity (mirrors the backtest).
                    continue

                current_shares = broker.position(sym)
                current_weight = (
                    (current_shares * fill_price) / account_value
                    if account_value > 0.0
                    else 0.0
                )
                desired_shares = (
                    (target * account_value) / fill_price
                    if fill_price > 0.0
                    else 0.0
                )
                delta = desired_shares - current_shares

                # --- Gate the move (when a gate is supplied). ----------------
                # The order's target is the resulting weight; it is risk-reducing
                # when it shrinks the symbol's current exposure. The cash size is
                # the absolute notional of the share change.
                if risk_gate is not None:
                    is_reducing = abs(target) < abs(current_weight)
                    order = Order(
                        strategy_name=getattr(strategy, "name", "paper"),
                        symbol=sym,
                        target_weight=float(target),
                        is_reducing=is_reducing,
                        notional=abs(delta) * fill_price,
                    )
                    account_state = AccountState(
                        weights={sym: float(current_weight)},
                        gross_exposure=abs(current_weight),
                        equity=float(account_value),
                        daily_pnl_fraction=0.0,
                    )

                    filled_trade: list = []

                    def _broker_fill(_order: Order, *, _sym=sym, _fp=fill_price,
                                     _av=account_value, _sig=sigma, _adv=adv_val,
                                     _tw=target, _bar=bar, _out=filled_trade) -> None:
                        # The ONLY broker call for a gated order, reached only when
                        # the gate approved. Fill via the SIMULATED broker.
                        tr = broker.fill_to_target(
                            symbol=_sym,
                            target_weight=float(_tw),
                            fill_price=_fp,
                            account_value=_av,
                            sigma=float(_sig),
                            adv=float(_adv),
                            timestamp=_bar,
                        )
                        if tr is not None:
                            _out.append(tr)

                    decision = submit_order(
                        order, account_state, risk_gate, _broker_fill
                    )
                    if not decision.approved:
                        n_gate_rejections += 1
                        continue
                    trades.extend(filled_trade)
                else:
                    trade = broker.fill_to_target(
                        symbol=sym,
                        target_weight=float(target),
                        fill_price=fill_price,
                        account_value=account_value,
                        sigma=float(sigma),
                        adv=float(adv_val),
                        timestamp=bar,
                    )
                    if trade is not None:
                        trades.append(trade)

        # --- Decide on THIS bar from the data PREFIX up to and including it. --
        # This is the streaming heart of the engine: the strategy sees ONLY bars
        # at/<= k. The decision becomes the pending target filled at bar k+1's
        # open. We only decide when there IS a next bar (k <= n-2), because a
        # decision on the last bar can never fill.
        if k <= n - 2:
            prefix = _prefix_through(data, bars[k])
            signals = strategy.generate_signals(prefix, params)
            signals.assert_long_only()
            row: dict[str, float] = {}
            new_targets: dict[str, float] = {}
            for sym in symbols:
                w = float(signals.get_target(bar, sym))
                row[sym] = w
                new_targets[sym] = w
            decision_index.append(bar)
            decision_rows.append(row)
            pending_targets = new_targets

        # --- Mark the account to market at THIS bar's close. ------------------
        close_prices = {
            sym: float(v["close"].loc[bar])
            for sym, v in per_symbol.items()
            if bar in v["close"].index
        }
        equity_index.append(bar)
        equity_values.append(broker.market_value(close_prices))

    equity_curve = pd.Series(
        equity_values,
        index=pd.DatetimeIndex(equity_index, name="timestamp"),
        dtype="float64",
        name="equity",
    )
    target_weights = pd.DataFrame(
        decision_rows,
        index=pd.DatetimeIndex(decision_index, name="timestamp"),
        columns=symbols,
        dtype="float64",
    )
    metrics = compute_metrics(equity_curve, trades)

    return PaperRunResult(
        equity_curve=equity_curve,
        target_weights=target_weights,
        trades=trades,
        metrics=metrics,
        n_decision_bars=len(decision_index),
        n_gate_rejections=n_gate_rejections,
        initial_capital=float(initial_capital),
        seed=int(seed),
    )


def _prefix_through(data: "pd.DataFrame", cutoff: Any) -> "pd.DataFrame":
    """The data PREFIX containing only bars at/<= ``cutoff`` (every symbol).

    Plain English: hand the strategy exactly the history it would have seen "as of"
    this bar -- every row at or before ``cutoff`` for every symbol, and nothing
    after. The canonical frame is sorted by (symbol, timestamp), so the rows for a
    given bar are NOT contiguous at the front; a positional slice would cut across
    symbols wrongly. Filtering by timestamp is the correct, look-ahead-free cut and
    works the same for a single symbol or many.
    """
    mask = pd.DatetimeIndex(data.index) <= cutoff
    return data.loc[mask]
