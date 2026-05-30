"""Mechanics tests for the realistic backtest engine (Builder BE).

What these tests defend, in plain English:

  * No same-bar fantasy fills. A decision made from a given day's data is filled at
    the NEXT day's opening price, never that same day's price. A decision that
    first appears on the very last day never fills at all (there is no next day).
    This is the single most important honesty rule in the engine: acting on a bar
    at that bar's own idealized price is look-ahead, and a backtest that does it is
    lying.

  * The next-bar canary. The trade booked on day k -- its share count, fill price,
    and cost -- depends ONLY on days at/<= k. Mutating or appending days strictly
    after k must not change the day-k trade by a single byte. The counter-check
    confirms the test has teeth: changing day k's OWN open DOES change the day-k
    fill.

  * Costs reduce final equity. Running the same strategy with a real cost model
    must leave less money on the table than running it with no cost at all -- if it
    did not, the engine would be giving away free trading.

  * The promotion gate runs first. A strategy that claims it can short but has not
    modeled the cost of shorting is refused BEFORE any backtest work happens.

  * Determinism. The same inputs produce a byte-identical equity curve and trade
    list.

All data is built offline and deterministically from the seeded synthetic adapter;
nothing here touches the network, the wall clock, or the filesystem.
"""

from __future__ import annotations

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from strategies.base import SignalFrame, Strategy

# The sibling cost/metrics/result modules may be built in parallel. If any are
# briefly absent, SKIP rather than ERROR (they must be present for the full-suite
# verifier). The engine itself imports the real names; a missing sibling surfaces
# here as an ImportError we convert to a skip.
backtest_engine = pytest.importorskip("backtest.engine")
backtest_costs = pytest.importorskip("backtest.costs")
pytest.importorskip("backtest.result")
pytest.importorskip("backtest.metrics")

BacktestEngine = backtest_engine.BacktestEngine
RealisticCostModel = backtest_costs.RealisticCostModel
FlatBpsCostModel = backtest_costs.FlatBpsCostModel


SYMBOL = "AAA"
START = "2022-01-01"
# A long-enough window that the trailing volatility/liquidity windows (20 bars)
# warm up well before the bars we assert on.
END = "2022-06-30"
SEED = 7


def _data() -> pd.DataFrame:
    """One symbol of deterministic synthetic daily bars (offline)."""
    return SyntheticAdapter(seed=SEED).fetch([SYMBOL], START, END)


def _bars(data: pd.DataFrame) -> pd.DatetimeIndex:
    """The ordered, distinct bar timestamps (the trading days)."""
    return pd.DatetimeIndex(data.index).unique().sort_values()


class _TurnOnAtBar(Strategy):
    """Hold a full position from a chosen DECISION bar onward; flat before it.

    Plain English: the strategy decides to buy starting on one specific day (the
    "turn-on" day) and holds from then on. Because the engine fills a decision at
    the NEXT day's open, the first actual fill must land on the day AFTER the
    turn-on day, at that day's open price. This gives the no-fantasy-fill test a
    precisely controlled signal whose first fill is predictable.
    """

    name = "turn_on_at_bar"
    long_only = True
    short_enabled = False

    def __init__(self, turn_on_index: int) -> None:
        self._turn_on_index = turn_on_index

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        bars = pd.DatetimeIndex(data.index).unique().sort_values()
        frame = SignalFrame()
        symbols = sorted(str(s) for s in data["symbol"].unique())
        for sym in symbols:
            for i, ts in enumerate(bars):
                frame.set_target(ts, sym, 1.0 if i >= self._turn_on_index else 0.0)
        return frame


class _UnmodeledShort(Strategy):
    """Declares it can short but models no shorting cost (must be refused)."""

    name = "unmodeled_short"
    long_only = False
    short_enabled = True  # and NO shorting_costs_modeled attribute -> blocked

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data, params):  # pragma: no cover - never reached
        raise AssertionError(
            "generate_signals must never run: the promotion gate should refuse "
            "this strategy before any backtest work."
        )


def _open_at(data: pd.DataFrame, symbol: str, ts) -> float:
    """The open price for one (symbol, timestamp) cell."""
    sub = data[data["symbol"] == symbol]
    return float(sub.loc[ts, "open"])


def _close_at(data: pd.DataFrame, symbol: str, ts) -> float:
    """The close price for one (symbol, timestamp) cell."""
    sub = data[data["symbol"] == symbol]
    return float(sub.loc[ts, "close"])


# ---------------------------------------------------------------------------
# No same-bar fantasy fill
# ---------------------------------------------------------------------------


def test_decision_fills_at_next_bar_open_not_decision_bar_price():
    """A target first ON at decision bar T fills at T+1's OPEN, not T's prices."""
    data = _data()
    bars = _bars(data)
    turn_on = 40  # well past the 20-bar warmup
    decision_bar = bars[turn_on]
    fill_bar = bars[turn_on + 1]

    engine = BacktestEngine()
    result = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )

    # Exactly one fill in this run (buy once, then hold). Find it.
    buys = [t for t in result.trades if t.side == "buy"]
    assert len(buys) == 1, f"expected one buy, got {len(buys)}: {result.trades}"
    trade = buys[0]

    # The fill is on bar T+1, at bar T+1's OPEN.
    assert trade.timestamp == fill_bar
    assert trade.fill_price == pytest.approx(_open_at(data, SYMBOL, fill_bar))
    # It is NOT the decision bar's own price (neither its open nor its close): a
    # same-bar fantasy fill would have used one of those.
    assert trade.fill_price != pytest.approx(_open_at(data, SYMBOL, decision_bar))
    # NOTE: in this synthetic generator each bar's open equals the prior bar's
    # close (open[T+1] == close[T]) by construction, so we do NOT assert against
    # the decision bar's close -- that equality is a data artifact, not a fill
    # rule. We instead pin the fill to T+1's open and confirm it differs from
    # T+1's own close, which the generator does not chain.
    assert trade.fill_price != pytest.approx(_close_at(data, SYMBOL, fill_bar))


def test_target_on_last_bar_produces_no_trade():
    """A signal that first turns on at the LAST bar never fills (no next bar)."""
    data = _data()
    bars = _bars(data)
    last_index = len(bars) - 1

    engine = BacktestEngine()
    result = engine.run(
        _TurnOnAtBar(turn_on_index=last_index),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    assert list(result.trades) == [], (
        "a target that first appears on the final bar must produce NO fill: there "
        "is no next bar to execute it on."
    )


# ---------------------------------------------------------------------------
# Next-bar canary (load-bearing)
# ---------------------------------------------------------------------------


def _first_trade(result) -> object:
    trades = list(result.trades)
    assert trades, "expected at least one trade for the canary"
    return trades[0]


def test_next_bar_canary_future_bars_cannot_change_an_earlier_fill():
    """The trade at bar k is byte-identical whether bars after k are mutated."""
    data = _data()
    bars = _bars(data)
    turn_on = 40
    fill_bar = bars[turn_on + 1]

    engine = BacktestEngine()
    base = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    base_trade = _first_trade(base)
    assert base_trade.timestamp == fill_bar

    # Mutate every bar STRICTLY AFTER the fill bar: blow up open/high/low/close and
    # volume. If the engine peeked ahead, the fill-bar trade would change.
    mutated = data.copy()
    after_mask = (mutated["symbol"] == SYMBOL) & (
        pd.DatetimeIndex(mutated.index) > fill_bar
    )
    for col in ("open", "high", "low", "close", "adj_close"):
        mutated.loc[after_mask, col] = mutated.loc[after_mask, col] * 3.0 + 17.0
    mutated.loc[after_mask, "volume"] = mutated.loc[after_mask, "volume"] * 5.0

    mutated_result = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=mutated,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    mut_trade = _first_trade(mutated_result)

    # Byte-identical: same fill bar, same quantity, same price, same cost.
    assert mut_trade.timestamp == base_trade.timestamp
    assert mut_trade.quantity == base_trade.quantity
    assert mut_trade.fill_price == base_trade.fill_price
    assert mut_trade.cost == base_trade.cost


def test_next_bar_canary_counter_check_changing_the_fill_bars_own_open_changes_fill():
    """Counter-check: mutating the FILL bar's own open DOES change the fill."""
    data = _data()
    bars = _bars(data)
    turn_on = 40
    fill_bar = bars[turn_on + 1]

    engine = BacktestEngine()
    base = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    base_trade = _first_trade(base)

    mutated = data.copy()
    fill_mask = (mutated["symbol"] == SYMBOL) & (
        pd.DatetimeIndex(mutated.index) == fill_bar
    )
    # Halve the fill bar's open: a different fill price (and thus share count) must
    # result. (Keep high/low consistent so the bar stays valid for completeness.)
    mutated.loc[fill_mask, "open"] = mutated.loc[fill_mask, "open"] * 0.5

    changed = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=mutated,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    changed_trade = _first_trade(changed)

    assert changed_trade.timestamp == base_trade.timestamp  # still bar T+1
    # The price and share count MUST differ now that the fill bar's open changed.
    assert changed_trade.fill_price != pytest.approx(base_trade.fill_price)
    assert changed_trade.quantity != pytest.approx(base_trade.quantity)


# ---------------------------------------------------------------------------
# Costs bite; the gate fires; determinism holds
# ---------------------------------------------------------------------------


def test_costs_reduce_final_equity_vs_zero_cost_run():
    """A real cost model leaves less final equity than a zero-cost run."""
    data = _data()
    turn_on = 40
    engine = BacktestEngine()

    zero_cost = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=data,
        cost_model=FlatBpsCostModel(bps=0.0),  # zero cost baseline
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    real_cost = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )

    # Both actually traded (otherwise the comparison is vacuous).
    assert len(zero_cost.trades) >= 1
    assert len(real_cost.trades) >= 1
    assert real_cost.final_equity < zero_cost.final_equity, (
        "trading under a realistic cost model must cost money: final equity should "
        "be strictly lower than a zero-cost run of the same strategy."
    )


def test_promotion_gate_runs_before_any_backtest_work():
    """An unmodeled-short strategy makes run() raise BEFORE producing a result."""
    from strategies.base import ShortingNotModeledError

    data = _data()
    engine = BacktestEngine()
    with pytest.raises(ShortingNotModeledError):
        engine.run(
            _UnmodeledShort(),
            params={},
            data=data,
            cost_model=RealisticCostModel(),
            initial_capital=100_000.0,
            allow_unregistered=True,
        )


def test_engine_is_deterministic():
    """Same inputs -> identical equity curve and identical trades."""
    data = _data()
    turn_on = 40
    engine = BacktestEngine()

    r1 = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    r2 = engine.run(
        _TurnOnAtBar(turn_on_index=turn_on),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )

    pd.testing.assert_series_equal(r1.equity_curve, r2.equity_curve)
    assert len(r1.trades) == len(r2.trades)
    for a, b in zip(r1.trades, r2.trades, strict=True):
        assert a.timestamp == b.timestamp
        assert a.symbol == b.symbol
        assert a.quantity == b.quantity
        assert a.fill_price == b.fill_price
        assert a.cost == b.cost
        assert a.side == b.side


def test_dsr_adjusted_sharpe_is_none_not_fabricated():
    """The primary ranking metric is honestly None until the later DSR stage."""
    data = _data()
    engine = BacktestEngine()
    result = engine.run(
        _TurnOnAtBar(turn_on_index=40),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    assert "dsr_adjusted_sharpe" in result.metrics
    assert result.metrics["dsr_adjusted_sharpe"] is None
