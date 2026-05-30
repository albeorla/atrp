"""Tests for the two mandatory baseline comparators: cash and buy-and-hold.

What these tests defend, in plain English:

  * The cash floor really does nothing. Every target it emits is 0.0, a backtest of
    it makes ZERO trades, ends flat at the starting capital, and its risk-adjusted
    return net of costs is exactly 0.0. This is the do-nothing bar a candidate must
    clear; if cash were not flat, the floor would be wrong.

  * Buy-and-hold is passive full exposure. Every target it emits is 1.0, it passes
    the long-only guard, on a rising series it ends with MORE money than it started
    and was actually in the market (exposure > 0), and it is deterministic.

All data is offline and deterministic (the synthetic adapter), like the existing
backtest tests.
"""

from __future__ import annotations

import pandas as pd
import pytest

# Sibling modules may build in parallel; SKIP (not ERROR) if briefly absent.
baselines = pytest.importorskip("strategies.baselines")
pytest.importorskip("backtest.engine")

from data.downloader import SyntheticAdapter  # noqa: E402

from backtest.engine import BacktestEngine  # noqa: E402

CashBaseline = baselines.CashBaseline
BuyAndHoldBaseline = baselines.BuyAndHoldBaseline


SYMBOL = "AAA"
START = "2022-01-01"
END = "2022-12-31"
SEED = 7
INITIAL = 100_000.0


def _rising_data() -> pd.DataFrame:
    """One symbol of deterministic synthetic daily bars with a clear upward drift."""
    return SyntheticAdapter(seed=SEED, annual_drift=0.20, annual_vol=0.10).fetch(
        [SYMBOL], START, END
    )


# ---------------------------------------------------------------------------
# CashBaseline: the do-nothing floor
# ---------------------------------------------------------------------------


def test_cash_baseline_emits_only_zero_targets_and_passes_long_only():
    """Every cash target is exactly 0.0; the long-only guard passes."""
    data = _rising_data()
    frame = CashBaseline().generate_signals(data, {})

    assert len(frame) > 0, "cash baseline emitted no targets at all"
    assert all(weight == 0.0 for weight in frame.targets.values()), (
        "cash baseline must emit target 0.0 everywhere; found a non-zero target."
    )
    # Long-only guard must not raise.
    frame.assert_long_only()


def test_cash_baseline_backtest_is_flat_no_trades_zero_sharpe():
    """A backtest of cash makes no trades, ends flat, and has Sharpe 0.0 net of costs."""
    data = _rising_data()
    result = BacktestEngine().run(
        CashBaseline(),
        params={},
        data=data,
        initial_capital=INITIAL,  # cost_model=None -> realistic costs (default)
        allow_unregistered=True,
    )

    assert list(result.trades) == [], "cash baseline must make ZERO trades."
    assert result.final_equity == pytest.approx(INITIAL), (
        "cash baseline never trades, so final equity must equal initial capital."
    )
    assert result.metrics["sharpe_net_costs"] == 0.0, (
        "a flat do-nothing curve carries no risk-adjusted edge: Sharpe must be 0.0."
    )
    assert result.metrics["exposure"] == 0.0, (
        "cash baseline never holds a position, so exposure must be 0.0."
    )


def test_cash_baseline_parameter_grid_is_single_empty_set():
    """There is nothing to tune about holding cash: one empty param set."""
    assert CashBaseline().parameter_grid() == [{}]


# ---------------------------------------------------------------------------
# BuyAndHoldBaseline: passive full exposure
# ---------------------------------------------------------------------------


def test_buy_and_hold_emits_only_unit_targets_and_passes_long_only():
    """Every buy-and-hold target is exactly 1.0; the long-only guard passes."""
    data = _rising_data()
    frame = BuyAndHoldBaseline().generate_signals(data, {})

    assert len(frame) > 0, "buy-and-hold emitted no targets at all"
    assert all(weight == 1.0 for weight in frame.targets.values()), (
        "buy-and-hold must emit target 1.0 everywhere; found a non-unit target."
    )
    frame.assert_long_only()


def test_buy_and_hold_makes_money_on_rising_series_and_is_invested():
    """On a rising series, buy-and-hold ends above its start and was in the market."""
    data = _rising_data()
    result = BacktestEngine().run(
        BuyAndHoldBaseline(),
        params={},
        data=data,
        initial_capital=INITIAL,  # realistic costs by default
        allow_unregistered=True,
    )

    assert result.final_equity > INITIAL, (
        "on a clearly rising series, passive full exposure must grow the account "
        "above its starting capital."
    )
    assert result.metrics["exposure"] > 0.0, (
        "buy-and-hold must actually hold a position, so exposure must exceed 0.0."
    )


def test_buy_and_hold_is_deterministic_across_two_runs():
    """Same data -> byte-identical equity curve and identical trades."""
    data = _rising_data()
    engine = BacktestEngine()
    r1 = engine.run(
        BuyAndHoldBaseline(), params={}, data=data,
        initial_capital=INITIAL, allow_unregistered=True,
    )
    r2 = engine.run(
        BuyAndHoldBaseline(), params={}, data=data,
        initial_capital=INITIAL, allow_unregistered=True,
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


def test_buy_and_hold_signals_are_point_in_time_deterministic():
    """The SignalFrame is identical across two generations on the same data."""
    data = _rising_data()
    f1 = BuyAndHoldBaseline().generate_signals(data, {})
    f2 = BuyAndHoldBaseline().generate_signals(data, {})
    assert f1.targets == f2.targets
