"""Tests for the backtest performance metrics (backtest.metrics).

Plain English: these tests prove the headline numbers a reviewer judges a
strategy by are computed honestly and match hand-arithmetic - not vacuously
"runs without error", but "equals the value I worked out by hand." The two
load-bearing honesty checks are (1) a do-nothing or flat equity curve does NOT
get flattered with an infinite Sharpe, and (2) the platform refuses to fabricate
a deflated Sharpe ratio: ``dsr_adjusted_sharpe`` stays ``None`` until the
multiple-testing deflation arrives in a later stage. Reporting a made-up
"survived multiple testing" number is exactly the overclaim this platform exists
to reject, so the test pins it to None.

Also covered: a rising curve has positive Sharpe and ~zero drawdown; a curve with
a known dip has the exact expected max drawdown; profit factor on a known
win/loss set equals the hand ratio (and the no-loss case is +inf, not capped);
turnover / exposure / concentration on a tiny known trade set equal hand values;
Sharpe on a constant-return series equals the closed form; zero variance -> 0.0.

Offline + deterministic. One real-shaped series is drawn from the Stage 1
synthetic adapter with a fixed seed to confirm the metrics run on engine-shaped
data; the value assertions use small hand-built series so the expected numbers
are checkable by eye. No network, no credentials, no wall-clock reads.

Run via:
    cd <repo> && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_backtest_metrics.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from backtest.metrics import (
    DEFAULT_PERIODS_PER_YEAR,
    METRIC_KEYS,
    PROFIT_FACTOR_NO_LOSS,
    compute_metrics,
    concentration_by_symbol,
    exposure,
    max_drawdown,
    profit_factor,
    sharpe_net_costs,
    trade_count,
    turnover,
)
from backtest.result import BacktestResult, Trade
from data.downloader import SyntheticAdapter


def _ts(n: int) -> pd.DatetimeIndex:
    """A tz-aware daily timestamp index of length n (engine-shaped)."""
    return pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")


def _equity(values) -> pd.Series:
    """A timestamp-indexed float64 equity curve from a list of values."""
    values = list(values)
    return pd.Series(values, index=_ts(len(values)), dtype="float64")


# --------------------------------------------------------------------------- #
# 1. Sharpe: rising curve positive; constant-return closed form; zero variance
# --------------------------------------------------------------------------- #


def test_sharpe_positive_on_monotonically_rising_curve():
    # Strictly increasing equity -> all positive returns -> positive Sharpe.
    curve = _equity([100, 101, 103, 104, 107, 110, 112])
    assert sharpe_net_costs(curve) > 0.0


def test_sharpe_constant_return_matches_closed_form():
    # A curve grown by repeated multiplication by (1+r) has byte-identical
    # period returns r, so the sample std (ddof=1) is EXACTLY 0 -> by our
    # documented zero-variance convention Sharpe = 0.0 (no risk-adjusted edge
    # evidence; a constant-return curve must not be flattered with +inf).
    r = 0.01
    vals = [100.0]
    for _ in range(9):
        vals.append(vals[-1] * (1.0 + r))
    curve = _equity(vals)
    # Confirm the construction really yields zero-variance returns (closed form
    # numerator mean=r, denominator std=0 -> the 0/0 path our convention maps to 0).
    assert curve.pct_change().dropna().std(ddof=1) == 0.0
    assert sharpe_net_costs(curve) == 0.0


def test_sharpe_known_two_value_return_set_matches_hand_arithmetic():
    # Returns alternate so std is non-zero and the closed form is checkable.
    # Equity: 100 -> 110 (+0.10) -> 99 (-0.10) -> 108.9 (+0.10) -> 98.01 (-0.10)
    curve = _equity([100.0, 110.0, 99.0, 108.9, 98.01])
    returns = pd.Series([0.10, -0.10, 0.10, -0.10])
    mean = returns.mean()  # 0.0
    std = returns.std(ddof=1)
    expected = float(mean / std * math.sqrt(DEFAULT_PERIODS_PER_YEAR))
    assert np.isclose(sharpe_net_costs(curve), expected)
    # Mean of these returns is 0 -> Sharpe is 0 here specifically.
    assert np.isclose(sharpe_net_costs(curve), 0.0)


def test_sharpe_zero_variance_and_too_few_returns_return_zero():
    # Flat curve: every return is 0 -> std 0 -> 0.0 (not NaN, not +inf).
    assert sharpe_net_costs(_equity([100.0, 100.0, 100.0, 100.0])) == 0.0
    # Single point: fewer than two returns -> 0.0.
    assert sharpe_net_costs(_equity([100.0])) == 0.0


def test_sharpe_annualization_factor_is_sqrt_periods():
    # Doubling periods_per_year scales Sharpe by sqrt(2) on the same curve.
    curve = _equity([100.0, 101.0, 100.5, 102.0, 101.0, 103.0])
    base = sharpe_net_costs(curve, periods_per_year=252)
    doubled = sharpe_net_costs(curve, periods_per_year=504)
    assert np.isclose(doubled, base * math.sqrt(2.0))


def test_sharpe_rejects_bad_periods_per_year():
    curve = _equity([100.0, 101.0, 102.0])
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError):
            sharpe_net_costs(curve, periods_per_year=bad)


# --------------------------------------------------------------------------- #
# 2. Max drawdown: rising curve ~0; known dip equals exact expected fraction
# --------------------------------------------------------------------------- #


def test_max_drawdown_zero_on_monotonically_rising_curve():
    curve = _equity([100, 101, 103, 104, 107, 110])
    assert max_drawdown(curve) == 0.0


def test_max_drawdown_exact_expected_fraction():
    # Peak 120 then trough 90 -> worst drawdown = 90/120 - 1 = -0.25.
    # A later smaller dip (110 -> 99) is -0.10, which must NOT win.
    curve = _equity([100, 120, 90, 110, 99, 130])
    assert np.isclose(max_drawdown(curve), -0.25)


def test_max_drawdown_sign_is_non_positive_and_single_point_zero():
    curve = _equity([100, 80, 100, 60, 100])  # worst is 60/100 - 1 = -0.40
    dd = max_drawdown(curve)
    assert dd <= 0.0
    assert np.isclose(dd, -0.40)
    assert max_drawdown(_equity([100.0])) == 0.0


# --------------------------------------------------------------------------- #
# 3. Profit factor: hand ratio; no-loss -> +inf (not capped); no trades -> 0
# --------------------------------------------------------------------------- #


def _trade(symbol, qty, price, cost, side, pnl=None):
    """A Trade with an optional pnl attribute attached (engine-style)."""
    t = Trade(timestamp=_ts(1)[0], symbol=symbol, quantity=qty,
              fill_price=price, cost=cost, side=side)
    if pnl is not None:
        t.pnl = pnl  # engine may attach realized P&L; profit_factor reads it
    return t


def test_profit_factor_matches_hand_ratio_with_explicit_pnl():
    # Winners sum to 30+20 = 50; losers sum to -10-15 = -25 (gross loss 25).
    # profit_factor = 50 / 25 = 2.0.
    trades = pd.DataFrame(
        {
            "timestamp": _ts(4),
            "symbol": ["AAA", "AAA", "BBB", "BBB"],
            "quantity": [10.0, -10.0, 5.0, -5.0],
            "price": [100.0, 103.0, 50.0, 48.0],
            "cost": [0.0, 0.0, 0.0, 0.0],
            "side": ["buy", "sell", "buy", "sell"],
            "pnl": [30.0, 20.0, -10.0, -15.0],
        }
    )
    assert np.isclose(profit_factor(trades), 2.0)


def test_profit_factor_no_loss_is_infinite_not_capped():
    # Only winners -> gross loss 0 -> +inf (we refuse to cap it to flatter).
    trades = pd.DataFrame(
        {
            "timestamp": _ts(2),
            "symbol": ["AAA", "AAA"],
            "quantity": [10.0, -10.0],
            "price": [100.0, 110.0],
            "cost": [0.0, 0.0],
            "side": ["buy", "sell"],
            "pnl": [40.0, 60.0],
        }
    )
    assert profit_factor(trades) == PROFIT_FACTOR_NO_LOSS
    assert math.isinf(profit_factor(trades))


def test_profit_factor_no_trades_is_zero():
    assert profit_factor([]) == 0.0


def test_profit_factor_fallback_cashflow_when_no_pnl_column():
    # Without a pnl column we fall back to signed cash flow minus cost:
    #   pnl = -quantity*price - cost
    # buy 10 @ 100 cost 1 -> -(10*100) - 1 = -1001 (a loss in cash terms)
    # sell 10 @ 110 cost 1 -> -(-10*110) - 1 = 1100 - 1 = 1099 (a gain)
    # gross profit 1099, gross loss 1001 -> 1099/1001.
    trades = [
        _trade("AAA", 10.0, 100.0, 1.0, "buy"),
        _trade("AAA", -10.0, 110.0, 1.0, "sell"),
    ]
    assert np.isclose(profit_factor(trades), 1099.0 / 1001.0)


# --------------------------------------------------------------------------- #
# 4. Turnover / concentration / exposure on a tiny KNOWN trade set
# --------------------------------------------------------------------------- #


def _known_trades() -> list[Trade]:
    """A tiny, fully hand-computable trade set used across several tests.

    AAA: buy 10 @ 100 (notional 1000), sell 10 @ 100 (notional 1000) -> 2000
    BBB: buy 5  @ 200 (notional 1000)                                 -> 1000
    Total traded notional = 3000. AAA share = 2000/3000 = 2/3.
    Fills at bars 1, 3, 4 (0-indexed) of a 6-bar curve.
    """
    idx = _ts(6)
    return [
        Trade(timestamp=idx[1], symbol="AAA", quantity=10.0, fill_price=100.0,
              cost=0.0, side="buy"),
        Trade(timestamp=idx[3], symbol="AAA", quantity=-10.0, fill_price=100.0,
              cost=0.0, side="sell"),
        Trade(timestamp=idx[4], symbol="BBB", quantity=5.0, fill_price=200.0,
              cost=0.0, side="buy"),
    ]


def test_turnover_matches_hand_value():
    # Total traded notional 3000; flat equity 1000 each of 6 bars -> avg 1000.
    # turnover = 3000 / 1000 = 3.0.
    curve = _equity([1000.0] * 6)
    assert np.isclose(turnover(curve, _known_trades()), 3.0)


def test_turnover_zero_with_no_trades_and_raises_on_nonpositive_equity():
    assert turnover(_equity([1000.0] * 3), []) == 0.0
    with pytest.raises(ValueError):
        turnover(_equity([0.0, 0.0, 0.0]), _known_trades())


def test_concentration_matches_hand_value():
    # AAA holds 2000 of 3000 traded notional -> 2/3.
    assert np.isclose(concentration_by_symbol(_known_trades()), 2.0 / 3.0)


def test_concentration_no_trades_is_zero_and_single_symbol_is_one():
    assert concentration_by_symbol([]) == 0.0
    one = [Trade(timestamp=_ts(1)[0], symbol="AAA", quantity=3.0,
                 fill_price=10.0, cost=0.0, side="buy")]
    assert concentration_by_symbol(one) == 1.0


def test_exposure_matches_hand_value():
    # 6-bar curve. Position from trades (cumulative, fwd-filled point-in-time):
    #   bar0: no trade yet            -> position 0  (flat)
    #   bar1: buy 10 AAA              -> position 10 (in market)
    #   bar2: (carry)                 -> position 10 (in market)
    #   bar3: sell 10 AAA -> net 0    -> position 0  (flat)
    #   bar4: buy 5 BBB               -> position 5  (in market)
    #   bar5: (carry)                 -> position 5  (in market)
    # Non-zero on bars 1,2,4,5 -> 4 of 6 -> exposure = 4/6 = 2/3.
    curve = _equity([1000.0] * 6)
    assert np.isclose(exposure(curve, _known_trades()), 4.0 / 6.0)


def test_exposure_no_trades_is_zero():
    assert exposure(_equity([1000.0] * 5), []) == 0.0


def test_trade_count_counts_fills():
    assert trade_count(_known_trades()) == 3
    assert trade_count([]) == 0


# --------------------------------------------------------------------------- #
# 5. The honesty pin: dsr_adjusted_sharpe is None (no fabricated DSR)
# --------------------------------------------------------------------------- #


def test_dsr_adjusted_sharpe_is_none_platform_does_not_fabricate():
    curve = _equity([100, 101, 103, 104, 107, 110])
    bundle = compute_metrics(curve, _known_trades())
    # The platform must NOT invent a deflated Sharpe before Stage 9.
    assert bundle["dsr_adjusted_sharpe"] is None
    # The raw net-of-costs Sharpe, the INPUT to that future deflation, IS present.
    assert isinstance(bundle["sharpe_net_costs"], float)


def test_compute_metrics_returns_exactly_the_contract_keys():
    curve = _equity([100, 101, 103, 104, 107, 110])
    bundle = compute_metrics(curve, _known_trades())
    assert set(bundle.keys()) == set(METRIC_KEYS)


def test_compute_metrics_bundle_values_match_individual_functions():
    curve = _equity([100.0, 120.0, 90.0, 110.0, 99.0, 130.0])
    trades = _known_trades()
    bundle = compute_metrics(curve, trades)
    assert np.isclose(bundle["sharpe_net_costs"], sharpe_net_costs(curve))
    assert np.isclose(bundle["max_drawdown"], max_drawdown(curve))
    assert np.isclose(bundle["turnover"], turnover(curve, trades))
    assert np.isclose(
        bundle["concentration_by_symbol"], concentration_by_symbol(trades)
    )
    assert bundle["trade_count"] == trade_count(trades)
    assert np.isclose(bundle["exposure"], exposure(curve, trades))


# --------------------------------------------------------------------------- #
# 6. Result object carries the bundle; runs on engine-shaped synthetic data
# --------------------------------------------------------------------------- #


def test_metrics_run_on_synthetic_engine_shaped_curve():
    # Build a realistic-shaped equity curve from the Stage 1 synthetic adapter
    # (offline, deterministic) to confirm the metrics compute on real-ish data.
    df = SyntheticAdapter(seed=11).fetch(["AAA"], "2024-01-01", "2024-03-01")
    close = df[df["symbol"] == "AAA"]["close"].astype("float64")
    curve = pd.Series(close.to_numpy(), index=close.index)  # treat close as equity
    bundle = compute_metrics(curve, [])
    assert set(bundle.keys()) == set(METRIC_KEYS)
    assert bundle["dsr_adjusted_sharpe"] is None
    assert bundle["trade_count"] == 0
    assert bundle["turnover"] == 0.0
    assert bundle["exposure"] == 0.0
    assert isinstance(bundle["sharpe_net_costs"], float)
    assert bundle["max_drawdown"] <= 0.0


def test_backtest_result_holds_curve_trades_and_metrics():
    curve = _equity([100.0, 101.0, 102.0])
    trades = _known_trades()
    metrics = compute_metrics(curve, trades)
    result = BacktestResult(
        equity_curve=curve,
        trades=trades,
        metrics=metrics,
        initial_capital=100.0,
        final_equity=float(curve.iloc[-1]),
    )
    assert result.initial_capital == 100.0
    assert result.final_equity == 102.0
    assert result.metrics["dsr_adjusted_sharpe"] is None
    assert result.equity_curve.iloc[0] == 100.0
    # Trade fields follow the shared contract (signed quantity + side).
    first = result.trades[0]
    assert first.symbol == "AAA"
    assert first.quantity == 10.0
    assert first.side == "buy"
    assert first.fill_price == 100.0
