"""Tests for the long-only reference strategies (charter 6.1, 6.2).

Offline and deterministic: every input frame is built from the seeded synthetic
data generator (``SyntheticAdapter``), never the network or the wall clock.

What is verified (non-vacuously):
  - Both strategies register in a ``StrategyRegistry`` and are retrievable by
    name; their parameter grids are non-empty and every param set is valid
    (e.g. ``fast < slow`` for the crossover).
  - The emitted targets match a directly-recomputed trailing rule on the same
    synthetic data for a spot-checked (timestamp, symbol).
  - Long-only: no target is ever negative (and the SignalFrame's own
    ``assert_long_only`` passes once a sibling adds it; guarded with ``hasattr``
    so this test runs for real and does not error if it is briefly absent).
  - Future-injection canary: appending/mutating bars STRICTLY AFTER a timestamp
    T leaves every target at/<= T byte-identical, while mutating the bar AT T can
    change the target at T (so the canary is not blind). Checked for BOTH
    strategies.
  - Determinism: same data + same params -> identical SignalFrame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from features.indicators import rsi, sma
from strategies.library import MovingAverageCrossover, RSIMeanReversion
from strategies.registry import StrategyRegistry

SYMBOLS = ["AAA", "BBB"]
START = "2021-01-01"
END = "2022-12-31"  # ~2 years of business days: well past a 100-bar warmup.


def _frame(seed: int = 7) -> pd.DataFrame:
    """A deterministic multi-symbol canonical OHLCV frame for the tests."""
    return SyntheticAdapter(seed=seed).fetch(SYMBOLS, START, END)


def _symbol_close(frame: pd.DataFrame, symbol: str) -> pd.Series:
    """Trailing close-price series for one symbol, sorted oldest-first."""
    sub = frame[frame["symbol"] == symbol]
    return sub["close"].astype("float64").sort_index()


def _assert_all_targets_non_negative(signal_frame) -> None:
    """Long-only invariant: no emitted target is negative.

    Prefers the SignalFrame's own ``assert_long_only`` (added by a sibling) when
    present, and ALSO checks every weight independently so the guarantee holds
    even before that method lands.
    """
    if hasattr(signal_frame, "assert_long_only"):
        signal_frame.assert_long_only()  # must not raise for a long-only frame
    assert all(weight >= 0.0 for weight in signal_frame.targets.values())
    assert signal_frame.has_short_positions() is False


# --------------------------------------------------------------------------- #
# Registration + parameter-grid validity
# --------------------------------------------------------------------------- #


def test_both_strategies_register_and_are_retrievable():
    """Each reference strategy registers and is fetched back by name."""
    registry = StrategyRegistry()
    registry.register(MovingAverageCrossover)
    registry.register(RSIMeanReversion)

    assert "ma_crossover" in registry.all_names()
    assert "rsi_mean_reversion" in registry.all_names()
    assert registry.get("ma_crossover") is MovingAverageCrossover
    assert registry.get("rsi_mean_reversion") is RSIMeanReversion

    for cls in (MovingAverageCrossover, RSIMeanReversion):
        instance = cls()
        assert instance.long_only is True
        assert instance.short_enabled is False


def test_ma_crossover_grid_nonempty_and_valid():
    """The crossover grid is non-empty and every combo has fast < slow."""
    grid = MovingAverageCrossover().parameter_grid()
    assert len(grid) > 0
    for params in grid:
        assert set(params) == {"fast", "slow"}
        assert isinstance(params["fast"], int) and isinstance(params["slow"], int)
        assert params["fast"] < params["slow"]


def test_rsi_grid_nonempty_and_valid():
    """The RSI grid is non-empty and every combo is well formed."""
    grid = RSIMeanReversion().parameter_grid()
    assert len(grid) > 0
    for params in grid:
        assert set(params) == {"window", "oversold"}
        assert isinstance(params["window"], int) and params["window"] >= 1
        assert isinstance(params["oversold"], (int, float))


# --------------------------------------------------------------------------- #
# Signals match a directly-recomputed trailing rule (non-vacuous)
# --------------------------------------------------------------------------- #


def test_ma_crossover_matches_recomputed_rule():
    """Crossover targets equal a directly-recomputed trailing SMA comparison.

    The whole emitted column for one symbol is checked against an independent
    recomputation, plus an explicit spot-check on one (timestamp, symbol) cell.
    """
    frame = _frame()
    params = {"fast": 10, "slow": 50}
    signals = MovingAverageCrossover().generate_signals(frame, params)

    symbol = "AAA"
    close = _symbol_close(frame, symbol)
    expected = (sma(close, 10) > sma(close, 50)).to_numpy()

    for i, ts in enumerate(close.index):
        assert signals.get_target(ts, symbol) == (1.0 if expected[i] else 0.0)

    # Explicit spot-check: a bar guaranteed past the 50-bar warmup.
    spot_ts = close.index[120]
    spot_expected = 1.0 if (sma(close, 10).iloc[120] > sma(close, 50).iloc[120]) else 0.0
    assert signals.get_target(spot_ts, symbol) == spot_expected


def test_rsi_mean_reversion_matches_recomputed_rule():
    """RSI targets equal a directly-recomputed trailing RSI-below-threshold rule."""
    frame = _frame()
    params = {"window": 14, "oversold": 30}
    signals = RSIMeanReversion().generate_signals(frame, params)

    symbol = "BBB"
    close = _symbol_close(frame, symbol)
    expected = (rsi(close, 14) < 30).to_numpy()

    for i, ts in enumerate(close.index):
        assert signals.get_target(ts, symbol) == (1.0 if expected[i] else 0.0)

    # Explicit spot-check past the RSI warmup.
    spot_ts = close.index[100]
    spot_expected = 1.0 if (rsi(close, 14).iloc[100] < 30) else 0.0
    assert signals.get_target(spot_ts, symbol) == spot_expected


def test_signals_cover_every_row():
    """Every (timestamp, symbol) row in the input gets a target (no gaps)."""
    frame = _frame()
    signals = MovingAverageCrossover().generate_signals(frame, {"fast": 20, "slow": 100})
    expected_keys = {(ts, str(sym)) for ts, sym in zip(frame.index, frame["symbol"])}
    assert set(signals.targets) == expected_keys


# --------------------------------------------------------------------------- #
# Long-only invariant
# --------------------------------------------------------------------------- #


def test_ma_crossover_is_long_only_across_grid():
    """No crossover target is negative, for every param set in the grid."""
    frame = _frame()
    strat = MovingAverageCrossover()
    for params in strat.parameter_grid():
        _assert_all_targets_non_negative(strat.generate_signals(frame, params))


def test_rsi_is_long_only_across_grid():
    """No RSI target is negative, for every param set in the grid."""
    frame = _frame()
    strat = RSIMeanReversion()
    for params in strat.parameter_grid():
        _assert_all_targets_non_negative(strat.generate_signals(frame, params))


# --------------------------------------------------------------------------- #
# Future-injection canary (load-bearing): the future cannot touch the past
# --------------------------------------------------------------------------- #


def _split_at(frame: pd.DataFrame):
    """Pick a cut timestamp T with bars both at/<= T and strictly after T.

    Returns ``(T, frame_up_to_T, full_frame)``. ``T`` is chosen well past any
    warmup window used in the canary so the targets at T are real signals, not
    warmup NaNs.
    """
    unique_ts = frame.index.unique().sort_values()
    # T two-thirds of the way in: comfortably past a 100-bar warmup, with a
    # healthy block of bars strictly after it to inject.
    cut = unique_ts[int(len(unique_ts) * 2 / 3)]
    up_to = frame[frame.index <= cut].copy()
    return cut, up_to, frame


def _canary_future_injection(strat, params):
    """Generating on bars up to T must equal the full-frame result for all t <= T."""
    frame = _frame()
    cut, up_to, full = _split_at(frame)

    signals_truncated = strat.generate_signals(up_to, params)
    signals_full = strat.generate_signals(full, params)

    # Every target decided at or before T must be byte-identical whether or not
    # the bars after T exist. (Compare the float bit patterns, not just ==.)
    checked = 0
    for (ts, symbol), weight in signals_truncated.targets.items():
        assert ts <= cut
        full_weight = signals_full.get_target(ts, symbol)
        assert weight == full_weight, (
            f"future leak: target at {ts} {symbol} changed when later bars were "
            f"added ({weight} -> {full_weight})"
        )
        # Byte-identical check (guards against a -0.0 / NaN style mismatch slipping
        # past ==): both are plain 0.0/1.0 floats here, so this is exact.
        assert np.float64(weight).tobytes() == np.float64(full_weight).tobytes()
        checked += 1
    assert checked > 0  # the loop actually ran over real targets
    return frame, cut, full, signals_full


def _counter_check_mutate_at_T(strat, params, frame, cut, baseline_signals):
    """Mutating the bar AT T must be ABLE to change the target at T.

    This proves the canary is not blind: if changing the at-T close changed
    nothing, the "targets at/<= T are identical after a future injection" check
    would be meaningless. Both reference rules give a binary 0/1 target, and the
    direction that FLIPS a given baseline differs by rule (a crash at T flips the
    crossover 1->0 but flips RSI 0->1 as oversold). So we try BOTH a hard up-spike
    and a hard down-spike at T and require that at least one of them moves at least
    one symbol's at-T target. We do NOT touch any bar other than the one at T.
    """
    low = float(frame["close"].min() * 1e-3)  # crash: huge down move at T
    high = float(frame["close"].max() * 1e3)  # spike: huge up move at T
    at_T = frame.index == cut
    symbols = [str(s) for s in frame["symbol"].unique()]

    any_change = False
    for new_close in (low, high):
        mutated = frame.copy()
        mutated.loc[at_T, "close"] = new_close
        mutated_signals = strat.generate_signals(mutated, params)
        for symbol in symbols:
            if baseline_signals.get_target(cut, symbol) != mutated_signals.get_target(
                cut, symbol
            ):
                any_change = True
    assert any_change, (
        "counter-check failed: neither an up- nor down-spike of the bar AT T "
        "changed any target at T, so the future-injection canary would be blind "
        "to changes at T."
    )


def test_ma_crossover_future_injection_canary():
    """Crossover: future bars cannot alter any past target; at-T mutation can."""
    strat = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}
    frame, cut, full, baseline = _canary_future_injection(strat, params)
    _counter_check_mutate_at_T(strat, params, frame, cut, baseline)


def test_rsi_future_injection_canary():
    """RSI: future bars cannot alter any past target; at-T mutation can."""
    strat = RSIMeanReversion()
    params = {"window": 14, "oversold": 30}
    frame, cut, full, baseline = _canary_future_injection(strat, params)
    _counter_check_mutate_at_T(strat, params, frame, cut, baseline)


# --------------------------------------------------------------------------- #
# Determinism + input guards
# --------------------------------------------------------------------------- #


def test_determinism_same_data_same_signals():
    """Same data + same params -> identical SignalFrame, for both strategies."""
    frame_a = _frame(seed=11)
    frame_b = _frame(seed=11)  # identical data from the same seed

    for strat, params in (
        (MovingAverageCrossover(), {"fast": 20, "slow": 100}),
        (RSIMeanReversion(), {"window": 7, "oversold": 25}),
    ):
        sig_a = strat.generate_signals(frame_a, params)
        sig_b = strat.generate_signals(frame_b, params)
        assert sig_a.targets == sig_b.targets


def test_ma_crossover_rejects_invalid_params():
    """fast >= slow is refused (raises ValueError, never a bare assert)."""
    frame = _frame()
    with pytest.raises(ValueError):
        MovingAverageCrossover().generate_signals(frame, {"fast": 50, "slow": 50})
    with pytest.raises(ValueError):
        MovingAverageCrossover().generate_signals(frame, {"fast": 100, "slow": 50})


def test_generate_signals_rejects_non_canonical_frame():
    """A frame missing the close column fails loudly rather than emitting nothing."""
    bad = pd.DataFrame({"symbol": ["AAA"], "open": [1.0]})
    with pytest.raises(ValueError):
        MovingAverageCrossover().generate_signals(bad, {"fast": 10, "slow": 50})
