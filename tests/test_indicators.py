"""Tests for point-in-time technical indicators (features.indicators).

Plain English: these tests prove the indicator building blocks are trailing-only
and cannot peek at the future. The load-bearing test is the "future-injection
canary": we compute an indicator, then append and change bars strictly AFTER some
day k, and assert every value up to and including day k is byte-identical. If
appending future data could ever change a past value, that is look-ahead leakage
and the whole feature layer's promise breaks - so these tests fail closed.

Also covered: each indicator matches an independently recomputed trailing value,
warmup is all-or-nothing (full window of NaN then values), window < 1 raises, and
the same input always yields the same output.

Offline + deterministic: real-shaped price series come from the Stage 1 synthetic
adapter (data.downloader.SyntheticAdapter) with a fixed seed. No network, no
credentials, no wall-clock reads.

Run via:
    cd <repo> && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_indicators.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from features.indicators import (
    ema,
    macd,
    realized_volatility,
    rsi,
    sma,
    trailing_return,
)

START = "2024-01-01"
END = "2024-06-28"


def _close(seed: int = 7, symbol: str = "AAA") -> pd.Series:
    """One symbol's close prices as a timestamp-indexed float64 Series."""
    df = SyntheticAdapter(seed=seed).fetch([symbol], START, END)
    sub = df[df["symbol"] == symbol]
    return sub["close"].astype("float64")


# --------------------------------------------------------------------------- #
# 1. Correctness against independently recomputed trailing values
# --------------------------------------------------------------------------- #


def test_sma_matches_trailing_mean():
    s = pd.Series([1.0, 2, 3, 4, 5, 6, 7])
    out = sma(s, 3)
    # idx 2 averages [1,2,3]=2; idx 6 averages [5,6,7]=6.
    assert np.isclose(out.iloc[2], 2.0)
    assert np.isclose(out.iloc[6], 6.0)
    # Equals an independent rolling recompute everywhere.
    expected = s.rolling(3, min_periods=3).mean()
    pd.testing.assert_series_equal(out, expected.astype("float64"), check_names=False)


def test_ema_matches_recursive_definition():
    s = pd.Series([1.0, 2, 3, 4, 5])
    out = ema(s, 3)  # span=3 -> alpha = 2/(3+1) = 0.5
    alpha = 2.0 / (3 + 1)
    expected = [1.0]
    for x in s.iloc[1:]:
        expected.append(alpha * x + (1 - alpha) * expected[-1])
    np.testing.assert_allclose(out.to_numpy(), np.array(expected))
    # First EMA value equals the first input (recursive seed), no warmup blanking.
    assert np.isclose(out.iloc[0], s.iloc[0])


def test_rsi_matches_wilder_reference():
    # Classic textbook series; Wilder RSI(14) at the first defined bar is ~70.46.
    prices = pd.Series(
        [
            44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84,
            46.08, 45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41,
            46.22, 45.64,
        ]
    )
    out = rsi(prices, 14)
    # First defined value sits at index 14 (needs 14 deltas = 15 prices).
    assert out.first_valid_index() == 14
    assert np.isclose(out.iloc[14], 70.46413502, atol=1e-6)
    assert np.isclose(out.iloc[15], 66.24961855, atol=1e-6)

    # Independent recompute of Wilder smoothing (simple-mean seed + recursion).
    delta = prices.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    w = 14
    ag = up.iloc[1 : w + 1].mean()
    al = dn.iloc[1 : w + 1].mean()
    ref = [100.0 - 100.0 / (1.0 + ag / al)]
    for i in range(w + 1, len(prices)):
        ag = (ag * (w - 1) + up.iloc[i]) / w
        al = (al * (w - 1) + dn.iloc[i]) / w
        ref.append(100.0 - 100.0 / (1.0 + ag / al))
    np.testing.assert_allclose(out.dropna().to_numpy(), np.array(ref))


def test_rsi_edge_cases_gains_losses_flat():
    inc = pd.Series(np.arange(1, 30, dtype=float))  # only gains
    assert set(np.round(rsi(inc, 14).dropna().to_numpy(), 9)) == {100.0}
    dec = pd.Series(np.arange(30, 1, -1, dtype=float))  # only losses
    assert set(np.round(rsi(dec, 14).dropna().to_numpy(), 9)) == {0.0}
    flat = pd.Series(np.full(20, 5.0))  # no movement -> 50 convention
    assert set(np.round(rsi(flat, 14).dropna().to_numpy(), 9)) == {50.0}


def test_macd_matches_ema_components():
    s = _close()
    macd_line, signal_line, hist = macd(s, fast=12, slow=26, signal=9)
    expected_macd = ema(s, 12) - ema(s, 26)
    expected_signal = ema(expected_macd, 9)
    expected_hist = expected_macd - expected_signal
    pd.testing.assert_series_equal(macd_line, expected_macd, check_names=False)
    pd.testing.assert_series_equal(signal_line, expected_signal, check_names=False)
    pd.testing.assert_series_equal(hist, expected_hist, check_names=False)
    # Histogram is exactly macd - signal at every defined point.
    np.testing.assert_allclose(
        (macd_line - signal_line).to_numpy(), hist.to_numpy(), equal_nan=True
    )


def test_realized_volatility_matches_trailing_std_and_is_raw():
    s = pd.Series([0.01, -0.02, 0.005, 0.0, 0.03, -0.01, 0.02])
    out = realized_volatility(s, 3)
    # idx 2 is the sample std (ddof=1) of the first 3 returns.
    assert np.isclose(out.iloc[2], s.iloc[0:3].std(ddof=1))
    # idx 5 is the sample std of returns at positions 3..5.
    assert np.isclose(out.iloc[5], s.iloc[3:6].std(ddof=1))
    # RAW (not annualized): equals plain rolling std with no time scaling.
    expected = s.rolling(3, min_periods=3).std()
    pd.testing.assert_series_equal(out, expected.astype("float64"), check_names=False)


def test_trailing_return_matches_past_shift():
    s = pd.Series([100.0, 110.0, 121.0, 133.1])
    out = trailing_return(s, 1)
    # 10% step each bar; first bar NaN (no prior bar).
    assert np.isnan(out.iloc[0])
    np.testing.assert_allclose(out.iloc[1:].to_numpy(), [0.10, 0.10, 0.10])
    out2 = trailing_return(s, 2)
    assert np.isnan(out2.iloc[0]) and np.isnan(out2.iloc[1])
    assert np.isclose(out2.iloc[2], 121.0 / 100.0 - 1.0)


# --------------------------------------------------------------------------- #
# 2. Warmup is all-or-nothing (full window NaN, then values)
# --------------------------------------------------------------------------- #


def test_sma_warmup_all_or_nothing():
    s = _close()
    window = 20
    out = sma(s, window)
    assert out.iloc[: window - 1].isna().all()
    assert out.iloc[window - 1 :].notna().all()


def test_realized_volatility_warmup_all_or_nothing():
    s = _close().pct_change().dropna()
    window = 10
    out = realized_volatility(s, window)
    assert out.iloc[: window - 1].isna().all()
    assert out.iloc[window - 1 :].notna().all()


def test_rsi_warmup_all_or_nothing():
    s = _close()
    window = 14
    out = rsi(s, window)
    # First `window` bars NaN (needs `window` deltas), then every later bar defined.
    assert out.iloc[:window].isna().all()
    assert out.iloc[window:].notna().all()


def test_trailing_return_warmup_all_or_nothing():
    s = _close()
    window = 5
    out = trailing_return(s, window)
    assert out.iloc[:window].isna().all()
    assert out.iloc[window:].notna().all()


# --------------------------------------------------------------------------- #
# 3. FUTURE-INJECTION CANARY (the load-bearing leakage test)
# --------------------------------------------------------------------------- #


def _assert_past_unchanged(fn, *, k: int, window):
    """Compute fn over a base series, then APPEND and CHANGE bars strictly after
    index k, recompute, and assert the prefix [0..k] is byte-identical.

    This proves the indicator value at any timestamp T uses only data at/<= T:
    nothing that happens after k can move a value at or before k.
    """
    base = _close(seed=7)
    base = base.reset_index(drop=True)  # positional index keeps prefixes aligned

    # Future variant: keep [0..k] EXACTLY, then perturb every bar after k and
    # append brand-new bars on the end. The past must not feel any of it.
    future = base.copy()
    rng = np.random.default_rng(999)
    future.iloc[k + 1 :] = future.iloc[k + 1 :] * (
        1.0 + rng.normal(0.0, 0.5, size=len(future) - (k + 1))
    )
    appended = pd.Series(
        base.iloc[-1] * (1.0 + rng.normal(0.0, 0.5, size=25)),
        index=range(len(base), len(base) + 25),
        dtype="float64",
    )
    future = pd.concat([future, appended])

    base_out = fn(base, window)
    future_out = fn(future, window)

    base_prefix = base_out.iloc[: k + 1].to_numpy()
    future_prefix = future_out.iloc[: k + 1].to_numpy()
    # Byte-identical on the non-NaN prefix (NaNs compared structurally too).
    assert np.array_equal(base_prefix, future_prefix, equal_nan=True), (
        f"{fn.__name__}: appending/changing bars after k={k} changed a value "
        f"at or before k -> look-ahead leakage"
    )


def test_future_injection_canary_sma():
    _assert_past_unchanged(sma, k=60, window=20)


def test_future_injection_canary_ema():
    _assert_past_unchanged(ema, k=60, window=12)


def test_future_injection_canary_rsi():
    _assert_past_unchanged(rsi, k=60, window=14)


def test_future_injection_canary_realized_volatility():
    # realized_volatility runs on returns; the canary still applies positionally.
    def rv(values, window):
        return realized_volatility(values, window)

    rv.__name__ = "realized_volatility"
    _assert_past_unchanged(rv, k=60, window=10)


def test_future_injection_canary_macd():
    # macd returns a tuple; canary each line's prefix independently.
    base = _close(seed=7).reset_index(drop=True)
    k = 60
    future = base.copy()
    rng = np.random.default_rng(13)
    future.iloc[k + 1 :] = future.iloc[k + 1 :] * (
        1.0 + rng.normal(0.0, 0.4, size=len(future) - (k + 1))
    )
    base_lines = macd(base)
    future_lines = macd(future)
    for b, f in zip(base_lines, future_lines):
        assert np.array_equal(
            b.iloc[: k + 1].to_numpy(), f.iloc[: k + 1].to_numpy(), equal_nan=True
        )


# --------------------------------------------------------------------------- #
# 4. window < 1 raises ValueError
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad", [0, -1, -5])
def test_window_less_than_one_raises(bad):
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        sma(s, bad)
    with pytest.raises(ValueError):
        ema(s, bad)
    with pytest.raises(ValueError):
        rsi(s, bad)
    with pytest.raises(ValueError):
        realized_volatility(s, bad)
    with pytest.raises(ValueError):
        trailing_return(s, bad)


def test_macd_rejects_bad_periods():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        macd(s, fast=0)
    with pytest.raises(ValueError):
        macd(s, slow=-1)
    with pytest.raises(ValueError):
        macd(s, signal=0)


# --------------------------------------------------------------------------- #
# 5. Determinism: same input -> identical output
# --------------------------------------------------------------------------- #


def test_determinism_same_input_same_output():
    s = _close(seed=42)
    assert sma(s, 20).equals(sma(s, 20))
    assert ema(s, 12).equals(ema(s, 12))
    assert rsi(s, 14).equals(rsi(s, 14))
    assert realized_volatility(s.pct_change().dropna(), 10).equals(
        realized_volatility(s.pct_change().dropna(), 10)
    )
    assert trailing_return(s, 5).equals(trailing_return(s, 5))
    a = macd(s)
    b = macd(s)
    for x, y in zip(a, b):
        assert x.equals(y)


# --------------------------------------------------------------------------- #
# Contract details: 1-D array-like accepted, output aligned + float64
# --------------------------------------------------------------------------- #


def test_accepts_array_like_and_returns_float64_series():
    arr = [1.0, 2.0, 3.0, 4.0, 5.0]
    out = sma(arr, 2)
    assert isinstance(out, pd.Series)
    assert out.dtype == np.float64
    assert np.isclose(out.iloc[1], 1.5)


def test_output_aligned_to_input_index():
    s = _close()
    out = sma(s, 20)
    assert out.index.equals(s.index)
    assert ema(s, 12).index.equals(s.index)
    assert rsi(s, 14).index.equals(s.index)
