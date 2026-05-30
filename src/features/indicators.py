"""Technical indicators (point-in-time, trailing-only, no look-ahead).

Plain English: this module holds the building-block calculations strategies
lean on - moving averages, momentum, RSI, MACD, and trailing volatility. Every
one is computed using ONLY the bar at a moment and the bars before it. None of
them can ever see a future bar, because the value at any timestamp is built from
a trailing (right-aligned) window or a recursive past-only formula. Concretely:
the number these functions report for day T is byte-identical whether or not any
day after T exists or later changes. That "the future cannot touch the past"
property is the whole point of the feature layer (charter 6.2).

How leakage is made impossible here, not merely avoided:
  - Rolling windows are always trailing with ``min_periods == window`` so a value
    appears only once a FULL window of past bars exists; warmup rows are NaN
    (all-or-nothing, never a partial average). ``center=True`` is never used.
  - Exponential averages (EMA, and the Wilder smoothing inside RSI) are
    recursive from the first bar forward, so each value depends only on bars at
    or before it.
  - Momentum and returns compare against a shifted PAST value (``shift(window)``),
    never a future one.
  - Nothing normalizes against whole-series statistics (no full-sample mean/std/
    min/max/quantile). That kind of normalization would leak the future and is
    simply not done here.

Window/period validation RAISES ``ValueError`` (never bare ``assert``) so the
no-future guard cannot be stripped out under ``python -O``.

Stage 2: numpy/pandas are used now. Returns are aligned to the input index and
float64.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "sma",
    "ema",
    "rsi",
    "macd",
    "realized_volatility",
    "trailing_return",
]


def _as_series(values) -> pd.Series:
    """Coerce a pd.Series or 1-D array-like into a float64 pd.Series.

    Plain English: indicators accept either a timestamp-indexed Series or a bare
    1-D array; either way we work with a float64 Series so the output can be
    aligned back to the caller's index. A passed-in Series keeps its index; an
    array gets a default RangeIndex. This never reorders or drops rows, so it
    cannot reach across time.
    """
    if isinstance(values, pd.Series):
        return values.astype("float64")
    arr = np.asarray(values, dtype="float64")
    if arr.ndim != 1:
        raise ValueError(f"expected 1-D values, got shape {arr.shape}")
    return pd.Series(arr, dtype="float64")


def _check_window(window: int) -> None:
    """Reject window/period < 1. Raises ValueError (never assert).

    This is a no-future guard input check, so it must survive ``python -O``;
    bare ``assert`` would be stripped and the guard would silently vanish.
    """
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError(f"window must be an integer >= 1, got {window!r}")


def sma(values, window: int) -> pd.Series:
    """Trailing simple moving average over ``window`` bars.

    Plain English: the average closing value over the last ``window`` bars,
    including today. The first ``window - 1`` bars are NaN because a full window
    of past data does not yet exist (all-or-nothing warmup). The window is
    trailing/right-aligned, so it can only ever look backwards.

    Point-in-time: the value at position ``i`` uses only positions
    ``i - window + 1 .. i``; appending or changing later bars cannot alter it.
    """
    _check_window(window)
    s = _as_series(values)
    out = s.rolling(window=window, min_periods=window).mean()
    return out.astype("float64")


def ema(values, window: int) -> pd.Series:
    """Trailing exponential moving average (recursive, ``adjust=False``).

    Plain English: a smoothed average that weights recent bars more heavily and
    older bars less, computed forward bar by bar. Because it is recursive from
    the first bar, the value at any bar is built only from that bar and earlier
    ones; the future can never enter it. Used as the building block for MACD.

    Note (honest scope): unlike ``sma``/``rsi``, this does NOT blank a warmup
    region - ``adjust=False`` EWMA is defined from the first bar (the first
    output equals the first input). That is intentional and standard for a
    recursive point-in-time EMA; it is still strictly past-only.
    """
    _check_window(window)
    s = _as_series(values)
    out = s.ewm(span=window, adjust=False).mean()
    return out.astype("float64")


def rsi(values, window: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index over a trailing ``window``.

    Plain English: a 0-100 momentum oscillator. It compares the size of recent
    up moves to recent down moves over the last ``window`` bars. High means
    "mostly going up lately", low means "mostly going down lately". The first
    ``window`` bars are NaN (you need ``window`` day-over-day changes, i.e.
    ``window + 1`` prices, before the first value can exist), so warmup is
    all-or-nothing.

    Method: Wilder's smoothing. The seed average gain/loss is the simple mean of
    the first ``window`` gains/losses; afterwards each average is updated
    recursively as ``(prev * (window - 1) + current) / window``. Both the seed
    and the recursion use only bars at or before the bar being scored, so the
    value is point-in-time and a later bar cannot change an earlier RSI.
    """
    _check_window(window)
    s = _as_series(values)

    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    # Wilder smoothing == EWM with alpha = 1/window, but with a simple-mean SEED
    # over the first `window` deltas (not an immediate recursive start). We build
    # it explicitly so the seed and recursion are unambiguous and past-only.
    n = len(s)
    avg_gain = np.full(n, np.nan, dtype="float64")
    avg_loss = np.full(n, np.nan, dtype="float64")

    g = gain.to_numpy(dtype="float64")
    losses = loss.to_numpy(dtype="float64")

    # Deltas exist for indices 1..n-1 (index 0 is NaN). The seed mean covers the
    # first `window` deltas: indices 1..window, so the first defined average sits
    # at index `window`. That needs window+1 prices, matching Wilder.
    seed_end = window  # last index included in the seed window
    if n > window:
        avg_gain[seed_end] = g[1 : window + 1].mean()
        avg_loss[seed_end] = losses[1 : window + 1].mean()
        w = float(window)
        for i in range(seed_end + 1, n):
            avg_gain[i] = (avg_gain[i - 1] * (w - 1.0) + g[i]) / w
            avg_loss[i] = (avg_loss[i - 1] * (w - 1.0) + losses[i]) / w

    avg_gain_s = pd.Series(avg_gain, index=s.index)
    avg_loss_s = pd.Series(avg_loss, index=s.index)

    rs = avg_gain_s / avg_loss_s
    out = 100.0 - (100.0 / (1.0 + rs))
    # When average loss is 0 (only gains in the window), RS is +inf and RSI -> 100.
    out = out.where(~((avg_loss_s == 0.0) & (avg_gain_s.notna())), 100.0)
    # When both averages are 0 (a perfectly flat window), RSI is conventionally 50.
    out = out.where(~((avg_loss_s == 0.0) & (avg_gain_s == 0.0)), 50.0)
    return out.astype("float64")


def macd(
    values,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Moving Average Convergence Divergence, all trailing via ``ema``.

    Plain English: MACD watches whether a faster trend line is pulling away from
    a slower one. It returns three lines: the MACD line (fast EMA minus slow EMA),
    the signal line (an EMA of the MACD line), and the histogram (their gap). A
    widening positive gap means upward momentum is building; a widening negative
    gap means the opposite.

    Every piece is a recursive, past-only EMA, so each value at a bar depends only
    on that bar and earlier ones - no future leakage by construction.

    Returns ``(macd_line, signal_line, histogram)``, each a float64 Series aligned
    to the input index.
    """
    _check_window(fast)
    _check_window(slow)
    _check_window(signal)
    s = _as_series(values)

    macd_line = ema(s, fast) - ema(s, slow)
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return (
        macd_line.astype("float64"),
        signal_line.astype("float64"),
        histogram.astype("float64"),
    )


def realized_volatility(returns, window: int) -> pd.Series:
    """Trailing standard deviation of ``returns`` over ``window`` bars.

    Plain English: how bouncy the returns have been over the last ``window``
    bars - a rolling standard deviation. The first ``window - 1`` bars are NaN
    (all-or-nothing warmup), and the window is trailing, so it only ever measures
    past-and-current volatility.

    Honest scope: this returns the RAW trailing standard deviation. It is NOT
    annualized and is NOT scaled by any time factor. Callers who want annualized
    vol must multiply by ``sqrt(periods_per_year)`` themselves. Uses pandas'
    default sample standard deviation (``ddof = 1``).

    Point-in-time: the value at position ``i`` uses only positions
    ``i - window + 1 .. i``.
    """
    _check_window(window)
    s = _as_series(returns)
    out = s.rolling(window=window, min_periods=window).std()
    return out.astype("float64")


def trailing_return(values, window: int) -> pd.Series:
    """Trailing (momentum) return over ``window`` bars: ``v / v.shift(window) - 1``.

    Plain English: the percent change from ``window`` bars ago to now - simple
    momentum. The first ``window`` bars are NaN because there is no bar ``window``
    steps in the past to compare against yet. It compares today against a PAST
    value (``shift(window)``), never a future one, so it is point-in-time.
    """
    _check_window(window)
    s = _as_series(values)
    out = s / s.shift(window) - 1.0
    return out.astype("float64")
