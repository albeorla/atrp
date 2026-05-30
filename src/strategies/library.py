"""Reference long-only strategies: scaffolding to exercise the pipeline.

Plain English: these are two simple, well-known trading recipes wired up so the
rest of the platform has something concrete to run end-to-end - a trend-following
moving-average crossover, and an RSI mean-reversion dip-buyer. They turn daily
price history into "how much of each stock do I want to hold today" decisions.

THESE ARE NOT RECOMMENDATIONS. They exist only to feed the validation gates built
in later stages a real signal to chew on. The platform's whole job is to REJECT
bad strategies: the default verdict for anything here is NO-GO, and any edge these
recipes might appear to have is UNPROVEN until it survives the later validation
stages. Do not read "ships in the reference library" as "this makes money."

Contract these strategies honor (charter 6.1 and 6.2):
  - Long-only: every target weight is 0.0 or 1.0, never negative. They do not
    enable shorting.
  - Point-in-time / no look-ahead: the decision for a given day and symbol is
    built only from that day's close and earlier closes, using the trailing
    indicators in ``features.indicators``. The decision for day T is byte-
    identical whether or not any bar after T exists or later changes. Per symbol
    the price series is handled in isolation, so one symbol can never leak into
    another's signal.
  - Deterministic: same data plus same params produces the same SignalFrame.
    Nothing here reads the wall clock, the filesystem, or the network.

Altitude note: these compose the Stage 2 trailing indicators (``sma``, ``rsi``)
and never recompute a window in a way that could peek ahead.
"""

from __future__ import annotations

import pandas as pd

from features.indicators import rsi, sma
from strategies.base import SignalFrame, Strategy

__all__ = [
    "MovingAverageCrossover",
    "RSIMeanReversion",
]


def _iter_symbol_closes(data: pd.DataFrame):
    """Yield ``(symbol, close_series)`` for each symbol in a canonical frame.

    Plain English: split the long-format price table into one trailing close-price
    series per symbol, sorted oldest-first, so each strategy can score one symbol
    at a time without ever mixing two symbols' history together.

    The close series keeps the frame's timestamp index (sorted ascending) so a
    trailing indicator computed on it stays point-in-time and aligns back to the
    rows it came from.

    Raises:
        ValueError: if the required ``symbol`` / ``close`` columns are absent, so
            a malformed frame fails loudly rather than producing empty signals.
    """
    for col in ("symbol", "close"):
        if col not in data.columns:
            raise ValueError(
                f"generate_signals requires a canonical OHLCV frame with a "
                f"'{col}' column; got columns {list(data.columns)}."
            )
    # Group by symbol; within each group keep the original (timestamp-sorted)
    # row order so trailing windows only ever look backwards.
    for symbol, group in data.groupby("symbol", sort=True):
        close = group["close"].astype("float64").sort_index()
        yield str(symbol), close


class MovingAverageCrossover(Strategy):
    """Trend-following: hold when the fast average is above the slow average.

    Plain English: when the recent short-window average price is above the longer-
    window average, the stock is treated as trending up and we hold a full position
    (target 1.0); otherwise we hold nothing (target 0.0). Both averages are
    trailing, so today's decision uses only today's and earlier closes.

    Long-only by construction: targets are exactly 0.0 or 1.0, never negative.
    """

    name = "ma_crossover"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        """Small fast/slow grid; invalid ``fast >= slow`` combos are excluded.

        A crossover only makes sense when the fast window is strictly shorter than
        the slow window, so any combination where it is not is left out of the grid
        rather than silently producing a degenerate (always-equal) signal.
        """
        fast_choices = (10, 20)
        slow_choices = (50, 100)
        grid = [
            {"fast": fast, "slow": slow}
            for fast in fast_choices
            for slow in slow_choices
            if fast < slow
        ]
        return grid

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        """Target 1.0 where trailing fast SMA > slow SMA, else 0.0, per (T, symbol).

        Point-in-time: ``sma`` is a trailing right-aligned average with an all-or-
        nothing warmup, so the value at T uses only closes at/<= T. During warmup
        (before a full slow window exists) the comparison involves NaN and the
        target is left at 0.0 (no position), never negative.
        """
        fast = params["fast"]
        slow = params["slow"]
        if not (isinstance(fast, int) and isinstance(slow, int)) or fast < 1 or slow < 1:
            raise ValueError(f"fast/slow must be ints >= 1, got fast={fast!r}, slow={slow!r}")
        if fast >= slow:
            raise ValueError(
                f"MovingAverageCrossover requires fast < slow; got fast={fast}, slow={slow}."
            )

        frame = SignalFrame()
        for symbol, close in _iter_symbol_closes(data):
            sma_fast = sma(close, fast)
            sma_slow = sma(close, slow)
            # NaN during warmup -> comparison is False -> target stays 0.0 (flat).
            held = (sma_fast > sma_slow).to_numpy()
            timestamps = close.index
            for i, ts in enumerate(timestamps):
                frame.set_target(ts, symbol, 1.0 if held[i] else 0.0)
        return frame


class RSIMeanReversion(Strategy):
    """Mean-reversion: buy when trailing RSI is oversold, otherwise stay flat.

    Plain English: the Relative Strength Index is a 0-100 momentum gauge; a low
    reading means the stock has been falling hard lately. This recipe buys the dip
    - it holds a full position (target 1.0) on days the trailing RSI is below the
    oversold threshold, and holds nothing (target 0.0) otherwise.

    Long-only by construction: targets are exactly 0.0 or 1.0, never negative.
    """

    name = "rsi_mean_reversion"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        """Small grid over RSI window length and the oversold threshold."""
        window_choices = (7, 14)
        oversold_choices = (25, 30)
        grid = [
            {"window": window, "oversold": oversold}
            for window in window_choices
            for oversold in oversold_choices
        ]
        return grid

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        """Target 1.0 where trailing RSI(window) < oversold, else 0.0, per (T, symbol).

        Point-in-time: ``rsi`` uses Wilder smoothing seeded and updated only from
        bars at/<= the bar being scored, so the value at T uses only closes at/<= T.
        During warmup the RSI is NaN, the comparison is False, and the target stays
        0.0 (no position), never negative.
        """
        window = params["window"]
        oversold = params["oversold"]
        if not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be an int >= 1, got {window!r}")
        if not isinstance(oversold, (int, float)):
            raise ValueError(f"oversold must be a number, got {oversold!r}")

        frame = SignalFrame()
        for symbol, close in _iter_symbol_closes(data):
            rsi_values = rsi(close, window)
            # NaN during warmup -> comparison is False -> target stays 0.0 (flat).
            oversold_mask = (rsi_values < oversold).to_numpy()
            timestamps = close.index
            for i, ts in enumerate(timestamps):
                frame.set_target(ts, symbol, 1.0 if oversold_mask[i] else 0.0)
        return frame
