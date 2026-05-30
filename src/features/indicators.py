"""Technical indicator interfaces (point-in-time, no look-ahead).

Plain English: this module will hold the building-block calculations strategies
lean on (moving averages, RSI, MACD, volatility, etc.). Every one must be
computed trailing-only, using the no-future feature access contract in
``no_future_interface.py`` so an indicator can never see a bar from the future.

Foundation altitude: signatures and docstrings only. Real math arrives in
Stage 2 and may use numpy/pandas THEN. Do not import heavy libs here.
"""

from __future__ import annotations


def sma(values, window: int):
    """Simple moving average over a trailing ``window`` of ``values``.

    Trailing-only: the average at each point uses just the prior ``window``
    observations (no centered window). Real implementation arrives in Stage 2.
    """
    raise NotImplementedError("Stage 2")


def rsi(values, window: int):
    """Relative Strength Index over a trailing ``window`` of ``values``.

    Trailing-only, point-in-time. Real implementation arrives in Stage 2.
    """
    raise NotImplementedError("Stage 2")


def macd(values, fast: int, slow: int, signal: int):
    """Moving Average Convergence Divergence of ``values``.

    Trailing-only, point-in-time. Real implementation arrives in Stage 2.
    """
    raise NotImplementedError("Stage 2")


def realized_volatility(returns, window: int):
    """Trailing realized volatility over a ``window`` of ``returns``.

    Trailing-only, point-in-time. Real implementation arrives in Stage 2.
    """
    raise NotImplementedError("Stage 2")
