"""Feature builder: assemble point-in-time feature sets through the no-future source.

Plain English: this module turns one symbol's past-only price history into the
handful of numbers a strategy reasons about at a single moment in time - a couple
of moving averages, a momentum oscillator, the MACD lines, recent realized
volatility, and a trailing return. Every one of those numbers is computed using
ONLY bars dated at or before the moment being scored, because the builder reaches
the data exclusively through the no-future access contract
(``NoFutureFeatureAccess.as_of`` / ``window``), which physically refuses to hand
back a future bar.

Foundation altitude (Stage 2): this is the real assembly. The abstract
``FeatureBuilder`` stays exactly as the foundation defined it; the concrete
``PointInTimeFeatureBuilder`` below composes the indicators in ``indicators.py``.

Why no look-ahead is impossible here, BY CONSTRUCTION not by comment:
  - The builder never touches a raw frame. It calls ``source.as_of(as_of)`` to
    get a past-only slice and reads the trailing ``close`` series from it. The
    source has already truncated everything after ``as_of``.
  - Every indicator is trailing/right-aligned (no centered windows); the builder
    takes the LAST value of each trailing series, which is the value knowable at
    ``as_of`` and no earlier point reaches forward to compute it.
  - No normalization uses whole-series statistics. Each feature is either a raw
    trailing indicator value or a trailing transform of one; nothing is scaled by
    a mean/std/min/max/quantile taken over the full (future-including) series.

NOTE: pandas is imported lazily inside methods so merely importing this module is
cheap and the foundation contract (interfaces importable without heavy libs)
holds for the abstract base above.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from features.no_future_interface import NoFutureFeatureAccess


class FeatureBuilder(ABC):
    """Abstract builder that assembles point-in-time feature sets.

    Plain English: given a point-in-time data source, produce the feature
    columns a strategy needs, guaranteeing every value is computed from past-only
    information. Concrete builders arrive in Stage 2.
    """

    @abstractmethod
    def build(self, source: "object", as_of):
        """Return the feature set knowable as of ``as_of`` from ``source``.

        ``source`` is a no-future feature access object; every feature value
        must derive only from data at/<= ``as_of``. Real implementation arrives
        in Stage 2.
        """
        raise NotImplementedError("Stage 2")

    @abstractmethod
    def feature_names(self) -> list[str]:
        """Return the ordered list of feature column names this builder emits.

        Real implementation arrives in Stage 2.
        """
        raise NotImplementedError("Stage 2")


class PointInTimeFeatureBuilder(FeatureBuilder):
    """Concrete builder: trailing indicators evaluated at a single timestamp.

    Plain English: hands back, for one moment in time, a small fixed set of
    technical readings on a stock - two simple moving averages and an exponential
    one, a relative-strength oscillator, the three MACD lines, recent realized
    volatility, and a trailing return. Each is the most recent point of a
    trailing-only calculation over the price history up to (and including) the
    asked-for moment, and nothing later.

    The feature columns it emits (in this fixed order):
      - ``sma_fast``   : simple moving average over ``sma_fast_window`` bars
      - ``sma_slow``   : simple moving average over ``sma_slow_window`` bars
      - ``ema_fast``   : exponential moving average over ``ema_fast_window`` bars
      - ``rsi``        : relative strength index over ``rsi_window`` bars
      - ``macd``       : MACD line (fast EMA minus slow EMA)
      - ``macd_signal``: signal line (EMA of the MACD line)
      - ``macd_hist``  : MACD histogram (MACD line minus signal line)
      - ``realized_vol``: trailing realized volatility over ``vol_window`` returns
      - ``trailing_return``: simple return over the last ``return_window`` bars

    Look-ahead is impossible by construction: the builder reads prices ONLY via
    ``source.as_of(as_of)`` (a past-only slice), computes each indicator
    trailing, and takes the last value. It never receives or touches a raw frame.
    """

    # Ordered feature column names. Kept as a class constant so feature_names()
    # and build() cannot drift apart: build() emits exactly these keys in order.
    _FEATURE_NAMES: tuple[str, ...] = (
        "sma_fast",
        "sma_slow",
        "ema_fast",
        "rsi",
        "macd",
        "macd_signal",
        "macd_hist",
        "realized_vol",
        "trailing_return",
    )

    def __init__(
        self,
        sma_fast_window: int = 10,
        sma_slow_window: int = 30,
        ema_fast_window: int = 12,
        rsi_window: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        vol_window: int = 20,
        return_window: int = 10,
    ) -> None:
        """Configure the trailing windows for each feature.

        Every window must be a positive integer; a non-positive window raises a
        ValueError (not an ``assert``, so the guard survives ``python -O``). The
        defaults are conventional daily-bar settings; the platform's gates judge
        whether any particular parameterization survives, not this builder.
        """
        windows = {
            "sma_fast_window": sma_fast_window,
            "sma_slow_window": sma_slow_window,
            "ema_fast_window": ema_fast_window,
            "rsi_window": rsi_window,
            "macd_fast": macd_fast,
            "macd_slow": macd_slow,
            "macd_signal": macd_signal,
            "vol_window": vol_window,
            "return_window": return_window,
        }
        for label, value in windows.items():
            if not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"{label} must be a positive integer, got {value!r}."
                )
        self._sma_fast_window = sma_fast_window
        self._sma_slow_window = sma_slow_window
        self._ema_fast_window = ema_fast_window
        self._rsi_window = rsi_window
        self._macd_fast = macd_fast
        self._macd_slow = macd_slow
        self._macd_signal = macd_signal
        self._vol_window = vol_window
        self._return_window = return_window

    def feature_names(self) -> list[str]:
        """Return the ordered list of feature columns this builder emits.

        These are exactly the keys ``build`` returns, in this order. A new list
        is returned each call so callers cannot mutate the builder's contract.
        """
        return list(self._FEATURE_NAMES)

    def build(self, source: "NoFutureFeatureAccess", as_of) -> dict:
        """Compute the point-in-time feature set knowable as of ``as_of``.

        Plain English: pull this symbol's price history up to and including
        ``as_of`` from the no-future source, compute each trailing indicator, and
        return the most recent value of each - the reading knowable at ``as_of``.

        Returns a plain ``dict`` mapping each name in ``feature_names()`` to a
        float. A feature whose trailing window has not warmed up yet (not enough
        bars at/<= ``as_of``) is ``float('nan')`` - the builder never invents a
        value from a partial window.

        Args:
            source: a ``NoFutureFeatureAccess`` provider (e.g. ``FrameFeatureSource``).
                The builder reaches the data ONLY through ``source.as_of``; it
                never touches a raw frame, so it physically cannot see a bar after
                ``as_of``.
            as_of: the moment to evaluate the features at. Every returned value
                derives only from bars dated at/<= this timestamp.

        Raises:
            ValueError: if the past-only slice is empty (no bar at/<= ``as_of``),
                because there is nothing to score. (A ValueError, not an assert.)
        """
        from features.indicators import (
            ema,
            macd,
            realized_volatility,
            rsi,
            sma,
            trailing_return,
        )

        # The ONLY data path: a past-only slice. The source has already dropped
        # everything after ``as_of``; the builder cannot reach a future bar.
        past = source.as_of(as_of)
        if len(past) == 0:
            raise ValueError(
                f"No bars at or before {as_of!r}; cannot build features for an "
                "empty point-in-time slice."
            )
        close = past["close"]

        # Trailing simple returns drive realized volatility. pct_change is a
        # past-only diff (each return uses today and yesterday only); the first
        # row is NaN and is dropped so the volatility window sees only real
        # returns. This is NOT normalization - it is a per-bar return, not a
        # whole-series rescaling.
        # NOTE: this builder uses SIMPLE returns; the regime labeler
        # (features.regimes) uses LOG returns for its own volatility. Both are
        # point-in-time and correct, but the two realized-vol numbers are on
        # different return conventions and are not directly comparable.
        returns = close.pct_change().dropna()

        sma_fast = self._last(sma(close, self._sma_fast_window))
        sma_slow = self._last(sma(close, self._sma_slow_window))
        ema_fast = self._last(ema(close, self._ema_fast_window))
        rsi_val = self._last(rsi(close, self._rsi_window))
        macd_line, macd_sig, macd_hist = self._unpack_macd(
            macd(close, self._macd_fast, self._macd_slow, self._macd_signal)
        )
        realized_vol = self._last(realized_volatility(returns, self._vol_window))
        tr = self._last(trailing_return(close, self._return_window))

        return {
            "sma_fast": sma_fast,
            "sma_slow": sma_slow,
            "ema_fast": ema_fast,
            "rsi": rsi_val,
            "macd": macd_line,
            "macd_signal": macd_sig,
            "macd_hist": macd_hist,
            "realized_vol": realized_vol,
            "trailing_return": tr,
        }

    @staticmethod
    def _last(series_or_scalar) -> float:
        """Return the most-recent value of a trailing indicator as a float.

        Plain English: indicators return either a trailing series aligned to the
        price history (take its last point - the value at ``as_of``) or already a
        scalar. Either way we end up with the single number knowable at ``as_of``.
        An empty series (no warmed-up value) yields NaN rather than an error, so a
        not-yet-warmed feature is honestly missing, never fabricated.
        """
        import pandas as pd

        if isinstance(series_or_scalar, (pd.Series, pd.Index)):
            if len(series_or_scalar) == 0:
                return float("nan")
            return float(series_or_scalar.iloc[-1])
        return float(series_or_scalar)

    @classmethod
    def _unpack_macd(cls, result) -> tuple[float, float, float]:
        """Reduce a MACD result to (macd line, signal, histogram) last values.

        MACD's three trailing lines (the MACD line, its signal EMA, and their
        difference) may come back as a tuple/list of three series, a DataFrame of
        three columns, or - degenerately - a single series. We take the last
        value of each so the builder works regardless of which shape the
        indicator returns, while still emitting exactly three scalar features.

        Raises:
            ValueError: if the MACD result is a tuple/list whose length is not 3,
                which would mean the indicator's contract changed under us.
        """
        import pandas as pd

        if isinstance(result, pd.DataFrame):
            cols = [result.iloc[:, i] for i in range(result.shape[1])]
            if len(cols) != 3:
                raise ValueError(
                    "MACD DataFrame must have exactly 3 columns "
                    "(macd, signal, histogram); got "
                    f"{result.shape[1]}."
                )
            return cls._last(cols[0]), cls._last(cols[1]), cls._last(cols[2])
        if isinstance(result, (tuple, list)):
            if len(result) != 3:
                raise ValueError(
                    "MACD must return exactly 3 lines (macd, signal, histogram); "
                    f"got {len(result)}."
                )
            return cls._last(result[0]), cls._last(result[1]), cls._last(result[2])
        # Degenerate single-series/scalar form: report it as the MACD line and
        # leave signal/histogram missing rather than fabricating them.
        line = cls._last(result)
        return line, float("nan"), float("nan")
