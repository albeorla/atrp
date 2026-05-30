"""No-future feature access: the interface that makes look-ahead impossible.

Plain English: features (moving averages, volatility, momentum, etc.) must be
computed using ONLY information that existed at the moment you'd actually trade.
Peeking at future bars, centering a window on "now," normalizing with statistics
from the whole dataset, or fitting a model before splitting train/test all leak
the future into the past and make a strategy look better than it is. This
interface forces every feature read to be point-in-time (charter 6.2).

Foundation altitude: this file defines the abstract contract (the
``NoFutureFeatureAccess`` ABC) AND, as of Stage 2, one concrete provider
(``FrameFeatureSource``) that serves point-in-time slices of a single symbol's
canonical OHLCV frame.

NOTE: no pandas/numpy imports at module top level - the abstract contract must
stay importable without heavy libs. ``FrameFeatureSource`` imports pandas lazily
inside its own methods, so the ABC at the top of this file remains zero-dependency.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


class NoFutureFeatureAccess(ABC):
    """Abstract gateway for point-in-time feature reads (charter 6.2).

    Plain English: any feature source the platform uses must answer two
    questions and ONLY in a past-respecting way:
      1. "What did the world look like as of this timestamp?" (``as_of``)
      2. "Give me the last N bars ending at this timestamp." (``window``)
    Both return data only at or before the asked-for time.

    Forbidden by construction (these are leakage and will be rejected upstream):
      - future bars (any data strictly after the timestamp);
      - centered rolling windows (windows that straddle "now");
      - full-sample normalization (scaling using stats from the whole series,
        including the future);
      - fit-before-split (fitting any transform/model before the train/test
        boundary);
      - global imputation/selection (filling or selecting using future data).
    """

    @abstractmethod
    def as_of(self, timestamp):
        """Return ONLY the data available at or before ``timestamp``.

        Plain English: a snapshot of the world as it was knowable at that moment.
        Implementations must never include any observation dated after
        ``timestamp``. Concrete behavior arrives in Stage 2.
        """

    @abstractmethod
    def window(self, end_ts, lookback):
        """Return the ``lookback`` bars ending at ``end_ts`` (past-only).

        Plain English: the most recent N bars up to and including ``end_ts``,
        never reaching past it. The window is trailing, never centered, so it can
        only ever look backwards. Concrete behavior arrives in Stage 2.
        """


class FrameFeatureSource(NoFutureFeatureAccess):
    """A point-in-time view over ONE symbol's canonical OHLCV history.

    Plain English: wrap a frozen table of one stock's daily bars and hand it out
    ONLY in past-respecting slices. Ask "what was knowable as of this date?" and
    you get every row dated at or before that date and not one row after it. Ask
    "give me the last N bars ending on this date" and you get a trailing window
    that can never reach into the future. There is no other way to reach the
    underlying table: the raw frame is stored under a name-mangled private
    attribute, so a feature computation built on top of this source physically
    cannot peek at a future bar.

    Why the future is unreachable BY CONSTRUCTION, not by discipline:
      - Both data methods slice with ``index <= timestamp`` before returning, so
        a row dated strictly after the asked-for time is never in the result.
      - The frame is copied in (``self.__frame``) and copied out of every method,
        so a caller cannot mutate the stored table to smuggle a future row in,
        and a later append to the caller's original frame cannot change what an
        earlier ``as_of``/``window`` already returned.
      - No public attribute or method exposes the full table; the only data path
        out of this object is ``as_of`` / ``window``, both of which truncate.

    Single-symbol contract: a source represents exactly one symbol. If the input
    frame is multi-symbol, pass ``symbol=`` to select one; passing a multi-symbol
    frame without choosing a symbol raises rather than silently mixing tickers.
    """

    def __init__(self, frame: "pd.DataFrame", symbol: str | None = None) -> None:
        """Freeze a single symbol's canonical OHLCV bars into a point-in-time view.

        Args:
            frame: a canonical OHLCV frame (long format, tz-aware UTC
                ``DatetimeIndex`` named ``timestamp``, the fixed Stage 1 columns).
                May contain one symbol or many; if many, ``symbol`` must be given.
            symbol: which symbol to view. Required when ``frame`` holds more than
                one symbol; optional (and validated) when it holds exactly one.

        Raises:
            ValueError: if ``frame`` is empty, is missing the ``symbol`` column,
                holds multiple symbols with no ``symbol`` chosen, or the requested
                ``symbol`` is not present.

        The stored slice is sorted ascending by timestamp and copied, so the
        source owns its own data and is insulated from later mutation of the
        caller's frame.
        """
        import pandas as pd

        if "symbol" not in frame.columns:
            raise ValueError(
                "FrameFeatureSource requires a canonical OHLCV frame with a "
                "'symbol' column; got columns "
                f"{list(frame.columns)}."
            )
        if len(frame) == 0:
            raise ValueError("FrameFeatureSource requires a non-empty frame.")

        present = list(pd.unique(frame["symbol"]))
        if symbol is None:
            if len(present) != 1:
                raise ValueError(
                    "FrameFeatureSource represents exactly one symbol; the frame "
                    f"holds {len(present)} symbols {present}. Pass symbol= to "
                    "choose one."
                )
            chosen = present[0]
        else:
            if symbol not in present:
                raise ValueError(
                    f"Symbol {symbol!r} is not present in the frame; available "
                    f"symbols are {present}."
                )
            chosen = symbol

        # Private, name-mangled store (``self._FrameFeatureSource__frame``): the
        # only data path out is as_of/window, both of which truncate at/<= a
        # timestamp. Sort ascending so trailing windows are unambiguous; copy so
        # the source is immune to later mutation of the caller's frame.
        sub = frame[frame["symbol"] == chosen].sort_index().copy()
        self.__frame = sub
        self.__symbol = str(chosen)

    @property
    def symbol(self) -> str:
        """Which single symbol this source views (metadata, not a data path)."""
        return self.__symbol

    def as_of(self, timestamp) -> "pd.DataFrame":
        """Return ONLY the bars dated at or before ``timestamp`` (a fresh copy).

        Plain English: a snapshot of this symbol's history as it was knowable at
        ``timestamp``. Every returned row has an index ``<= timestamp``; a row
        dated strictly after ``timestamp`` is impossible to get back. The result
        is a copy, so mutating it cannot reach the stored table, and a later
        append to the source's data (which is itself a private copy) cannot
        retroactively change what an earlier call returned.

        ``timestamp`` is compared against the tz-aware UTC index; a naive or
        differently-zoned timestamp is normalized to UTC for the comparison.
        """
        ts = self.__normalize_ts(timestamp)
        return self.__frame.loc[self.__frame.index <= ts].copy()

    def window(self, end_ts, lookback: int) -> "pd.DataFrame":
        """Return the last ``lookback`` bars dated at or before ``end_ts``.

        Plain English: the most recent N bars up to and including ``end_ts``,
        right-aligned (trailing) and never centered. The window can only look
        backwards: it first drops every row after ``end_ts``, then takes the tail.

        Partial-warmup honesty: if fewer than ``lookback`` rows exist at or before
        ``end_ts`` (early in the history), this returns ALL of them - i.e. fewer
        than ``lookback`` rows. It does NOT pad, fabricate, or claim a full window
        it does not have. Callers that need a full window must check the row count.

        Args:
            end_ts: the inclusive right edge of the window.
            lookback: number of trailing bars requested; must be >= 1.

        Raises:
            ValueError: if ``lookback`` < 1. (A ValueError, not an ``assert``, so
                the guard survives ``python -O``.)
        """
        if lookback < 1:
            raise ValueError(f"lookback must be >= 1, got {lookback}.")
        ts = self.__normalize_ts(end_ts)
        past_only = self.__frame.loc[self.__frame.index <= ts]
        return past_only.iloc[-lookback:].copy()

    def __normalize_ts(self, timestamp) -> "pd.Timestamp":
        """Coerce ``timestamp`` to a tz-aware UTC ``Timestamp`` for comparison.

        The stored index is tz-aware UTC (Stage 1 contract). A naive timestamp is
        localized to UTC; a zoned one is converted to UTC, so the ``<=`` cut is
        always made on the same clock and never silently mixes zones.
        """
        import pandas as pd

        ts = pd.Timestamp(timestamp)
        if ts.tz is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts
