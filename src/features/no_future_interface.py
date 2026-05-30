"""No-future feature access: the interface that makes look-ahead impossible.

Plain English: features (moving averages, volatility, momentum, etc.) must be
computed using ONLY information that existed at the moment you'd actually trade.
Peeking at future bars, centering a window on "now," normalizing with statistics
from the whole dataset, or fitting a model before splitting train/test all leak
the future into the past and make a strategy look better than it is. This
interface forces every feature read to be point-in-time (charter 6.2).

Foundation altitude: this file defines the abstract contract only. Concrete
point-in-time feature builders arrive in Stage 2.

NOTE: no pandas/numpy imports at module top level.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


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
