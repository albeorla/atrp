"""Market regime labeling interface (point-in-time).

Plain English: markets behave differently in calm versus volatile periods, in
trends versus chop. This module will label which "regime" each point in time
belongs to, so a strategy can be tested for whether its edge survives across
regimes rather than living in only one lucky stretch. Labels must be assigned
using only past-and-present data (no future bars), so a regime label at a given
time never depends on what happens afterwards.

Foundation altitude: interface signatures and docstrings only. Real regime
detection arrives in Stage 2 and may use numpy/pandas THEN. Do not import heavy
libs here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class RegimeLabeler(ABC):
    """Abstract point-in-time market-regime labeler.

    Plain English: assigns each timestamp a regime label (for example calm vs.
    volatile, trend vs. range) using only data available at/<= that timestamp.
    Concrete labelers arrive in Stage 2.
    """

    @abstractmethod
    def label(self, source: "object", as_of) -> str:
        """Return the regime label knowable as of ``as_of``.

        Must use only data at/<= ``as_of`` (no future bars). Real implementation
        arrives in Stage 2.
        """
        raise NotImplementedError("Stage 2")

    @abstractmethod
    def regime_names(self) -> list[str]:
        """Return the set of regime labels this labeler can emit.

        Real implementation arrives in Stage 2.
        """
        raise NotImplementedError("Stage 2")
