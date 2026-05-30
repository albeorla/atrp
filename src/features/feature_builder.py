"""Feature builder interface: assemble point-in-time feature sets.

Plain English: this module will take raw point-in-time market data and turn it
into the table of features a strategy or model consumes (each row knowable only
from data at/<= its timestamp). It composes the indicators in ``indicators.py``
through the no-future access contract so the assembled feature set carries no
look-ahead.

Foundation altitude: interface signatures and docstrings only. Real assembly
arrives in Stage 2 and may use pandas THEN. Do not import heavy libs here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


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
