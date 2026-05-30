"""Market-data downloader interface.

Plain English: this module will fetch raw price/volume history from a vendor
(Yahoo, Alpaca, Polygon, Databento) so it can be snapshotted and validated. It
records WHICH vendor the data came from, because results are never comparable
across vendors (charter section 6.4).

Foundation altitude: interface ABC + signatures + docstrings only. The real
fetch logic (network calls, vendor SDKs) arrives in Stage 1. Do not import heavy
or network libs here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from data.snapshot import DataSource


class Downloader(ABC):
    """Abstract fetcher of raw market data from a single vendor.

    Plain English: a downloader knows how to pull history for a list of symbols
    over a date range from one source. The result feeds the snapshot + validation
    path. Concrete vendor downloaders arrive in Stage 1.
    """

    source: "DataSource"

    @abstractmethod
    def download(self, symbols: list[str], start: str, end: str):
        """Fetch raw history for ``symbols`` between ``start`` and ``end``.

        ``start``/``end`` are ISO-8601 date strings. Returns vendor-shaped raw
        data for the snapshot path. Real implementation arrives in Stage 1.
        """
        raise NotImplementedError("Stage 1")
