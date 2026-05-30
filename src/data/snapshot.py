"""Data source identity, the cross-source guard, and the snapshot record.

Plain English: results from one data vendor are NOT comparable to results from
another. A Sharpe ratio measured on Yahoo data and one measured on Polygon data
are different experiments; comparing them directly is a silent leak that the
platform refuses (charter section 8: "data source changed without
re-validation"). This module names the allowed sources, provides the guard that
blocks cross-source comparisons, and defines the content-hashed snapshot record
that pins exactly which data an experiment ran on.

Foundation altitude: enum + guard + dataclass interface, stdlib-only. The
machinery that actually builds and writes snapshots arrives in Stage 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class DataSource(Enum):
    """Allowed market-data vendors (charter 6.4).

    A metric measured on one source may never be compared to a metric measured
    on another without full re-validation on the new source.
    """

    YAHOO = "yahoo"
    ALPACA = "alpaca"
    POLYGON = "polygon"
    DATABENTO = "databento"


class CrossSourceComparisonError(Exception):
    """Raised when a comparison would span two different data sources.

    Comparing metrics across vendors is leakage by another name; switching
    sources requires re-validation on the new source (charter sections 6.4, 8).
    """


def assert_same_source(a: DataSource, b: DataSource) -> None:
    """Reject a metric comparison that spans two different data sources.

    Plain English: if someone tries to compare a result from one vendor against
    a result from another, stop them. Same-source comparisons pass unchanged.

    Raises:
        CrossSourceComparisonError: if ``a`` and ``b`` are different sources.
    """
    if a != b:
        raise CrossSourceComparisonError(
            f"Refusing to compare metrics across data sources: {a} vs {b}. "
            "Switching sources requires full re-validation on the new source "
            "(charter sections 6.4, 8)."
        )


@dataclass(frozen=True)
class Snapshot:
    """A content-hashed pin of exactly which data an experiment ran on.

    Plain English: a snapshot freezes a slice of market data so an experiment is
    reproducible. The ``data_hash`` is a fingerprint of the snapshot's contents;
    if the data changes, the hash changes, and the platform can tell. The
    ``source`` records which vendor it came from so cross-source comparisons stay
    blocked.

    Foundation altitude: this is the record shape only. The ingestion +
    hashing + write path arrives in Stage 1 (see ``downloader.py``,
    ``storage.py``, ``validation.py``).

    Attributes:
        source: which vendor the data came from.
        data_hash: SHA-256 (full 64 hex) of the snapshot content (charter
            section 2). The first 12 hex appear in the ``snapshot_id``.
        created_at: ISO-8601 UTC string, caller-supplied (never wall-clock
            magic, per the time rule in charter section 3).
        universe: the set of symbols this snapshot covers.
    """

    source: DataSource
    data_hash: str
    created_at: str
    universe: tuple[str, ...] = field(default_factory=tuple)
