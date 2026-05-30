"""Snapshot storage interface (content-hashed, on disk).

Plain English: once data is fetched it is frozen into a content-hashed snapshot
on disk so any experiment can be re-run against the exact same bytes. This module
will write and read those snapshots (under ``data/snapshots/``, gitignored) keyed
by their content hash, and mint the ``snapshot_id`` named in charter section 2.

Foundation altitude: interface ABC + signatures + docstrings only. The real
read/write path arrives in Stage 1. Do not import heavy libs here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from data.snapshot import Snapshot


class SnapshotStorage(ABC):
    """Abstract store for content-hashed data snapshots.

    Plain English: saves a frozen slice of market data and hands back the record
    that identifies it; loads it later by id. Storage is keyed by content hash so
    identical data is never duplicated and any drift changes the id. Concrete
    storage arrives in Stage 1.
    """

    @abstractmethod
    def save(self, raw, source, universe: tuple[str, ...], created_at: str) -> "Snapshot":
        """Freeze ``raw`` data into a content-hashed snapshot and return its record.

        ``created_at`` is a caller-supplied ISO-8601 UTC string (never read from
        the wall clock, per the time rule in charter section 3). Real
        implementation arrives in Stage 1.
        """
        raise NotImplementedError("Stage 1")

    @abstractmethod
    def load(self, snapshot_id: str):
        """Load the raw data for a previously saved ``snapshot_id``.

        Real implementation arrives in Stage 1.
        """
        raise NotImplementedError("Stage 1")
