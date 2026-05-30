"""Data source identity, the cross-source guard, and the snapshot record.

Plain English: results from one data vendor are NOT comparable to results from
another. A Sharpe ratio measured on Yahoo data and one measured on Polygon data
are different experiments; comparing them directly is a silent leak that the
platform refuses (charter section 8: "data source changed without
re-validation"). This module names the allowed sources, provides the guard that
blocks cross-source comparisons, and defines the content-hashed snapshot record
that pins exactly which data an experiment ran on.

The fingerprint (``data_hash``) is content-addressed: it is computed over a
canonical text rendering of the price table (sorted rows, fixed column order,
UTF-8 CSV), so the SAME data always yields the SAME hash and ANY change to the
data changes the hash. We store the frozen table as parquet on disk for speed,
but the hash is always taken over the canonical CSV so it is reproducible
regardless of parquet's internal metadata.

Stage 1: real snapshot minting + content hashing live here. The on-disk
read/write path lives in ``storage.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from core.repro import content_hash

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "DataSource",
    "CrossSourceComparisonError",
    "assert_same_source",
    "Snapshot",
    "CANONICAL_COLUMNS",
    "canonical_frame",
    "canonical_csv_bytes",
    "canonical_hash",
    "mint_snapshot_id",
    "make_snapshot",
]


class DataSource(Enum):
    """Allowed market-data vendors (charter 6.4).

    A metric measured on one source may never be compared to a metric measured
    on another without full re-validation on the new source.
    """

    YAHOO = "yahoo"
    ALPACA = "alpaca"
    POLYGON = "polygon"
    DATABENTO = "databento"
    # Deterministic, seeded test data. Tagged as its own source so synthetic
    # results can NEVER be silently compared against real-vendor results: the
    # cross-source guard (assert_same_source) treats it like any other vendor.
    SYNTHETIC = "synthetic"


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


# Canonical OHLCV column order (Stage 1 data contract). The timezone-aware UTC
# index named "timestamp" is rendered as the first CSV column for hashing.
CANONICAL_COLUMNS: tuple[str, ...] = (
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "splits",
)


@dataclass(frozen=True)
class Snapshot:
    """A content-hashed pin of exactly which data an experiment ran on.

    Plain English: a snapshot freezes a slice of market data so an experiment is
    reproducible. The ``data_hash`` is a fingerprint of the snapshot's contents;
    if the data changes, the hash changes, and the platform can tell. The
    ``source`` records which vendor it came from so cross-source comparisons stay
    blocked. The ``snapshot_id`` is the human-and-machine-readable name that
    embeds the source, the universe, the date the snapshot was minted, and the
    first 12 hex of the fingerprint (charter section 2).

    Attributes:
        snapshot_id: ``snap_<source>_<universe-slug>_<YYYYMMDD>_<12hex>`` (charter 2).
        source: which vendor the data came from.
        symbols: the set of symbols this snapshot covers (sorted, unique).
        start: earliest covered date, ISO ``YYYY-MM-DD``, derived from the
            frame's own timestamps (not a caller claim).
        end: latest covered date, ISO ``YYYY-MM-DD``, derived from the frame's
            own timestamps (not a caller claim).
        created_at: ISO-8601 UTC string, caller-supplied (never wall-clock
            magic, per the time rule in charter section 3).
        data_hash: SHA-256 (full 64 hex) of the canonical-CSV content of the
            frame (charter section 2). The first 12 hex appear in ``snapshot_id``.
        rows: total number of long-format rows in the frame
            (= trading days x symbols), not a per-symbol count.
    """

    snapshot_id: str
    source: DataSource
    symbols: list[str]
    start: str
    end: str
    created_at: str
    data_hash: str
    rows: int

    def as_manifest(self) -> dict:
        """Return the JSON-serializable manifest body for on-disk storage.

        Mirrors the fields the charter requires a snapshot to carry so a
        reviewer can reconstruct what an experiment ran against. ``source`` is
        stored as its string value (e.g. ``"yahoo"``) so the manifest is plain
        JSON.
        """
        return {
            "snapshot_id": self.snapshot_id,
            "source": self.source.value,
            "symbols": list(self.symbols),
            "start": self.start,
            "end": self.end,
            "created_at": self.created_at,
            "data_hash": self.data_hash,
            "rows": self.rows,
        }


def canonical_frame(frame: "pd.DataFrame") -> "pd.DataFrame":
    """Return the frame in canonical form: index reset, fixed columns, sorted.

    Plain English: put the price table into one exact shape so its fingerprint
    is reproducible. The timezone-aware UTC index named ``timestamp`` becomes
    the first column, columns follow the fixed Stage 1 order, and rows are
    sorted by ``(symbol, timestamp)``. This does not mutate the input frame.

    Raises:
        ValueError: if the index is not named ``timestamp`` or a required
            column is missing - the snapshot path is fail-closed, so a frame
            that does not match the contract must not be silently hashed.
    """
    if frame.index.name != "timestamp":
        raise ValueError(
            "Canonical OHLCV frame must have a DatetimeIndex named 'timestamp'; "
            f"got index name {frame.index.name!r}."
        )
    missing = [c for c in CANONICAL_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"Canonical OHLCV frame is missing required columns: {missing}. "
            f"Expected columns (after timestamp): {list(CANONICAL_COLUMNS)}."
        )

    flat = frame.reset_index()
    flat = flat[["timestamp", *CANONICAL_COLUMNS]]
    flat = flat.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    return flat


def canonical_csv_bytes(frame: "pd.DataFrame") -> bytes:
    """Render the frame to deterministic canonical CSV bytes (UTF-8).

    The bytes are what ``data_hash`` is taken over. Because the row order and
    column order are fixed and float64 values render identically, the same data
    always produces the same bytes - including after a parquet round-trip, since
    parquet preserves the values bit-for-bit.
    """
    return canonical_frame(frame).to_csv(index=False).encode("utf-8")


def canonical_hash(frame: "pd.DataFrame") -> str:
    """Return the full 64-hex SHA-256 of the frame's canonical-CSV content.

    Plain English: the content fingerprint of the frozen price table. Identical
    data yields an identical hash; any cell change yields a different hash. This
    is the ``data_hash`` recorded on the snapshot and later pinned into a
    backtest's run metadata (charter sections 2, 3).
    """
    return content_hash(canonical_csv_bytes(frame))


def _universe_slug(symbols: list[str]) -> str:
    """Build a short, stable universe slug for the snapshot id.

    A handful of symbols are joined lowercase with hyphens (e.g. ``aaa-bbb``).
    Larger universes are summarized as ``<n>syms`` so the id stays short while
    the full symbol list lives in the snapshot/manifest.
    """
    cleaned = [s.strip().lower() for s in symbols if s.strip()]
    if len(cleaned) <= 4:
        return "-".join(cleaned) if cleaned else "empty"
    return f"{len(cleaned)}syms"


def mint_snapshot_id(
    source: DataSource,
    symbols: list[str],
    created_at: str,
    data_hash: str,
) -> str:
    """Build a ``snap_<source>_<universe-slug>_<YYYYMMDD>_<12hex>`` id (charter 2).

    The date component is derived from the caller-supplied ``created_at`` ISO
    string (its date part, ``YYYYMMDD``); the wall clock is never read. The hex
    suffix is the first 12 chars of the content fingerprint, so the id changes
    whenever the data changes.
    """
    slug = _universe_slug(symbols)
    date_part = created_at[:10].replace("-", "")
    return f"snap_{source.value}_{slug}_{date_part}_{data_hash[:12]}"


def make_snapshot(
    frame: "pd.DataFrame",
    source: DataSource,
    symbols: list[str],
    start: str,
    end: str,
    created_at: str,
) -> Snapshot:
    """Freeze a canonical OHLCV frame into a ``Snapshot`` record.

    Plain English: takes the price table plus the facts about where it came from
    and over what window, fingerprints the data, mints the id, and returns the
    record that pins this exact slice of market data. ``created_at`` is the
    caller-supplied ISO-8601 UTC string; the wall clock is never read here
    (charter section 3 time rule).

    Provenance must not lie: the recorded window and universe are derived from
    the frame itself (its actual timestamp span and the symbols actually
    present), not trusted from the caller's claim. A caller-supplied ``start`` /
    ``end`` that does not bracket the real data, or a ``symbols`` set that does
    not match the data, raises - that mismatch is a caller bug that would
    otherwise let a backtest believe it ran on a window or universe the data
    does not cover (charter section 2).
    """
    data_hash = canonical_hash(frame)
    canonical_frame_ = canonical_frame(frame)

    # Window the data ACTUALLY covers, derived from the frame's own timestamps.
    timestamps = canonical_frame_["timestamp"]
    actual_start = timestamps.min().strftime("%Y-%m-%d")
    actual_end = timestamps.max().strftime("%Y-%m-%d")
    if not (start <= actual_start and actual_end <= end):
        raise ValueError(
            f"make_snapshot: claimed window [{start}, {end}] does not bracket the "
            f"frame's actual coverage [{actual_start}, {actual_end}]; the recorded "
            "provenance window must not misstate what the snapshot contains "
            "(charter section 2)."
        )

    # Universe the data ACTUALLY contains, derived from the frame's symbol column.
    frame_symbols = sorted({str(s) for s in canonical_frame_["symbol"].unique()})
    claimed_symbols = sorted(set(symbols))
    if frame_symbols != claimed_symbols:
        raise ValueError(
            f"make_snapshot: claimed symbols {claimed_symbols} do not match the "
            f"symbols present in the frame {frame_symbols}; the recorded universe "
            "must match the data (charter section 2)."
        )

    snapshot_id = mint_snapshot_id(source, frame_symbols, created_at, data_hash)
    return Snapshot(
        snapshot_id=snapshot_id,
        source=source,
        symbols=frame_symbols,
        start=actual_start,
        end=actual_end,
        created_at=created_at,
        data_hash=data_hash,
        rows=int(len(frame)),
    )
