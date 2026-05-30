"""Snapshot storage (content-hashed, on disk).

Plain English: once data is fetched it is frozen into a content-hashed snapshot
on disk so any experiment can be re-run against the exact same bytes. This module
writes and reads those snapshots under ``data/snapshots/`` (gitignored): the
price table goes to ``<snapshot_id>.parquet`` and the facts about it (source,
symbols, window, fingerprint) go to ``<snapshot_id>.manifest.json``.

A snapshot is content-addressed: re-reading one and re-fingerprinting it MUST
reproduce the stored ``data_hash`` (round-trip integrity), and a later backtest
pins its inputs by recording ``(source, data_hash)`` into its run metadata. The
``snapshot_ref`` helper hands back exactly that pair so pinning is trivial.

Stage 1: real read/write path. Parquet I/O is lazy (pandas/pyarrow are not
imported at module load) so importing this module never requires heavy libs.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

from data.snapshot import DataSource, Snapshot, canonical_hash

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "SnapshotIntegrityError",
    "write_snapshot",
    "read_snapshot",
    "snapshot_ref",
    "parquet_path",
    "manifest_path",
]

DEFAULT_BASE_DIR = "data/snapshots"


class SnapshotIntegrityError(Exception):
    """Raised when a stored snapshot fails its content-hash round-trip check.

    Plain English: the data read back from disk does not fingerprint to the
    hash recorded in the manifest, so the snapshot is not the data it claims to
    be. The platform refuses to hand back data it cannot vouch for (fail-closed).
    """


def parquet_path(snapshot_id: str, base_dir: str = DEFAULT_BASE_DIR) -> str:
    """Absolute-or-relative path to a snapshot's frozen price table on disk."""
    return os.path.join(base_dir, f"{snapshot_id}.parquet")


def manifest_path(snapshot_id: str, base_dir: str = DEFAULT_BASE_DIR) -> str:
    """Absolute-or-relative path to a snapshot's manifest JSON on disk."""
    return os.path.join(base_dir, f"{snapshot_id}.manifest.json")


def write_snapshot(
    frame: "pd.DataFrame",
    snapshot: Snapshot,
    base_dir: str = DEFAULT_BASE_DIR,
) -> str:
    """Write a frozen price table + its manifest under ``base_dir``.

    Plain English: saves the snapshot so it can be re-loaded byte-for-byte
    later. The price table is stored as parquet for speed; the facts that pin it
    (source, symbols, window, fingerprint, row count) are stored as JSON next to
    it. Returns the path to the parquet body.

    The frame's content is fingerprinted before writing and checked against the
    snapshot's recorded ``data_hash`` so a mismatched (frame, snapshot) pair is
    refused at write time rather than silently persisted.
    """
    import pandas as pd  # lazy: keep module import free of heavy deps

    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"write_snapshot expects a pandas DataFrame, got {type(frame).__name__}.")

    recomputed = canonical_hash(frame)
    if recomputed != snapshot.data_hash:
        raise SnapshotIntegrityError(
            "Refusing to write: the frame's content hash does not match the "
            f"snapshot's recorded data_hash ({recomputed} != {snapshot.data_hash}). "
            "The snapshot record must describe the exact frame being stored."
        )

    os.makedirs(base_dir, exist_ok=True)
    body_path = parquet_path(snapshot.snapshot_id, base_dir)
    frame.to_parquet(body_path, engine="pyarrow")

    with open(manifest_path(snapshot.snapshot_id, base_dir), "w", encoding="utf-8") as fh:
        json.dump(snapshot.as_manifest(), fh, indent=2, sort_keys=True)

    return body_path


def read_snapshot(
    snapshot_id: str,
    base_dir: str = DEFAULT_BASE_DIR,
) -> tuple["pd.DataFrame", Snapshot]:
    """Load a snapshot's price table and record, verifying content integrity.

    Plain English: reads the frozen price table and the manifest back from disk
    and returns them together. Before handing the data back, it re-fingerprints
    the table and confirms it matches the manifest's recorded hash - so what an
    experiment receives is provably the same data that was frozen.

    Raises:
        SnapshotIntegrityError: if the re-read frame does not fingerprint to the
            manifest's ``data_hash``.
    """
    import pandas as pd  # lazy: keep module import free of heavy deps

    with open(manifest_path(snapshot_id, base_dir), encoding="utf-8") as fh:
        manifest = json.load(fh)

    snapshot = Snapshot(
        snapshot_id=manifest["snapshot_id"],
        source=DataSource(manifest["source"]),
        symbols=list(manifest["symbols"]),
        start=manifest["start"],
        end=manifest["end"],
        created_at=manifest["created_at"],
        data_hash=manifest["data_hash"],
        rows=int(manifest["rows"]),
    )

    frame = pd.read_parquet(parquet_path(snapshot_id, base_dir), engine="pyarrow")

    recomputed = canonical_hash(frame)
    if recomputed != snapshot.data_hash:
        raise SnapshotIntegrityError(
            f"Snapshot {snapshot_id!r} failed its content-hash round-trip: the "
            f"data on disk fingerprints to {recomputed} but the manifest records "
            f"{snapshot.data_hash}. The stored data is not what it claims to be."
        )

    return frame, snapshot


def snapshot_ref(snapshot_id_or_snapshot: str | Snapshot, base_dir: str = DEFAULT_BASE_DIR) -> tuple[str, str]:
    """Return the ``(source, data_hash)`` a backtest pins into its run metadata.

    Plain English: hand back the two facts a later backtest needs to prove which
    data it ran on - the vendor string (e.g. ``"yahoo"``, ``"synthetic"``) and
    the content fingerprint. Accepts either a ``Snapshot`` in hand or a stored
    ``snapshot_id`` (in which case the manifest is read; no parquet load and no
    re-hash needed, since the manifest already carries both facts).
    """
    if isinstance(snapshot_id_or_snapshot, Snapshot):
        snap = snapshot_id_or_snapshot
        return (snap.source.value, snap.data_hash)

    with open(manifest_path(snapshot_id_or_snapshot, base_dir), encoding="utf-8") as fh:
        manifest = json.load(fh)
    return (manifest["source"], manifest["data_hash"])
