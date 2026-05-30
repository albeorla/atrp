"""Tests for the content-addressed snapshot core (minting + storage).

Plain English: these tests prove the discipline the platform depends on - that a
frozen slice of market data has a fingerprint which is the SAME for identical
data and DIFFERENT for any change, that writing a snapshot to disk and reading it
back gives you the exact same data and fingerprint, that a snapshot remembers
which vendor it came from, that the cross-source guard refuses to compare two
vendors, and that a backtest can pin its inputs to a simple (source, hash) pair.

Offline-first: all data comes from the deterministic seeded synthetic generator
(``SyntheticAdapter``). No network, no credentials.
"""

from __future__ import annotations

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from data.snapshot import (
    CrossSourceComparisonError,
    DataSource,
    assert_same_source,
    canonical_hash,
    make_snapshot,
)
from data.storage import (
    SnapshotIntegrityError,
    read_snapshot,
    snapshot_ref,
    write_snapshot,
)

SYMBOLS = ["AAA", "BBB", "CCC"]
START = "2024-01-01"
END = "2024-03-31"
CREATED_AT = "2026-05-29T00:00:00Z"


def _frame(seed: int = 7) -> pd.DataFrame:
    """A deterministic canonical OHLCV frame for the standard test universe."""
    return SyntheticAdapter(seed=seed).fetch(SYMBOLS, START, END)


def _snapshot(frame: pd.DataFrame, source: DataSource = DataSource.SYNTHETIC):
    return make_snapshot(
        frame,
        source=source,
        symbols=SYMBOLS,
        start=START,
        end=END,
        created_at=CREATED_AT,
    )


def test_same_data_same_hash():
    """Identical data MUST yield an identical fingerprint."""
    h1 = canonical_hash(_frame(seed=7))
    h2 = canonical_hash(_frame(seed=7))
    assert h1 == h2
    # Full 64-hex SHA-256 (charter section 2).
    assert len(h1) == 64
    assert all(c in "0123456789abcdef" for c in h1)


def test_different_seed_different_hash():
    """Different generated data MUST yield a different fingerprint."""
    assert canonical_hash(_frame(seed=1)) != canonical_hash(_frame(seed=2))


def test_any_cell_change_changes_hash():
    """Changing a single cell MUST change the fingerprint."""
    frame = _frame(seed=7)
    before = canonical_hash(frame)

    mutated = frame.copy()
    # Bump exactly one close price by a tiny amount.
    pos = mutated.columns.get_loc("close")
    mutated.iloc[0, pos] = mutated.iloc[0, pos] + 1e-6
    after = canonical_hash(mutated)

    assert before != after


def test_row_order_does_not_change_hash():
    """Hash is content-addressed: shuffling rows MUST NOT change it.

    The canonical serialization sorts by (symbol, timestamp), so the fingerprint
    depends on content, not on the incidental row order of the in-memory frame.
    """
    frame = _frame(seed=7)
    shuffled = frame.sample(frac=1.0, random_state=123)
    assert canonical_hash(frame) == canonical_hash(shuffled)


def test_write_read_round_trip_reproduces_frame_and_hash(tmp_path):
    """Writing then reading a snapshot reproduces the data AND the fingerprint."""
    frame = _frame(seed=7)
    snap = _snapshot(frame)

    write_snapshot(frame, snap, base_dir=str(tmp_path))
    loaded_frame, loaded_snap = read_snapshot(snap.snapshot_id, base_dir=str(tmp_path))

    # The frame survives the parquet round-trip exactly.
    pd.testing.assert_frame_equal(frame, loaded_frame)
    # And re-hashing the re-read frame reproduces the stored fingerprint.
    assert canonical_hash(loaded_frame) == snap.data_hash
    assert loaded_snap.data_hash == snap.data_hash
    assert loaded_snap.snapshot_id == snap.snapshot_id
    assert loaded_snap.rows == len(frame)


def test_snapshot_id_format():
    """snapshot_id matches snap_<source>_<universe-slug>_<YYYYMMDD>_<12hex> (charter 2)."""
    frame = _frame(seed=7)
    snap = _snapshot(frame)

    parts = snap.snapshot_id.split("_")
    # snap, <source>, <slug>, <YYYYMMDD>, <12hex>
    assert parts[0] == "snap"
    assert parts[1] == DataSource.SYNTHETIC.value
    assert parts[-2] == "20260529"
    assert parts[-1] == snap.data_hash[:12]
    assert len(parts[-1]) == 12


def test_snapshot_carries_its_source():
    """A snapshot records which vendor its data came from."""
    frame = _frame(seed=7)
    snap = _snapshot(frame, source=DataSource.SYNTHETIC)
    assert snap.source is DataSource.SYNTHETIC

    yahoo_snap = _snapshot(frame, source=DataSource.YAHOO)
    assert yahoo_snap.source is DataSource.YAHOO


def test_assert_same_source_passes_for_equal_and_raises_across():
    """Same-source comparison passes; cross-source comparison is refused."""
    # Equal sources: no error.
    assert_same_source(DataSource.YAHOO, DataSource.YAHOO) is None

    # Two different sources: refused (charter sections 6.4, 8).
    with pytest.raises(CrossSourceComparisonError):
        assert_same_source(DataSource.YAHOO, DataSource.ALPACA)

    # Synthetic is its own source and is never silently comparable to a vendor.
    with pytest.raises(CrossSourceComparisonError):
        assert_same_source(DataSource.SYNTHETIC, DataSource.YAHOO)


def test_snapshot_ref_returns_source_and_hash_from_object():
    """snapshot_ref hands back the (source, data_hash) a backtest pins, from a Snapshot."""
    frame = _frame(seed=7)
    snap = _snapshot(frame, source=DataSource.SYNTHETIC)

    source, data_hash = snapshot_ref(snap)
    assert source == DataSource.SYNTHETIC.value
    assert data_hash == snap.data_hash
    assert data_hash == canonical_hash(frame)


def test_snapshot_ref_returns_source_and_hash_from_stored_id(tmp_path):
    """snapshot_ref also resolves a stored snapshot_id without loading parquet."""
    frame = _frame(seed=7)
    snap = _snapshot(frame, source=DataSource.SYNTHETIC)
    write_snapshot(frame, snap, base_dir=str(tmp_path))

    source, data_hash = snapshot_ref(snap.snapshot_id, base_dir=str(tmp_path))
    assert (source, data_hash) == (DataSource.SYNTHETIC.value, snap.data_hash)


def test_write_refuses_mismatched_frame_and_snapshot(tmp_path):
    """Writing a frame whose content does not match the snapshot record is refused."""
    frame = _frame(seed=7)
    snap = _snapshot(frame)

    other_frame = _frame(seed=99)  # different content, same shape
    with pytest.raises(SnapshotIntegrityError):
        write_snapshot(other_frame, snap, base_dir=str(tmp_path))


def test_make_snapshot_records_window_and_symbols_derived_from_frame():
    """Recorded window/universe come from the data, not the caller's claim."""
    frame = _frame(seed=7)
    # Deliberately claim a much wider window than the data covers.
    snap = make_snapshot(
        frame,
        source=DataSource.SYNTHETIC,
        symbols=SYMBOLS,
        start="2000-01-01",
        end="2030-12-31",
        created_at=CREATED_AT,
    )
    assert snap.start == frame.index.min().strftime("%Y-%m-%d")
    assert snap.end == frame.index.max().strftime("%Y-%m-%d")
    assert snap.symbols == sorted(SYMBOLS)


def test_make_snapshot_rejects_window_that_does_not_bracket_data():
    """A claimed window that does not contain the real data is a provenance lie."""
    frame = _frame(seed=7)  # data spans early 2024
    with pytest.raises(ValueError):
        make_snapshot(
            frame,
            source=DataSource.SYNTHETIC,
            symbols=SYMBOLS,
            start="1999-01-01",
            end="1999-12-31",
            created_at=CREATED_AT,
        )


def test_make_snapshot_rejects_symbols_that_do_not_match_frame():
    """Claimed universe must match the symbols actually present in the frame."""
    frame = _frame(seed=7)  # contains AAA, BBB, CCC
    with pytest.raises(ValueError):
        make_snapshot(
            frame,
            source=DataSource.SYNTHETIC,
            symbols=["AAA", "BBB"],  # under-claims the universe
            start=START,
            end=END,
            created_at=CREATED_AT,
        )
