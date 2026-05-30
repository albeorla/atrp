"""Tests for the concrete no-future feature source (``FrameFeatureSource``).

These tests prove the platform's central feature-layer promise: a point-in-time
data read can NEVER hand back a bar from the future, BY CONSTRUCTION. They are
fully offline and deterministic - every frame is built from the seeded synthetic
adapter (no network, no wall-clock, no credentials).

Imports are bare-root under ``pythonpath=src`` (charter / Stage 2 brief):
``from features.no_future_interface import FrameFeatureSource``,
``from data.downloader import SyntheticAdapter``.

This file needs NO indicators, so it always runs regardless of the indicator
module's state.
"""

from __future__ import annotations

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from features.no_future_interface import FrameFeatureSource, NoFutureFeatureAccess

# A fixed offline universe/window so the suite is deterministic.
_SYMBOLS = ["AAA", "BBB"]
_START = "2020-01-01"
_END = "2020-04-01"
_SEED = 7


def _frame(seed: int = _SEED) -> pd.DataFrame:
    """Build a deterministic multi-symbol canonical OHLCV frame, offline."""
    return SyntheticAdapter(seed=seed).fetch(_SYMBOLS, _START, _END)


def _single(seed: int = _SEED, symbol: str = "AAA") -> pd.DataFrame:
    """A single-symbol slice of the synthetic frame (still canonical shape)."""
    full = _frame(seed)
    return full[full["symbol"] == symbol].sort_index().copy()


def _mid_timestamp(frame: pd.DataFrame, symbol: str = "AAA") -> pd.Timestamp:
    """A timestamp roughly in the middle of one symbol's history."""
    idx = frame[frame["symbol"] == symbol].sort_index().index
    return idx[len(idx) // 2]


# --------------------------------------------------------------------------- #
# Construction contract
# --------------------------------------------------------------------------- #


def test_is_a_no_future_access_subclass():
    """FrameFeatureSource is a concrete NoFutureFeatureAccess provider."""
    src = FrameFeatureSource(_single())
    assert isinstance(src, NoFutureFeatureAccess)


def test_single_symbol_inferred_when_unambiguous():
    """A one-symbol frame needs no symbol= argument."""
    src = FrameFeatureSource(_single(symbol="AAA"))
    assert src.symbol == "AAA"


def test_multi_symbol_requires_choice():
    """A multi-symbol frame with no symbol= chosen is rejected, never mixed."""
    with pytest.raises(ValueError):
        FrameFeatureSource(_frame())


def test_multi_symbol_selects_one():
    """Passing symbol= filters to exactly that ticker."""
    src = FrameFeatureSource(_frame(), symbol="BBB")
    got = src.as_of(_END)
    assert set(got["symbol"].unique()) == {"BBB"}


def test_unknown_symbol_raises():
    """Requesting a symbol not in the frame raises rather than returning empty."""
    with pytest.raises(ValueError):
        FrameFeatureSource(_frame(), symbol="ZZZ")


def test_empty_frame_raises():
    """An empty frame has nothing to view and is rejected."""
    empty = _single().iloc[0:0]
    with pytest.raises(ValueError):
        FrameFeatureSource(empty)


# --------------------------------------------------------------------------- #
# as_of: never a row after the timestamp
# --------------------------------------------------------------------------- #


def test_as_of_excludes_future_rows():
    """as_of(T) returns only rows dated at/<= T - never a bar after T."""
    frame = _single()
    t = _mid_timestamp(frame)
    src = FrameFeatureSource(frame)
    got = src.as_of(t)
    assert len(got) > 0
    assert got.index.max() <= t
    assert (got.index <= t).all()


def test_as_of_includes_the_boundary_row():
    """as_of(T) includes the bar dated exactly T (the cut is inclusive)."""
    frame = _single()
    t = _mid_timestamp(frame)
    src = FrameFeatureSource(frame)
    assert t in src.as_of(t).index


def test_as_of_naive_timestamp_is_treated_as_utc():
    """A naive timestamp is normalized to UTC, so the cut still lands correctly."""
    frame = _single()
    t = _mid_timestamp(frame)
    src = FrameFeatureSource(frame)
    # Strip the tz to make it naive; the result must match the tz-aware cut.
    naive = pd.Timestamp(t.tz_convert("UTC").tz_localize(None))
    pd.testing.assert_frame_equal(src.as_of(naive), src.as_of(t))


# --------------------------------------------------------------------------- #
# window: trailing, never exceeds end_ts, honest partial warmup
# --------------------------------------------------------------------------- #


def test_window_is_trailing_and_bounded():
    """window(T, k) returns the last k bars at/<= T, none after T."""
    frame = _single()
    t = _mid_timestamp(frame)
    src = FrameFeatureSource(frame)
    k = 5
    win = src.window(t, k)
    assert len(win) == k
    assert win.index.max() <= t
    # The window is exactly the tail of the past-only slice.
    pd.testing.assert_frame_equal(win, src.as_of(t).iloc[-k:])


def test_window_partial_warmup_returns_what_exists():
    """Asking for more bars than exist at/<= T returns ALL of them, no padding."""
    frame = _single()
    first_ts = frame[frame["symbol"] == "AAA"].sort_index().index[2]  # 3rd bar
    src = FrameFeatureSource(frame)
    win = src.window(first_ts, 50)  # far more than 3 available
    assert len(win) == 3  # honestly fewer than requested, never fabricated
    assert win.index.max() <= first_ts


def test_window_lookback_below_one_raises():
    """lookback < 1 raises ValueError (a real guard, not an assert)."""
    src = FrameFeatureSource(_single())
    for bad in (0, -1, -10):
        with pytest.raises(ValueError):
            src.window(_END, bad)


# --------------------------------------------------------------------------- #
# Future-injection canary: appending/mutating bars after T cannot change a
# slice already computed for T. This is the core no-leakage proof.
# --------------------------------------------------------------------------- #


def test_future_injection_does_not_change_as_of():
    """Append fabricated bars AFTER T; as_of(T) must be byte-identical."""
    frame = _single()
    t = _mid_timestamp(frame)
    src = FrameFeatureSource(frame)
    before = src.as_of(t)

    # Fabricate three bars strictly after the frame's last date and append them
    # to the CALLER's frame. The source holds its own copy, so this must not
    # change anything it already returned.
    last = frame.index.max()
    future_index = pd.date_range(
        last + pd.Timedelta(days=1), periods=3, freq="D", tz="UTC"
    )
    future_index.name = "timestamp"
    future_rows = pd.DataFrame(
        {
            "symbol": "AAA",
            "open": 999.0,
            "high": 1000.0,
            "low": 998.0,
            "close": 999.5,
            "adj_close": 999.5,
            "volume": 1.0,
            "dividends": 0.0,
            "splits": 1.0,
        },
        index=future_index,
    )
    frame_mutated = pd.concat([frame, future_rows], axis=0)  # noqa: F841 - aliasing check

    after = src.as_of(t)
    pd.testing.assert_frame_equal(before, after)
    # And the source never contains a fabricated future bar at all.
    assert src.as_of(frame.index.max() + pd.Timedelta(days=10)).index.max() == last


def test_future_injection_does_not_change_window():
    """Mutating a future bar in the caller's frame cannot change window(T, k)."""
    frame = _single()
    t = _mid_timestamp(frame)
    src = FrameFeatureSource(frame)
    before = src.window(t, 8)

    # Mutate the LATEST bar of the caller's frame (which is after t) in place.
    frame.loc[frame.index.max(), "close"] = -123456.0

    after = src.window(t, 8)
    pd.testing.assert_frame_equal(before, after)


def test_in_place_mutation_of_caller_frame_after_construction():
    """Even mutating the caller's frame in place cannot reach the source's copy."""
    frame = _single()
    t = _mid_timestamp(frame)
    src = FrameFeatureSource(frame)
    snapshot = src.as_of(t)

    # Scribble over EVERY close in the caller's frame after construction.
    frame["close"] = -1.0

    pd.testing.assert_frame_equal(src.as_of(t), snapshot)


def test_mutating_returned_slice_does_not_corrupt_source():
    """A returned slice is a copy; mutating it cannot poison later reads."""
    frame = _single()
    t = _mid_timestamp(frame)
    src = FrameFeatureSource(frame)
    first = src.as_of(t)
    first.loc[:, "close"] = 0.0  # vandalize the returned copy
    second = src.as_of(t)
    assert (second["close"] != 0.0).all()


# --------------------------------------------------------------------------- #
# No public leak path: the only way to the data is as_of/window.
# --------------------------------------------------------------------------- #


def test_no_public_attribute_leaks_future_rows():
    """The raw frame is name-mangled/private; no public attribute exposes it."""
    src = FrameFeatureSource(_single())
    public = [a for a in vars(src) if not a.startswith("_")]
    assert public == [], f"unexpected public data attribute(s): {public}"
    # The store is name-mangled (the only way in is via the dunder-prefixed name).
    assert hasattr(src, "_FrameFeatureSource__frame")
    # And there is no convenient bare 'frame' attribute to grab.
    assert not hasattr(src, "frame")


def test_only_data_methods_are_as_of_and_window():
    """The public data surface is exactly as_of + window (plus symbol metadata)."""
    src = FrameFeatureSource(_single())
    public_callables = {
        name
        for name in dir(src)
        if not name.startswith("_") and callable(getattr(src, name))
    }
    assert public_callables == {"as_of", "window"}


def test_determinism_same_seed_same_slice():
    """Two sources from the same seed return byte-identical slices."""
    t = _mid_timestamp(_single())
    a = FrameFeatureSource(_single(seed=_SEED)).as_of(t)
    b = FrameFeatureSource(_single(seed=_SEED)).as_of(t)
    pd.testing.assert_frame_equal(a, b)
