"""Tests for the frozen walk-forward window schedule (optimization.walk_forward_windows).

Plain English: these tests prove the train/test window schedule is honest and
reproducible. The schedule (a) tiles the calendar so the test window is ALWAYS
strictly after the train window (no look-ahead in the plan itself), (b) advances
by the configured step each window, (c) supports both a sliding ("rolling") and
a growing-from-the-start ("anchored") training window, and (d) is a pure
function of (the list of bar dates, the spec) -- so the same inputs always hash
to the same fingerprint and a different spec produces a different one. They also
prove the discipline guards RAISE real exceptions (so they survive ``python -O``,
which strips bare asserts) and that a too-short calendar fails loudly.

This module touches NO backtest engine and NO result object -- the whole point
is that the schedule can be computed and frozen before any results exist.

Offline, deterministic, bare-root imports. Run via:
    cd <repo> && PYTHONPATH=src python3 -m pytest -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from optimization.walk_forward_windows import (
    FrozenWindowPlan,
    WalkForwardSpec,
    WalkForwardWindow,
    build_windows,
    freeze_window_plan,
)


# --------------------------------------------------------------------------- #
# Fixtures: a deterministic, offline calendar of unique bar timestamps
# --------------------------------------------------------------------------- #


def _timestamps(n_symbols: int = 2) -> list[pd.Timestamp]:
    """Return the sorted unique bar timestamps from a deterministic synthetic frame.

    We use the canonical synthetic data adapter (seed-fixed, no network) and
    collapse to the unique trading-day timestamps, exactly the calendar the
    schedule operates on.
    """
    symbols = ["AAA", "BBB", "CCC"][:n_symbols]
    frame = SyntheticAdapter(seed=7).fetch(symbols, "2022-01-01", "2024-12-31")
    return sorted(frame.index.unique())


# A plain integer-stamp calendar is enough for most schedule math; using ISO
# strings here also proves the module treats timestamps as opaque ordered values.
def _iso_calendar(n: int) -> list[str]:
    base = pd.date_range("2022-01-03", periods=n, freq="B", tz="UTC")
    return [t.isoformat() for t in base]


# --------------------------------------------------------------------------- #
# WalkForwardSpec guards (must RAISE, survive python -O)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("field", ["train_size", "test_size", "step_size"])
def test_spec_rejects_size_below_one(field):
    kwargs = {"train_size": 10, "test_size": 5, "step_size": 5}
    kwargs[field] = 0
    with pytest.raises(ValueError):
        WalkForwardSpec(**kwargs)


def test_spec_rejects_negative_size():
    with pytest.raises(ValueError):
        WalkForwardSpec(train_size=10, test_size=-1, step_size=5)


def test_spec_rejects_invalid_mode():
    with pytest.raises(ValueError):
        WalkForwardSpec(train_size=10, test_size=5, step_size=5, mode="sliding")


def test_spec_accepts_valid_modes():
    rolling = WalkForwardSpec(train_size=10, test_size=5, step_size=5, mode="rolling")
    anchored = WalkForwardSpec(train_size=10, test_size=5, step_size=5, mode="anchored")
    assert rolling.mode == "rolling"
    assert anchored.mode == "anchored"


def test_spec_default_mode_is_rolling():
    assert WalkForwardSpec(train_size=10, test_size=5, step_size=5).mode == "rolling"


def test_spec_guard_is_a_raise_not_an_assert():
    # Under ``python -O`` bare asserts are stripped; a real ValueError survives.
    # Re-raise check: the message identifies the offending field, not a generic
    # AssertionError. This is the discipline-guard contract.
    with pytest.raises(ValueError) as exc:
        WalkForwardSpec(train_size=0, test_size=5, step_size=5)
    assert "train_size" in str(exc.value)


# --------------------------------------------------------------------------- #
# Rolling mode: tiling, ordering, advancement
# --------------------------------------------------------------------------- #


def test_rolling_windows_tile_and_advance_by_step():
    ts = _iso_calendar(100)
    spec = WalkForwardSpec(train_size=40, test_size=10, step_size=10, mode="rolling")
    windows = build_windows(ts, spec)

    assert len(windows) >= 2
    for k, w in enumerate(windows):
        # Window index is sequential.
        assert w.index == k
        # Train precedes test; test starts exactly where train ends.
        assert w.train_start_idx < w.train_end_idx
        assert w.test_start_idx == w.train_end_idx
        assert w.test_start_idx < w.test_end_idx
        # Sizes match the spec.
        assert w.train_end_idx - w.train_start_idx == spec.train_size
        assert w.test_end_idx - w.test_start_idx == spec.test_size
        # The last test bar never runs past the calendar.
        assert w.test_end_idx <= len(ts)

    # Consecutive windows advance by exactly step_size in both train and test.
    for prev, cur in zip(windows, windows[1:]):
        assert cur.train_start_idx - prev.train_start_idx == spec.step_size
        assert cur.test_start_idx - prev.test_start_idx == spec.step_size


def test_rolling_boundary_timestamps_match_index_positions():
    ts = _iso_calendar(100)
    spec = WalkForwardSpec(train_size=40, test_size=10, step_size=10, mode="rolling")
    windows = build_windows(ts, spec)
    for w in windows:
        # *_ts are the ISO strings at the boundary positions; *_end_idx exclusive.
        assert w.train_start_ts == ts[w.train_start_idx]
        assert w.train_end_ts == ts[w.train_end_idx - 1]
        assert w.test_start_ts == ts[w.test_start_idx]
        assert w.test_end_ts == ts[w.test_end_idx - 1]


def test_rolling_train_window_slides_and_keeps_fixed_length():
    ts = _iso_calendar(100)
    spec = WalkForwardSpec(train_size=40, test_size=10, step_size=10, mode="rolling")
    windows = build_windows(ts, spec)
    for w in windows:
        # In rolling mode the train start moves forward (does not stay at 0).
        assert w.train_start_idx == w.index * spec.step_size
        assert w.train_end_idx - w.train_start_idx == spec.train_size


# --------------------------------------------------------------------------- #
# Anchored mode: train_start stays 0, train grows
# --------------------------------------------------------------------------- #


def test_anchored_train_starts_at_zero_and_grows():
    ts = _iso_calendar(100)
    spec = WalkForwardSpec(train_size=40, test_size=10, step_size=10, mode="anchored")
    windows = build_windows(ts, spec)

    assert len(windows) >= 2
    for w in windows:
        # Anchored: train always begins at bar 0.
        assert w.train_start_idx == 0
        # And the train end grows by step each window.
        assert w.train_end_idx == w.index * spec.step_size + spec.train_size
        # Test is still strictly after train.
        assert w.test_start_idx == w.train_end_idx
        assert w.test_end_idx <= len(ts)

    # Train end advances by exactly step_size between consecutive windows.
    for prev, cur in zip(windows, windows[1:]):
        assert cur.train_end_idx - prev.train_end_idx == spec.step_size
        assert cur.train_start_idx == prev.train_start_idx == 0


# --------------------------------------------------------------------------- #
# No look-ahead in the schedule (both modes)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("mode", ["rolling", "anchored"])
def test_no_lookahead_test_never_precedes_or_overlaps_train(mode):
    ts = _iso_calendar(120)
    spec = WalkForwardSpec(train_size=50, test_size=15, step_size=15, mode=mode)
    windows = build_windows(ts, spec)
    for w in windows:
        # The cardinal integrity invariant: every test bar is strictly after the
        # last train bar -- the test range never overlaps or precedes train.
        assert w.test_start_idx >= w.train_end_idx
        assert w.test_start_idx >= w.train_start_idx
        # Boundary timestamps respect the same ordering.
        assert w.train_end_ts < w.test_start_ts


# --------------------------------------------------------------------------- #
# Calendar too short -> loud failure
# --------------------------------------------------------------------------- #


def test_build_windows_raises_when_calendar_too_short():
    ts = _iso_calendar(20)
    spec = WalkForwardSpec(train_size=40, test_size=10, step_size=10)
    with pytest.raises(ValueError):
        build_windows(ts, spec)


def test_build_windows_raises_when_one_bar_short_of_a_window():
    # train_size + test_size = 50; with exactly 49 bars not even one window fits.
    ts = _iso_calendar(49)
    spec = WalkForwardSpec(train_size=40, test_size=10, step_size=10)
    with pytest.raises(ValueError):
        build_windows(ts, spec)


def test_build_windows_emits_exactly_one_window_at_minimum_length():
    # train_size + test_size = 50; with exactly 50 bars exactly one window fits.
    ts = _iso_calendar(50)
    spec = WalkForwardSpec(train_size=40, test_size=10, step_size=10)
    windows = build_windows(ts, spec)
    assert len(windows) == 1
    assert windows[0].test_end_idx == 50


# --------------------------------------------------------------------------- #
# freeze_window_plan: pure function of (timestamps, spec)
# --------------------------------------------------------------------------- #


def test_freeze_is_pure_same_inputs_same_hash_and_json():
    ts = _iso_calendar(100)
    spec = WalkForwardSpec(train_size=40, test_size=10, step_size=10)
    a = freeze_window_plan(ts, spec)
    b = freeze_window_plan(list(ts), spec)  # fresh list, identical content
    assert isinstance(a, FrozenWindowPlan)
    assert a.window_json == b.window_json
    assert a.config_hash == b.config_hash


def test_freeze_different_spec_changes_hash():
    ts = _iso_calendar(300)
    plan_150 = freeze_window_plan(ts, WalkForwardSpec(150, 30, 30))
    plan_160 = freeze_window_plan(ts, WalkForwardSpec(160, 30, 30))
    assert plan_150.config_hash != plan_160.config_hash
    assert plan_150.window_json != plan_160.window_json


def test_freeze_different_mode_changes_hash():
    ts = _iso_calendar(300)
    rolling = freeze_window_plan(ts, WalkForwardSpec(150, 30, 30, mode="rolling"))
    anchored = freeze_window_plan(ts, WalkForwardSpec(150, 30, 30, mode="anchored"))
    assert rolling.config_hash != anchored.config_hash


def test_freeze_different_calendar_changes_hash():
    spec = WalkForwardSpec(40, 10, 10)
    short = freeze_window_plan(_iso_calendar(100), spec)
    long = freeze_window_plan(_iso_calendar(140), spec)
    # A longer calendar fits more windows -> the serialized plan differs.
    assert short.config_hash != long.config_hash


def test_freeze_hash_is_twelve_hex_chars():
    ts = _iso_calendar(100)
    plan = freeze_window_plan(ts, WalkForwardSpec(40, 10, 10))
    assert len(plan.config_hash) == 12
    int(plan.config_hash, 16)  # parses as hex; raises if not


def test_freeze_windows_match_build_windows():
    ts = _iso_calendar(100)
    spec = WalkForwardSpec(40, 10, 10)
    plan = freeze_window_plan(ts, spec)
    direct = build_windows(ts, spec)
    assert list(plan.windows) == direct
    assert all(isinstance(w, WalkForwardWindow) for w in plan.windows)


def test_freeze_is_computable_with_zero_backtest_results():
    # The plan is built from the calendar alone -- no engine, no equity, no
    # metric. Proving it here doubles as the "frozen before results" guarantee:
    # nothing in this call path can observe a result.
    ts = _iso_calendar(100)
    plan = freeze_window_plan(ts, WalkForwardSpec(40, 10, 10))
    assert plan.window_json  # non-empty canonical JSON
    assert plan.spec.train_size == 40


# --------------------------------------------------------------------------- #
# Works on real (pandas Timestamp) calendars too, not just ISO strings
# --------------------------------------------------------------------------- #


def test_works_on_pandas_timestamp_calendar():
    ts = _timestamps(n_symbols=2)
    spec = WalkForwardSpec(train_size=200, test_size=50, step_size=50)
    plan = freeze_window_plan(ts, spec)
    assert len(plan.windows) >= 1
    for w in plan.windows:
        # ISO strings were produced from the pandas Timestamps.
        assert w.train_start_ts == ts[w.train_start_idx].isoformat()
        assert w.test_start_idx == w.train_end_idx
        assert w.test_end_idx <= len(ts)


def test_pandas_and_iso_calendars_share_window_geometry():
    # The schedule geometry depends only on the count and spec, not the timestamp
    # type: a pandas calendar and an equal-length ISO calendar produce identical
    # index boundaries (only the *_ts strings may differ in formatting).
    pts = _timestamps(n_symbols=2)
    iso = _iso_calendar(len(pts))
    spec = WalkForwardSpec(train_size=200, test_size=50, step_size=50)
    wp = build_windows(pts, spec)
    wi = build_windows(iso, spec)
    assert len(wp) == len(wi)
    for a, b in zip(wp, wi):
        assert (a.train_start_idx, a.train_end_idx, a.test_start_idx, a.test_end_idx) == (
            b.train_start_idx,
            b.train_end_idx,
            b.test_start_idx,
            b.test_end_idx,
        )
