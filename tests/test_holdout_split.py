"""Tests for the locked holdout split discipline (validation.holdout).

Plain English: these tests prove the platform's one sacred slice of unseen data
is drawn honestly and stays put. They check that (a) locking the line puts about
the requested trailing fraction of bars into the holdout; (b) splitting the data
at the line gives two halves that never overlap and together cover every row, so
research can never see a holdout bar; (c) the line's fingerprint is a pure
function of the locking RULE -- identical when the price VALUES change, identical
when the calendar is EXTENDED with later bars, and DIFFERENT only when the
fraction changes; (d) the holdout ACCRUES -- the same locked line on a longer
calendar yields strictly more holdout bars while the cutoff and fingerprint never
move; and (e) every discipline guard RAISES a real exception that survives
``python -O`` (which strips bare asserts).

This module touches NO error budget, NO registry, and NO backtest engine -- the
holdout line is pure data. Offline, deterministic, bare-root imports. Run via:
    cd <repo> && PYTHONPATH=src python3 -m pytest -q
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from dataclasses import replace

from validation.holdout import (
    HoldoutSplit,
    extend_calendar,
    fingerprint_payload,
    lock_holdout,
    split_research_holdout,
    verify_split_fingerprint,
)

START = "2020-01-01"
END = "2021-01-01"
SYMBOLS = ["AAA"]


def _data(seed: int = 0, start: str = START, end: str = END, symbols=None) -> pd.DataFrame:
    """A deterministic single-symbol canonical OHLCV frame for the test calendar."""
    syms = symbols if symbols is not None else SYMBOLS
    return SyntheticAdapter(seed=seed).fetch(syms, start=start, end=end)


def _unique_days(data: pd.DataFrame) -> list:
    """The sorted unique trading-day timestamps of a canonical frame."""
    return sorted(data.index.unique())


# --------------------------------------------------------------------------
# lock_holdout: the line lands at ~holdout_fraction of bars at/after the cutoff
# --------------------------------------------------------------------------


def test_verify_split_fingerprint_accepts_real_and_rejects_forged():
    """A genuinely-locked split verifies; a split whose fingerprint no longer
    matches its own rule/cutoff/fraction is rejected (tamper-evidence)."""
    split = lock_holdout(_data(), holdout_fraction=0.2)
    # A real locked split verifies silently.
    verify_split_fingerprint(split)
    # Forge the fingerprint (cutoff/rule/fraction unchanged) -> must be caught.
    forged = replace(split, fingerprint="0" * 12)
    with pytest.raises(ValueError):
        verify_split_fingerprint(forged)
    # Forge the cutoff but keep the old fingerprint -> the hash no longer matches.
    moved = replace(split, as_of_cutoff="1999-01-01T00:00:00+00:00")
    with pytest.raises(ValueError):
        verify_split_fingerprint(moved)


def test_lock_holdout_puts_fraction_at_or_after_cutoff():
    """About holdout_fraction of bars fall at or after the locked cutoff."""
    data = _data()
    n = len(_unique_days(data))
    split = lock_holdout(data, holdout_fraction=0.2)

    _, holdout = split_research_holdout(data, split)
    frac = len(holdout) / n
    # floor(n*(1-0.2)) cutoff index -> holdout ~= ceil(n*0.2); allow one bar slack.
    assert abs(frac - 0.2) <= (1.0 / n) + 1e-9


def test_lock_holdout_returns_frozen_split_with_expected_fields():
    """lock_holdout returns a HoldoutSplit carrying cutoff, fraction, rule, hash."""
    split = lock_holdout(_data(), holdout_fraction=0.25)
    assert isinstance(split, HoldoutSplit)
    assert split.holdout_fraction == 0.25
    assert split.rule == "trailing_fraction"
    assert isinstance(split.as_of_cutoff, str) and split.as_of_cutoff
    assert isinstance(split.fingerprint, str) and len(split.fingerprint) == 12


def test_lock_holdout_accepts_bare_timestamp_sequence():
    """Locking works from a bare list of bar dates, not just a frame."""
    data = _data()
    days = _unique_days(data)
    from_frame = lock_holdout(data, holdout_fraction=0.2)
    from_seq = lock_holdout(days, holdout_fraction=0.2)
    # Same calendar, same rule -> same cutoff and same fingerprint.
    assert from_seq.as_of_cutoff == from_frame.as_of_cutoff
    assert from_seq.fingerprint == from_frame.fingerprint


def test_lock_holdout_deduplicates_multisymbol_calendar():
    """A multi-symbol frame repeats each day per symbol; the line is per-day."""
    multi = _data(symbols=["AAA", "BBB", "CCC"])
    one = _data(symbols=["AAA"])
    split_multi = lock_holdout(multi, holdout_fraction=0.2)
    split_one = lock_holdout(one, holdout_fraction=0.2)
    # Same trading-day calendar regardless of symbol count -> same locked line.
    assert split_multi.as_of_cutoff == split_one.as_of_cutoff
    assert split_multi.fingerprint == split_one.fingerprint


# --------------------------------------------------------------------------
# split_research_holdout: disjoint and exhaustive, research strictly before
# --------------------------------------------------------------------------


def test_split_is_disjoint_and_exhaustive():
    """Research + holdout = all rows, with no shared row."""
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.2)
    research, holdout = split_research_holdout(data, split)

    # Exhaustive: together they account for every row.
    assert len(research) + len(holdout) == len(data)
    # Disjoint: no timestamp appears on both sides.
    overlap = set(research.index) & set(holdout.index)
    assert overlap == set()


def test_research_strictly_before_holdout_at_or_after_cutoff():
    """Research is timestamp < cutoff; holdout is timestamp >= cutoff."""
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.2)
    research, holdout = split_research_holdout(data, split)

    cutoff = pd.Timestamp(split.as_of_cutoff)
    assert (research.index < cutoff).all()
    assert (holdout.index >= cutoff).all()


def test_research_never_contains_a_holdout_timestamp():
    """No research bar's timestamp is at or after the locked cutoff."""
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.3)
    research, holdout = split_research_holdout(data, split)

    holdout_days = set(holdout.index)
    research_days = set(research.index)
    assert research_days.isdisjoint(holdout_days)
    # The first holdout bar is exactly the cutoff bar.
    assert holdout.index.min() == pd.Timestamp(split.as_of_cutoff)


# --------------------------------------------------------------------------
# fingerprint: pure function of the rule
# --------------------------------------------------------------------------


def test_fingerprint_identical_when_data_values_change():
    """A different seed changes the prices but not the locked line or its hash."""
    a = _data(seed=0)
    b = _data(seed=12345)
    # Same calendar (same start/end/symbol), different price VALUES.
    assert _unique_days(a) == _unique_days(b)

    split_a = lock_holdout(a, holdout_fraction=0.2)
    split_b = lock_holdout(b, holdout_fraction=0.2)
    assert split_a.as_of_cutoff == split_b.as_of_cutoff
    assert split_a.fingerprint == split_b.fingerprint


def test_fingerprint_identical_when_calendar_extended():
    """Extending the calendar with later bars leaves cutoff and hash unchanged."""
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.2)

    extended = extend_calendar(data, extra_bars=20)
    # Re-lock is NOT what we test here; the SAME locked line must apply unchanged.
    # But locking again on the extended calendar would move the line, which is why
    # the line is locked once and reused. Here we confirm the fingerprint of the
    # ALREADY-LOCKED split is a pure function of (rule, cutoff, fraction): it does
    # not depend on the data at all.
    from validation.holdout import _fingerprint

    recomputed = _fingerprint(split.rule, split.as_of_cutoff, split.holdout_fraction)
    assert recomputed == split.fingerprint
    # And the extended calendar genuinely added later bars.
    assert extended.index.max() > data.index.max()


def test_fingerprint_differs_when_fraction_changes():
    """A different holdout_fraction picks a different line and a different hash."""
    data = _data()
    s20 = lock_holdout(data, holdout_fraction=0.2)
    s40 = lock_holdout(data, holdout_fraction=0.4)
    assert s20.as_of_cutoff != s40.as_of_cutoff
    assert s20.fingerprint != s40.fingerprint


def test_fingerprint_is_pure_function_of_rule_cutoff_fraction():
    """The fingerprint is recomputable from only (rule, cutoff, fraction)."""
    from core.repro import config_hash

    split = lock_holdout(_data(), holdout_fraction=0.2)
    payload = {
        "rule": split.rule,
        "cutoff": split.as_of_cutoff,
        "fraction": split.holdout_fraction,
    }
    assert config_hash(payload) == split.fingerprint
    # The canonical JSON the hash commits to mentions no data values.
    canon = fingerprint_payload(split)
    assert json.loads(canon) == payload
    assert "close" not in canon and "volume" not in canon


# --------------------------------------------------------------------------
# ACCRUAL: same locked line, longer calendar -> strictly more holdout bars
# --------------------------------------------------------------------------


def test_holdout_accrues_as_calendar_extends():
    """Same locked split + longer calendar -> strictly MORE holdout bars."""
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.2)
    _, holdout_before = split_research_holdout(data, split)

    extended = extend_calendar(data, extra_bars=20)
    research_after, holdout_after = split_research_holdout(extended, split)

    # The boundary never moved.
    cutoff = pd.Timestamp(split.as_of_cutoff)
    assert (research_after.index < cutoff).all()
    assert (holdout_after.index >= cutoff).all()
    # More bars fell past the locked line into the holdout.
    assert len(holdout_after) > len(holdout_before)
    # Research is unchanged -- only the holdout grew (accrual past a fixed line).
    research_before, _ = split_research_holdout(data, split)
    assert len(research_after) == len(research_before)


def test_accrual_keeps_cutoff_and_fingerprint_fixed():
    """Accrual touches the data only; the locked line's identity is invariant."""
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.2)
    cutoff_before = split.as_of_cutoff
    fp_before = split.fingerprint

    extended = extend_calendar(data, extra_bars=30)
    # Reusing the SAME split object on extended data: its fields cannot change
    # (frozen dataclass) and the split is what we carry forward.
    split_research_holdout(extended, split)
    assert split.as_of_cutoff == cutoff_before
    assert split.fingerprint == fp_before


# --------------------------------------------------------------------------
# Guards RAISE (and survive python -O)
# --------------------------------------------------------------------------


def test_guard_fraction_zero_raises():
    """holdout_fraction must be strictly inside (0, 1): 0.0 is rejected."""
    with pytest.raises(ValueError):
        lock_holdout(_data(), holdout_fraction=0.0)


def test_guard_fraction_one_raises():
    """holdout_fraction must be strictly inside (0, 1): 1.0 is rejected."""
    with pytest.raises(ValueError):
        lock_holdout(_data(), holdout_fraction=1.0)


def test_guard_fraction_above_one_raises():
    """A fraction above 1 is rejected."""
    with pytest.raises(ValueError):
        lock_holdout(_data(), holdout_fraction=1.5)


def test_guard_too_few_research_bars_raises():
    """A high fraction that starves the research side raises."""
    # ~10 trading days; fraction 0.9 leaves only ~1 research bar.
    small = _data(start="2020-01-01", end="2020-01-15")
    with pytest.raises(ValueError):
        lock_holdout(small, holdout_fraction=0.9, min_research_bars=5)


def test_guard_too_few_holdout_bars_raises():
    """A low fraction that starves the holdout side raises."""
    small = _data(start="2020-01-01", end="2020-01-15")
    with pytest.raises(ValueError):
        lock_holdout(small, holdout_fraction=0.05, min_holdout_bars=5)


def test_guard_empty_calendar_raises():
    """An empty calendar cannot be locked."""
    with pytest.raises(ValueError):
        lock_holdout([], holdout_fraction=0.2)


def test_guard_degenerate_single_bar_calendar_raises():
    """A single-bar calendar cannot satisfy both min-bar guards."""
    days = _unique_days(_data())[:1]
    with pytest.raises(ValueError):
        lock_holdout(days, holdout_fraction=0.2)


def test_guard_split_data_not_straddling_cutoff_raises():
    """split_research_holdout raises if the data is entirely on one side."""
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.2)
    # Data entirely BEFORE the cutoff -> empty holdout side.
    cutoff = pd.Timestamp(split.as_of_cutoff)
    only_research = data[data.index < cutoff]
    with pytest.raises(ValueError):
        split_research_holdout(only_research, split)

    # Data entirely AT/AFTER the cutoff -> empty research side.
    only_holdout = data[data.index >= cutoff]
    with pytest.raises(ValueError):
        split_research_holdout(only_holdout, split)


# --------------------------------------------------------------------------
# to_dict JSON-safe; determinism
# --------------------------------------------------------------------------


def test_to_dict_is_json_safe_and_round_trips():
    """HoldoutSplit.to_dict serializes to JSON and re-parses to plain types."""
    split = lock_holdout(_data(), holdout_fraction=0.2)
    d = split.to_dict()
    encoded = json.dumps(d)  # raises if any value is not JSON-safe
    decoded = json.loads(encoded)
    assert decoded["as_of_cutoff"] == split.as_of_cutoff
    assert decoded["holdout_fraction"] == split.holdout_fraction
    assert decoded["rule"] == split.rule
    assert decoded["fingerprint"] == split.fingerprint
    # All built-in types, no numpy/pandas scalars leaking through.
    assert isinstance(decoded["holdout_fraction"], float)
    assert isinstance(decoded["fingerprint"], str)


def test_lock_holdout_is_deterministic():
    """Identical inputs -> byte-identical locked line on repeated calls."""
    data = _data()
    a = lock_holdout(data, holdout_fraction=0.2)
    b = lock_holdout(data, holdout_fraction=0.2)
    assert a.to_dict() == b.to_dict()


def test_split_is_deterministic():
    """Splitting the same data at the same line is repeatable."""
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.2)
    r1, h1 = split_research_holdout(data, split)
    r2, h2 = split_research_holdout(data, split)
    assert list(r1.index) == list(r2.index)
    assert list(h1.index) == list(h2.index)
