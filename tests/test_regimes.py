"""Tests for the point-in-time volatility x trend regime labeler.

Plain English: prove the regime labeler can only ever see the past. The label it
assigns to a given day must be byte-identical whether or not any later day
exists or is changed afterwards, and it must never judge today's volatility
against a number computed from the whole series (which would secretly include
the future). These tests build fake but deterministic market data with the
seeded synthetic generator (no network, no wall clock), wrap one symbol in the
no-future source, and check exactly those properties.

Offline + deterministic: input frames come from
``data.downloader.SyntheticAdapter(seed=...).fetch(...)``. The no-future source
(``features.no_future_interface.FrameFeatureSource``) and the indicators
(``features.indicators``) are siblings; if the source is briefly missing while a
sibling is mid-build, these tests SKIP (via ``importorskip``) rather than ERROR.
In the full Stage 2 suite the import succeeds and every test runs for real.

Run:
    cd <repo> && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_regimes.py
"""

from __future__ import annotations

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from features.regimes import (
    WARMUP_LABEL,
    RegimeLabeler,
    VolatilityTrendRegimeLabeler,
)

# The no-future source is a sibling Stage 2 build. Skip cleanly if it is briefly
# absent; in the full suite it is present and every test runs for real.
no_future_interface = pytest.importorskip("features.no_future_interface")
FrameFeatureSource = getattr(no_future_interface, "FrameFeatureSource", None)
if FrameFeatureSource is None:  # sibling landed the module but not the class yet
    pytest.skip(
        "FrameFeatureSource not yet available (sibling building in parallel)",
        allow_module_level=True,
    )

# The indicators are also a sibling build; skip cleanly if still stubbed.
_indicators = pytest.importorskip("features.indicators")


START = "2023-01-02"  # a Monday
END = "2023-12-29"  # a full year of business days -> plenty past warmup
SYMBOL = "AAA"
VOL_WINDOW = 20
TREND_WINDOW = 20


def _frame(seed: int = 7, symbol: str = SYMBOL, start: str = START, end: str = END):
    """One symbol's deterministic canonical OHLCV frame."""
    return SyntheticAdapter(seed=seed).fetch([symbol], start, end)


def _source(frame, symbol: str = SYMBOL):
    return FrameFeatureSource(frame, symbol=symbol)


def _labeler() -> VolatilityTrendRegimeLabeler:
    return VolatilityTrendRegimeLabeler(
        vol_window=VOL_WINDOW, trend_window=TREND_WINDOW, symbol=SYMBOL
    )


def _normal_as_of(frame) -> pd.Timestamp:
    """A timestamp well past warmup: the last bar of the year."""
    return frame.index.max()


# --------------------------------------------------------------------------- #
# Interface / wiring
# --------------------------------------------------------------------------- #


def test_is_a_regime_labeler():
    """The concrete labeler is a RegimeLabeler and is instantiable."""
    assert isinstance(_labeler(), RegimeLabeler)


def test_regime_names_is_the_fixed_set_and_includes_warmup():
    names = _labeler().regime_names()
    assert isinstance(names, list)
    assert WARMUP_LABEL in names
    # The crossed labels: calm/volatile x trend_up/trend_down/range.
    for vol in ("calm", "volatile"):
        for trend in ("trend_up", "trend_down", "range"):
            assert f"{vol}_{trend}" in names, f"missing {vol}_{trend}"
    # No duplicates in the declared contract.
    assert len(names) == len(set(names))


# --------------------------------------------------------------------------- #
# Normal labeling
# --------------------------------------------------------------------------- #


def test_label_returns_a_value_in_regime_names_for_a_normal_as_of():
    frame = _frame()
    labeler = _labeler()
    src = _source(frame)
    label = labeler.label(src, _normal_as_of(frame))
    assert label in labeler.regime_names()
    # A normal (post-warmup) as_of must NOT be the warmup default.
    assert label != WARMUP_LABEL


def test_warmup_returns_the_documented_default():
    """Before a full window exists, the label is the warmup default, not a guess."""
    frame = _frame()
    labeler = _labeler()
    src = _source(frame)
    # The 3rd bar cannot possibly have a full 20-bar window behind it.
    early_ts = frame.index[2]
    assert labeler.label(src, early_ts) == WARMUP_LABEL


# --------------------------------------------------------------------------- #
# FUTURE-INJECTION CANARY (the core leakage test)
# --------------------------------------------------------------------------- #


def test_label_unchanged_when_future_bars_are_appended():
    """label(source, T) is identical whether or not bars AFTER T exist.

    Build the source from the full year, pick a mid-year T, and record the label.
    Then build a second source from ONLY the bars at/<= T (the future literally
    does not exist) and confirm the label matches. If any future bar leaked into
    the computation, these would differ.
    """
    frame = _frame()
    labeler = _labeler()
    as_of = frame.index[160]  # deep past warmup, with real future bars after it

    full_src = _source(frame)
    label_full = labeler.label(full_src, as_of)

    truncated = frame.loc[frame.index <= as_of]
    trunc_src = _source(truncated)
    label_trunc = labeler.label(trunc_src, as_of)

    assert label_full == label_trunc, (
        "Label at T changed when future bars were removed -> the labeler is "
        f"reading the future. full={label_full!r} truncated={label_trunc!r}"
    )


def test_label_unchanged_when_future_bars_are_mutated():
    """Mutating bars strictly after T must not change the label at T.

    Replace every close after T with an absurd spike (10x). A leakage-free
    labeler ignores it entirely; a leaky one (e.g. one normalizing against a
    full-sample max/median, or peeking at a future bar) would shift.
    """
    frame = _frame()
    labeler = _labeler()
    as_of = frame.index[160]

    baseline = labeler.label(_source(frame), as_of)

    mutated = frame.copy()
    after = mutated.index > as_of
    # Spike every price column after T; vol/trend of the FUTURE goes crazy.
    for col in ("open", "high", "low", "close", "adj_close"):
        mutated.loc[after, col] = mutated.loc[after, col] * 10.0

    mutated_label = labeler.label(_source(mutated), as_of)
    assert mutated_label == baseline, (
        "Label at T changed when future bars were mutated -> leakage. "
        f"baseline={baseline!r} mutated={mutated_label!r}"
    )


def test_no_full_sample_statistic_full_equals_truncated_across_many_as_ofs():
    """The label at T on the full series equals the label at T on the series

    truncated at T, for many T. This is the strongest no-leakage / no-full-sample
    statistic proof: if the volatility threshold were a whole-series median (which
    includes the future), or any feature peeked ahead, at least one T would differ.
    """
    frame = _frame()
    labeler = _labeler()
    full_src = _source(frame)

    # Sample a spread of post-warmup timestamps across the year.
    candidates = frame.index[40::15]
    assert len(candidates) > 0
    for as_of in candidates:
        label_full = labeler.label(full_src, as_of)
        truncated = frame.loc[frame.index <= as_of]
        label_trunc = labeler.label(_source(truncated), as_of)
        assert label_full == label_trunc, (
            f"as_of={as_of}: full={label_full!r} != truncated={label_trunc!r} "
            "-> a future bar or full-sample statistic leaked into the label."
        )


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_label_is_deterministic_for_same_inputs():
    frame = _frame(seed=42)
    labeler = _labeler()
    as_of = _normal_as_of(frame)
    first = labeler.label(_source(frame), as_of)
    second = labeler.label(_source(frame), as_of)
    assert first == second


def test_same_seed_same_label_different_seed_may_differ_but_stays_in_contract():
    """Same seed -> identical label; different seeds stay within the label set."""
    a = _frame(seed=1)
    b = _frame(seed=1)
    c = _frame(seed=2)
    labeler = _labeler()
    la = labeler.label(_source(a), _normal_as_of(a))
    lb = labeler.label(_source(b), _normal_as_of(b))
    lc = labeler.label(_source(c), _normal_as_of(c))
    assert la == lb  # determinism across identical seeds
    assert lc in labeler.regime_names()  # different seed still in-contract


# --------------------------------------------------------------------------- #
# Guards RAISE (not assert) - survive python -O
# --------------------------------------------------------------------------- #


def test_source_without_as_of_raises_value_error():
    """A source missing the past-respecting access method is rejected loudly."""
    labeler = _labeler()

    class NotASource:
        pass

    with pytest.raises(ValueError):
        labeler.label(NotASource(), pd.Timestamp("2023-06-01", tz="UTC"))


def test_invalid_constructor_args_raise_value_error():
    with pytest.raises(ValueError):
        VolatilityTrendRegimeLabeler(vol_window=1)
    with pytest.raises(ValueError):
        VolatilityTrendRegimeLabeler(trend_window=1)
    with pytest.raises(ValueError):
        VolatilityTrendRegimeLabeler(trend_dead_band=-0.1)


# --------------------------------------------------------------------------- #
# It really judges volatility against a PAST-ONLY threshold
# --------------------------------------------------------------------------- #


def test_threshold_is_past_only_not_full_sample():
    """Direct check: the cutoff equals the median of PAST vols, not all vols.

    Re-derive the labeler's volatility reading by hand from the truncated (past-
    only) series and confirm it matches. Because the truncated series contains no
    future bars, its median is by definition a past-only statistic. If the
    labeler instead used a full-sample median, the full-series reading would not
    match this hand-rolled past-only one - and the future-injection canaries above
    would already have failed.
    """
    import numpy as np

    from features.indicators import realized_volatility

    frame = _frame()
    labeler = _labeler()
    as_of = frame.index[120]

    # Hand-rolled past-only volatility reading.
    past_only = frame.loc[frame.index <= as_of]
    log_close = np.log(past_only["close"].astype("float64"))
    returns = log_close.diff()
    vol = realized_volatility(returns, VOL_WINDOW).dropna()
    current_vol = float(vol.iloc[-1])
    past_threshold = float(vol.median())
    expected_vol_reading = "volatile" if current_vol > past_threshold else "calm"

    label = labeler.label(_source(frame), as_of)
    assert label.startswith(expected_vol_reading), (
        f"label {label!r} disagrees with hand-rolled past-only volatility reading "
        f"{expected_vol_reading!r} (current={current_vol}, "
        f"past-median threshold={past_threshold})."
    )
