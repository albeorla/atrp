"""Tests for the concrete point-in-time feature builder.

Proves that ``PointInTimeFeatureBuilder``:
  - composes the trailing indicators THROUGH the no-future source only;
  - emits exactly the feature names it advertises;
  - is immune to future bars (the future-injection canary);
  - is deterministic;
  - takes the LAST (==as_of) value of each trailing indicator.

Offline and deterministic: every frame comes from the seeded synthetic adapter.

Indicator dependency: the indicators module is implemented by a sibling in
parallel. Until ``sma/ema/rsi/macd/realized_volatility/trailing_return`` all
exist AND compute (not just raise ``NotImplementedError``), this whole file
SKIPS rather than ERRORS. Once indicators land, the final full-suite verifier
runs these for real.
"""

from __future__ import annotations

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from features.feature_builder import FeatureBuilder, PointInTimeFeatureBuilder
from features.no_future_interface import FrameFeatureSource

_SYMBOLS = ["AAA"]
_START = "2020-01-01"
_END = "2020-12-31"
_SEED = 11


def _require_indicators() -> None:
    """Skip the whole module unless every needed indicator exists and computes.

    Imports the six indicator functions (skip if any is missing) and runs each
    on a tiny synthetic series (skip if any still raises NotImplementedError).
    This makes the file SKIP while a sibling is mid-build, but RUN for real the
    moment indicators land - exactly the brief's requirement.
    """
    try:
        from features.indicators import (  # noqa: F401
            ema,
            macd,
            realized_volatility,
            rsi,
            sma,
            trailing_return,
        )
    except ImportError as exc:
        pytest.skip(f"indicators not landed yet: {exc}")

    probe = pd.Series([float(i) for i in range(1, 60)])
    rets = probe.pct_change().dropna()
    try:
        sma(probe, 5)
        ema(probe, 5)
        rsi(probe, 14)
        macd(probe, 12, 26, 9)
        realized_volatility(rets, 10)
        trailing_return(probe, 5)
    except NotImplementedError:
        pytest.skip("indicators present but not yet implemented (stub raises)")


# Module-level gate: collect-time skip if indicators are not ready.
_require_indicators()


def _source(seed: int = _SEED) -> FrameFeatureSource:
    """A single-symbol point-in-time source built offline from synthetic data."""
    frame = SyntheticAdapter(seed=seed).fetch(_SYMBOLS, _START, _END)
    return FrameFeatureSource(frame, symbol="AAA")


def _late_timestamp(src: FrameFeatureSource) -> pd.Timestamp:
    """A timestamp late in the history so every trailing window has warmed up."""
    idx = src.as_of(_END).index
    return idx[-5]


# --------------------------------------------------------------------------- #
# Contract: feature_names matches what build emits
# --------------------------------------------------------------------------- #


def test_is_a_feature_builder():
    """PointInTimeFeatureBuilder is a concrete FeatureBuilder."""
    assert isinstance(PointInTimeFeatureBuilder(), FeatureBuilder)


def test_feature_names_match_build_keys():
    """The keys build emits are exactly feature_names(), in the same order."""
    builder = PointInTimeFeatureBuilder()
    src = _source()
    t = _late_timestamp(src)
    out = builder.build(src, t)
    assert list(out.keys()) == builder.feature_names()


def test_feature_names_is_a_fresh_list():
    """feature_names returns a new list each call (caller cannot mutate state)."""
    builder = PointInTimeFeatureBuilder()
    a = builder.feature_names()
    a.append("hacked")
    assert "hacked" not in builder.feature_names()


def test_non_positive_window_raises():
    """A non-positive window is rejected at construction (guard, not assert)."""
    with pytest.raises(ValueError):
        PointInTimeFeatureBuilder(sma_fast_window=0)
    with pytest.raises(ValueError):
        PointInTimeFeatureBuilder(rsi_window=-3)


# --------------------------------------------------------------------------- #
# Values: build == directly-computed trailing indicators at T
# --------------------------------------------------------------------------- #


def test_build_values_equal_direct_trailing_indicators():
    """Each feature equals the LAST value of the same trailing indicator at T.

    Computed independently here from the same past-only slice, proving the
    builder (a) reaches data only through the source and (b) takes the value
    knowable at T. Indicator math is the sibling's contract; we mirror the
    builder's own composition so the test stays valid across indicator shapes.
    """
    from features.indicators import (
        ema,
        macd,
        realized_volatility,
        rsi,
        sma,
        trailing_return,
    )

    builder = PointInTimeFeatureBuilder()
    src = _source()
    t = _late_timestamp(src)
    out = builder.build(src, t)

    # Reconstruct the exact past-only inputs the builder used.
    past = src.as_of(t)
    close = past["close"]
    rets = close.pct_change().dropna()

    def last(x):
        return float(x.iloc[-1]) if isinstance(x, pd.Series) else float(x)

    assert out["sma_fast"] == last(sma(close, 10))
    assert out["sma_slow"] == last(sma(close, 30))
    assert out["ema_fast"] == last(ema(close, 12))
    assert out["rsi"] == last(rsi(close, 14))
    assert out["realized_vol"] == last(realized_volatility(rets, 20))
    assert out["trailing_return"] == last(trailing_return(close, 10))

    # MACD: compare against whatever shape the indicator returns, reduced to its
    # last values the same way the builder does.
    macd_res = macd(close, 12, 26, 9)
    if isinstance(macd_res, pd.DataFrame):
        cols = [macd_res.iloc[:, i] for i in range(macd_res.shape[1])]
        assert out["macd"] == last(cols[0])
        assert out["macd_signal"] == last(cols[1])
        assert out["macd_hist"] == last(cols[2])
    elif isinstance(macd_res, (tuple, list)):
        assert out["macd"] == last(macd_res[0])
        assert out["macd_signal"] == last(macd_res[1])
        assert out["macd_hist"] == last(macd_res[2])
    else:
        assert out["macd"] == last(macd_res)


def test_all_features_are_floats():
    """Every emitted feature is a float scalar (NaN allowed for cold windows)."""
    out = PointInTimeFeatureBuilder().build(_source(), _late_timestamp(_source()))
    for name, value in out.items():
        assert isinstance(value, float), f"{name} is not a float: {value!r}"


def test_cold_window_yields_nan_not_fabricated_value():
    """Before a window warms up, its feature is NaN, never invented from partial data."""
    import math

    src = _source()
    early = src.as_of(_END).index[2]  # only 3 bars known: slow windows are cold
    out = PointInTimeFeatureBuilder().build(src, early)
    # The 30-bar slow SMA cannot have warmed up on the 3rd bar.
    assert math.isnan(out["sma_slow"])


def test_empty_slice_raises():
    """Asking for features before any bar exists raises (nothing to score)."""
    src = _source()
    before_history = src.as_of(_END).index[0] - pd.Timedelta(days=30)
    with pytest.raises(ValueError):
        PointInTimeFeatureBuilder().build(src, before_history)


# --------------------------------------------------------------------------- #
# Future-injection canary: bars after T cannot change build(source, T)
# --------------------------------------------------------------------------- #


def test_future_injection_does_not_change_build():
    """Appending/mutating bars after T leaves build(source, T) exactly unchanged.

    Two sources from the SAME seed: one viewed as-is, one whose underlying frame
    has fabricated bars appended AFTER T. The feature dicts at T must be equal,
    proving the builder never sees the future.
    """
    frame = SyntheticAdapter(seed=_SEED).fetch(_SYMBOLS, _START, _END)
    frame = frame[frame["symbol"] == "AAA"].sort_index().copy()
    t = frame.index[-30]  # leave room for "future" bars after t

    builder = PointInTimeFeatureBuilder()
    clean_src = FrameFeatureSource(frame.copy(), symbol="AAA")
    baseline = builder.build(clean_src, t)

    # Fabricate wild bars AFTER t and build a source on the polluted frame.
    last = frame.index.max()
    fut_idx = pd.date_range(last + pd.Timedelta(days=1), periods=5, freq="D", tz="UTC")
    fut_idx.name = "timestamp"
    polluted = pd.concat(
        [
            frame,
            pd.DataFrame(
                {
                    "symbol": "AAA",
                    "open": 1e6,
                    "high": 1e6,
                    "low": 1e6,
                    "close": 1e6,
                    "adj_close": 1e6,
                    "volume": 1.0,
                    "dividends": 0.0,
                    "splits": 1.0,
                },
                index=fut_idx,
            ),
        ],
        axis=0,
    )
    polluted_src = FrameFeatureSource(polluted, symbol="AAA")
    after = builder.build(polluted_src, t)

    assert baseline == after, "future bars leaked into a point-in-time feature"


def test_mutating_caller_frame_after_construction_does_not_change_build():
    """Scribbling on post-T bars in the caller's frame cannot change build at T."""
    frame = SyntheticAdapter(seed=_SEED).fetch(_SYMBOLS, _START, _END)
    frame = frame[frame["symbol"] == "AAA"].sort_index().copy()
    t = frame.index[-30]

    builder = PointInTimeFeatureBuilder()
    src = FrameFeatureSource(frame, symbol="AAA")
    baseline = builder.build(src, t)

    # Corrupt every bar AFTER t in the caller's frame, in place.
    frame.loc[frame.index > t, "close"] = -9999.0

    assert builder.build(src, t) == baseline


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_determinism_same_input_same_output():
    """Same seed + same as_of -> identical feature dict."""
    t = _late_timestamp(_source())
    a = PointInTimeFeatureBuilder().build(_source(seed=_SEED), t)
    b = PointInTimeFeatureBuilder().build(_source(seed=_SEED), t)
    assert a == b
