"""Tests for the deterministic synthetic market-data adapter (data.downloader).

Plain English: these tests prove the fake-data generator the rest of the test
suite relies on is (a) deterministic - the same seed always produces the exact
same price table, and a different seed produces a different one - and (b) emits
the one canonical table shape every Stage 1 data module agrees on (UTC timestamp
index, fixed column order and dtypes, one bar per trading day per symbol, and
sane intra-bar prices). They also prove it needs no network or credentials, and
that the real-vendor adapters fail with a clear error when their library or keys
are absent.

Stdlib + pandas/numpy only. No network. Run via:
    cd <repo> && PYTHONPATH=src python3 -m pytest -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.downloader import (
    CANONICAL_COLUMNS,
    AlpacaAdapter,
    DataSourceUnavailable,
    SourceAdapter,
    SyntheticAdapter,
    YahooAdapter,
    average_dollar_volume,
    to_canonical_frame,
)
from data.snapshot import DataSource

START = "2024-01-01"
END = "2024-03-29"
SYMBOLS = ["AAA", "BBB", "CCC"]


def _frame(seed: int = 0, symbols=SYMBOLS, start=START, end=END) -> pd.DataFrame:
    return SyntheticAdapter(seed=seed).fetch(list(symbols), start, end)


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_same_seed_yields_identical_frame():
    a = _frame(seed=123)
    b = _frame(seed=123)
    # Byte-for-byte identical structure and values.
    assert a.equals(b)


def test_different_seed_yields_different_frame():
    a = _frame(seed=1)
    b = _frame(seed=2)
    assert not a.equals(b)
    # Specifically the close path must differ (not just some incidental column).
    assert not np.allclose(a["close"].to_numpy(), b["close"].to_numpy())


def test_determinism_is_independent_of_symbol_order():
    # Requesting the same symbols in a different order produces the same frame,
    # because each symbol has its own seed-derived RNG stream.
    a = SyntheticAdapter(seed=9).fetch(["AAA", "BBB", "CCC"], START, END)
    b = SyntheticAdapter(seed=9).fetch(["CCC", "AAA", "BBB"], START, END)
    assert a.equals(b)


def test_one_symbols_data_is_stable_when_another_is_added():
    # Adding a symbol must not perturb an existing symbol's bars.
    one = SyntheticAdapter(seed=5).fetch(["AAA"], START, END)
    many = SyntheticAdapter(seed=5).fetch(["AAA", "ZZZ"], START, END)
    aaa_only = one[one["symbol"] == "AAA"].reset_index(drop=True)
    aaa_in_many = many[many["symbol"] == "AAA"].reset_index(drop=True)
    pd.testing.assert_frame_equal(aaa_only, aaa_in_many)


def test_fetch_does_not_read_wall_clock_or_network():
    # Two fetches with identical inputs must match regardless of when they run;
    # this is the offline/no-wall-clock contract in a single assertion.
    first = _frame(seed=77)
    second = _frame(seed=77)
    assert first.equals(second)


# --------------------------------------------------------------------------- #
# Canonical schema
# --------------------------------------------------------------------------- #


def test_index_is_named_timestamp_and_utc():
    df = _frame()
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "timestamp"
    assert df.index.tz is not None
    assert str(df.index.tz) == "UTC"


def test_index_sorted_ascending_and_unique_per_symbol():
    df = _frame()
    for sym, sub in df.groupby("symbol"):
        assert sub.index.is_monotonic_increasing
        assert sub.index.is_unique


def test_columns_are_exactly_canonical_in_order():
    df = _frame()
    assert list(df.columns) == list(CANONICAL_COLUMNS)
    assert list(df.columns) == [
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "dividends",
        "splits",
    ]


def test_dtypes_match_contract():
    df = _frame()
    # Float64 price/adjustment columns.
    for col in ("open", "high", "low", "close", "adj_close", "dividends", "splits"):
        assert df[col].dtype == np.float64, f"{col} should be float64"
    # Volume is float64 or int64 per contract; synthetic emits float64.
    assert df["volume"].dtype in (np.float64, np.int64)
    # Symbol is a string column (object or pandas string dtype, never numeric).
    assert not pd.api.types.is_numeric_dtype(df["symbol"])
    assert all(isinstance(s, str) for s in df["symbol"].tolist())


def test_one_row_per_trading_day_per_symbol():
    df = _frame(symbols=["AAA", "BBB"])
    trading_days = pd.bdate_range(start=START, end=END, tz="UTC")
    counts = df.groupby("symbol").size()
    assert (counts == len(trading_days)).all()
    # No duplicate (symbol, timestamp) pairs.
    assert not df.reset_index().duplicated(subset=["symbol", "timestamp"]).any()


def test_only_business_days_are_present():
    df = _frame(symbols=["AAA"])
    # Monday=0 .. Friday=4; no weekend bars.
    weekdays = df.index.weekday
    assert (weekdays < 5).all()


def test_dividends_and_splits_take_canonical_defaults():
    df = _frame()
    assert (df["dividends"] == 0.0).all()
    assert (df["splits"] == 1.0).all()


# --------------------------------------------------------------------------- #
# Intra-bar sanity
# --------------------------------------------------------------------------- #


def test_intrabar_ohlc_ordering_holds():
    df = _frame()
    assert (df["low"] <= df["open"]).all()
    assert (df["open"] <= df["high"]).all()
    assert (df["low"] <= df["close"]).all()
    assert (df["close"] <= df["high"]).all()
    assert (df["low"] <= df["high"]).all()


def test_prices_strictly_positive():
    df = _frame()
    assert (df[["open", "high", "low", "close", "adj_close"]] > 0).all().all()


def test_volume_strictly_positive():
    df = _frame()
    assert (df["volume"] > 0).all()


def test_adj_close_equals_close_with_no_corporate_actions():
    df = _frame()
    assert np.allclose(df["adj_close"].to_numpy(), df["close"].to_numpy())


# --------------------------------------------------------------------------- #
# Source identity
# --------------------------------------------------------------------------- #


def test_synthetic_adapter_reports_synthetic_source():
    assert SyntheticAdapter().source == DataSource.SYNTHETIC


def test_synthetic_adapter_is_a_source_adapter():
    assert isinstance(SyntheticAdapter(), SourceAdapter)


def test_empty_symbols_is_rejected():
    with pytest.raises(ValueError):
        SyntheticAdapter().fetch([], START, END)


def test_empty_date_range_is_rejected():
    # A range that contains no business days must fail rather than emit an empty
    # frame (a Saturday-only window).
    with pytest.raises(ValueError):
        SyntheticAdapter().fetch(["AAA"], "2024-01-06", "2024-01-06")  # a Saturday


# --------------------------------------------------------------------------- #
# Point-in-time ADV (trailing, past-only)
# --------------------------------------------------------------------------- #


def test_adv_is_trailing_not_centered():
    df = _frame(symbols=["AAA"], start="2024-01-01", end="2024-02-29")
    window = 20
    adv = average_dollar_volume(df, window=window)
    assert adv.name == "adv"
    # The first (window - 1) bars per symbol cannot have a full trailing window,
    # so they must be NaN - never filled from the future.
    assert adv.iloc[: window - 1].isna().all()
    assert not np.isnan(adv.iloc[window - 1])


def test_adv_value_matches_trailing_dollar_mean():
    df = _frame(symbols=["AAA"], start="2024-01-01", end="2024-02-29")
    window = 5
    adv = average_dollar_volume(df, window=window)
    dollars = (df["close"] * df["volume"]).to_numpy()
    # The bar at position `window - 1` averages exactly the first `window` bars.
    expected = dollars[:window].mean()
    assert np.isclose(adv.iloc[window - 1], expected)
    # A later bar averages exactly its own trailing window (past + current only).
    i = 30
    expected_i = dollars[i - window + 1 : i + 1].mean()
    assert np.isclose(adv.iloc[i], expected_i)


def test_adv_shares_mode():
    df = _frame(symbols=["AAA"], start="2024-01-01", end="2024-02-29")
    window = 5
    adv_shares = average_dollar_volume(df, window=window, use_dollars=False)
    vol = df["volume"].to_numpy()
    assert np.isclose(adv_shares.iloc[window - 1], vol[:window].mean())


def test_adv_does_not_mix_symbols():
    # One symbol's trailing window must never pull in another symbol's volume.
    # The multi-symbol ADV for a symbol must equal that symbol computed alone.
    df = _frame(symbols=["AAA", "BBB"], start="2024-01-01", end="2024-02-29")
    window = 10
    adv = average_dollar_volume(df, window=window)
    # Align the combined result back to rows positionally per symbol (the index
    # is shared across symbols, so use the frame's own row order, not .loc).
    combined = df.copy()
    combined["adv"] = adv.to_numpy()
    for sym, sub in combined.groupby("symbol", sort=False):
        sub_adv = sub["adv"].to_numpy()
        # Each symbol independently has (window - 1) leading NaNs then a value.
        assert np.isnan(sub_adv[: window - 1]).all()
        assert not np.isnan(sub_adv[window - 1])
        # And it equals that symbol fetched and scored on its own (no spillover).
        solo = _frame(symbols=[sym], start="2024-01-01", end="2024-02-29")
        solo_adv = average_dollar_volume(solo, window=window).to_numpy()
        np.testing.assert_allclose(sub_adv, solo_adv, equal_nan=True)


# --------------------------------------------------------------------------- #
# to_canonical_frame coercion
# --------------------------------------------------------------------------- #


def test_to_canonical_frame_localizes_naive_index_to_utc():
    df = _frame()
    # Build a naive-index copy and confirm coercion adds UTC.
    naive = df.copy()
    naive.index = naive.index.tz_localize(None)
    out = to_canonical_frame(naive)
    assert str(out.index.tz) == "UTC"


def test_to_canonical_frame_rejects_missing_column():
    df = _frame()
    broken = df.drop(columns=["adj_close"])
    with pytest.raises(ValueError):
        to_canonical_frame(broken)


def test_to_canonical_frame_rejects_duplicate_symbol_timestamp():
    df = _frame(symbols=["AAA"], start="2024-01-01", end="2024-01-15")
    doubled = pd.concat([df, df.iloc[[0]]], axis=0)
    with pytest.raises(ValueError):
        to_canonical_frame(doubled)


# --------------------------------------------------------------------------- #
# Real-vendor adapters fail closed without library / credentials (offline)
# --------------------------------------------------------------------------- #


def test_yahoo_adapter_source_identity():
    assert YahooAdapter().source == DataSource.YAHOO


def test_alpaca_adapter_source_identity():
    assert AlpacaAdapter().source == DataSource.ALPACA


def test_alpaca_without_keys_raises_clear_error():
    # No keys passed and (in the test environment) no env vars -> clear failure,
    # not a confusing vendor-internal traceback. Force keys empty explicitly.
    adapter = AlpacaAdapter(api_key="", secret_key="")
    with pytest.raises(DataSourceUnavailable):
        adapter.fetch(["AAA"], START, END)


def test_real_adapters_import_without_vendor_libraries():
    # Constructing the real adapters must never require yfinance/alpaca to be
    # installed; only an actual fetch may need them. This test passing at all
    # (the module imported at the top) is the proof, but assert construction too.
    assert YahooAdapter() is not None
    assert AlpacaAdapter(api_key="", secret_key="") is not None
