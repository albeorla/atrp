"""Market-data source adapters: pull raw price/volume history into one shape.

Plain English: this module fetches daily price and volume history (open, high,
low, close, adjusted close, volume, plus dividends and splits) from a named
source and hands it back in ONE canonical table shape that the rest of the
platform agrees on. It always records WHICH source the data came from, because a
result measured on one vendor's data is never comparable to one measured on
another's (charter section 6.4). Concrete sources here are: a deterministic
synthetic generator for tests (no network, seeded so the same seed always
produces the exact same data), Yahoo, and Alpaca (read-only historical bars).

Offline-first discipline: the synthetic generator needs nothing installed beyond
numpy and pandas and never touches the network, so the whole test suite runs
without credentials or connectivity. The real Yahoo and Alpaca clients are
imported lazily INSIDE ``fetch`` so that merely importing this module (or running
tests) never requires those packages to be present; if a real fetch is attempted
without the package or credentials, a clear ``DataSourceUnavailable`` is raised.

Canonical OHLCV frame (the contract every Stage 1 data module conforms to):
a pandas DataFrame in LONG format with a timezone-aware UTC ``DatetimeIndex``
named ``timestamp`` (sorted ascending, unique per symbol), and columns in this
exact order: ``symbol`` (str), ``open``, ``high``, ``low``, ``close``,
``adj_close`` (float64), ``volume`` (float64 - normalized so adjusted/fractional
counts stay loss-free), ``dividends``, ``splits`` (float64; defaults 0.0 / 1.0).
One row per trading day per symbol.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from data.snapshot import DataSource

__all__ = [
    "CANONICAL_COLUMNS",
    "DataSourceUnavailable",
    "SourceAdapter",
    "SyntheticAdapter",
    "YahooAdapter",
    "AlpacaAdapter",
    "to_canonical_frame",
    "average_dollar_volume",
]

# The fixed column order of the canonical OHLCV frame. ``symbol`` is a column
# (long format); the timestamp is the index, not a column.
CANONICAL_COLUMNS: list[str] = [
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

# Columns that must be float64 in the canonical frame.
_FLOAT_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "dividends",
    "splits",
)


class DataSourceUnavailable(Exception):
    """Raised when a real vendor fetch cannot be performed.

    Plain English: we tried to pull live data from a real vendor (Yahoo or
    Alpaca) but the vendor's library is not installed, the network is down, or
    the credentials are missing. Rather than silently return nothing or crash
    deep inside a vendor SDK, we stop with a clear message. This never happens
    for the synthetic generator, which is exactly why the test suite uses it.
    """


def to_canonical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce a per-symbol-stacked frame into the canonical OHLCV shape.

    Plain English: take a roughly-right table of bars and force it into the one
    shape the whole platform agrees on, so two different sources (or two runs of
    the same source) produce byte-identical structure. This sets the column
    order, the dtypes, the UTC timezone, the index name, and the sort order, and
    rejects anything that cannot be made to fit.

    The input must already carry every canonical column (``symbol`` plus the
    OHLCV/adjustment columns) and a ``DatetimeIndex``. Returns a NEW frame; the
    input is not mutated.

    Raises:
        ValueError: if a required column is missing, the index is not a
            ``DatetimeIndex``, or the result would have a duplicate
            ``(symbol, timestamp)`` pair.
    """
    missing = [c for c in CANONICAL_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            f"Frame is missing required canonical columns: {missing}. "
            f"Expected exactly {CANONICAL_COLUMNS}."
        )
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(
            "Canonical OHLCV frame requires a DatetimeIndex named 'timestamp'; "
            f"got index type {type(frame.index).__name__}."
        )

    out = frame.copy()

    # Index: timezone-aware UTC, named 'timestamp'.
    idx = out.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    out.index = idx
    out.index.name = "timestamp"

    # Fixed column order (drop any extras, keep only canonical columns).
    out = out[CANONICAL_COLUMNS]

    # Dtypes: symbol str, float columns float64, volume float64 (a count that may
    # be fractional after adjustment; float keeps it loss-free and parquet-safe).
    out["symbol"] = out["symbol"].astype(str)
    for col in _FLOAT_COLUMNS:
        out[col] = out[col].astype("float64")
    out["volume"] = out["volume"].astype("float64")

    # Sort by (symbol, timestamp) ascending for a stable, deterministic order.
    out = out.sort_values(["symbol", out.index.name], kind="stable")

    # Uniqueness: no duplicate (symbol, timestamp) rows; each symbol may have at
    # most one bar per trading day.
    pair_dupes = out.reset_index().duplicated(subset=["symbol", "timestamp"]).any()
    if pair_dupes:
        raise ValueError(
            "Canonical frame has duplicate (symbol, timestamp) rows; each symbol "
            "must have at most one bar per trading day."
        )

    return out


def average_dollar_volume(
    frame: pd.DataFrame,
    window: int = 20,
    use_dollars: bool = True,
) -> pd.Series:
    """Point-in-time trailing average daily volume, per symbol (past-only).

    Plain English: for each trading day this reports the recent typical trading
    activity of each symbol, measured ONLY from that day and the days before it,
    never from the future. By default it measures dollars traded
    (close price times share volume) averaged over the trailing window; set
    ``use_dollars=False`` to average raw share volume instead. This is the
    liquidity figure later stages use to decide whether a position is realistic
    to fill.

    Critically this is a TRAILING window, not a centered one. A centered window
    would average days that come after the day being scored, which is
    look-ahead leakage and is forbidden (charter section 6.2). The window is
    right-aligned and includes the current bar.

    Args:
        frame: a canonical OHLCV frame (long format, possibly multi-symbol).
        window: number of trailing trading days to average over (default 20).
        use_dollars: True -> average ``close * volume``; False -> average
            ``volume`` (shares).

    Returns:
        A pandas Series aligned to ``frame``'s index, named ``adv``. Early bars
        with fewer than ``window`` observations for their symbol are NaN (we do
        not invent liquidity from a partial window).
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    canonical = to_canonical_frame(frame)
    base = canonical["close"] * canonical["volume"] if use_dollars else canonical["volume"]

    # Group by symbol so one symbol's window never spills into another's. The
    # rolling window is right-aligned (past-only) with min_periods == window so
    # a partial leading window yields NaN rather than a smaller-sample average.
    adv = (
        base.groupby(canonical["symbol"], sort=False)
        .rolling(window=window, min_periods=window)
        .mean()
        # groupby().rolling() prepends the group key to the index; drop it so the
        # result lines up with the original frame's timestamp index.
        .reset_index(level=0, drop=True)
    )
    adv = adv.reindex(canonical.index)
    adv.name = "adv"
    return adv


class SourceAdapter(ABC):
    """A fetcher of canonical OHLCV history from one named market-data source.

    Plain English: a source adapter knows how to pull daily bars for a list of
    symbols over a date range from exactly one source, and hand them back in the
    canonical shape. Every adapter exposes which source it represents so the rest
    of the platform can record it and refuse cross-source comparisons.
    """

    @property
    @abstractmethod
    def source(self) -> DataSource:
        """Which named data source this adapter represents (charter 6.4)."""

    @abstractmethod
    def fetch(self, symbols: list[str], start: str, end: str) -> pd.DataFrame:
        """Fetch canonical OHLCV bars for ``symbols`` between ``start`` and ``end``.

        ``start`` and ``end`` are ISO-8601 date strings (``YYYY-MM-DD``),
        inclusive of both ends where the source supports it. Returns a canonical
        OHLCV frame (long format, UTC ``timestamp`` index, fixed column order and
        dtypes). Real vendor adapters raise ``DataSourceUnavailable`` if their
        client library, network, or credentials are absent.
        """


class SyntheticAdapter(SourceAdapter):
    """Deterministic, seeded fake market data for tests (no network, ever).

    Plain English: generates believable daily bars from a seeded random walk
    (geometric Brownian motion on the close, with each bar's open/high/low drawn
    consistently around it). The same seed always produces byte-identical data,
    and different seeds produce different data, which is exactly what reproducible
    tests need. It uses a real trading-day calendar (business days) and always
    emits valid bars: ``low <= open,close <= high``, strictly positive prices and
    volume, and dividends/splits at their defaults (0.0 / 1.0).

    Tagged as ``DataSource.SYNTHETIC`` so the cross-source guard will refuse to
    compare synthetic results against real-vendor results, just like any other
    pair of mismatched sources.
    """

    def __init__(
        self,
        seed: int = 0,
        source: DataSource = DataSource.SYNTHETIC,
        start_price: float = 100.0,
        annual_drift: float = 0.05,
        annual_vol: float = 0.20,
    ) -> None:
        """Configure the generator.

        Args:
            seed: RNG seed. Same seed -> identical frame; different -> different.
            source: which source label to tag the data with (default SYNTHETIC).
            start_price: the close on the first bar of every symbol.
            annual_drift: annualized drift of the geometric random walk.
            annual_vol: annualized volatility of the geometric random walk.
        """
        self._seed = int(seed)
        self._source = source
        self._start_price = float(start_price)
        self._annual_drift = float(annual_drift)
        self._annual_vol = float(annual_vol)

    @property
    def source(self) -> DataSource:
        return self._source

    def fetch(self, symbols: list[str], start: str, end: str) -> pd.DataFrame:
        """Generate a deterministic canonical OHLCV frame for ``symbols``.

        Determinism contract: the output depends ONLY on ``(seed, symbols,
        start, end)`` and the generator's configured drift/vol/start_price. It
        never reads the wall clock, the filesystem, or the network.
        """
        if not symbols:
            raise ValueError("SyntheticAdapter.fetch requires at least one symbol.")

        # Real trading-day calendar: business days (Mon-Fri), inclusive of ends.
        trading_days = pd.bdate_range(start=start, end=end, tz="UTC")
        if len(trading_days) == 0:
            raise ValueError(
                f"No trading days between {start} and {end} (inclusive)."
            )

        n = len(trading_days)
        # Daily drift/vol from annualized inputs (252 trading days/year).
        dt = 1.0 / 252.0
        mu = self._annual_drift
        sigma = self._annual_vol

        per_symbol_frames: list[pd.DataFrame] = []
        # Sort symbols so output order is independent of caller-supplied order;
        # to_canonical_frame sorts again, but this keeps per-symbol RNG streams
        # stable regardless of how the caller ordered the request.
        for sym in sorted(set(symbols)):
            rng = self._symbol_rng(sym)

            # Geometric Brownian motion on the close.
            shocks = rng.normal(
                loc=(mu - 0.5 * sigma * sigma) * dt,
                scale=sigma * np.sqrt(dt),
                size=n,
            )
            log_path = np.cumsum(shocks)
            close = self._start_price * np.exp(log_path)

            # Open: previous close (first bar opens at start_price). Keeps bars
            # contiguous and realistic without leaking the future.
            open_ = np.empty(n, dtype="float64")
            open_[0] = self._start_price
            open_[1:] = close[:-1]

            # Intrabar high/low: stretch a non-negative fraction beyond the
            # max/min of open and close so the ordering invariant always holds.
            body_high = np.maximum(open_, close)
            body_low = np.minimum(open_, close)
            high_pad = np.abs(rng.normal(0.0, sigma * np.sqrt(dt), size=n)) * close
            low_pad = np.abs(rng.normal(0.0, sigma * np.sqrt(dt), size=n)) * close
            high = body_high + high_pad
            low = body_low - low_pad
            # Floor the low so prices stay strictly positive even on a deep walk.
            low = np.maximum(low, close * 0.01)

            # Volume: strictly positive integer-like share counts.
            volume = rng.integers(low=100_000, high=5_000_000, size=n).astype("float64")

            df = pd.DataFrame(
                {
                    "symbol": sym,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    # No corporate-action model in synthetic data: adj_close
                    # equals close, dividends 0.0, splits 1.0 (defaults).
                    "adj_close": close,
                    "volume": volume,
                    "dividends": 0.0,
                    "splits": 1.0,
                },
                index=trading_days,
            )
            df.index.name = "timestamp"
            per_symbol_frames.append(df)

        combined = pd.concat(per_symbol_frames, axis=0)
        return to_canonical_frame(combined)

    def _symbol_rng(self, symbol: str) -> np.random.Generator:
        """A per-symbol RNG that is deterministic given (seed, symbol).

        Mixing the symbol into the seed means each symbol gets its own
        reproducible random stream, so adding or reordering symbols never
        perturbs another symbol's bars.
        """
        # Stable 64-bit mix of the integer seed and the symbol's bytes.
        sym_hash = int.from_bytes(symbol.encode("utf-8"), "big", signed=False)
        mixed = (self._seed * 0x9E3779B97F4A7C15 + sym_hash) % (2**63)
        return np.random.default_rng(mixed)


class YahooAdapter(SourceAdapter):
    """Best-effort historical daily bars from Yahoo Finance (lazy-imported).

    Plain English: pulls daily history from Yahoo via the ``yfinance`` package,
    which is imported only when ``fetch`` actually runs so that importing this
    module (and the whole test suite) never depends on ``yfinance`` or the
    network. If ``yfinance`` is not installed or the fetch returns nothing
    (offline, rate-limited, bad symbol), a clear ``DataSourceUnavailable`` is
    raised rather than a confusing vendor-internal error.
    """

    @property
    def source(self) -> DataSource:
        return DataSource.YAHOO

    def fetch(self, symbols: list[str], start: str, end: str) -> pd.DataFrame:
        if not symbols:
            raise ValueError("YahooAdapter.fetch requires at least one symbol.")
        try:
            import yfinance  # lazy: never required to import this module/tests
        except ImportError as exc:  # pragma: no cover - exercised only with no yfinance
            raise DataSourceUnavailable(
                "yfinance is not installed; cannot fetch from Yahoo. "
                "Install yfinance or use SyntheticAdapter for offline tests."
            ) from exc

        try:
            # yfinance's 'end' is exclusive; bump by a day so 'end' is inclusive
            # to match the rest of the platform's inclusive date ranges.
            end_inclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            raw = yfinance.download(
                tickers=list(symbols),
                start=start,
                end=end_inclusive,
                auto_adjust=False,
                actions=True,
                progress=False,
                group_by="ticker",
            )
        except Exception as exc:  # pragma: no cover - network/vendor errors
            raise DataSourceUnavailable(
                f"Yahoo fetch failed for {symbols} ({start}..{end}): {exc}"
            ) from exc

        if raw is None or len(raw) == 0:
            raise DataSourceUnavailable(
                f"Yahoo returned no data for {symbols} ({start}..{end}); "
                "offline, rate-limited, or unknown symbols?"
            )

        return self._normalize(raw, list(symbols))

    @staticmethod
    def _normalize(raw: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:  # pragma: no cover
        """Reshape yfinance's wide/multiindex output into the canonical frame.

        Not exercised by the offline test suite (no network); kept thin and
        defensive so a live fetch lands in the same shape every other source does.
        """
        per_symbol: list[pd.DataFrame] = []
        for sym in symbols:
            if isinstance(raw.columns, pd.MultiIndex):
                if sym not in raw.columns.get_level_values(0):
                    continue
                sub = raw[sym].copy()
            else:
                sub = raw.copy()

            cols = {c.lower(): c for c in sub.columns}
            close_col = cols.get("close")
            adj_col = cols.get("adj close", close_col)
            df = pd.DataFrame(
                {
                    "symbol": sym,
                    "open": sub[cols["open"]].astype("float64"),
                    "high": sub[cols["high"]].astype("float64"),
                    "low": sub[cols["low"]].astype("float64"),
                    "close": sub[close_col].astype("float64"),
                    "adj_close": sub[adj_col].astype("float64"),
                    "volume": sub[cols["volume"]].astype("float64"),
                    "dividends": sub[cols["dividends"]].astype("float64")
                    if "dividends" in cols
                    else 0.0,
                    "splits": sub[cols["stock splits"]].astype("float64")
                    if "stock splits" in cols
                    else 1.0,
                },
                index=pd.DatetimeIndex(sub.index),
            )
            # yfinance reports a 0.0 split on no-action days; the canonical
            # default for "no split" is 1.0.
            df["splits"] = df["splits"].replace(0.0, 1.0)
            df = df.dropna(subset=["open", "high", "low", "close"])
            per_symbol.append(df)

        if not per_symbol:
            raise DataSourceUnavailable("Yahoo returned no usable rows after normalization.")
        return to_canonical_frame(pd.concat(per_symbol, axis=0))


class AlpacaAdapter(SourceAdapter):
    """Read-only historical daily bars from Alpaca (lazy-imported, keys required).

    Plain English: pulls daily history from Alpaca's market-data API. The Alpaca
    client is imported only inside ``fetch`` so this module imports without the
    package. This is a RESEARCH-ONLY platform: this adapter touches historical
    bar endpoints ONLY, never orders or account endpoints. If the client library
    or API keys are missing, a clear ``DataSourceUnavailable`` is raised.
    """

    def __init__(self, api_key: str | None = None, secret_key: str | None = None) -> None:
        """Configure with explicit keys, or fall back to environment variables.

        Keys are read at construction from the arguments first, then from the
        ``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY`` environment variables. No keys
        are required to construct the object; the absence is reported only when a
        real fetch is attempted.
        """
        import os

        self._api_key = api_key or os.environ.get("ALPACA_API_KEY")
        self._secret_key = secret_key or os.environ.get("ALPACA_SECRET_KEY")

    @property
    def source(self) -> DataSource:
        return DataSource.ALPACA

    def fetch(self, symbols: list[str], start: str, end: str) -> pd.DataFrame:
        if not symbols:
            raise ValueError("AlpacaAdapter.fetch requires at least one symbol.")
        if not self._api_key or not self._secret_key:
            raise DataSourceUnavailable(
                "Alpaca API keys are missing (pass api_key/secret_key or set "
                "ALPACA_API_KEY / ALPACA_SECRET_KEY). Use SyntheticAdapter for "
                "offline tests."
            )
        try:
            # Lazy import of the historical-data client only; no trading client.
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame
        except ImportError as exc:  # pragma: no cover - exercised only with no alpaca
            raise DataSourceUnavailable(
                "alpaca-py is not installed; cannot fetch from Alpaca. "
                "Install alpaca-py or use SyntheticAdapter for offline tests."
            ) from exc

        try:  # pragma: no cover - network/vendor path, not run offline
            client = StockHistoricalDataClient(self._api_key, self._secret_key)
            request = StockBarsRequest(
                symbol_or_symbols=list(symbols),
                timeframe=TimeFrame.Day,
                start=pd.Timestamp(start).to_pydatetime(),
                end=pd.Timestamp(end).to_pydatetime(),
            )
            bars = client.get_stock_bars(request)
        except Exception as exc:  # pragma: no cover - network/vendor errors
            raise DataSourceUnavailable(
                f"Alpaca fetch failed for {symbols} ({start}..{end}): {exc}"
            ) from exc

        return self._normalize(bars)

    @staticmethod
    def _normalize(bars) -> pd.DataFrame:  # pragma: no cover - network path only
        """Reshape an Alpaca bars response into the canonical frame.

        Alpaca returns a per-(symbol, timestamp) frame with lowercase OHLCV
        columns; Alpaca daily bars carry no dividend/split columns, so those take
        the canonical defaults (0.0 / 1.0).
        """
        df = bars.df.copy()
        # Alpaca's .df has a (symbol, timestamp) MultiIndex.
        df = df.reset_index()
        out = pd.DataFrame(
            {
                "symbol": df["symbol"].astype(str),
                "open": df["open"].astype("float64"),
                "high": df["high"].astype("float64"),
                "low": df["low"].astype("float64"),
                "close": df["close"].astype("float64"),
                "adj_close": df["close"].astype("float64"),
                "volume": df["volume"].astype("float64"),
                "dividends": 0.0,
                "splits": 1.0,
            }
        )
        out.index = pd.DatetimeIndex(df["timestamp"])
        out.index.name = "timestamp"
        return to_canonical_frame(out)
