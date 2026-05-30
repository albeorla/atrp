"""Market regime labeling interface (point-in-time).

Plain English: markets behave differently in calm versus volatile periods, in
trends versus chop. This module labels which "regime" each point in time
belongs to, so a strategy can be tested for whether its edge survives across
regimes rather than living in only one lucky stretch. Labels must be assigned
using only past-and-present data (no future bars), so a regime label at a given
time never depends on what happens afterwards.

Foundation altitude: the abstract base ``RegimeLabeler`` is the Stage 0/1
interface. Stage 2 adds the concrete ``VolatilityTrendRegimeLabeler`` below,
which may use numpy/pandas (imported lazily inside the method so merely
importing this module stays cheap and dependency-light).

LEAKAGE CONTRACT (charter 6.2 - by construction, not by comment):
  - A label at time T uses only data at/<= T, obtained THROUGH the no-future
    source's ``as_of`` method. The labeler never touches a raw frame directly.
  - The volatility threshold a bar is judged against is computed PAST-ONLY: it
    is the trailing/expanding median of the realized-volatility series up to T.
    It is NEVER a full-sample quantile/median over the whole series (that would
    be full-sample normalization = leakage).
  - Trend is the sign of the trailing simple-moving-average slope (trailing
    windows only, no centered windows).
  - Guards that protect the no-future contract RAISE ``ValueError`` (never bare
    ``assert``, which is stripped under ``python -O`` and would silently vanish).
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class RegimeLabeler(ABC):
    """Abstract point-in-time market-regime labeler.

    Plain English: assigns each timestamp a regime label (for example calm vs.
    volatile, trend vs. range) using only data available at/<= that timestamp.
    Concrete labelers arrive in Stage 2.
    """

    @abstractmethod
    def label(self, source: "object", as_of) -> str:
        """Return the regime label knowable as of ``as_of``.

        Must use only data at/<= ``as_of`` (no future bars). Real implementation
        arrives in Stage 2.
        """
        raise NotImplementedError("Stage 2")

    @abstractmethod
    def regime_names(self) -> list[str]:
        """Return the set of regime labels this labeler can emit.

        Real implementation arrives in Stage 2.
        """
        raise NotImplementedError("Stage 2")


# Default label used during warmup (history too short to judge a real regime).
# Exposed as a module constant so tests and callers can reference it without
# hard-coding the string in two places.
WARMUP_LABEL = "warmup"


class VolatilityTrendRegimeLabeler(RegimeLabeler):
    """Concrete point-in-time regime labeler: volatility x trend.

    Plain English: for a single symbol, this looks at how choppy prices have
    been recently and which way the trend is pointing, using only the bars up
    to and including the moment being judged. It crosses two simple readings:

      - "calm" vs. "volatile": is the most recent trailing realized volatility
        at/below, or above, the typical (median) trailing volatility seen so
        far up to now? "So far up to now" is the whole point - the bar a vol is
        judged against is the MEDIAN OF PAST VOLS ONLY, never a number that
        peeks at the future.
      - "trend_up" / "trend_down" / "range": is the recent slope of the trailing
        moving average clearly up, clearly down, or flat (within a small dead
        band so noise is not called a trend)?

    The two readings combine into a small fixed label set (see
    ``regime_names``). When there is not yet enough history to compute either
    reading honestly, the label is the documented warmup default
    (``"warmup"``) rather than a guessed regime built from a partial window.

    Why this is leakage-proof by construction (charter 6.2):
      - All inputs are pulled THROUGH ``source.as_of(as_of)``, which by its
        contract returns only data at/<= ``as_of``. The labeler holds no raw
        frame and has no other path to the data.
      - The realized-volatility series and the moving-average series are
        trailing (right-aligned, ``min_periods == window``), so warmup rows are
        NaN all-or-nothing and no value is built from a partial window.
      - The volatility cutoff is the trailing/expanding median of the
        past-only vol series (median of vols dated at/<= ``as_of``), so it is a
        past-only statistic, not a full-sample one. Appending or mutating bars
        strictly after ``as_of`` cannot change any input or the cutoff, so the
        label at ``as_of`` is byte-identical with or without future bars.

    Parameters
    ----------
    vol_window:
        Trailing window (in bars) for realized volatility.
    trend_window:
        Trailing window (in bars) for the moving average whose slope defines the
        trend reading.
    trend_dead_band:
        Fractional dead band on the per-bar SMA slope (relative to the SMA
        level). A slope whose magnitude is at/below this fraction is "range";
        above it (and positive) is "trend_up", (and negative) "trend_down".
        Default 0.0005 (about 5 bps per bar) keeps noise from being called a
        trend. Must be >= 0.
    symbol:
        Optional symbol to select when ``source.as_of`` returns a multi-symbol
        long frame. If ``None`` and the snapshot carries exactly one symbol,
        that symbol is used; if it carries more than one symbol, a ``ValueError``
        is raised (ambiguous which symbol to label).
    """

    def __init__(
        self,
        vol_window: int = 20,
        trend_window: int = 20,
        trend_dead_band: float = 0.0005,
        symbol: str | None = None,
    ) -> None:
        if vol_window < 2:
            raise ValueError(f"vol_window must be >= 2, got {vol_window}")
        if trend_window < 2:
            raise ValueError(f"trend_window must be >= 2, got {trend_window}")
        if trend_dead_band < 0.0:
            raise ValueError(
                f"trend_dead_band must be >= 0, got {trend_dead_band}"
            )
        self._vol_window = int(vol_window)
        self._trend_window = int(trend_window)
        self._trend_dead_band = float(trend_dead_band)
        self._symbol = symbol

    def regime_names(self) -> list[str]:
        """The fixed set of labels this labeler can emit.

        Six regimes (calm/volatile x trend_up/trend_down/range) plus the warmup
        default. The order is stable so callers can use it as a categorical
        ordering.
        """
        return [
            WARMUP_LABEL,
            "calm_trend_up",
            "calm_trend_down",
            "calm_range",
            "volatile_trend_up",
            "volatile_trend_down",
            "volatile_range",
        ]

    def label(self, source: "object", as_of) -> str:
        """Return the regime label as of ``as_of``, using only data at/<= it.

        Pulls the past-only history through ``source.as_of(as_of)`` (never a raw
        frame), extracts this symbol's trailing close prices, and crosses a
        past-only volatility reading with a trailing trend reading. Returns the
        warmup default when history is too short to judge honestly.

        Raises
        ------
        ValueError
            If ``source`` exposes no ``as_of`` method (the only sanctioned,
            past-respecting access path); if ``as_of`` hands back data that is
            not point-in-time-shaped (no usable close prices); or if the
            snapshot is multi-symbol and no ``symbol`` was configured to
            disambiguate. These guards RAISE rather than ``assert`` so they
            survive ``python -O`` (charter Stage 1 review rule).
        """
        # Heavy libs are imported here, not at module top, so importing this
        # module stays cheap and foundation-altitude friendly.
        import numpy as np
        import pandas as pd

        # ----- Past-only access guard (must RAISE, never assert) ------------
        as_of_method = getattr(source, "as_of", None)
        if not callable(as_of_method):
            raise ValueError(
                "VolatilityTrendRegimeLabeler requires a no-future source with a "
                "callable 'as_of(timestamp)' method (see "
                "features.no_future_interface). Got a source without it; the "
                "labeler must never touch a raw frame directly."
            )

        # The no-future source returns ONLY data at/<= as_of (charter 6.2).
        snapshot = as_of_method(as_of)
        close = self._extract_close(snapshot, pd)

        # ----- Warmup: not enough history to judge either reading -----------
        # Realized vol needs `vol_window` returns -> `vol_window + 1` closes.
        # Trend slope needs at least two SMA points -> `trend_window + 1` closes.
        min_closes = max(self._vol_window + 1, self._trend_window + 1)
        if len(close) < min_closes:
            return WARMUP_LABEL

        vol_reading = self._volatility_reading(close, np, pd)
        trend_reading = self._trend_reading(close, np, pd)

        if vol_reading is None or trend_reading is None:
            # A reading came back all-NaN despite enough rows (e.g. flat prices
            # making vol exactly zero is still a valid reading; None only on a
            # genuine warmup-shaped NaN). Treat as warmup rather than guess.
            return WARMUP_LABEL

        label = f"{vol_reading}_{trend_reading}"
        # Defensive: the composed label must be in the declared set. RAISE if a
        # future edit ever lets a reading drift out of the contract.
        if label not in self.regime_names():
            raise ValueError(
                f"Composed regime label {label!r} is not in the declared set "
                f"{self.regime_names()!r}; readings drifted out of contract."
            )
        return label

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _extract_close(self, snapshot, pd) -> "object":
        """Pull a single-symbol trailing close Series from an as_of snapshot.

        Accepts what the no-future source hands back and reduces it to one
        symbol's ``close`` prices indexed by timestamp, ascending. Tolerates:
        a canonical long OHLCV frame (with ``symbol`` and ``close`` columns), a
        single-symbol frame (``close`` column, no ``symbol``), or a bare close
        Series. Raises ``ValueError`` on anything else so a malformed source
        cannot silently produce a bogus label.
        """
        # Bare price Series already.
        if isinstance(snapshot, pd.Series):
            return snapshot.sort_index()

        if not isinstance(snapshot, pd.DataFrame):
            raise ValueError(
                "source.as_of(...) must return a pandas DataFrame or Series of "
                f"past-only bars; got {type(snapshot).__name__}."
            )

        if "close" not in snapshot.columns:
            raise ValueError(
                "Past-only snapshot has no 'close' column; cannot label a "
                f"price regime. Columns present: {list(snapshot.columns)}."
            )

        frame = snapshot
        if "symbol" in frame.columns:
            symbols = list(pd.unique(frame["symbol"]))
            if self._symbol is not None:
                if self._symbol not in symbols:
                    raise ValueError(
                        f"Configured symbol {self._symbol!r} not present in "
                        f"past-only snapshot symbols {symbols}."
                    )
                frame = frame[frame["symbol"] == self._symbol]
            elif len(symbols) == 1:
                frame = frame[frame["symbol"] == symbols[0]]
            else:
                raise ValueError(
                    "Past-only snapshot carries multiple symbols "
                    f"{symbols}; construct the labeler with symbol=... to say "
                    "which one to label."
                )

        return frame["close"].sort_index()

    def _volatility_reading(self, close, np, pd):
        """Return "calm" or "volatile" from a past-only vol series, or None.

        Computes trailing realized volatility on close-to-close log returns via
        ``features.indicators.realized_volatility``, then compares the latest
        (current) volatility against the TRAILING/EXPANDING MEDIAN of that same
        past-only vol series. The median is a statistic of vols dated at/<=
        ``as_of`` only - never a full-sample quantile - which is exactly the
        anti-leakage requirement.
        """
        from features.indicators import realized_volatility

        # Close-to-close log returns; first return is NaN (no prior close), which
        # the trailing realized-vol window will warm up past on its own.
        # NOTE: this labeler uses LOG returns; the feature builder
        # (features.feature_builder) uses SIMPLE returns for its realized-vol
        # feature. Both are point-in-time and correct, but their volatility
        # numbers use different return conventions and are not interchangeable.
        log_close = np.log(close.astype("float64"))
        returns = log_close.diff()

        vol_series = realized_volatility(returns, self._vol_window)
        vol_series = self._as_series(vol_series, returns.index, pd)

        # Only past-and-present vol observations exist here (returns came from a
        # past-only snapshot), so dropping NaNs leaves a strictly past-only set.
        vol_valid = vol_series.dropna()
        if len(vol_valid) == 0:
            return None

        current_vol = float(vol_valid.iloc[-1])
        # Trailing/expanding median up to and including now. This is the cutoff.
        # Using the full valid vol history (all at/<= as_of) is an expanding,
        # past-only statistic - NOT a full-sample one, because the series itself
        # contains no future bars.
        threshold = float(vol_valid.median())

        # Strictly-above is volatile; at/below the typical past level is calm.
        return "volatile" if current_vol > threshold else "calm"

    def _trend_reading(self, close, np, pd):
        """Return "trend_up" / "trend_down" / "range" from trailing SMA slope.

        Uses ``features.indicators.sma`` (trailing) and looks at the slope of the
        moving average over the last two available SMA points, expressed as a
        fraction of the SMA level so the dead band is scale-free. Returns None
        if fewer than two trailing SMA points exist (still warming up).
        """
        from features.indicators import sma

        sma_series = sma(close.astype("float64"), self._trend_window)
        sma_series = self._as_series(sma_series, close.index, pd)
        sma_valid = sma_series.dropna()
        if len(sma_valid) < 2:
            return None

        last = float(sma_valid.iloc[-1])
        prev = float(sma_valid.iloc[-2])
        if last == 0.0:
            # Degenerate (non-positive prices should not occur in canonical
            # data); treat as flat rather than divide by zero.
            return "range"

        slope_frac = (last - prev) / abs(last)
        if slope_frac > self._trend_dead_band:
            return "trend_up"
        if slope_frac < -self._trend_dead_band:
            return "trend_down"
        return "range"

    @staticmethod
    def _as_series(value, index, pd):
        """Normalize an indicator result to a Series aligned to ``index``.

        The Stage 2 indicator siblings return a trailing Series aligned to their
        input (the established pattern in ``data.downloader.average_dollar_volume``).
        This stays tolerant if an indicator instead returns a numpy array or a
        bare scalar, so the labeler does not over-couple to one return shape.
        """
        if isinstance(value, pd.Series):
            return value
        # numpy array / list aligned positionally to the input index.
        try:
            length = len(value)
        except TypeError:
            # Scalar reading (e.g. a single current value): place it at the last
            # index position so iloc[-1] / median behave sensibly.
            return pd.Series([float(value)], index=[index[-1]])
        if length == len(index):
            return pd.Series(value, index=index)
        # Length mismatch: align to the tail of the index (trailing convention).
        return pd.Series(value, index=index[-length:])
