"""Data-quality gate and trailing-volume helper for canonical OHLCV frames.

Plain English: bad data quietly ruins a backtest, so before any slice of price
history is allowed into an experiment it has to pass a battery of sanity checks.
Are there missing trading days where there should be bars? Are there two rows for
the same day? Are the timestamps in time order, timezone-aware, and unique? Is the
most recent bar so old that the data is stale? Are the prices internally sane
(low at or below open/close, both at or below high, volume not negative)? And is
the split/dividend adjustment consistent (does the adjusted-close column actually
track the raw close after accounting for splits and dividends)? This module runs
those checks, reports which passed and which failed (with the offending rows), and
refuses to call a frame clean unless every check passes. A frame that is not clean
must not be used, which keeps the platform fail-closed (charter section 8: "data
source changed without re-validation").

It also provides the trailing average-volume helper (``adv``), which measures how
much a symbol typically trades using ONLY past bars. It deliberately uses a
past-only rolling window (never a centered window) so a value at a given day can
never peek at volume from days that come after it - that would be look-ahead
leakage, forbidden by construction (charter section 6.2).

Canonical OHLCV frame (the shared Stage 1 contract every build agent conforms to):
a pandas DataFrame in LONG format with a timezone-aware UTC DatetimeIndex named
"timestamp", sorted ascending and unique per symbol, and columns in this exact
order: symbol (str), open, high, low, close, adj_close (float64), volume
(float64 - normalized so adjusted/fractional counts stay loss-free), dividends,
splits (float64). One row per trading day per symbol.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "DataValidationError",
    "CheckResult",
    "DataQualityReport",
    "INDEX_NAME",
    "CANONICAL_COLUMNS",
    "missing_bars",
    "duplicate_timestamps",
    "timestamp_consistency",
    "stale_data",
    "ohlc_sanity",
    "split_dividend_consistency",
    "validate",
    "adv",
]


# Canonical frame contract (shared across all Stage 1 build agents).
INDEX_NAME = "timestamp"
CANONICAL_COLUMNS = [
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


class DataValidationError(Exception):
    """Raised when a frame fails a mandatory data-quality check.

    A frame that fails validation must not be used by any experiment
    (fail-closed). Most call sites prefer the non-raising ``validate()`` which
    returns a report; this exception exists for callers that want a hard stop.
    """


@dataclass
class CheckResult:
    """Outcome of one individual data-quality check.

    Attributes:
        name: short identifier of the check (e.g. ``"missing_bars"``).
        passed: True when the check found no problems.
        detail: one-line plain-English summary of what was found.
        offenders: per-symbol counts or descriptions of offending rows, empty
            when the check passed. Keys are symbols (or ``"<frame>"`` for
            frame-wide checks); values are human-readable strings.
    """

    name: str
    passed: bool
    detail: str = ""
    offenders: dict[str, str] = field(default_factory=dict)


@dataclass
class DataQualityReport:
    """Aggregated result of validating one canonical OHLCV frame.

    Plain English: the verdict on a slice of data. It bundles every individual
    check's pass/fail plus a count of how many rows and symbols were inspected.
    The frame is usable only when ``is_clean`` is True (every check passed).

    Attributes:
        checks: each individual check's :class:`CheckResult`, in run order.
        rows: total number of rows inspected.
        symbols: the symbols inspected, sorted.
        as_of: the caller-supplied reference time used by the staleness check,
            ISO-8601 UTC string, or None when staleness was not evaluated.
    """

    checks: list[CheckResult] = field(default_factory=list)
    rows: int = 0
    symbols: list[str] = field(default_factory=list)
    as_of: str | None = None

    @property
    def is_clean(self) -> bool:
        """True only when every check passed (the frame is fit to use)."""
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        """The checks that failed, for quick reporting."""
        return [c for c in self.checks if not c.passed]

    def get(self, name: str) -> CheckResult:
        """Return the :class:`CheckResult` for a named check.

        Raises ``KeyError`` if no check with that name ran.
        """
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(f"no check named {name!r} in report")


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #


def _require_canonical_columns(frame: pd.DataFrame) -> None:
    """Confirm the frame carries the canonical columns; raise if not.

    Checks presence (not order) of every canonical column so the checks below
    can rely on them. Order is enforced by the snapshot writer, not here.
    """
    missing = [c for c in CANONICAL_COLUMNS if c not in frame.columns]
    if missing:
        raise DataValidationError(
            "frame is missing canonical columns: "
            + ", ".join(missing)
            + f" (expected {CANONICAL_COLUMNS})"
        )


def _symbols(frame: pd.DataFrame) -> list[str]:
    """Return the sorted unique symbols in the frame."""
    return sorted(map(str, pd.unique(frame["symbol"])))


def _per_symbol_index(frame: pd.DataFrame, symbol: str) -> pd.DatetimeIndex:
    """Return the timestamp index for one symbol's rows, in row order."""
    sub = frame[frame["symbol"] == symbol]
    return pd.DatetimeIndex(sub.index)


# --------------------------------------------------------------------------- #
# Individual checks (each returns a CheckResult; none mutate the frame)
# --------------------------------------------------------------------------- #


def missing_bars(frame: pd.DataFrame) -> CheckResult:
    """Flag trading days that are absent versus the expected weekday calendar.

    Plain English: for each symbol we expect one bar per trading day between its
    first and last observed day. We compare the observed days against the
    business-day calendar (Mon-Fri) spanning that symbol's range and report any
    business day with no bar. This is a calendar-gap heuristic: it does not know
    exchange holidays, so genuine holidays would show as gaps. That is the
    conservative direction - it never hides a gap, it may over-report one - and
    the report's plain-English detail names the count so a reviewer can judge
    whether the gaps are holidays or real data loss.

    Returns a passing result when no symbol has a missing expected weekday.
    """
    _require_canonical_columns(frame)
    offenders: dict[str, str] = {}
    for sym in _symbols(frame):
        idx = _per_symbol_index(frame, sym).normalize()
        if len(idx) == 0:
            continue
        expected = pd.bdate_range(idx.min(), idx.max(), tz=idx.tz)
        missing = expected.difference(idx)
        if len(missing) > 0:
            shown = ", ".join(d.date().isoformat() for d in missing[:5])
            more = "" if len(missing) <= 5 else f" (+{len(missing) - 5} more)"
            offenders[sym] = f"{len(missing)} missing weekday bar(s): {shown}{more}"
    passed = not offenders
    detail = (
        "no missing expected trading-day bars"
        if passed
        else f"{len(offenders)} symbol(s) with calendar gaps"
    )
    return CheckResult("missing_bars", passed, detail, offenders)


def duplicate_timestamps(frame: pd.DataFrame) -> CheckResult:
    """Flag any symbol with more than one row for the same timestamp.

    Plain English: each symbol must have exactly one bar per day. Two rows
    sharing a timestamp mean the data was double-counted or merged wrong, which
    silently distorts every downstream calculation. We report, per symbol, how
    many duplicate timestamps exist.

    Returns a passing result when every symbol's timestamps are unique.
    """
    _require_canonical_columns(frame)
    offenders: dict[str, str] = {}
    for sym in _symbols(frame):
        idx = _per_symbol_index(frame, sym)
        dup_mask = idx.duplicated(keep=False)
        if dup_mask.any():
            dups = sorted(set(idx[dup_mask]))
            shown = ", ".join(d.isoformat() for d in dups[:5])
            more = "" if len(dups) <= 5 else f" (+{len(dups) - 5} more)"
            offenders[sym] = f"{len(dups)} duplicated timestamp(s): {shown}{more}"
    passed = not offenders
    detail = (
        "no duplicate timestamps per symbol"
        if passed
        else f"{len(offenders)} symbol(s) with duplicate timestamps"
    )
    return CheckResult("duplicate_timestamps", passed, detail, offenders)


def timestamp_consistency(frame: pd.DataFrame) -> CheckResult:
    """Confirm the index is timezone-aware UTC, named, sorted, and unique.

    Plain English: the time axis itself must be trustworthy. We require the
    index to be a real datetime index named "timestamp", carrying UTC timezone
    info (not a naive clock that could mean anything), strictly increasing per
    symbol (no out-of-order rows), and with no repeated days per symbol. Any of
    these failing means later code that assumes a clean, ordered, UTC time axis
    would quietly misbehave.

    Returns a passing result only when all of those hold.
    """
    _require_canonical_columns(frame)
    offenders: dict[str, str] = {}

    idx = frame.index
    if not isinstance(idx, pd.DatetimeIndex):
        offenders["<frame>"] = f"index is not a DatetimeIndex (got {type(idx).__name__})"
        return CheckResult(
            "timestamp_consistency", False, "index is not a datetime index", offenders
        )

    if idx.name != INDEX_NAME:
        offenders["<frame:name>"] = f"index name is {idx.name!r}, expected {INDEX_NAME!r}"

    if idx.tz is None:
        offenders["<frame:tz>"] = "index is timezone-naive; UTC tz-awareness required"
    elif str(idx.tz) not in ("UTC", "utc"):
        offenders["<frame:tz>"] = f"index tz is {idx.tz!r}, expected UTC"

    # Per-symbol monotonic + unique.
    for sym in _symbols(frame):
        sidx = _per_symbol_index(frame, sym)
        if not sidx.is_monotonic_increasing:
            offenders[f"{sym}:order"] = "timestamps not strictly ascending"
        if sidx.has_duplicates:
            offenders[f"{sym}:unique"] = "timestamps not unique"

    passed = not offenders
    detail = (
        "index is tz-aware UTC, named, sorted ascending, unique per symbol"
        if passed
        else f"{len(offenders)} timestamp-axis problem(s)"
    )
    return CheckResult("timestamp_consistency", passed, detail, offenders)


def stale_data(frame: pd.DataFrame, as_of: str | pd.Timestamp, max_age_days: int = 5) -> CheckResult:
    """Flag a symbol whose most recent bar is older than a freshness threshold.

    Plain English: data that stops updating is dangerous - a strategy keeps
    trading on a price that no longer moves. Given a reference time the CALLER
    supplies (``as_of``; never the wall clock), we check each symbol's last bar
    and flag any whose newest day is more than ``max_age_days`` calendar days
    behind ``as_of``. The threshold defaults to 5 days so a normal weekend plus a
    holiday does not trip it.

    Returns a passing result when every symbol's last bar is fresh enough.
    """
    _require_canonical_columns(frame)
    ref = pd.Timestamp(as_of)
    if ref.tz is None:
        ref = ref.tz_localize("UTC")
    else:
        ref = ref.tz_convert("UTC")

    offenders: dict[str, str] = {}
    for sym in _symbols(frame):
        idx = _per_symbol_index(frame, sym)
        if len(idx) == 0:
            continue
        last = idx.max()
        age = ref - last
        if age > pd.Timedelta(days=max_age_days):
            offenders[sym] = (
                f"last bar {last.date().isoformat()} is {age.days} day(s) before "
                f"as_of {ref.date().isoformat()} (threshold {max_age_days})"
            )
    passed = not offenders
    detail = (
        f"all symbols fresh within {max_age_days} day(s) of as_of"
        if passed
        else f"{len(offenders)} stale symbol(s)"
    )
    return CheckResult("stale_data", passed, detail, offenders)


def ohlc_sanity(frame: pd.DataFrame) -> CheckResult:
    """Flag rows whose prices or volume are internally impossible.

    Plain English: within a single bar the low must be the lowest and the high
    the highest, so we require low <= open, low <= close, open <= high,
    close <= high, and low <= high. Volume can never be negative. Prices must be
    finite and non-negative. A row breaking any of these is corrupt data that
    would inject fake gains, fake losses, or impossible fills downstream.

    Returns a passing result when every row is internally sane.
    """
    _require_canonical_columns(frame)
    o, h, low, c = frame["open"], frame["high"], frame["low"], frame["close"]
    vol = frame["volume"]

    price_cols = {"open": o, "high": h, "low": low, "close": c, "adj_close": frame["adj_close"]}
    bad = pd.Series(False, index=frame.index)
    reasons: dict[str, pd.Series] = {}

    for nm, col in price_cols.items():
        nonfinite = ~np.isfinite(col.to_numpy(dtype="float64", na_value=np.nan))
        negative = col < 0
        reasons[f"{nm}_nonfinite"] = pd.Series(nonfinite, index=frame.index)
        reasons[f"{nm}_negative"] = negative
        bad = bad | reasons[f"{nm}_nonfinite"] | negative

    rule_low_open = low > o
    rule_low_close = low > c
    rule_open_high = o > h
    rule_close_high = c > h
    rule_low_high = low > h
    rule_vol_neg = vol < 0

    for nm, rule in {
        "low>open": rule_low_open,
        "low>close": rule_low_close,
        "open>high": rule_open_high,
        "close>high": rule_close_high,
        "low>high": rule_low_high,
        "volume<0": rule_vol_neg,
    }.items():
        reasons[nm] = rule
        bad = bad | rule

    offenders: dict[str, str] = {}
    if bad.any():
        bad_rows = frame[bad]
        for sym in sorted(map(str, pd.unique(bad_rows["symbol"]))):
            sym_bad = bad_rows[bad_rows["symbol"] == sym]
            tss = ", ".join(t.date().isoformat() for t in pd.DatetimeIndex(sym_bad.index)[:5])
            more = "" if len(sym_bad) <= 5 else f" (+{len(sym_bad) - 5} more)"
            offenders[sym] = f"{len(sym_bad)} bad row(s): {tss}{more}"
    passed = not offenders
    detail = (
        "all rows satisfy low<=open/close<=high and non-negative volume/prices"
        if passed
        else f"{len(offenders)} symbol(s) with impossible OHLC/volume rows"
    )
    return CheckResult("ohlc_sanity", passed, detail, offenders)


def split_dividend_consistency(
    frame: pd.DataFrame, tolerance: float = 1e-6
) -> CheckResult:
    """Confirm the adjusted close tracks the raw close given splits/dividends.

    Plain English: the adjusted-close column is supposed to be the raw close
    rewound for every split and dividend so a return series is continuous across
    those events. If that adjustment is wrong, a backtest sees a fake jump on the
    split/dividend day. We verify it the robust way: the ratio adj_close/close
    should only ever change between consecutive days by the corporate-action
    factor on the later day. Concretely, on a day with a 2-for-1 split (splits =
    2.0) the close roughly halves but adj_close stays continuous, so the ratio
    adj_close/close should roughly double; on a day with a dividend the
    adjustment factor is (1 - dividend/prev_close). On a plain day with no action
    the ratio should not move at all. We walk consecutive bars per symbol, predict
    the expected ratio change from that day's splits/dividends, and flag days where
    the observed change deviates beyond ``tolerance`` (relative).

    Returns a passing result when every symbol's adjustment is consistent.
    """
    _require_canonical_columns(frame)
    offenders: dict[str, str] = {}

    for sym in _symbols(frame):
        sub = frame[frame["symbol"] == sym].sort_index()
        if len(sub) < 2:
            continue
        close = sub["close"].to_numpy(dtype="float64")
        adj = sub["adj_close"].to_numpy(dtype="float64")
        splits = sub["splits"].to_numpy(dtype="float64")
        divs = sub["dividends"].to_numpy(dtype="float64")
        ts = pd.DatetimeIndex(sub.index)

        # Per-day ratio of adjusted to raw close.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(close != 0.0, adj / close, np.nan)

        bad_days: list[pd.Timestamp] = []
        for i in range(1, len(sub)):
            prev_close = close[i - 1]
            if not np.isfinite(ratio[i]) or not np.isfinite(ratio[i - 1]) or ratio[i - 1] == 0.0:
                continue
            # Split factor: a split of s means raw close divides by ~s while the
            # adjusted series stays continuous, so the adj/close ratio scales by s.
            split_factor = splits[i] if splits[i] not in (0.0, np.nan) else 1.0
            if split_factor == 0.0:
                split_factor = 1.0
            # Dividend factor applied on the ex-day relative to the prior close.
            if prev_close > 0.0 and np.isfinite(divs[i]) and divs[i] != 0.0:
                div_factor = 1.0 / (1.0 - divs[i] / prev_close)
            else:
                div_factor = 1.0
            expected_change = split_factor * div_factor
            observed_change = ratio[i] / ratio[i - 1]
            if abs(observed_change - expected_change) > tolerance * max(1.0, abs(expected_change)):
                bad_days.append(ts[i])

        if bad_days:
            shown = ", ".join(d.date().isoformat() for d in bad_days[:5])
            more = "" if len(bad_days) <= 5 else f" (+{len(bad_days) - 5} more)"
            offenders[sym] = f"{len(bad_days)} inconsistent adjustment day(s): {shown}{more}"

    passed = not offenders
    detail = (
        "adjusted close is consistent with close given splits/dividends"
        if passed
        else f"{len(offenders)} symbol(s) with inconsistent split/dividend adjustment"
    )
    return CheckResult("split_dividend_consistency", passed, detail, offenders)


# --------------------------------------------------------------------------- #
# Aggregator
# --------------------------------------------------------------------------- #


def validate(
    frame: pd.DataFrame,
    as_of: str | pd.Timestamp | None = None,
    *,
    stale_max_age_days: int = 5,
    adjustment_tolerance: float = 1e-6,
) -> DataQualityReport:
    """Run every data-quality check over a canonical frame and bundle the result.

    Plain English: this is the one call a caller makes to ask "is this slice of
    data fit to use?". It runs the time-axis, duplicate, gap, OHLC-sanity, and
    split/dividend checks always, and the staleness check only when the caller
    supplies a reference time (``as_of``). The returned report says which checks
    passed, which failed, and which rows offended; ``report.is_clean`` is True
    only when every check passed. Staleness needs a caller-supplied ``as_of`` (an
    ISO-8601 UTC string or pandas Timestamp) because the platform never reads the
    wall clock for a logged judgment (charter section 3).

    The frame is not mutated. ``as_of`` is recorded on the report for audit.
    """
    _require_canonical_columns(frame)
    checks: list[CheckResult] = [
        timestamp_consistency(frame),
        duplicate_timestamps(frame),
        missing_bars(frame),
        ohlc_sanity(frame),
        split_dividend_consistency(frame, tolerance=adjustment_tolerance),
    ]
    as_of_str: str | None = None
    if as_of is not None:
        checks.append(stale_data(frame, as_of, max_age_days=stale_max_age_days))
        as_of_str = str(as_of)

    return DataQualityReport(
        checks=checks,
        rows=int(len(frame)),
        symbols=_symbols(frame),
        as_of=as_of_str,
    )


# --------------------------------------------------------------------------- #
# Average daily volume (point-in-time, past-only)
# --------------------------------------------------------------------------- #


def adv(frame: pd.DataFrame, window: int = 20, *, centered: bool = False) -> pd.Series:
    """Trailing average traded volume per symbol, using ONLY past bars.

    Plain English: a measure of how much a symbol typically trades, used later to
    judge whether a strategy's orders are small enough to actually fill. It is the
    average of the trailing ``window`` trading days' volume, computed per symbol.
    Crucially it is point-in-time and past-only: the value on a given day depends
    only on that day and the days before it, never on any later day. A centered
    window (which would average days on both sides and so peek into the future) is
    forbidden by construction - asking for one raises, because that would be
    look-ahead leakage (charter section 6.2).

    The returned series is indexed exactly like the input frame (same row order),
    so it aligns row-for-row with the canonical long-format frame. The first
    ``window - 1`` rows of each symbol are NaN: it is all-or-nothing (the rolling
    minimum-periods equals the full window), so a value is produced only once a
    complete trailing window exists - never a partial, warmup-period average.

    Args:
        frame: canonical long-format OHLCV frame.
        window: number of trailing trading days to average (default 20).
        centered: must be False. Present only to make the no-future contract
            explicit; passing True raises.

    Returns:
        A float64 ``pd.Series`` named ``"adv"`` aligned to ``frame.index``.
    """
    _require_canonical_columns(frame)
    # Raise (not assert): a bare assert is stripped under `python -O`, which would
    # silently remove the single most important look-ahead guardrail. This must
    # hold in optimized bytecode too (charter section 6.2).
    if centered:
        raise ValueError(
            "adv() forbids centered windows: a centered average peeks at future "
            "volume, which is look-ahead leakage (charter section 6.2)."
        )
    if window < 1:
        raise ValueError(f"adv window must be >= 1, got {window}")

    # Assign by integer position, not index label: the long frame repeats each
    # timestamp once per symbol, so label-based assignment would be ambiguous.
    values = np.full(len(frame), np.nan, dtype="float64")
    symbol_arr = frame["symbol"].to_numpy()
    positions = np.arange(len(frame))
    for sym in _symbols(frame):
        mask = symbol_arr == sym
        sym_pos = positions[mask]
        sub = frame.iloc[sym_pos]
        # Rows for a symbol must already be in ascending time order (the
        # canonical contract). Sort defensively so the trailing window is
        # genuinely past-only even if the caller passed an unsorted frame, then
        # map results back to the original row positions.
        order = np.argsort(pd.DatetimeIndex(sub.index).to_numpy(), kind="stable")
        ordered_pos = sym_pos[order]
        rolled = (
            pd.Series(sub["volume"].to_numpy(dtype="float64")[order])
            .rolling(window=window, min_periods=window, center=False)
            .mean()
            .to_numpy()
        )
        values[ordered_pos] = rolled
    return pd.Series(values, index=frame.index, dtype="float64", name="adv")
