"""Locked holdout split: the platform's one sacred slice of unseen data.

Plain English: the holdout is the final exam a strategy must pass on data it has
never been tuned on. This module draws the line that separates "data you may
research and optimize on" from "data reserved for the final exam", LOCKS that line
in place, and FINGERPRINTS it so a reviewer can prove the boundary was fixed
before any result was ever seen. Everything strictly BEFORE the line is research
data; everything AT OR AFTER the line is the holdout.

Two properties make this honest and load-bearing:

  1. The boundary is a fixed CALENDAR DATE (an as-of cutoff timestamp), and its
     fingerprint is a pure function of the LOCKING RULE -- the cutoff date plus the
     fraction and rule name. It is recomputable with zero backtests, it does NOT
     change when the price VALUES change, and it does NOT change when the calendar
     is EXTENDED with later bars. The line stays put; only the data around it
     grows.

  2. The holdout ACCRUES. As the calendar extends, more bars fall past the locked
     boundary into the holdout, but the boundary itself never moves. So the same
     locked split applied to a longer calendar yields strictly MORE holdout bars
     while the cutoff and fingerprint are unchanged.

This module is PURE DATA. It never runs a backtest, never touches the error
budget, never writes to the registry. It only draws and fingerprints the line.
Spending budget on a peek and logging the touch live in the holdout-touch engine
that imports this one.

Guards RAISE ``ValueError`` (never a bare ``assert``, which ``python -O`` strips,
and the suite is gated under ``-O``). Timestamps are treated as opaque ordered
values and serialized via their ISO-8601 string form, exactly like Stage 7's
frozen window plan.

Stdlib + numpy/pandas plus ``core.repro.config_hash``. No scipy, no engine, no
registry.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from core.repro import config_hash

__all__ = [
    "HoldoutSplit",
    "lock_holdout",
    "split_research_holdout",
    "extend_calendar",
    "verify_split_fingerprint",
]

# The default and only locking rule shipped here: the cutoff is chosen so that a
# trailing ``holdout_fraction`` of the calendar's bars fall at or after it.
TRAILING_FRACTION_RULE = "trailing_fraction"


@dataclass(frozen=True)
class HoldoutSplit:
    """The locked, fingerprinted holdout boundary (frozen, JSON-safe via to_dict).

    Plain English: this is the line in the calendar that was locked before any
    result was seen. ``as_of_cutoff`` is the boundary date itself; bars strictly
    before it are research, bars at or after it are the sacred holdout. ``rule``
    and ``holdout_fraction`` record HOW the line was chosen, and ``fingerprint`` is
    a short stable hash of exactly those three facts -- the cutoff, the rule, and
    the fraction -- so a reviewer can recompute it with zero backtests and confirm
    the boundary never moved.

    The fingerprint deliberately depends ONLY on (rule, cutoff, fraction). It does
    NOT depend on the data values and it does NOT depend on how many bars exist on
    either side, so extending the calendar with later bars leaves it unchanged.

    Fields:
        as_of_cutoff: ISO-8601 timestamp string of the boundary bar. Research is
            ``timestamp < as_of_cutoff``; holdout is ``timestamp >= as_of_cutoff``.
        holdout_fraction: the trailing fraction of bars targeted for the holdout
            when the line was locked, or ``None`` for a rule that does not use one.
        rule: the name of the locking rule (e.g. ``"trailing_fraction"``).
        fingerprint: 12-hex ``config_hash`` over ``{rule, cutoff, fraction}``.
    """

    as_of_cutoff: str
    holdout_fraction: float | None
    rule: str
    fingerprint: str

    def to_dict(self) -> dict:
        """Return a plain-strings/floats dict that ``json.dumps`` round-trips.

        ``holdout_fraction`` may be ``None`` (rules that do not use a fraction);
        JSON encodes that as ``null``. Everything else is a built-in str/float.
        """
        return {
            "as_of_cutoff": str(self.as_of_cutoff),
            "holdout_fraction": (
                None if self.holdout_fraction is None else float(self.holdout_fraction)
            ),
            "rule": str(self.rule),
            "fingerprint": str(self.fingerprint),
        }


def _to_iso(timestamp: object) -> str:
    """Return a stable ISO-8601 string for a timestamp without assuming pandas.

    Accepts anything with an ``isoformat()`` method (``datetime``,
    ``pandas.Timestamp``, etc.) and falls back to ``str()`` for plain strings or
    other ordered, stringifiable values, mirroring Stage 7's window plan so the
    fingerprint canonicalization is identical.
    """
    iso = getattr(timestamp, "isoformat", None)
    if callable(iso):
        return str(iso())
    return str(timestamp)


def _sorted_unique_timestamps(data_or_timestamps: object) -> list[object]:
    """Pull the sorted, unique bar calendar from a frame or a timestamp sequence.

    Plain English: whether the caller hands us a full canonical price table or
    just a bare list of bar dates, we reduce it to the one thing the boundary
    cares about -- the ascending list of distinct trading-day timestamps. A
    canonical OHLCV frame keeps timestamps in its index (named ``timestamp``); a
    bare sequence is taken as-is. Either way we de-duplicate (a multi-symbol frame
    repeats each day per symbol) and sort ascending.

    Raises ``ValueError`` on an empty or degenerate calendar.
    """
    if isinstance(data_or_timestamps, pd.DataFrame):
        index = data_or_timestamps.index
        values = list(index)
    elif isinstance(data_or_timestamps, pd.Series):
        values = list(data_or_timestamps)
    elif isinstance(data_or_timestamps, pd.DatetimeIndex):
        values = list(data_or_timestamps)
    elif isinstance(data_or_timestamps, Sequence) and not isinstance(
        data_or_timestamps, (str, bytes)
    ):
        values = list(data_or_timestamps)
    else:
        raise ValueError(
            "lock_holdout expects a canonical OHLCV DataFrame or a sequence of "
            f"timestamps; got {type(data_or_timestamps).__name__}."
        )

    if not values:
        raise ValueError("Cannot lock a holdout on an empty calendar (no bars).")

    # De-duplicate on the ISO string (a multi-symbol frame repeats each day per
    # symbol) and sort ascending. Sorting the unique ISO strings gives the same
    # chronological order as the timestamps because ISO-8601 sorts lexically.
    by_iso: dict[str, object] = {}
    for ts in values:
        by_iso.setdefault(_to_iso(ts), ts)
    sorted_isos = sorted(by_iso.keys())
    return [by_iso[iso] for iso in sorted_isos]


def lock_holdout(
    data_or_timestamps: object,
    *,
    holdout_fraction: float = 0.2,
    min_research_bars: int = 2,
    min_holdout_bars: int = 2,
    rule: str = TRAILING_FRACTION_RULE,
) -> HoldoutSplit:
    """Lock and fingerprint the sacred boundary from the calendar alone.

    Plain English: from the sorted, distinct bar dates, pick the cutoff date so
    that roughly ``holdout_fraction`` of the bars fall AT OR AFTER it (the trailing
    slice becomes the holdout), then freeze that line and hash it. The hash covers
    only the rule, the cutoff date, and the fraction -- nothing about the data
    values or the bar counts -- so it is the freeze-before-results proof the
    holdout discipline demands.

    The cutoff index is ``floor(n * (1 - holdout_fraction))`` into the sorted
    unique calendar of ``n`` bars; the bar at that position is the boundary, so
    bars before it (``n - holdout_count`` of them) are research and bars from it
    onward (``holdout_count = n - cutoff_idx``) are the holdout.

    Args:
        data_or_timestamps: a canonical OHLCV frame (timestamps in the index) or a
            bare sequence of bar timestamps.
        holdout_fraction: target trailing fraction reserved for the holdout, in
            the open interval (0, 1). Default 0.2.
        min_research_bars: minimum bars that must land strictly before the cutoff.
        min_holdout_bars: minimum bars that must land at or after the cutoff.
        rule: the locking-rule name recorded and fingerprinted.

    Returns:
        A ``HoldoutSplit`` carrying the cutoff ISO string, the fraction, the rule,
        and the 12-hex fingerprint.

    Raises:
        ValueError: if ``holdout_fraction`` is not in (0, 1); if the calendar is
            empty or degenerate; or if fewer than ``min_research_bars`` land before
            the cutoff or fewer than ``min_holdout_bars`` land at/after it.
    """
    if not isinstance(holdout_fraction, (int, float)) or isinstance(
        holdout_fraction, bool
    ):
        raise ValueError(
            f"holdout_fraction must be a real number, got {type(holdout_fraction).__name__}"
        )
    if not (0.0 < float(holdout_fraction) < 1.0):
        raise ValueError(
            f"holdout_fraction must be in the open interval (0, 1), got {holdout_fraction}"
        )

    timestamps = _sorted_unique_timestamps(data_or_timestamps)
    n = len(timestamps)

    # Cutoff position: floor(n * (1 - fraction)). The bar AT this index is the
    # first holdout bar, so holdout_count = n - cutoff_idx ~= n * fraction.
    cutoff_idx = int(n * (1.0 - float(holdout_fraction)))
    # Clamp so a tiny calendar still produces at least one bar on each side; the
    # min-bar guards below are the real, configurable acceptance check.
    if cutoff_idx <= 0:
        cutoff_idx = 1
    if cutoff_idx >= n:
        cutoff_idx = n - 1

    research_count = cutoff_idx
    holdout_count = n - cutoff_idx

    if research_count < min_research_bars:
        raise ValueError(
            f"too few research bars: cutoff leaves {research_count} bars before it, "
            f"need at least min_research_bars={min_research_bars} "
            f"(calendar has {n} bars, holdout_fraction={holdout_fraction})"
        )
    if holdout_count < min_holdout_bars:
        raise ValueError(
            f"too few holdout bars: cutoff leaves {holdout_count} bars at/after it, "
            f"need at least min_holdout_bars={min_holdout_bars} "
            f"(calendar has {n} bars, holdout_fraction={holdout_fraction})"
        )

    cutoff_iso = _to_iso(timestamps[cutoff_idx])
    fingerprint = _fingerprint(rule, cutoff_iso, float(holdout_fraction))

    return HoldoutSplit(
        as_of_cutoff=cutoff_iso,
        holdout_fraction=float(holdout_fraction),
        rule=rule,
        fingerprint=fingerprint,
    )


def _fingerprint(rule: str, cutoff_iso: str, fraction: float | None) -> str:
    """Hash the LOCKING RULE only: {rule, cutoff, fraction}. Pure, recomputable.

    Plain English: the fingerprint is a short stable hash of the three facts that
    define the line -- the rule name, the cutoff date, and the fraction. It is
    computed with zero backtests and is deliberately blind to the data values and
    the bar counts, so changing the prices or extending the calendar leaves it
    identical while changing the fraction (a different rule) changes it. Uses the
    same canonicalization as Stage 7: sorted keys, separator-tight, UTF-8 JSON.
    """
    payload = {
        "rule": str(rule),
        "cutoff": str(cutoff_iso),
        "fraction": None if fraction is None else float(fraction),
    }
    # config_hash applies the canonical json.dumps(sort_keys=True,
    # separators=(',',':'), ensure_ascii=False) internally; pass the dict so the
    # canonicalization matches freeze_window_plan exactly.
    return config_hash(payload)


def verify_split_fingerprint(split: HoldoutSplit) -> None:
    """Raise if a split's stored fingerprint does not match its own rule/cutoff/fraction.

    Plain English: the fingerprint is supposed to be a recomputable hash of exactly
    the boundary that was locked. This re-derives it from the split's own three
    facts and refuses any split whose stored fingerprint disagrees -- so a
    hand-forged split that claims one boundary while carrying a fingerprint for a
    different one is caught at the door, not left for a downstream reviewer. The
    holdout touch engine calls this before logging a peek, making the recorded
    boundary tamper-evident.

    Raises:
        ValueError: if ``split.fingerprint`` differs from the hash recomputed over
            ``(split.rule, split.as_of_cutoff, split.holdout_fraction)``.
    """
    expected = _fingerprint(split.rule, split.as_of_cutoff, split.holdout_fraction)
    if split.fingerprint != expected:
        raise ValueError(
            "holdout split fingerprint does not match its own rule/cutoff/fraction "
            f"(stored {split.fingerprint!r}, recomputed {expected!r}); the locked "
            "boundary may have been tampered with and the touch is refused."
        )


def fingerprint_payload(split: HoldoutSplit) -> str:
    """Return the exact canonical JSON string the fingerprint hashes over.

    Plain English: this is the human-inspectable form of what the fingerprint
    commits to -- only the rule, the cutoff date, and the fraction. Provided so a
    reviewer can see, byte for byte, that the data values were never part of the
    locked line.
    """
    payload = {
        "rule": str(split.rule),
        "cutoff": str(split.as_of_cutoff),
        "fraction": (
            None if split.holdout_fraction is None else float(split.holdout_fraction)
        ),
    }
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def split_research_holdout(
    data: pd.DataFrame,
    split: HoldoutSplit,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cut a canonical frame at the locked line: (research_before, holdout_atafter).

    Plain English: split the price table into the part research is allowed to see
    (everything strictly BEFORE the locked cutoff date) and the sacred holdout
    (everything AT OR AFTER it). The two halves are DISJOINT (no shared bar) and
    EXHAUSTIVE (together they are every row of the input), so research can never
    accidentally see a holdout bar.

    Args:
        data: a canonical OHLCV frame with the timestamps in its index.
        split: the locked ``HoldoutSplit`` whose ``as_of_cutoff`` is the boundary.

    Returns:
        ``(research_df, holdout_df)`` -- rows with ``timestamp < cutoff`` and rows
        with ``timestamp >= cutoff`` respectively, each a copy, index order
        preserved.

    Raises:
        ValueError: if ``data`` is not a frame with a ``DatetimeIndex``, or if the
            data does not straddle the cutoff (one side would be empty). A holdout
            you cannot split into two non-empty halves is not a usable test.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError(
            f"split_research_holdout expects a DataFrame, got {type(data).__name__}"
        )
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError(
            "split_research_holdout requires a canonical frame with a DatetimeIndex "
            f"named 'timestamp'; got index type {type(data.index).__name__}."
        )

    # Compare timestamps in their tz-aware form. The cutoff was serialized from a
    # tz-aware UTC index, so parse it back to a tz-aware Timestamp for an honest
    # comparison against the index.
    cutoff = pd.Timestamp(split.as_of_cutoff)
    if cutoff.tzinfo is None and data.index.tz is not None:
        cutoff = cutoff.tz_localize(data.index.tz)
    elif cutoff.tzinfo is not None and data.index.tz is not None:
        cutoff = cutoff.tz_convert(data.index.tz)

    research_mask = data.index < cutoff
    holdout_mask = ~research_mask  # timestamp >= cutoff; disjoint + exhaustive

    research_df = data[research_mask].copy()
    holdout_df = data[holdout_mask].copy()

    if len(research_df) == 0:
        raise ValueError(
            f"data does not straddle the cutoff: no bars strictly before {split.as_of_cutoff}; "
            "research slice would be empty."
        )
    if len(holdout_df) == 0:
        raise ValueError(
            f"data does not straddle the cutoff: no bars at/after {split.as_of_cutoff}; "
            "holdout slice would be empty."
        )

    return research_df, holdout_df


def extend_calendar(
    data: pd.DataFrame,
    *,
    extra_bars: int = 5,
    seed: int = 0,
    annual_drift: float = 0.05,
    annual_vol: float = 0.20,
) -> pd.DataFrame:
    """Append later synthetic bars to a canonical frame to demonstrate ACCRUAL.

    Plain English: simulate time passing. Take a canonical price table and tack on
    ``extra_bars`` more trading days after its last bar, for every symbol it
    already contains, using the deterministic synthetic generator. This is the
    helper the tests use to prove the accrual property: with the SAME locked line,
    a longer calendar drops MORE bars into the holdout while the cutoff and
    fingerprint never move.

    The appended bars are deterministic given ``(seed, symbols, dates)``; this
    helper never touches the network. It is a test/demonstration convenience, not
    part of the locking discipline.

    Args:
        data: a canonical OHLCV frame to extend.
        extra_bars: how many additional trading days to append after the last bar.
        seed: synthetic generator seed for the appended bars.
        annual_drift: drift for the appended synthetic walk.
        annual_vol: volatility for the appended synthetic walk.

    Returns:
        A NEW canonical frame containing the original rows plus the appended ones,
        sorted and de-duplicated by ``(symbol, timestamp)``.

    Raises:
        ValueError: if ``data`` is empty, lacks a ``DatetimeIndex``, or
            ``extra_bars < 1``.
    """
    # Imported here, not at module top, so the locking discipline itself carries
    # no dependency on the data adapter -- this helper is the only consumer.
    from data.downloader import SyntheticAdapter, to_canonical_frame

    if not isinstance(data, pd.DataFrame) or len(data) == 0:
        raise ValueError("extend_calendar requires a non-empty canonical frame.")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError(
            "extend_calendar requires a canonical frame with a DatetimeIndex."
        )
    if extra_bars < 1:
        raise ValueError(f"extra_bars must be >= 1, got {extra_bars}")

    symbols = sorted(data["symbol"].astype(str).unique().tolist())
    last_ts = data.index.max()

    # Generate a window that starts the next business day after the last bar and
    # is long enough to yield at least ``extra_bars`` new trading days, then keep
    # only the first ``extra_bars`` of them.
    start = (last_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    # Calendar days needed to cover ``extra_bars`` business days, with slack for
    # weekends/edges.
    end = (last_ts + pd.Timedelta(days=extra_bars * 2 + 10)).strftime("%Y-%m-%d")

    adapter = SyntheticAdapter(
        seed=seed, annual_drift=annual_drift, annual_vol=annual_vol
    )
    tail = adapter.fetch(symbols, start=start, end=end)
    tail = tail[tail.index > last_ts]

    # Keep only the first ``extra_bars`` new trading days across the union of dates.
    new_days = sorted(tail.index.unique())[:extra_bars]
    tail = tail[tail.index.isin(new_days)]

    combined = pd.concat([data, tail], axis=0)
    return to_canonical_frame(combined)
