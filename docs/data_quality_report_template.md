# Data Quality Report

What this is and why it matters: before any slice of market-price history is
allowed into an experiment, the platform inspects it for the quiet defects that
ruin a backtest without ever throwing an error - a trading day silently missing,
the same day counted twice, timestamps that are out of order or have lost their
timezone, data that simply stopped updating, a bar whose prices are impossible,
or an adjusted-price column that does not actually account for a stock split or
dividend. This report is the verdict on one frozen slice of data: which of those
checks it passed, which it failed, and exactly which rows caused the failure. The
rule is fail-closed - the data is usable ONLY when every check passes. A slice
that fails any check is not "mostly fine"; it is rejected until fixed or
re-sourced.

Where this connects: the checks live in `src/data/validation.py`
(`validate(frame, as_of=None) -> DataQualityReport`); the data slice being judged
is the canonical OHLCV frame produced by the source adapters in
`src/data/downloader.py`; and the resulting `data_hash` of an accepted snapshot is
what every experiment pins in its run metadata (charter section 3). If you are
resuming work: run `validate()` on the candidate frame, read `report.is_clean`,
and if it is False, walk the failed checks below in order.

How to read a result:

- `report.is_clean` is True only when every check passed.
- `report.checks` is the list of individual outcomes, each a `CheckResult` with
  `name`, `passed`, a one-line plain-English `detail`, and `offenders` (a
  per-symbol map of what went wrong; empty when the check passed).
- `report.failures` is just the checks that failed, for a quick scan.
- `report.rows` and `report.symbols` record how much data was inspected.
- `report.as_of` records the caller-supplied reference time used for the
  staleness check (or None if staleness was not evaluated).

A note on time: the staleness check needs a reference "now", and the platform
NEVER reads the wall clock for a logged judgment (charter section 3). So the
caller passes `as_of` in (an ISO-8601 UTC string or a pandas Timestamp). If you
do not pass `as_of`, the staleness check is skipped entirely and everything else
still runs.

---

## Check: timestamp_consistency

Plain English: is the time axis itself trustworthy? The day-stamps on the data
must be real datetimes named `timestamp`, must carry UTC timezone information (not
a bare clock that could mean any zone), must run strictly forward in time for each
symbol (no row landing before the one above it), and must never repeat a day for a
symbol.

What a failure means: every later calculation assumes a clean, ordered, UTC time
axis. A naive (timezone-less) index can silently shift a whole series by hours
when combined with another source. Out-of-order rows corrupt any trailing window.
A wrong index name breaks code that looks the axis up by name.

What to do: re-localize the index to UTC at ingestion (do not just relabel it -
confirm the underlying instants are correct), sort each symbol's rows ascending,
and confirm the index is named `timestamp`. If the source delivered a local-time
index, treat the conversion as a data-handling change and re-snapshot.

---

## Check: duplicate_timestamps

Plain English: does any symbol have more than one row for the same day? Each
symbol must have exactly one bar per trading day.

What a failure means: a duplicated day usually comes from a bad merge or a
double-append. It double-counts that day's return and volume and quietly biases
every metric computed downstream.

What to do: find the duplicated days in `offenders`, decide which row is correct
(they are sometimes identical, sometimes conflicting), drop the extras, and
re-snapshot. If the two rows disagree on price, do not guess - go back to the
source for that day.

---

## Check: missing_bars

Plain English: are there trading days where a bar should exist but does not? For
each symbol we compare the days we actually have against the business-day calendar
(Monday-Friday) spanning that symbol's first and last observed day, and flag any
weekday with no bar.

What a failure means: a gap is either a real data loss (the source dropped days)
or an exchange holiday that this simple Mon-Fri calendar does not know about. This
check is deliberately conservative: it never hides a gap, but it may over-report
one on a genuine market holiday. The `detail` and `offenders` name the count and
the first few missing dates so you can tell the two apart at a glance.

What to do: cross-check the flagged dates against the exchange holiday calendar.
If they are real holidays, the data is fine and you can accept the frame
(holidays are expected absences). If they are not holidays, the source lost data -
re-fetch the range, and if the source cannot supply it, the slice is unusable as
is.

---

## Check: ohlc_sanity

Plain English: is each single bar internally possible? Within one bar the low must
be the lowest value and the high the highest, so we require low <= open,
low <= close, open <= high, close <= high, and low <= high. Volume can never be
negative, and no price may be negative or non-finite (no NaN/inf).

What a failure means: a bar that breaks these rules is corrupt. A low above the
high, a negative price, or a NaN injects a fake gain, a fake loss, or an
impossible fill the moment a strategy touches it.

What to do: inspect the offending rows (`offenders` lists them per symbol). A
single bad bar is usually a source glitch - re-fetch that day. Widespread breakage
points at a parsing or column-mapping bug in the ingestion path; fix that before
re-snapshotting. Never "repair" a bad bar by clamping it silently; correct the
source value or drop the bar and record why.

---

## Check: stale_data

Plain English: did the data simply stop updating? Given the caller-supplied
reference time `as_of`, we check each symbol's most recent bar and flag any whose
newest day is more than the threshold (default 5 calendar days) behind `as_of`.
The 5-day default tolerates a normal weekend plus a holiday.

What a failure means: a strategy trading on stale data keeps acting on a price
that no longer moves, which looks like a frozen or falsely-stable signal. Staleness
is one of the most dangerous defects because nothing crashes - the numbers just
quietly stop being real.

What to do: confirm the symbol is still actively traded and that the fetch range
reached the present. Re-fetch to the current date. If the symbol was delisted or
halted, that is a real event - handle it explicitly (drop the symbol from the
universe for the affected period) rather than carrying a frozen last price forward.
Remember `as_of` must be passed in by the caller; if you did not pass it, this
check did not run.

---

## Check: split_dividend_consistency

Plain English: does the adjusted-close column actually account for stock splits
and dividends? The adjusted close is supposed to rewind the raw close for every
corporate action so a return series is continuous across those events. We verify
it the robust way: the ratio of adjusted close to raw close should only change
between consecutive days by the corporate-action factor recorded on the later day -
roughly the split factor on a split day, and `1 / (1 - dividend/prior_close)` on a
dividend day, and no change at all on an ordinary day. Days where the observed
change in that ratio disagrees with what the recorded split/dividend implies (beyond
a small tolerance) are flagged.

What a failure means: a wrong adjustment makes the backtest see a fake jump on the
split or dividend day - a 2-for-1 split looks like a 50% overnight loss, or a
dividend looks like a discontinuity - and that fake move can masquerade as alpha or
as a drawdown that never happened.

What to do: re-derive the adjusted close from the raw close and the recorded
split/dividend series (or re-fetch an adjusted series the source vouches for), then
re-snapshot. If the source's splits/dividends columns themselves look wrong, that is
a source-quality problem - see the source-switching rule below before swapping
vendors to "fix" it.

---

## The data-source-switching rule (charter section 6.4)

This is the most important discipline attached to this report, and it is easy to
violate by accident when a quality check fails.

When a quality check fails, the tempting fix is "just pull this symbol from a
different vendor." Do NOT silently do that mid-experiment. A number measured on one
vendor's data and a number measured on another's are NOT comparable - different
vendors adjust splits and dividends differently, stamp timestamps differently,
and handle halts and odd lots differently. Treating them as interchangeable is
leakage by another name (charter sections 6.4 and 8: "data source changed without
re-validation").

The platform enforces this in code: every snapshot records its `source`
(`DataSource` in `src/data/snapshot.py`), and `assert_same_source(a, b)` raises a
`CrossSourceComparisonError` the moment a comparison would span two sources. So:

- Fixing a data defect by switching the vendor for some-or-all symbols means you
  are now on a new source. That is a NEW data slice with a new `data_hash`, and any
  prior verdict on the old source does not carry over.
- Re-validate the strategy from scratch on the new source. Do not compare the new
  source's metric against the old source's metric to "confirm it still works" - the
  guard will (correctly) refuse that comparison.
- Record the source switch as what it is: a new experiment input, logged in the
  registry, spending budget like any other touch, never a quiet patch.

The short version: a failed quality check is fixed by correcting or re-fetching
the data on the SAME source where possible. Changing sources is allowed, but it
resets the evidence - it is never a free repair.
