# ATRP v3.0 - End-to-End Data Flow

## What this document is, in plain English

This is the assembly line. It traces a single trading idea from the moment raw
market data enters the building all the way to a final GO or NO-GO verdict, one
station at a time. Each station does one job and hands its output to the next.
The whole line is built so that an idea can only move forward by surviving each
station's test; the honest default at every step is rejection.

A non-technical reader should come away understanding the order of operations and
why it matters: we pin the exact data first, we forbid peeking at the future, we
simulate trading realistically (with costs), we re-test out-of-sample, we
actively try to prove the idea is fooling us, we discount the result for how many
ideas we tried, we check it does not depend on one lucky trade, and only at the
very end do we touch the data we deliberately held back. Touching that held-back
data costs us from a fixed budget, so we cannot keep peeking.

After this plain-English framing, the doc uses code shorthand (package paths,
class and field names). The single source of truth for the contracts referenced
here is `docs/foundation_charter.md`; the registry's full schema and API live in
`docs/global_trial_registry.md`, the freeze-and-hash rules in
`docs/config_contracts.md`, the gate conditions in `docs/stage_gates.md`, and the
module interfaces in `docs/module_interfaces.md`. This data-flow doc must not
contradict those.

Why this doc exists: so anyone can see the full pipeline and understand where any
given module fits, what runs today versus later, and where the shared logbook and
the error budget are touched. What it governs: the ordering and responsibilities
of the pipeline stages, plus the existence markers. Where to resume: this is a
Stage 0 (foundation) document; the next concrete action is in the final section.

---

## How to read the stage markers

Each stage below is tagged with one of three existence markers, consistent with
the foundation altitude rule in `docs/architecture.md`:

- `[REAL CODE NOW]` - authored and tested in this foundation stage.
- `[INTERFACE NOW]` - the types and abstract base classes exist now; the full
  implementation arrives in that stage.
- `[DOCUMENTED NOW]` - only the contract docstring and any disabled/off guardrail
  exist now; the behavior is specified in `docs/module_interfaces.md` and built
  when its stage arrives.

Two cross-cutting concerns are touched throughout the line and are called out at
each relevant stage: the shared logbook (`src/registry/`) and the family-wise
error budget (`src/registry/error_budget.py`).

---

## The pipeline, station by station

### Stage A - Ingest raw market data  [INTERFACE NOW]

What happens: historical bars are fetched from a single named source (for example
Yahoo, Alpaca, Polygon, or Databento) for a chosen symbol universe and date
range. Only one source feeds any given experiment, and metrics are never compared
across two sources - switching sources requires full re-validation on the new
source.

Code surface: `src/data/`. The source guard is an enum
(`DataSource: YAHOO, ALPACA, POLYGON, DATABENTO`) plus a check
(`assert_same_source(a, b)`) that raises if a comparison spans two sources.

Registry / budget touch: none yet; the source name is captured for the run
metadata that later trials must carry.

### Stage B - Snapshot and validate  [INTERFACE NOW]

What happens: the ingested data is validated (sanity checks for gaps, bad ticks,
adjustments) and then frozen into a content-hashed snapshot written under
`data/snapshots/` (gitignored). The hash pins the experiment to exact bytes, so a
result can always be traced to the precise data that produced it.

Code surface: `src/data/` for validation and snapshotting; the hashing primitive
is `content_hash(data: bytes) -> str` in `src/core/repro.py` (SHA-256 hex).
Snapshot identifiers follow the form
`snap_<source>_<universe-slug>_<YYYYMMDD>_<12hex-content-hash>`.

Registry / budget touch: the snapshot's data hash becomes the mandatory
`data_hash` recorded on every trial. A trial missing it is rejected at write
time.

### Stage C - Point-in-time features  [INTERFACE NOW]

What happens: raw prices are turned into strategy inputs using only information
available at or before each timestamp. Peeking at the future is forbidden by
construction, not by convention.

Code surface: `src/features/no_future_interface.py` defines the abstract
`NoFutureFeatureAccess` with `as_of(timestamp)` (returns only data at or before
the timestamp) and `window(end_ts, lookback)` (past-only, no centered windows).
Forbidden by construction: future bars, centered rolling windows, full-sample
normalization, fitting before the train/test split, and global imputation or
feature selection.

Registry / budget touch: none directly; this stage's discipline is what later
leakage canaries verify.

### Stage D - Strategy signals  [INTERFACE NOW]

What happens: a strategy turns features into target positions or weights for a
specific parameter set. Strategies are long-only by default; short-enabled
strategies are blocked from promotion until borrow, locate, financing, and
pattern-day-trader constraints are modeled.

Code surface: `src/strategies/base.py` defines the `Strategy` abstract base class
with `name`, `long_only = True`, `short_enabled = False`, a `parameter_grid()`
method, and a `generate_signals(data, params) -> SignalFrame` method. The
`SignalFrame` is the typed container of target positions indexed by timestamp and
symbol, built from point-in-time data only. A short-enabled strategy with no cost
model is rejected on the promotion path (`assert_shorting_modeled()` raises). The
strategy lookup lives in `src/strategies/registry.py` (`StrategyRegistry`).

Registry / budget touch: the strategy name, parameters, and symbol set are part
of the global search space and are recorded on every trial.

### Stage E - Realistic backtest  [DOCUMENTED NOW]

What happens: the target positions are replayed over the snapshot with realistic
fills and a realistic cost model. No same-bar fantasy fills by default; flat
fixed-basis-point cost sweeps are a floor sanity check only, not the cost model
that promotion requires.

Code surface: `src/backtest/` for the engine, broker, execution simulation,
costs, and metrics. Capacity and market-impact estimation live in
`src/execution/`.

Registry / budget touch: a backtest is a trial of `kind = backtest` in the
logbook, carrying its full metadata (data source, data hash, code version, seed,
config hash).

### Stage F - Walk-forward validation  [DOCUMENTED NOW]

What happens: instead of fitting parameters on all the data, the line retrains or
re-selects parameters on a rolling in-sample window and tests on the next
out-of-sample window, stepping forward through time. This approximates how a
strategy would actually have been run and exposes parameters that only worked in
hindsight.

Code surface: `src/optimization/` for walk-forward and parameter search. The
walk-forward configuration (train length, test length, step, anchored vs rolling)
is itself a logged search dimension.

Registry / budget touch: walk-forward runs are trials of `kind = walk_forward`
(and parameter sweeps `kind = search`); the window configuration is recorded in
each trial's `window_json`.

### Stage G - Anti-overfit canaries  [DOCUMENTED NOW]

What happens: the platform actively tries to prove the result is an illusion.
Leakage canaries probe for future information bleeding into features. A
shuffled-label test checks that the supposed edge disappears when the labels are
randomized (if it survives, the pipeline is leaking). A pure-noise pipeline feeds
in random data that has no edge at all; if any "survivor" emerges, the pipeline
itself is broken and everything it produced is suspect.

Code surface: `src/validation/` (the rejection machinery).

Registry / budget touch: canary runs are logged trials; a failed canary is a
hard rejection recorded in the logbook (and referenced from `docs/no_go_log.md`).

### Stage H - Statistical correction for multiple testing  [DOCUMENTED NOW]

What happens: the raw performance is discounted for how many things were tried.
The Deflated Sharpe Ratio shrinks a Sharpe ratio by the number of effective
independent trials, so a result that looks strong after thousands of attempts is
correctly deflated. The Probability of Backtest Overfitting estimates how likely
it is that the chosen configuration is the best only by luck.

Code surface: `src/validation/` for the Deflated Sharpe Ratio and the Probability
of Backtest Overfitting. The trial count comes from the logbook;
`src/registry/effective_trials.py` provides `estimate_effective_trials(...)`,
which in the foundation is a conservative placeholder returning the raw count
(no haircut) until the Stage 9 estimator using the lineage graph arrives.

Registry / budget touch: this stage reads the global trial count out of the
logbook - this is the concrete reason the logbook is a hard dependency. Honest
correction is impossible without an honest count of attempts.

### Stage I - Robustness  [DOCUMENTED NOW]

What happens: the line checks the edge is not fragile. It must not live on a
single parameter island, depend on one trade, one symbol, or one month, or die
under a realistic cost model. A stable neighborhood of parameters should all work
roughly as well.

Code surface: `src/validation/` for robustness sweeps; `src/portfolio/` for
concentration and correlation checks when a portfolio is involved.

Registry / budget touch: robustness runs are trials of `kind = robustness` (and
`kind = regime` for regime tests).

### Stage J - Accruing holdout  [DOCUMENTED NOW]

What happens: a slice of recent data is locked away and never used during
research. Only after a strategy has survived everything above may the holdout be
touched, and each touch is pre-registered, logged, and charged against the error
budget. The holdout accrues over time as new data arrives, which is what keeps it
genuinely out-of-sample.

Code surface: `src/validation/` for the accruing-holdout engine (Stage 11). The
logbook's `holdout_touches` table and append API exist in the foundation
(`src/registry/schema.py`); the engine that fills the behavior arrives in its
stage.

Registry / budget touch: this is where the error budget is debited most
deliberately. Each holdout touch records its `alpha_spent` and writes a ledger
entry; the budget (default `alpha_total = 0.05`) is enforced by
`require_available(...)`, which raises `BudgetExhaustedError` rather than allow an
overdraw. When the budget is exhausted, no further promotion is allowed without an
explicit, logged reset protocol.

### Stage K - Paper trading as engineering validation  [DOCUMENTED NOW]

What happens: if a strategy reaches this rung, it is run against a paper
(simulated-money) broker account to validate the plumbing - that signals turn
into orders, orders turn into fills, and the platform's view reconciles with the
broker's. This proves the engineering works. It is explicitly not evidence of
edge, and it is the ceiling of this build.

Code surface: the paper path only. Real-money trading is disabled
(`src/live/__init__.py`: `LIVE_TRADING_ENABLED = False`,
`assert_live_disabled()` raises). The paper-account credentials in
`.env.example` are for this engineering validation only.

Registry / budget touch: signal-parity results between backtest and paper are
recorded; divergence is a hard rejection per `docs/no_go_log.md`.

---

## The verdict

A GO/NO-GO decision is not a single number; it is a logged decision row in the
shared logbook (`decisions` table) with a verdict (`GO`, `NO_GO`, or `HOLD`), the
gate it concerns, a rationale, the trial ids and metrics it relied on, and the
alpha it spent. The default verdict is NO-GO until every gate condition for the
target gate passes (see `docs/stage_gates.md`). The primary ranking metric used
to reach the verdict is the DSR-adjusted Sharpe ratio, net of realistic costs;
drawdown, turnover, concentration, trade count, profit factor, exposure, and cost
survival are hard constraints, not score addends.

---

## What exists now versus later (summary)

- `[REAL CODE NOW]`: the reproducibility spine and hashing (`src/core/`), the
  config freeze-and-hash layer (`src/config/`), and the shared logbook with its
  fail-closed guard and error budget (`src/registry/`). These run with only
  `pytest` installed.
- `[INTERFACE NOW]`: the data source guard and snapshot contract (`src/data/`),
  the no-future feature interface (`src/features/`), and the strategy base class
  and registry (`src/strategies/`).
- `[DOCUMENTED NOW]`: the backtest and execution (`src/backtest/`,
  `src/execution/`), walk-forward and search (`src/optimization/`), the
  validation/rejection machinery and accruing holdout (`src/validation/`),
  portfolio construction (`src/portfolio/`), the risk gate and kill switch
  (`src/risk/`), the machine-learning layer (`src/ml/`, off by default), the
  disabled live layer (`src/live/`), and monitoring (`src/monitoring/`).

---

## Where to resume

This is a Stage 0 foundation document. The pipeline above is fully specified but
only Stages A through D have any authored code today, and only the foundation
spine (`core`, `config`, `registry`) is fully implemented and tested.

Next concrete action: read `docs/global_trial_registry.md` to see exactly how
each stage's trial is recorded and how the error budget is debited, then run the
foundation test suite from the repo root - set the source path and run pytest:
`PYTHONPATH=src python3 -m pytest -q`.
