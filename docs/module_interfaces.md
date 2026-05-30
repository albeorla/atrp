# ATRP v3.0 - Module Interface Contract

## What this document does and why it matters

This is the wiring diagram for the whole platform written in plain words: it
says what each part of the system is responsible for, what it hands to the next
part, and the one promise each part can never break. Think of the platform as an
assembly line whose job is to throw out bad trading ideas. Every station on that
line has to agree on the shape of the thing it receives and the shape of the
thing it passes on, or the line jams and bad ideas slip through. This document
is the shared agreement between all the stations.

Two things make this document load-bearing rather than decorative. First, the
platform is built in stages, so most stations are described here long before
they are built; an engineer arriving to build the backtest station weeks from
now must build it to match what the rest of the line already expects. Second,
every station guards a discipline rule (no peeking at the future, no order that
skips the risk check, no live trading at all in this build), and those rules are
only real if they are written down where the next builder will read them.

This document governs the public interface of every code package under `src/`.
For each package it states, in human terms, what the package is for and the
invariant it protects, then gives the concrete function and class signatures.
Where a package has authored code in this build, the signatures are the real,
implemented ones (and they must match the Foundation Charter sections 4 and 6
exactly). Where a package is specified for a later stage, the signatures are the
intended contract plus the key invariant, and the package on disk is a single
`__init__.py` with a docstring pointing here. We deliberately do not scatter
empty placeholder files for stations that are weeks away; we write the contract
here and build the station when its stage arrives.

Authoritative companions: the Foundation Charter (`docs/foundation_charter.md`)
is the seed contract this document must never contradict; the Global Trial
Registry deep-dive (`docs/global_trial_registry.md`) expands the registry
package; the config contract doc (`docs/config_contracts.md`) expands the config
package. Where this document and the charter ever disagree, the charter wins and
this document is the bug.

## How to read the per-package entries

Each package below has the same shape:

- `Status:` one of `IMPLEMENTED THIS BUILD` (real authored code this stage; note
  this may mean the interfaces and guards are live while the heavy behavior
  arrives in a named later stage, e.g. the data source guard is live but the
  fetch bodies are abstract) or `SPECIFIED FOR LATER` (interface fixed here, code
  arrives in the named stage; on disk it is `__init__.py` only).
- `What it does:` plain-English purpose a non-technical reader can follow.
- `Key invariant:` the single promise the package must never break. This is the
  discipline rule, not a nice-to-have.
- `Interface:` the concrete signatures. For implemented packages these are real.
  For later packages these are the agreed shape the future builder must match.

A note on the build boundary. This build authors six packages with real code:
the reproducibility spine, the config layer, the trial registry, the data layer,
the feature-access layer, and the strategy layer (`core`, `config`, `registry`,
`data`, `features`, `strategies`). Everything else is specified here and built
in its own stage. The registry is the hard dependency that every other package
leans on, so it is documented in the most detail and again, in full, in its own
deep-dive doc.

---

## core - the reproducibility spine

- Status: IMPLEMENTED THIS BUILD.
- What it does: stamps every experiment with a fingerprint of exactly how it was
  run, so that months later a reviewer can re-derive the same go/no-go verdict
  from the logs. It records which code ran, whether that code had uncommitted
  edits, which data snapshot was used, the random seed, the frozen-config
  fingerprint, and the Python and machine details. It also provides the hashing
  helpers the rest of the platform uses to turn data and configs into stable
  identifiers.
- Key invariant: decision-reproducibility, not bit-for-bit reproducibility. A
  reviewer must be able to re-derive the same verdict even if a float differs in
  the last digit. Timestamps are always passed in by the caller; these helpers
  never silently read the wall clock where doing so would make a logged record
  unreproducible.

Interface (`src/core/metadata.py`):

```python
@dataclass
class RunMetadata:
    experiment_id: str
    code_version: str            # git commit SHA, or "uncommitted+<sha>" if dirty
    code_dirty: bool             # working tree had uncommitted changes
    data_source: str             # e.g. "yahoo", "alpaca", "polygon", "databento"
    data_hash: str               # snapshot content hash
    seed: int
    config_hash: str
    python_version: str
    platform: str                # OS / arch
    key_package_versions: dict[str, str]  # numpy, pandas, etc. when used
    created_at: str              # ISO-8601 UTC, caller-supplied
    prereg_id: str | None
```

Interface (`src/core/repro.py`):

```python
def content_hash(data: bytes) -> str            # SHA-256 hex (full 64 chars)
def config_hash(config: dict) -> str            # canonical JSON -> SHA-256, 12 hex
def git_commit() -> tuple[str, bool]            # (sha, dirty); tolerant of "not a git repo"
def capture_run_metadata(...) -> RunMetadata    # assembles a RunMetadata for a run
```

`config_hash` here and `config_hash` in the config package compute the same
value the same way (canonical sorted-key UTF-8 JSON, then SHA-256, first 12 hex);
they are deliberately one definition shared by two callers, not two algorithms.

---

## config - frozen-before-search configuration

- Status: IMPLEMENTED THIS BUILD. Authoritative expansion: `docs/config_contracts.md`.
- What it does: loads the platform's settings from human-edited YAML files,
  merges a base file with an experiment-specific override, then freezes the
  result so nothing can quietly change it mid-run, and fingerprints it so the
  exact settings used are recorded with the experiment.
- Key invariant: frozen before search. The ranking metric, any composite-score
  weights, the hard constraints, the walk-forward windows, and the symbol
  universe must all be fixed and fingerprinted before any result is seen.
  Changing any of them after seeing results is not an edit; it is a new
  experiment that spends from the error budget. Composite scores are discouraged
  outright; if used at all, their weights are frozen, versioned, and logged.

Interface (`src/config/`):

```python
def load_config(path) -> dict        # deep-merges base + override; PyYAML at load time only
def freeze(config: dict)             # returns a read-only mapping; no mutation after freeze
def config_hash(config: dict) -> str # canonical sorted-key JSON -> SHA-256, 12 hex
```

The freezing and hashing functions operate on plain dictionaries, so the config
unit tests need no third-party libraries. YAML parsing is the only step that
touches PyYAML.

---

## registry - the Global Trial Registry (the hard dependency)

- Status: IMPLEMENTED THIS BUILD. Authoritative deep-dive:
  `docs/global_trial_registry.md`.
- What it does: this is the platform's permanent memory of every research action
  it has ever taken. Every backtest, parameter search, walk-forward run,
  robustness check, regime test, holdout touch, machine-learning trial, and
  portfolio test is one entry. It also stores the up-front declarations of what
  an experiment is testing (pre-registrations), the go/no-go decisions, the
  running tally of how much statistical risk the platform has spent
  (the error budget), every time the locked holdout was looked at, and the family
  tree of how strategies descend from one another. It lives in one SQLite file so
  it is queryable, transactional, and reproducible from a single artifact.
- Key invariant: no experiment runs off the books, and the platform fails closed.
  A trial missing any of the mandatory fields (data source, data hash, code
  version, seed, config hash) is rejected at write time. An experiment without a
  matching open pre-registration cannot enter the run context. When the error
  budget is exhausted, no further promotion is allowed without an explicit,
  logged reset protocol.

Interface (`src/registry/trial_registry.py` -> class `TrialRegistry`):

```python
class TrialRegistry:
    def __init__(self, db_path: str | None = None) -> None  # None / ":memory:" -> in-memory
    def init_schema(self) -> None                           # idempotent DDL
    def register_trial(self, record: TrialRecord) -> str    # validates mandatory fields; returns trial_id; raises RegistryError if invalid
    def get_trial(self, trial_id) -> TrialRecord
    def list_trials(self, **filters) -> list[TrialRecord]
    def count_trials(self, **filters) -> int
    def log_decision(self, decision: Decision) -> str
    def create_preregistration(self, p: PreRegistration) -> str
    def get_preregistration(self, prereg_id) -> PreRegistration
    def consume_preregistration(self, prereg_id, trial_id) -> None  # open -> consumed
```

Interface (`src/registry/guard.py`) - the fail-closed context manager:

```python
with registered_experiment(registry, prereg_id, run_metadata) as trial_ctx:
    # run the backtest; on success: trial_ctx.record_result(result)
```

Entering requires an existing OPEN pre-registration whose id matches, or it
raises `UnregisteredExperimentError`. The run metadata must carry all mandatory
fields or it raises. On a clean exit a trial row is written and the
pre-registration is marked consumed. If the body raises, no result is recorded
but the attempt is still logged, so experiments cannot run silently.

Interface (`src/registry/error_budget.py` -> class `ErrorBudget`):

```python
class ErrorBudget:
    def spend(self, alpha_delta: float, reason: str,
              decision_id=None, holdout_touch_id=None) -> None
    def remaining(self) -> float
    def is_exhausted(self) -> bool                  # remaining <= 0
    def require_available(self, alpha_delta) -> None  # raise BudgetExhaustedError if it would overdraw
```

Default family-wise budget `alpha_total = 0.05`.

Interface (`src/registry/effective_trials.py`) - conservative placeholder:

```python
def estimate_effective_trials(trials, correlation_haircut: float | None = None) -> float
```

In this build it returns the raw trial count (no haircut). Its docstring states
plainly that it is a conservative placeholder; the real correlation-aware
estimator is filled in Stage 9 using the lineage graph and parameter/window
correlations. It must not pretend to be the real estimator.

The schema module (`src/registry/schema.py`) defines the record dataclasses and
the table DDL. Every recorded field of every table is enumerated in the registry
deep-dive doc; this entry intentionally points there rather than duplicating the
full column list.

---

## data - point-in-time market data and snapshots

- Status: INTERFACES IMPLEMENTED THIS BUILD; ingestion behavior arrives in
  Stage 1. On disk: the live source guard (`snapshot.py`: `DataSource` +
  `assert_same_source`) plus abstract interface files (`downloader.py`,
  `storage.py`, `validation.py`) whose fetch/validate/snapshot bodies raise
  until their stage. The source guard below is the part the charter fixes now.
- What it does: pulls historical market data, checks it for gaps and bad values,
  and freezes each pull into a content-hashed snapshot so an experiment always
  refers to an exact, unchanging copy of its inputs.
- Key invariant: metrics are never compared across data sources. A number
  produced from Yahoo data and a number produced from Polygon data are not
  comparable, and switching a strategy to a new source requires full
  re-validation on that source, not a carried-over verdict.

Interface (`src/data/`, the source guard is charter-fixed):

```python
class DataSource(Enum):
    YAHOO; ALPACA; POLYGON; DATABENTO

def assert_same_source(a, b) -> None   # raises if a metric comparison spans two sources
```

Intended later interface (specified, built in its stage): a snapshot writer that
produces ids of the form `snap_<source>_<universe-slug>_<YYYYMMDD>_<12hex>`, a
loader that returns the frozen bytes plus their content hash, and validators that
flag missing bars, duplicate timestamps, suspicious splits, and look-ahead-prone
adjustments. The snapshot content hash is the `data_hash` recorded on every
trial.

---

## features - point-in-time feature access

- Status: INTERFACES IMPLEMENTED THIS BUILD; feature-computation behavior
  arrives in Stage 2. On disk: the live no-future access interface
  (`no_future_interface.py`) plus abstract stubs (`indicators.py`,
  `feature_builder.py`, `regimes.py`) whose bodies raise until their stage.
- What it does: builds the inputs a strategy reasons about (moving averages,
  volatility, regime flags, and the like) in a way that, by construction, can
  only see data up to and including the moment being evaluated.
- Key invariant: no future leakage by construction. Future bars, centered rolling
  windows, full-sample normalization, fitting before the train/test split, and
  global imputation or feature selection are forbidden by the shape of the
  interface, not merely by reviewer discipline.

Interface (`src/features/no_future_interface.py`):

```python
class NoFutureFeatureAccess(ABC):
    @abstractmethod
    def as_of(self, timestamp): ...        # returns ONLY data at or before timestamp
    @abstractmethod
    def window(self, end_ts, lookback): ...  # past-only window; no centered windows
```

Any concrete feature provider must implement these two methods and may expose no
other path to the underlying data, so a feature computation physically cannot
reach a future bar.

---

## strategies - the modular strategy library

- Status: IMPLEMENTED THIS BUILD for the abstract base, the registry, and the
  short-block guard; the full pandas-backed signal container arrives in Stage 3.
  The charter-fixed signatures are below.
- What it does: defines what a trading strategy is in this platform: something
  that can enumerate the parameter combinations it wants tested and, given data
  and a chosen parameter set, produce target positions. It also keeps a registry
  mapping strategy names to their classes, and it blocks any strategy that wants
  to short until shorting is properly modeled.
- Key invariant: long-only by default, and short strategies are blocked from
  promotion until borrow, locate, financing, and pattern-day-trader rules are
  modeled. A short-enabled strategy with no cost model is rejected on the
  promotion path.

Interface (`src/strategies/base.py`):

```python
class Strategy(ABC):
    name: str
    long_only: bool = True        # short strategies blocked until modeled
    short_enabled: bool = False   # requires risk-gate approval + cost model

    @abstractmethod
    def parameter_grid(self) -> list[dict]: ...

    @abstractmethod
    def generate_signals(self, data, params: dict) -> "SignalFrame": ...
```

`SignalFrame` is a typed container of target positions or weights indexed by
timestamp and symbol, produced using only point-in-time data. This build defines
the type and its column contract; the full pandas-backed implementation arrives
in Stage 3. The short-block guard `assert_shorting_modeled()` raises when a
short-enabled strategy lacks a cost model.

Interface (`src/strategies/registry.py` -> class `StrategyRegistry`):

```python
class StrategyRegistry:
    def register(self, strategy_cls) -> type   # name -> class; returns the class so it works as a decorator
    def get(self, name) -> type
    def all_names(self) -> list[str]
```

---

## backtest - realistic backtest and execution simulation

- Status: SPECIFIED FOR LATER (backtest stage). On disk: `__init__.py` only.
- What it does: replays a strategy over historical data bar by bar, simulating
  the broker, the order fills, the trading costs, and the resulting equity curve,
  then computes the performance metrics the rest of the platform judges.
- Key invariant: no same-bar fantasy fills by default. An order decided on a bar
  does not fill at that same bar's idealized price; the engine respects the gap
  between decision and execution. A realistic cost model is required for
  promotion; flat fixed-basis-point cost sweeps are only a floor sanity check,
  never the evidence that a strategy survives costs.

Intended interface (specified, built in its stage): an engine that takes a
strategy, a data snapshot, a cost model, and a broker model and returns a result
object carrying the equity curve, the trade list, and the metric bundle. The
primary metric it must expose for ranking is the deflated-Sharpe-adjusted Sharpe
ratio net of realistic costs; max drawdown, turnover, concentration, trade count,
profit factor, and exposure are reported as hard-constraint checks, not as score
addends. Every backtest run is one `kind="backtest"` trial in the registry.

---

## execution - capacity and market impact

- Status: SPECIFIED FOR LATER (execution-modeling stage). On disk: `__init__.py`
  only.
- What it does: estimates how much money a strategy can actually deploy before it
  moves the market against itself, and how much of its paper edge is eaten by
  the price impact of its own orders.
- Key invariant: capacity is a hard constraint on promotion. A strategy whose
  edge evaporates at realistic size, or whose required size would move the
  market, does not pass on raw backtest numbers alone.

Intended interface (specified): a capacity estimator that, given a strategy's
turnover and the traded universe's liquidity, returns an estimated capacity
ceiling and an impact-adjusted performance figure. These feed the backtest cost
model and the promotion checks.

---

## optimization - walk-forward and parameter search

- Status: SPECIFIED FOR LATER (optimization stage). On disk: `__init__.py` only.
- What it does: runs the honest version of parameter tuning, where parameters are
  chosen on a past window and evaluated on the next, unseen window, rolling
  forward through time. It also runs grid and random searches over a strategy's
  parameter space.
- Key invariant: the walk-forward configuration is itself a logged search
  dimension. The choice of train length, test length, step size, and whether the
  window is anchored is part of the global search space and is recorded on every
  trial; you cannot quietly try several window schemes and report only the
  flattering one.

Intended interface (specified): a walk-forward runner that takes a strategy, a
parameter grid, a data snapshot, and a window specification and emits one
registry trial per evaluated configuration (`kind="walk_forward"` or
`kind="search"`), each carrying its window JSON, so the registry can later count
how many effective trials the search consumed.

---

## validation - the rejection machinery

- Status: SPECIFIED FOR LATER (validation stage). On disk: `__init__.py` only.
  This is the heart of the platform's purpose.
- What it does: this is the set of tests built to kill bad strategies. It runs
  leakage canaries (does the strategy retain an edge when labels are shuffled or
  when fed pure noise?), it applies the statistical corrections that account for
  how many things were tried (deflated Sharpe ratio, probability of backtest
  overfitting), it stress-tests robustness across symbols and time, and it
  governs access to the locked-away holdout data.
- Key invariant: default verdict is NO-GO, and the holdout is sacred. A strategy
  is invalid until it survives every check. Any touch of the holdout is logged
  and spends from the error budget; the holdout cannot be casually peeked at.

Intended interface (specified): canary functions that return pass/fail against
quantitative thresholds and reject any strategy that keeps an edge on shuffled
labels or pure-noise data; a deflated-Sharpe calculator parameterized by the
effective trial count from the registry; a probability-of-backtest-overfitting
estimator; robustness sweeps over symbol subsets, regimes, and windows; and a
holdout-touch API that writes a `holdout_touches` row and spends budget on every
access. Each check writes a trial of the matching kind
(`robustness`, `regime`, `reality_check`, `holdout_touch`).

---

## portfolio - construction and allocation

- Status: SPECIFIED FOR LATER (portfolio stage). On disk: `__init__.py` only.
- What it does: turns one or more validated strategies into an actual portfolio:
  how much weight each gets, how positions are constrained, how often it
  rebalances, and how the strategies' correlations are estimated so the combined
  risk is understood.
- Key invariant: construction choices are logged search dimensions. The weighting
  scheme, the constraints, the rebalance cadence, and the covariance estimator
  are all part of the global search space and are recorded; you cannot try
  several portfolio recipes and report only the best.

Intended interface (specified): an allocator that takes a set of strategies and a
construction specification and returns target weights; a correlation/covariance
model; and constraint checks (concentration, exposure). Each materially different
construction is one `kind="portfolio"` trial in the registry.

---

## risk - the hard pre-trade gate and kill switch

- Status: SPECIFIED FOR LATER (Stage 13). On disk: `__init__.py` only. The kill
  switch states are charter-fixed now.
- What it does: the last checkpoint before any order would go out. It enforces
  position, exposure, and loss limits, and it provides the emergency controls
  that can stop new orders, cancel or flatten existing ones, or disable a
  strategy or the whole platform.
- Key invariant: no order bypasses the gate. There is no code path by which an
  order reaches a broker (paper or otherwise) without passing the pre-trade
  checks. This invariant exists in the design even though this build cannot trade
  live, because the same gate guards paper trading.

Intended interface (charter-fixed kill-switch states, authored in Stage 13; not
yet on disk - `src/risk/` is currently `__init__.py` only):

```python
class KillSwitchState(Enum):
    STOP_NEW_ORDERS; CANCEL_OPEN; FLATTEN; DISABLE_STRATEGY; DISABLE_PLATFORM
```

Intended interface (specified): a pre-trade gate function that every order must
pass through, returning approve/reject with a reason, and a kill-switch
controller that can move the platform between the states above. Promotion past
the paper gate requires the gate to be verified and the kill switch tested.

---

## ml - machine-learning strategy selection (OFF BY DEFAULT)

- Status: SPECIFIED FOR LATER (ML stage), and gated OFF. On disk: `__init__.py`
  with `ML_ENABLED = False`.
- What it does: an optional layer that would use machine learning to select or
  weight strategies. It is switched off and stays off until it earns its place.
- Key invariant: ML is off by default and must beat the non-ML walk-forward
  system on locked-holdout or genuinely new data before it may be enabled. If it
  does not beat that baseline, it is removed, not kept around.

Interface (`src/ml/`):

```python
ML_ENABLED = False
```

Intended interface (specified): any ML selector must implement the same
point-in-time, no-future feature access as everything else, must register its
trials under `kind="ml"`, and must be evaluated head-to-head against the non-ML
walk-forward optimizer baseline on holdout data before its enable flag may flip.

---

## live - live trading adapters (DISABLED in this build)

- Status: SPECIFIED FOR LATER and DISABLED. On disk: `__init__.py` with the
  disabled guardrail.
- What it does: in a future, separately approved build, this would connect to a
  broker to place real orders. In this build it does nothing but refuse.
- Key invariant: live trading is disabled and fails closed. Paper trading is the
  ceiling. Any attempt to use a live code path raises. Flipping this requires a
  documented promotion protocol and explicit human approval; the small-live and
  scale gates are design-only and not reachable in this build.

Interface (`src/live/`):

```python
LIVE_TRADING_ENABLED = False

def assert_live_disabled() -> None:
    """Fail closed if any code path attempts live trading in this build."""
    # raises RuntimeError while LIVE_TRADING_ENABLED is False
```

Intended interface (specified, design-only): a broker adapter mirroring the paper
adapter's surface, guarded so that every entry point first calls
`assert_live_disabled()`. The small-live gate (locked-holdout pass,
pre-registration complete, budget available, signal parity, risk engine
verified, kill switch tested, approved live test plan) and the scale gate are
documented for completeness but are not reachable here.

---

## monitoring - drift and alerts

- Status: SPECIFIED FOR LATER (monitoring stage). On disk: `__init__.py` only.
- What it does: watches a running strategy (in research and, later, in paper) for
  signs that the world has shifted out from under it: the live behavior drifting
  away from the backtest, the input data distribution changing, or performance
  decaying. It raises alerts when it sees these.
- Key invariant: divergence is a rejection signal, not a tuning opportunity. If
  paper or live behavior diverges from the backtest, that is grounds for
  demotion, not for quietly re-fitting the strategy until it matches again.

Intended interface (specified): drift detectors comparing live versus expected
distributions and returning a drift score against a pre-registered threshold, and
an alerting hook. Material drift findings are logged as trials and can feed a
demotion decision.

---

## Cross-package invariants (the rules no single package owns)

Some promises only make sense across the whole line, so they are stated here once:

- Every experiment is registered before it runs, via the registry's fail-closed
  context manager. There is no supported way to run an unregistered experiment.
- The primary ranking metric everywhere is the deflated-Sharpe-adjusted Sharpe
  ratio, net of realistic costs. Drawdown, turnover, concentration, trade count,
  profit factor, exposure, and cost survival are hard constraints, never score
  addends. Raw return is never the sole ranking metric.
- Configs are frozen and fingerprinted before any search; changing a frozen
  decision input after seeing results is a new trial that spends budget.
- Data sources are never mixed in a comparison; switching sources forces
  re-validation.
- Features can only see the past, by construction.
- No order reaches a broker without passing the risk gate; live trading is off.

## Where to resume and the next concrete action

Resume by confirming the six implemented packages match these signatures exactly
and that their `__init__.py` docstrings still point here. The next concrete
action when a later-stage package is picked up: open this document, build that
package to the intended interface and invariant recorded above, wire its trials
into the registry with the correct `kind`, and update this entry's status from
`SPECIFIED FOR LATER` to `IMPLEMENTED` with any signature refinements reflected
back into the Foundation Charter so the two never drift apart.

## intake

Status: IMPLEMENTED THIS BUILD

What it does: the loose-coupled door an outside idea generator writes through. It reads a
trading-idea file off disk, checks it is a real mechanism-first idea (it must name who
loses money on the other side of the trade and why that edge is not competed away, or it
is rejected), and locks it into the registry as an OPEN pre-registration. From there the
existing validation gauntlet owns it.

Key invariant (the wall): the wall between idea generation and results is physical. finsys
imports nothing from the generator, calls no model, and makes no network calls; the only
contact point is a file on disk. A thin idea (no losing counterparty, no persistence
reason, no falsifier) is refused before anything is written.

Interface signatures:

- `load_idea_file(path: str) -> Idea` -- parse a TOML idea file (no validation yet).
- `validate_idea(idea: Idea) -> None` -- raise IdeaIncompleteError on a thin idea.
- `ingest_idea(registry, idea, experiment_id, gate="research") -> str` -- validate, then
  lock as an OPEN pre-registration; return the prereg_id.
- `Idea` -- the mechanism-first dataclass (hypothesis, losing_counterparty, why_persists,
  why_not_arbitraged, falsifier, candidate_desc, metric, threshold, ...).
- `IdeaIncompleteError` -- raised when a mechanism-first required field is missing/blank.
