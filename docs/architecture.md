# ATRP v3.0 - System Architecture

## What this document is, in plain English

This is the map of how the whole platform fits together. ATRP is a research
workbench whose only job is to decide, with discipline, whether a trading idea
is good enough to take seriously. The honest default answer is "no." This
document explains the parts of the system, how a raw idea travels through them,
and why one part in particular - the shared logbook of every experiment we ever
run - is wired in as a hard requirement rather than a nice-to-have.

A non-technical reader should come away knowing three things: (1) the platform
exists to throw out bad strategies, not to chase winners; (2) it cannot place
real-money trades in this build, on purpose; and (3) nothing is allowed to run
without being written down first, because the biggest danger in this kind of
work is fooling yourself by quietly trying thousands of ideas and keeping only
the lucky ones.

After the plain-English framing, this doc uses the project's code shorthand
(package paths like `src/registry/`, class names, flag names). The single source
of truth for the cross-cutting contracts named here is the seed contract in
`docs/foundation_charter.md`; where a fuller policy doc exists (for example
`docs/global_trial_registry.md`, `docs/config_contracts.md`, `docs/data_flow.md`),
that doc is the authoritative expansion and this architecture overview must not
contradict it.

Why this doc exists: so any contributor or reviewer can understand the system's
boundaries and data flow without reading every module. What it governs: the
service boundaries, the package map, the end-to-end decision flow at a high
level, the configuration strategy, the research-only scope, and the disabled-live
policy. Where to resume: this is a Stage 0 (foundation) document; the live code
that exists today is only the reproducibility spine, the config layer, and the
trial registry. The next concrete action after reading this is to read
`docs/data_flow.md` for the stage-by-stage pipeline and
`docs/global_trial_registry.md` for the logbook's full schema and API.

---

## 1. The disciplined-rejection philosophy

Most trading-research tooling is built to help you find a strategy that looks
good. That framing is dangerous: if you search hard enough over enough ideas,
something will look good by pure chance. ATRP inverts the framing. A strategy is
assumed worthless (verdict NO-GO) until it survives a gauntlet of tests
specifically designed to catch self-deception: lookahead bias, overfitting,
multiple-testing luck, cost-fragility, and dependence on a single trade, symbol,
or month.

The platform is best understood as a multiple-testing machine. Every strategy,
every parameter set, every symbol filter, every time window, every regime test,
every touch of held-back data, every machine-learning choice, and every
portfolio rule is part of one global search space. The more things you try, the
higher the bar any single survivor must clear. The system can only enforce that
bar if it can see everything that was tried - which is why the shared logbook is
central (see section 5).

---

## 2. Service boundaries and the package map

The system is a single Python package tree under `src/`, organized into
domains. There is no network service boundary in the foundation; the "services"
are logical layers that depend on each other in one direction (later layers
depend on earlier ones, never the reverse). Python is required at version 3.11
or newer.

The package map (from the foundation charter, section 1):

```
finsys/
  pyproject.toml  .gitignore  .env.example  README.md
  docs/           # all policy + architecture docs
  configs/        # YAML config files (base + experiment overrides)
  scripts/        # entrypoints (later stages)
  dashboard/      # monitoring UI (later stages)
  data/snapshots/ # content-hashed data snapshots (gitignored)
  tests/          # pytest suite
  src/
    core/         # run metadata, environment fingerprint, content hashing
    config/       # config load / freeze / hash
    registry/     # Global Trial Registry (the hard dependency)
    data/         # ingestion, validation, content-hashed snapshots
    features/     # point-in-time features, no-future interface
    strategies/   # Strategy base class, registry, short-block
    backtest/     # engine, broker, execution, costs, metrics
    execution/    # capacity / market-impact estimation
    optimization/ # walk-forward, grid/random parameter search
    validation/   # canaries, DSR, PBO, robustness, accruing holdout
    portfolio/    # allocator, risk model, correlation, constraints
    risk/         # pre-trade gate, kill switch
    ml/           # OFF by default
    live/         # DISABLED (research-only)
    monitoring/   # drift / alerts
```

What each domain is responsible for, in human terms:

- `core` - the reproducibility spine. It records the fingerprint of every
  experiment (which code commit, which data, which random seed, which config)
  so a reviewer can later re-derive the same verdict from the logs.
- `config` - turns human-edited settings files into a frozen, hashed snapshot of
  the experiment's choices so those choices cannot silently change mid-search.
- `registry` - the shared logbook. Every experiment, pre-commitment, and verdict
  lands here. Nothing runs off the books.
- `data` - fetches and validates historical market data and freezes it into
  content-hashed snapshots, so an experiment always knows exactly which bytes it
  ran on. Metrics are never compared across two different data sources.
- `features` - turns raw prices into inputs a strategy can use, under a strict
  rule: only past-and-present information, never future information.
- `strategies` - the library of trading ideas, each exposing its parameter
  choices and a way to turn data into target positions. Long-only by default;
  short-selling ideas are blocked from promotion until their real costs are
  modeled.
- `backtest` - replays a strategy over historical data with realistic fills and
  costs (no same-bar fantasy fills, no zero-cost trading).
- `execution` - estimates how much capital a strategy can actually deploy before
  its own trading moves the market against it (capacity and market impact).
- `optimization` - runs walk-forward validation and parameter search; the search
  configuration is itself a logged dimension of the global search space.
- `validation` - the rejection machinery: leakage canaries, statistical
  corrections for multiple testing, robustness sweeps, and the accruing holdout.
- `portfolio` - combines strategies into a portfolio under constraints; the
  construction choices are logged search dimensions too.
- `risk` - the hard pre-trade gate and the kill switch. No order may bypass it.
- `ml` - an optional machine-learning selection layer, off by default, that must
  earn its place by beating the simpler non-ML system on new data.
- `live` - the real-money adapter layer, deliberately disabled in this build.
- `monitoring` - drift detection and alerting for research and (later)
  production.

### 2.1 Foundation altitude rule (what is real code now)

Not every package contains code yet, and that is intentional. The foundation
charter fixes an altitude rule: this stage authors real, tested code only in
`core`, `config`, `registry`, `data`, `features`, and `strategies`. Every other
package exists as an `__init__.py` carrying a docstring contract; their full
interfaces are specified in `docs/module_interfaces.md`, not stubbed as empty
`NotImplementedError` files. We do not scaffold speculative code for stages that
are weeks away. The contract is documented; the code is built when its stage
arrives.

Concretely, by altitude:

- Real, tested code this stage: `core`, `config`, `registry`. These are
  stdlib-only by design (`sqlite3`, `dataclasses`, `hashlib`, `json`,
  `datetime`, `subprocess`, `importlib.metadata`) so the registry and its tests
  run with nothing installed but `pytest`. Heavier libraries (numpy, pandas,
  PyYAML) belong to later stages and must not be imported on these modules'
  tested paths.
- Interface-level code this stage: `data`, `features`, `strategies` define the
  types and abstract base classes other modules must match (for example the
  `Strategy` base class, the `NoFutureFeatureAccess` interface, and the
  `DataSource` source guard), with full implementations arriving in their stages.
- Documented-only this stage: `backtest`, `execution`, `optimization`,
  `validation`, `portfolio`, `risk`, `ml`, `live`, `monitoring`. Their
  `__init__.py` files carry the contract docstring and the disabled/off
  guardrails where applicable; the behavior is specified in
  `docs/module_interfaces.md`.

---

## 3. How data flows from ingestion to a GO/NO-GO decision

This is the high-level path; the stage-by-stage version with what-exists-now
markers lives in `docs/data_flow.md`. At a glance, an idea travels like this:

1. Raw historical market data is ingested and validated, then frozen into a
   content-hashed snapshot so the experiment is pinned to exact bytes
   (`src/data/`).
2. Features are derived point-in-time, using only information available at or
   before each timestamp, with no future leakage (`src/features/`).
3. A strategy turns those features into target positions for a given parameter
   set (`src/strategies/`).
4. The realistic backtest replays those positions with realistic fills and
   costs, producing performance metrics (`src/backtest/`, `src/execution/`).
5. Walk-forward validation retrains/reselects parameters out-of-sample across
   rolling windows (`src/optimization/`).
6. Anti-overfit canaries run: leakage probes, shuffled-label tests, and a
   pure-noise pipeline that must reject everything (`src/validation/`).
7. Statistical correction discounts the result for how many things were tried -
   the Deflated Sharpe Ratio and the Probability of Backtest Overfitting
   (`src/validation/`).
8. Robustness sweeps confirm the edge does not live on a single parameter island,
   one trade, one symbol, or one month (`src/validation/`).
9. Only after all of the above may the accruing, locked holdout be touched, and
   each touch spends from a fixed error budget (`src/validation/`, `src/registry/`).
10. Paper trading, if reached, validates plumbing (signals, orders, fills,
    reconciliation) as engineering - it is not evidence of edge (`src/live/`
    paper path only).

Throughout, two things are continuously touched: the shared logbook
(`src/registry/`), which records every trial, pre-registration, and verdict; and
the family-wise error budget, which is debited every time a promotion decision is
made or the holdout is touched. The primary ranking metric at every stage is the
DSR-adjusted Sharpe ratio, net of realistic costs. Maximum drawdown, turnover,
concentration, trade count, profit factor, exposure, and cost survival are hard
constraints, not score addends; raw return may never be the sole ranking metric.

---

## 4. Configuration strategy

Settings are human-edited YAML files under `configs/` - a `base.yaml` plus
per-experiment overrides that deep-merge onto it. The load step uses PyYAML, but
the parts that matter for reproducibility (freezing and hashing) operate on plain
Python dictionaries so the unit tests need no third-party libraries.

The core discipline is the frozen-before-search rule: the ranking metric, any
composite-score weights, the hard constraints, the walk-forward windows, and the
symbol universe must all be fixed and hashed before any results are seen.
Changing any of them after seeing results is not an edit; it is a new experiment
that spends from the error budget. The frozen config's hash (`config_hash`, the
first 12 hex characters of the SHA-256 of the canonicalized JSON) is recorded on
every run's metadata and on every trial in the logbook, which is how a reviewer
ties a result back to the exact choices that produced it. Composite scores are
discouraged; if used at all, their weights are frozen, versioned, and logged. The
full contract is in `docs/config_contracts.md`.

---

## 5. Why the Global Trial Registry is a first-class hard dependency

The single most important architectural decision in ATRP is that the shared
logbook is not optional infrastructure bolted on for convenience - it is a hard
dependency that the rest of the platform cannot run without.

The reasoning follows directly from the philosophy. If the platform is a
multiple-testing machine, then the validity of any single positive result
depends entirely on knowing how many things were tried. A Sharpe ratio that
looks impressive after one honest attempt is meaningless after ten thousand
quiet attempts. The only defense is to make unregistered experiments impossible
by construction, so that the true count of attempts is always knowable and the
statistical corrections (effective trials, the Deflated Sharpe Ratio, the
Probability of Backtest Overfitting) have honest inputs.

Mechanically, the logbook lives in a single SQLite file (`registry.db` by
default, configurable, in-memory for tests), chosen because it is queryable,
transactional, and reproducible as one file. It records trials, pre-registrations,
decisions, the family-wise error budget and its ledger, holdout touches, and the
lineage edges between related strategies (`src/registry/schema.py`,
`src/registry/trial_registry.py`). Every trial must carry, non-null, its data
source, data hash, code version, random seed, and config hash; a trial missing
any of these is rejected at write time.

The fail-closed mechanism is what makes the dependency "hard": a context manager
(`registered_experiment(...)` in `src/registry/guard.py`) requires an existing
open pre-registration before an experiment body may run, requires complete run
metadata, writes a trial row and consumes the pre-registration on clean exit,
and - critically - still logs the attempt even when the body raises. Experiments
cannot run off the books. Promotion is further throttled by a family-wise alpha
budget (default total 0.05) that is debited on every promotion decision and
every holdout touch; when it is exhausted, no further promotion is allowed
without an explicit, logged reset protocol. The authoritative expansion of all
of this is `docs/global_trial_registry.md`.

---

## 6. Research-only scope

This build is research and discipline only. Its entire output is evidence and
verdicts, not orders. The highest operational rung it can reach is paper trading,
and even paper trading is treated as engineering validation - proof that the
signal-to-order-to-fill plumbing works - never as evidence that a strategy has
an edge. The two design-only promotion gates (small-live and scale) are
documented for completeness in `docs/stage_gates.md` but are not reachable in
this build.

Two safety flags carry the scope in code and default to their safe values:
real-money trading is off (`LIVE_TRADING_ENABLED = False`) and machine learning
is off (`ML_ENABLED = False`). Machine learning must first prove it beats the
non-ML walk-forward system on locked-holdout or genuinely new data before it may
be turned on. Short-selling strategies are blocked from promotion until borrow,
locate, financing, and pattern-day-trader constraints are modeled.

---

## 7. The DISABLED-LIVE policy

Plain-English intent: this platform must be incapable of sending a real-money
order in this build, and that incapacity should fail loudly rather than depend on
a contributor remembering not to call something.

How it is enforced (`src/live/__init__.py`):

- A module-level flag declares the policy: `LIVE_TRADING_ENABLED = False`.
- A guard function, `assert_live_disabled()`, fails closed. In this build it
  raises a `RuntimeError` whenever it is called, because the flag is False - the
  message points the caller at this policy. It exists so that any code path which
  ever tries to reach live trading hits a hard stop with a clear explanation
  rather than silently proceeding.
- There are intentionally no live-trading API keys in `.env.example`. The only
  broker keys present are for an Alpaca paper account used for engineering
  validation. Two environment flags mirror the safe defaults
  (`ATRP_LIVE_TRADING_ENABLED=false`, `ATRP_ML_ENABLED=false`).

What flipping it would require (and why it is not a code edit you would casually
make): turning live trading on is a promotion event, not a configuration tweak.
It would require passing the design-only small-live gate in
`docs/stage_gates.md` in full - a locked-holdout pass, a complete
pre-registration, available and spent error budget, a paper-trading engineering
pass, a signal-parity pass between backtest and paper, a verified risk engine, a
tested kill switch, and an approved live test plan - plus explicit human
approval. Even then, this build is scoped to stop at paper; reaching live is out
of scope here by design. Any change to the live flag without that protocol is a
violation of the charter's non-negotiables.

---

## 8. Where to resume

This is a Stage 0 foundation document. The code that exists today is the
reproducibility spine (`src/core/`), the config layer (`src/config/`), and the
trial registry (`src/registry/`), plus the interface-level types in `src/data/`,
`src/features/`, and `src/strategies/`. Everything else is documented contract.

Next concrete actions for a contributor:

1. Read `docs/data_flow.md` to see the full pipeline and which stages exist now
   versus later.
2. Read `docs/global_trial_registry.md` for the logbook's complete schema, API,
   and fail-closed guarantees.
3. Read `docs/config_contracts.md` for the freeze-and-hash discipline.
4. Run the foundation test suite (from the repo root): set the source path and
   run pytest - `PYTHONPATH=src python3 -m pytest -q`.
