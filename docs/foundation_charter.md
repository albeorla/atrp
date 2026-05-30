# ATRP v3.0 - Foundation Charter (Stage 0 seed contract)

Status: SEED CONTRACT for the foundation build. This document fixes the
cross-cutting decisions (layout, schemas, gates, key interfaces) so that every
other document and module is mutually consistent. Where a full policy doc exists
(e.g. `docs/global_trial_registry.md`, `docs/architecture.md`), that doc is the
authoritative expansion; this charter is the seed they must not contradict.

Plain-English purpose: this file is the rulebook the whole platform agrees on
before anyone runs a single backtest. It says where files live, what every
experiment must record, and what a strategy must survive before it is allowed
anywhere near money.

---

## 0. Scope and non-negotiables

- **Build scope: research-and-discipline only.** Paper trading is the ceiling.
  Real-money / live order submission is DISABLED. The live package
  (`src/live/`) exposes `LIVE_TRADING_ENABLED = False` and `assert_live_disabled()`,
  which raises. No code path may submit live orders in this build.
- **Default verdict: NO-GO.** A strategy is invalid until evidence accumulates
  and validation gates pass. The platform's job is disciplined rejection, not
  alpha discovery.
- **The platform is a multiple-testing machine.** Every strategy, parameter
  set, symbol filter, window, regime test, holdout touch, ML choice and
  portfolio rule is part of one global search space and must be logged.
- **ML is OFF by default** (`ML_ENABLED = False`). It must beat the non-ML
  walk-forward system on holdout/new data before it may be enabled.
- **Short strategies are BLOCKED** from promotion until borrow/locate/financing/
  PDT are modeled.

---

## 1. Stack and layout

- Python >= 3.11. Packaging via `pyproject.toml` (PEP 621). Tests run with
  `pytest` and `pythonpath = ["src"]` (no install step required).
- **Foundation code (`src/core`, `src/config`, `src/registry`) is stdlib-only**
  (`sqlite3`, `dataclasses`, `hashlib`, `json`, `datetime`, `subprocess`,
  `importlib.metadata`). This keeps the registry and its tests runnable with
  nothing installed but `pytest`. Heavier deps (numpy/pandas/pyyaml) are for
  later stages and must not be imported by foundation modules' tested paths.

Directory tree (foundation):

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
    core/         # run metadata, env fingerprint, content hashing  [REAL CODE]
    config/       # config load / freeze / hash                     [REAL CODE]
    registry/     # Global Trial Registry (hard dependency)         [REAL CODE]
    data/         # ingestion, validation, snapshots                [INTERFACES]
    features/     # point-in-time features, no-future interface     [INTERFACES]
    strategies/   # Strategy ABC, registry, short-block             [INTERFACES]
    backtest/     # engine, broker, execution, costs, metrics       [__init__ + docs]
    execution/    # capacity / market impact                        [__init__ + docs]
    optimization/ # walk-forward, grid/random search                [__init__ + docs]
    validation/   # canaries, DSR, PBO, robustness, holdout         [__init__ + docs]
    portfolio/    # allocator, risk model, correlation, constraints [__init__ + docs]
    risk/         # pre-trade gate, kill switch                     [__init__ + docs]
    ml/           # OFF by default                                  [__init__ + docs]
    live/         # DISABLED (research-only)                        [__init__ + docs]
    monitoring/   # drift / alerts                                  [__init__ + docs]
```

**Foundation altitude rule.** Only `core`, `config`, `registry`, `data`,
`features`, `strategies` get authored code this stage. All other packages exist
as `__init__.py` with a docstring contract; their interfaces are specified in
`docs/module_interfaces.md`, NOT stubbed as empty files. We do not create
speculative `NotImplementedError` files for stages weeks away. Document the
contract; build it when its stage arrives.

---

## 2. Naming conventions

- **experiment_id**: `exp_<YYYYMMDD>_<shortslug>_<8hexconfighash>` (e.g.
  `exp_20260529_macd_rsi_a1b2c3d4`). Time component is the date the experiment
  was registered.
- **prereg_id**: `prereg_<YYYYMMDD>_<shortslug>_<6hex>`.
- **snapshot_id**: `snap_<source>_<universe-slug>_<YYYYMMDD>_<12hex-content-hash>`.
- **decision_id**: `dec_<YYYYMMDD>_<6hex>`.
- **config_hash**: first 12 hex chars of the SHA-256 of the canonicalized
  (sorted-keys, UTF-8 JSON) frozen config.
- **data_hash**: SHA-256 (full 64 hex) of snapshot content; first 12 used in ids.
- Code shorthand belongs in code/docs; doc prose leads with plain English
  (see section 9).

---

## 3. Reproducibility standard (what every experiment pins)

Bit-for-bit is NOT required. Decision-reproducibility IS. A reviewer must be
able to re-derive the same GO/NO-GO verdict from the logs even if floats differ
slightly. Every experiment records `RunMetadata`:

`src/core/metadata.py` -> dataclass `RunMetadata`:

- `experiment_id: str`
- `code_version: str`         # git commit SHA (or "uncommitted+<sha>" if dirty)
- `code_dirty: bool`          # working tree had uncommitted changes
- `data_source: str`          # e.g. "yahoo", "alpaca", "polygon", "databento"
- `data_hash: str`            # snapshot content hash
- `seed: int`
- `config_hash: str`
- `python_version: str`
- `platform: str`             # OS / arch
- `key_package_versions: dict[str, str]`  # numpy, pandas, etc. when used
- `created_at: str`           # ISO-8601 UTC, caller-supplied (never wall-clock magic)
- `prereg_id: str | None`

`src/core/repro.py` provides:
- `content_hash(data: bytes) -> str` (SHA-256 hex)
- `config_hash(config: dict) -> str` (canonical JSON -> SHA-256, 12 hex)
- `git_commit() -> tuple[str, bool]` (sha, dirty) via `subprocess`, tolerant of
  "not a git repo"
- `capture_run_metadata(...) -> RunMetadata`

Time rule: callers pass timestamps in; helpers never silently read wall-clock
where it would harm reproducibility of logged records.

---

## 4. Global Trial Registry (the hard dependency)

Authoritative doc: `docs/global_trial_registry.md`. Storage: a single SQLite
file (`registry.db` by default, path configurable / in-memory for tests),
chosen for queryable, ACID, single-file reproducibility. Source of truth.

### 4.1 Tables / record schemas (`src/registry/schema.py`)

- **trials**: `trial_id` (pk), `experiment_id`, `prereg_id` (nullable),
  `kind` (enum: backtest | search | walk_forward | robustness | regime |
  holdout_touch | ml | portfolio | reality_check | other), `strategy_name`,
  `params_json`, `symbol_set_json`, `window_json` (train/test/step/anchored),
  `data_source`, `data_hash`, `code_version`, `code_dirty`, `seed`,
  `config_hash`, `ranking_metric`, `objective`, `thresholds_json`,
  `result_json`, `created_at`, `notes`.
- **pre_registrations**: `prereg_id` (pk), `experiment_id`, `hypothesis`,
  `candidate_desc`, `metric`, `threshold_json`, `symbol_set_json`,
  `window_json`, `gate` (research|paper|small_live|scale), `created_at`,
  `status` (open|consumed|rejected), `consumed_by_trial_id` (nullable).
- **decisions**: `decision_id` (pk), `experiment_id`, `prereg_id` (nullable),
  `verdict` (GO|NO_GO|HOLD), `gate`, `rationale`, `evidence_json`
  (trial ids + metrics referenced), `alpha_spent`, `created_at`.
- **error_budget**: `budget_id` (pk), `name`, `alpha_total`, `alpha_spent`,
  `created_at`, `updated_at`.  + **budget_ledger**: `entry_id` (pk),
  `budget_id`, `decision_id` (nullable), `holdout_touch_id` (nullable),
  `alpha_delta`, `reason`, `created_at`.
- **holdout_touches**: `holdout_touch_id` (pk), `prereg_id`, `candidate_desc`,
  `metric`, `threshold_json`, `as_of_start`, `as_of_end`, `result_json`,
  `alpha_spent`, `created_at`. (Stage-11 engine fills behavior; foundation
  provides schema + append API.)
- **lineage_edges**: `edge_id` (pk), `parent_strategy`, `child_strategy`,
  `reason`, `motivation` (theory|failed_result|post_holdout|other),
  `param_changes_json`, `created_at`. (Stage-9 graph fills analysis; foundation
  provides schema + append API.)

Mandatory non-null on every trial: `data_source`, `data_hash`, `code_version`,
`seed`, `config_hash`. A trial missing any of these must be rejected at write
time.

### 4.2 API (`src/registry/trial_registry.py` -> class `TrialRegistry`)

- `__init__(db_path: str | None = None)` (None / ":memory:" -> in-memory)
- `init_schema() -> None` (idempotent DDL)
- `register_trial(record: TrialRecord) -> str` (validates mandatory fields,
  inserts, returns trial_id; raises `RegistryError` if invalid)
- `get_trial(trial_id) -> TrialRecord`
- `list_trials(**filters) -> list[TrialRecord]`
- `count_trials(**filters) -> int`
- `log_decision(decision: Decision) -> str`
- `create_preregistration(p: PreRegistration) -> str`
- `get_preregistration(prereg_id) -> PreRegistration`
- `consume_preregistration(prereg_id, trial_id) -> None` (open -> consumed)

### 4.3 Fail-closed mechanism (`src/registry/guard.py`)

The platform must make unregistered experiments impossible by default. Provide
a context manager:

```python
with registered_experiment(registry, prereg_id, run_metadata) as trial_ctx:
    # ... run backtest; on success trial_ctx.record_result(result) ...
```

Rules enforced (these are the Stage-6 gate, previewed now):
- entering requires an existing OPEN pre-registration whose id matches;
  otherwise raise `UnregisteredExperimentError`.
- `run_metadata` must carry all mandatory fields; otherwise raise.
- on clean exit a trial row is written and the pre-registration consumed.
- if the body raises, no result is recorded but the attempt is still logged
  (kind/notes capture the failure) - experiments cannot run "off the books".

### 4.4 Error budget (`src/registry/error_budget.py` -> class `ErrorBudget`)

Family-wise alpha budget. Default `alpha_total = 0.05`.
- `spend(alpha_delta: float, reason: str, decision_id=None, holdout_touch_id=None) -> None`
- `remaining() -> float`
- `is_exhausted() -> bool` (remaining <= 0)
- `require_available(alpha_delta) -> None` (raise `BudgetExhaustedError` if the
  spend would overdraw). When exhausted, no further promotion is allowed without
  an explicit, logged reset/re-derivation protocol.

### 4.5 Effective trials (`src/registry/effective_trials.py`) - placeholder

`estimate_effective_trials(trials, correlation_haircut: float | None = None) -> float`.
Foundation default: return the raw count, with a documented TODO and a hook for
a correlation-based haircut (Stage 9 fills the real estimator using the lineage
graph and parameter/window correlations). MUST NOT pretend to be the real thing
- docstring states it is a conservative placeholder (raw count = no haircut).

---

## 5. Config contracts (`src/config/`)

Authoritative doc: `docs/config_contracts.md`.
- Configs are YAML under `configs/` (`base.yaml` + experiment overrides). YAML
  parsing uses PyYAML at load time only; **the hashing/freezing API operates on
  plain dicts** so unit tests need no third-party deps.
- `load_config(path) -> dict` (deep-merges base + override; PyYAML).
- `freeze(config: dict) -> MappingProxy/frozen dict` (no mutation after freeze).
- `config_hash(config: dict) -> str` (canonical sorted-key JSON -> SHA-256, 12 hex).
- **Frozen-before-search rule**: ranking metric, composite-score weights, hard
  constraints, walk-forward windows and symbol universe must be fixed and hashed
  BEFORE results are seen. Changing them after seeing results is a new trial and
  spends budget. Composite scores are discouraged; if used, weights are frozen,
  versioned, and logged.

---

## 6. Key interfaces other modules must match (specified, mostly built later)

These signatures are fixed here so docs and near-term code agree.

### 6.1 Strategy (`src/strategies/base.py`)

```python
class Strategy(ABC):
    name: str
    long_only: bool = True          # short strategies blocked until modeled
    short_enabled: bool = False     # requires risk-gate approval + cost model

    @abstractmethod
    def parameter_grid(self) -> list[dict]: ...

    @abstractmethod
    def generate_signals(self, data, params: dict) -> "SignalFrame": ...
```

- `SignalFrame`: typed container of target positions/weights indexed by
  timestamp and symbol, generated using only point-in-time data. Foundation
  defines the type + column contract; full impl with pandas arrives in Stage 3.
- A short-enabled strategy with no cost model must be rejected by the registry
  guard / promotion path (`assert_shorting_modeled()` raises).
- `src/strategies/registry.py`: `StrategyRegistry` (name -> class), `register`,
  `get`, `all_names`.

### 6.2 No-future feature access (`src/features/no_future_interface.py`)

```python
class NoFutureFeatureAccess(ABC):
    @abstractmethod
    def as_of(self, timestamp): ...      # returns ONLY data at/<= timestamp
    @abstractmethod
    def window(self, end_ts, lookback): ...  # past-only, no centered windows
```
Forbidden by construction: future bars, centered rolling windows, full-sample
normalization, fit-before-split, global imputation/selection.

### 6.3 Kill switch states (`src/risk/`, documented now, built Stage 13)

Enum: `STOP_NEW_ORDERS | CANCEL_OPEN | FLATTEN | DISABLE_STRATEGY | DISABLE_PLATFORM`.

### 6.4 Data source guard (`src/data/`)

`class DataSource(Enum): YAHOO, ALPACA, POLYGON, DATABENTO`.
`assert_same_source(a, b)` raises if a metric comparison spans two sources.

---

## 7. Promotion gates (authoritative: docs/stage_gates.md)

Four gates, NO-GO until all conditions for the gate pass. Each promotion
decision and holdout touch spends from the family-wise error budget.

- **Research gate**: no leakage; canaries pass quantitative thresholds;
  pure-noise pipeline rejects all; positive walk-forward net of realistic
  costs; acceptable drawdown; minimum trade count; no major concentration;
  registry logging complete.
- **Paper gate**: PBO < 20%; DSR-adjusted Sharpe positive on effective trial
  count; pre-registered majority-symbol pass; stable parameter neighborhood;
  survives realistic cost model; error budget available; holdout not casually
  touched.
- **Small-live gate** (DESIGN-ONLY in this build): locked-holdout pass;
  pre-registration complete; budget spent+available; paper engineering pass;
  signal parity pass; risk engine verified; kill switch tested; live test plan
  approved. *Not reachable in a research-only build.*
- **Scale gate** (DESIGN-ONLY): live performance consistent with expectation;
  no unacceptable drift; risk acceptable; capacity not exceeded; budget
  reviewed; human approval. *Not reachable in a research-only build.*

Primary ranking metric everywhere: **DSR-adjusted Sharpe, net of realistic
costs.** Max drawdown, turnover, concentration, trade count, profit factor,
exposure and cost survival are HARD CONSTRAINTS, not score addends. Raw return
may never be the sole ranking metric.

---

## 8. Non-negotiable rejection rules (docs/no_go_log.md references these)

Reject if any: leakage canary fails; shuffled labels retain edge; pure-noise
data yields survivors; PBO high; DSR-adjusted Sharpe not positive after
effective trials; performance dies under realistic costs; depends on one trade /
one symbol / one month; lives only in a tiny parameter island; data source
changed without re-validation; holdout reused improperly; registry logging
incomplete; signal parity fails; paper/live diverges from backtest; risk gate
bypassable; strategy not reproducible within tolerance; decision not re-derivable
from logs.

---

## 9. Documentation conventions (every doc obeys these)

- **Lead with plain English.** Each doc opens with a short "what this does / why
  it matters" in human terms before any code identifiers, file paths, or jargon.
  Reader test: a non-technical co-founder should understand what the doc governs.
- Code shorthand (paths, class/field names) is allowed AFTER the plain-English
  framing, in parentheses or code blocks.
- ASCII only. No em dashes, smart quotes, ellipsis chars, emojis.
- Every governance doc states: why it exists, what it governs, where to resume,
  and the next concrete decision/action.
- Stage-gate entries use this shape:
  `Gate: <name>` / `Plain-English intent:` / `Pass only if (checklist):` /
  `Evidence required (registry artifacts):` / `Budget impact:`.

---

## 10. Mandatory baselines (every strategy compared against)

cash; buy-and-hold; fixed-parameter version; simple SMA crossover; non-ML
walk-forward optimizer. ML must beat the non-ML walk-forward optimizer on
genuinely new/holdout data or it is removed.
