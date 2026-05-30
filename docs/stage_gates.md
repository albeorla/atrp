# ATRP v3.0 - Stage Gates

## What this is and why it matters

This document is the set of locked doors a trading strategy must pass through.
Each door is a gate. A gate has a single plain-English purpose, a checklist that
must ALL be true before the door opens, a list of the evidence that must already
exist in the shared experiment database before anyone may claim the gate is
passed, and a note on how much of our shared "luck budget" the passage costs.

The default state of every door is LOCKED. The verdict is NO-GO until the
checklist is fully satisfied and the evidence is on record. A gate is never
passed on judgment, opinion, or a good-looking chart. It is passed only when the
registry artifacts named below actually exist and the numbers clear the bar.

Two of the four promotion gates - small-live and scale - are DESIGN-ONLY in this
build. They are specified here for completeness, but real-money trading is
disabled (`src/live/` raises via `assert_live_disabled()`), so these gates are
UNREACHABLE. No path in this build can satisfy them.

Charter reference: `docs/foundation_charter.md` sections 7 (promotion gates),
8 (rejection rules), and 9 (the gate entry shape used below). The error budget
mechanics are in `docs/error_budget_policy.md`.

The "luck budget" mentioned throughout is the family-wise alpha budget. We get
one shared allowance of statistical luck (default total 0.05). Every promotion
decision and every touch of the final-exam holdout data spends some of it. When
it is gone, no further promotions are allowed without a logged reset protocol.

---

## Part A - Per-stage development gates

These gates govern advancing from one build stage to the next. They protect the
integrity of the platform itself, not the promotion of any single strategy.

Gate: Stage 0 -> Stage 1 (Foundation complete)
Plain-English intent: the rulebook, the reproducibility standard, and the shared
  experiment database all exist and work before any data or strategy code is
  written.
Pass only if (checklist):
  - The Global Trial Registry schema and API are implemented and pass tests.
  - Reproducibility metadata capture works (git SHA, data hash, seed, config
    hash, environment fingerprint).
  - Config load, freeze, and hash work on plain dictionaries with no third-party
    dependency in the tested path.
  - Foundation code imports standard library only in its tested paths.
  - All governance docs in `docs/` are seeded.
Evidence required (registry artifacts): passing test suite for `src/registry`,
  `src/core`, `src/config`; an `error_budget` row created with `alpha_total`.
Budget impact: none (no strategy promotion at this gate).

Gate: Stage 1 -> Stage 2 (Data foundation)
Plain-English intent: market data is ingested, validated, and frozen into named,
  content-hashed snapshots that any experiment can reference exactly.
Pass only if (checklist):
  - Snapshots are content-hashed and reproducible from their id.
  - The data-source guard rejects cross-vendor metric comparisons
    (`assert_same_source`).
  - Validation catches gaps, duplicates, and obvious bad bars.
Evidence required (registry artifacts): at least one `snapshot_id` recorded;
  data-source guard tests passing.
Budget impact: none.

Gate: Stage 2 -> Stage 3 (No-future features)
Plain-English intent: feature computation provably cannot see the future.
Pass only if (checklist):
  - Feature access exposes only at-or-before-timestamp data (`as_of`, `window`).
  - Centered windows, full-sample normalization, and fit-before-split are
    impossible by construction.
  - A leakage canary against the feature layer fails to find any future peeking.
Evidence required (registry artifacts): leakage canary trial logged with kind
  `robustness` showing no leakage.
Budget impact: none (canary is integrity tooling, not a promotion).

Gate: Stage 3 -> Stage 4 (Strategy framework)
Plain-English intent: strategies can be defined, registered, and produce target
  positions, with short strategies blocked.
Pass only if (checklist):
  - Strategy base class and registry work.
  - Signal container holds positions using point-in-time data only.
  - A short-enabled strategy with no cost model is rejected
    (`assert_shorting_modeled()` raises).
Evidence required (registry artifacts): strategy registry tests passing;
  short-block test passing.
Budget impact: none.

Gate: Stage 4 -> Stage 5 (Backtest engine)
Plain-English intent: a strategy can be simulated bar by bar through history
  without leaking future information.
Pass only if (checklist):
  - Engine produces a deterministic record from a fixed seed and snapshot.
  - No future bar is ever visible to a signal.
  - Results are written to the registry as `backtest` trials.
Evidence required (registry artifacts): `backtest` trials with all mandatory
  non-null fields (`data_source`, `data_hash`, `code_version`, `seed`,
  `config_hash`).
Budget impact: none.

Gate: Stage 5 -> Stage 6 (Realistic costs)
Plain-English intent: commissions, spreads, slippage, and financing are modeled,
  so zero-cost fantasies are exposed.
Pass only if (checklist):
  - Cost model is applied to every backtest by default.
  - A strategy that survives only at zero cost is flagged as failing.
Evidence required (registry artifacts): backtests recording net-of-cost metrics;
  cost-model parameters captured in `config_hash`.
Budget impact: none.

Gate: Stage 6 -> Stage 7 (Registry guard enforced)
Plain-English intent: it becomes impossible to run an experiment off the books.
Pass only if (checklist):
  - Entering an experiment requires an existing OPEN pre-registration whose id
    matches; otherwise `UnregisteredExperimentError` raises.
  - Missing mandatory metadata raises before any run.
  - On clean exit a trial is written and the pre-registration consumed; on
    failure the attempt is still logged.
Evidence required (registry artifacts): guard tests passing; a consumed
  pre-registration linked to its trial.
Budget impact: none.

Gate: Stage 7 -> Stage 8 (Walk-forward baseline)
Plain-English intent: the non-machine-learning rolling optimizer exists and is
  the bar machine learning must later beat.
Pass only if (checklist):
  - Train/test/step windows are frozen and hashed before results are seen.
  - Walk-forward produces out-of-sample results net of realistic costs.
Evidence required (registry artifacts): `walk_forward` trials with frozen
  `window_json` and `config_hash`.
Budget impact: none.

Gate: Stage 8 -> Stage 9 (Validation suite)
Plain-English intent: the rejection tooling that kills overfit strategies is in
  place and demonstrably rejects junk.
Pass only if (checklist):
  - Leakage canary, shuffled-label test, and pure-noise pipeline all REJECT
    when they should.
  - Deflated-Sharpe and probability-of-backtest-overfitting checks run.
Evidence required (registry artifacts): `robustness` and `reality_check` trials
  proving the suite rejects noise and shuffled labels.
Budget impact: none (integrity tooling).

Gate: Stage 9 -> Stage 10 (Lineage and effective trials)
Plain-English intent: we honestly count how many independent bets we really made
  by accounting for correlated strategy variants.
Pass only if (checklist):
  - Lineage edges are recorded for every variant relationship.
  - The effective-trial estimator replaces the raw-count placeholder with a
    correlation-aware estimate.
Evidence required (registry artifacts): `lineage_edges` populated; effective-trial
  estimate logged and used in downstream decisions.
Budget impact: none directly; changes how much budget future decisions cost by
  changing the effective trial count.

Gate: Stage 10 -> Stage 11 (Portfolio)
Plain-English intent: multiple strategies can be combined under risk and
  concentration constraints.
Pass only if (checklist):
  - Allocator respects hard constraints (concentration, exposure, turnover).
  - Correlation between strategies is modeled.
Evidence required (registry artifacts): `portfolio` trials with constraint
  checks recorded.
Budget impact: none.

Gate: Stage 11 -> Stage 12 (Holdout engine)
Plain-English intent: the locked final-exam dataset exists and every touch is
  charged to the budget.
Pass only if (checklist):
  - Holdout is locked and accrues over time, not reused casually.
  - Every touch writes a `holdout_touch` record and spends budget.
Evidence required (registry artifacts): `holdout_touches` rows with `alpha_spent`
  and a matching `budget_ledger` entry.
Budget impact: each holdout touch spends alpha.

Gate: Stage 12 -> Stage 13 (Reality check and reproducibility)
Plain-English intent: any verdict can be re-derived from the logs alone, and
  results reproduce within tolerance.
Pass only if (checklist):
  - A reviewer can re-derive the GO/NO-GO verdict from registry records.
  - Results reproduce within the documented tolerance from the same seed and
    snapshot.
Evidence required (registry artifacts): `reality_check` trials; decision rows
  whose `evidence_json` fully supports the verdict.
Budget impact: none.

Gate: Stage 13 -> Stage 14 (Risk engine and kill switch)
Plain-English intent: the pre-trade risk gate and the kill switch are built and
  verified under simulated conditions.
Pass only if (checklist):
  - Pre-trade risk gate cannot be bypassed.
  - Kill-switch states all function (`STOP_NEW_ORDERS`, `CANCEL_OPEN`,
    `FLATTEN`, `DISABLE_STRATEGY`, `DISABLE_PLATFORM`).
Evidence required (registry artifacts): risk-gate and kill-switch verification
  trials logged.
Budget impact: none.

Gate: Stage 14 (Paper trading - the ceiling of this build)
Plain-English intent: approved strategies run on simulated live money with
  signal parity against the backtest. This is as far as this build goes.
Pass only if (checklist):
  - Paper signals match backtest signals (signal parity).
  - No real-money order path is reachable (`assert_live_disabled()` still
    raises).
Evidence required (registry artifacts): paper-run trials; signal-parity check
  recorded; a `decision` row at the paper gate.
Budget impact: paper-gate promotion spends alpha (see Part B).

---

## Part B - The four promotion gates (charter section 7)

These gates govern promoting a single strategy toward money. The default is
NO-GO until all conditions for the gate pass. Each promotion decision and each
holdout touch spends from the family-wise alpha budget.

Across all gates the primary ranking metric is the deflated/deflation-adjusted
Sharpe ratio, net of realistic costs (the "DSR-adjusted Sharpe"). Maximum
drawdown, turnover, concentration, trade count, profit factor, exposure, and
survival under realistic costs are HARD CONSTRAINTS that must all be satisfied,
not points that can be traded off against return. Raw return alone may never be
the ranking metric.

Gate: Research gate
Plain-English intent: prove the strategy is not an artifact of leakage, luck, or
  free-money assumptions before it is taken seriously at all.
Pass only if (checklist):
  - No leakage detected.
  - Leakage and pure-noise canaries pass their quantitative thresholds.
  - A pure-noise pipeline rejects all survivors (noise produces no winners).
  - Positive walk-forward performance net of realistic costs.
  - Drawdown within the hard-constraint limit.
  - Minimum trade count met.
  - No major concentration in one symbol, trade, or period.
  - Registry logging is complete (no missing mandatory fields).
Evidence required (registry artifacts): `walk_forward`, `robustness`, and
  `reality_check` trials; a `decision` row with verdict and `evidence_json`
  referencing them.
Budget impact: a research-gate promotion spends alpha; the spend is recorded in
  `budget_ledger` against the decision.

Gate: Paper gate
Plain-English intent: prove the strategy holds up statistically once we account
  for how many things we tried, and that it survives realistic costs, before it
  runs on simulated live money.
Pass only if (checklist):
  - Probability of backtest overfitting (PBO) below 20 percent.
  - Deflated-Sharpe-adjusted Sharpe positive on the EFFECTIVE trial count (not
    the naive count).
  - Pre-registered majority of symbols pass.
  - Parameter neighborhood is stable (not a lone island).
  - Survives the realistic cost model.
  - Error budget still has room.
  - The holdout has not been casually touched.
Evidence required (registry artifacts): trials supporting PBO and DSR on
  effective trials; the consumed pre-registration; a `decision` row at gate
  `paper` with `alpha_spent` and a `budget_ledger` entry.
Budget impact: a paper-gate promotion spends alpha; recorded in `budget_ledger`.

Gate: Small-live gate  [DESIGN-ONLY / UNREACHABLE in this build]
Plain-English intent: the smallest possible real-money test, allowed only after
  the locked final exam is passed and the entire risk apparatus is verified.
  This build CANNOT reach this gate because real-money trading is disabled
  (`LIVE_TRADING_ENABLED = False`, `assert_live_disabled()` raises).
Pass only if (checklist) [for design reference only]:
  - Locked-holdout pass.
  - Pre-registration complete.
  - Budget both spent appropriately and still available.
  - Paper engineering pass.
  - Signal parity pass.
  - Risk engine verified.
  - Kill switch tested.
  - Live test plan approved by a human.
Evidence required (registry artifacts): would require a `holdout_touch` pass, a
  consumed pre-registration, and a `decision` at gate `small_live`. Not produced
  in this build.
Budget impact: would spend alpha for the holdout touch and the promotion. Not
  applicable here.

Gate: Scale gate  [DESIGN-ONLY / UNREACHABLE in this build]
Plain-English intent: scale capital on a strategy already proven in live trading,
  under drift and capacity monitoring with explicit human sign-off. UNREACHABLE
  here for the same reason as small-live: real-money trading is disabled.
Pass only if (checklist) [for design reference only]:
  - Live performance consistent with expectation.
  - No unacceptable drift.
  - Risk remains acceptable.
  - Capacity not exceeded.
  - Budget reviewed.
  - Human approval recorded.
Evidence required (registry artifacts): would require live-performance trials and
  a `decision` at gate `scale`. Not produced in this build.
Budget impact: reviewed, not necessarily spent. Not applicable here.

---

## Where to resume and next action

We are at Stage 0. The only gate in play is "Stage 0 -> Stage 1 (Foundation
complete)." The next concrete action is to confirm the registry, core
reproducibility, and config foundation pass their tests, then open Stage 1.

No promotion gate can be passed yet, and the two real-money gates can never be
passed in this research-only build.
