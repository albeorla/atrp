# ATRP v3.0 - Project Plan (16-stage gated program)

## What this is and why it matters

This document is the map of the whole project. It tells you, in order, every
chunk of work the platform is built from, what each chunk delivers, and which
chunk we are standing on right now. If you are new to the project or returning
after time away, read this first to learn where we are and what comes next.

The single most important thing to understand about this platform: its job is
to REJECT bad trading strategies, not to find good ones. Every strategy starts
out assumed worthless (verdict NO-GO) and stays that way until a mountain of
evidence forces a different conclusion. We are building a machine whose default
answer is "no," and the stages below are the obstacle course a strategy must
clear before that "no" can ever become a "yes."

This is a RESEARCH-ONLY build. The platform can study strategies and, at most,
run them on simulated paper money. It cannot place real-money orders. That
capability is switched off in code and stays off for this entire build. Stages
that would touch real money are designed on paper but are not reachable here.

Charter reference: the cross-cutting rules (file layout, schemas, gates, naming)
live in `docs/foundation_charter.md`. This plan must not contradict that charter.

## The NO-GO-by-default philosophy

Most trading research fails for a boring reason: people test thousands of ideas,
keep the handful that looked good by luck, and fool themselves into thinking they
found an edge. This is the multiple-testing trap. Our entire design fights it.

The rules we live by:

- A strategy is invalid until proven otherwise. The starting verdict is NO-GO.
- Every test we run anywhere on the platform counts against one shared budget of
  statistical luck. We track all of it so we cannot cheat by quietly trying many
  things and reporting only the winner. This shared accounting lives in the
  Global Trial Registry (a single tracked database, `registry.db`).
- We decide what counts as success BEFORE we look at the answer. Changing the
  goalposts after seeing results is treated as a brand-new test that costs
  budget. This is pre-registration.
- Machine learning is OFF by default. It is allowed only after it beats a simple,
  non-machine-learning baseline on data it has never seen.
- Strategies that bet on falling prices (short selling) cannot be promoted until
  the real-world costs and constraints of shorting are modeled.

If at any stage the evidence does not clearly clear the bar, the answer stays
NO-GO. That is the platform working correctly, not failing.

## Current status

- Stage: STAGE 0 (Foundation). In progress.
- Scope of this build: research-only. Paper trading is the ceiling. Real-money
  trading is disabled in code (`src/live/` exposes `LIVE_TRADING_ENABLED = False`
  and `assert_live_disabled()` which raises on any attempt).
- What exists right now: the rulebook (`docs/foundation_charter.md`), the
  governance docs in this folder, and the foundation code packages
  (`src/core`, `src/config`, `src/registry`) plus the interface contracts for
  `src/data`, `src/features`, `src/strategies`. All later packages exist only as
  documented contracts, not code.
- Machine learning: OFF (`ML_ENABLED = False`).
- Live trading: DISABLED.

## The 16 stages

Each stage delivers a concrete capability and ends at a gate. You do not advance
until the gate's evidence exists in the registry. Stages marked DESIGN-ONLY are
specified but not built or reachable in this research-only build.

### Stage 0 - Foundation (CURRENT)

Delivers: the rulebook, the file layout, the reproducibility standard, and the
Global Trial Registry (the shared experiment database that makes off-the-books
testing impossible). Foundation code is standard-library only so the registry
and its tests run with nothing installed but the test runner. Governance docs in
this folder are seeded here.

### Stage 1 - Data ingestion and snapshots

Delivers: pulling price/market data from a chosen vendor, validating it, and
freezing it into content-hashed snapshots so every experiment can name the exact
data it ran on. Establishes the data-source guard that forbids comparing metrics
across different vendors.

### Stage 2 - Point-in-time features

Delivers: feature computation that can only ever see data at or before a given
moment. Centered windows, full-sample normalization, and any other form of
peeking into the future are forbidden by construction (`NoFutureFeatureAccess`).

### Stage 3 - Strategy framework

Delivers: the strategy base class, the strategy registry, and the signal
container that holds target positions. Short strategies are blocked from
promotion here until their costs are modeled.

### Stage 4 - Backtest engine

Delivers: the simulator that walks a strategy through historical data bar by bar,
with a broker model, order execution, and bookkeeping. No future leakage allowed.

### Stage 5 - Realistic cost model

Delivers: commissions, spreads, slippage, and financing modeled realistically.
A strategy that only works with zero costs is a fantasy; this stage exposes that.

### Stage 6 - Registry guard enforcement

Delivers: the fail-closed mechanism that makes an unregistered experiment
impossible to run. You cannot start a backtest without an open pre-registration,
and every attempt (success or failure) is logged.

### Stage 7 - Walk-forward optimization

Delivers: the non-machine-learning baseline optimizer that fits on a training
window, tests on the next window, and rolls forward. This is the bar machine
learning must later beat.

### Stage 8 - Validation suite

Delivers: the rejection tooling - leakage canaries, pure-noise pipelines,
deflated-Sharpe and probability-of-backtest-overfitting checks, and robustness
tests. This is where most strategies die.

### Stage 9 - Lineage graph and effective trials

Delivers: the family tree of strategy variants and the honest estimate of how
many independent bets we really made, accounting for correlated variants. This
replaces the conservative placeholder count used in the foundation.

### Stage 10 - Portfolio construction

Delivers: allocation across multiple strategies, a risk model, correlation
handling, and hard constraints on concentration and exposure.

### Stage 11 - Holdout engine

Delivers: the locked, rarely-touched final exam dataset and the accounting that
charges budget every time it is touched. Touching the holdout is expensive on
purpose.

### Stage 12 - Reality-check and reproducibility audit

Delivers: confirmation that a strategy's verdict can be re-derived from the logs
alone, and that results reproduce within tolerance.

### Stage 13 - Risk engine and kill switch

Delivers: the pre-trade risk gate and the kill-switch states
(`STOP_NEW_ORDERS`, `CANCEL_OPEN`, `FLATTEN`, `DISABLE_STRATEGY`,
`DISABLE_PLATFORM`). Verified against simulated conditions.

### Stage 14 - Paper trading

Delivers: running approved strategies on simulated live money with signal-parity
checks against the backtest. This is the ceiling of this build.

### Stage 15 - Small-live (DESIGN-ONLY, unreachable here)

Designed: the smallest possible real-money test, gated behind a locked-holdout
pass and full risk verification. NOT built and NOT reachable in this
research-only build because real-money trading is disabled.

### Stage 16 - Scale (DESIGN-ONLY, unreachable here)

Designed: scaling capital on a proven live strategy under capacity and drift
monitoring with human approval. NOT built and NOT reachable in this
research-only build.

## Where to resume

The build is COMPLETE through its ceiling. Every buildable stage (0 through 14)
is implemented, tested, and committed, each behind an adversarially-verified gate:

  0 governance/architecture; 1 content-hashed data snapshots; 2 point-in-time
  features; 3 long-only strategy library; 4 no-fantasy-fill backtest engine;
  5 zero-cost-fantasy exposure (realistic costs by default); 6 fail-closed registry
  enforcement (no off-the-books runs); 7 walk-forward optimizer; 8 validation suite
  (leakage/shuffle/noise canaries, deflated Sharpe, PBO, robustness); 9 lineage
  families + correlation-aware effective trials (the deflated Sharpe is now computed
  from a real independent-bet count); 10 portfolio construction under hard
  constraints; 11 locked pay-to-peek holdout; 12 reproducibility + reality-check
  audit; 13 pre-trade risk gate + kill switch; 14 paper trading with signal parity.

Stages 15 (small-live) and 16 (scale) remain DESIGN-ONLY and UNREACHABLE: they
require real-money trading, which is disabled in this build. The live package
exposes `LIVE_TRADING_ENABLED = False` and `assert_live_disabled()` (raises), and
paper trading is the ceiling.

The next concrete actions are research/validation USAGE, not further platform
stages: pre-register a candidate, run it through walk-forward and the validation
suite, account for effective trials, and -- only if every gate passes -- touch the
holdout (spending alpha) and paper-trade it under signal parity. No strategy may be
promoted, and no real money may ever be touched, in this build. The verdict for
everything is NO-GO until the gates in `docs/stage_gates.md` say otherwise.
