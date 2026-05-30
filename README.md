# ATRP v3.0 - Adaptive Trading Research Platform

## What this is, in plain English

ATRP is a research workbench for trading strategies whose entire purpose is to
throw out bad ideas with discipline. It is not a tool for finding winners and it
is not a trading bot. It is a machine for saying "no" - honestly, repeatably, and
for documented reasons - to strategies that only look good because of luck,
hindsight, or wishful accounting.

The honest default answer about any strategy is NO-GO. A strategy stays NO-GO
until it survives a gauntlet of tests built specifically to catch the ways people
fool themselves in this field: peeking at the future, overfitting to noise,
getting lucky across thousands of quiet attempts, or ignoring the real costs of
trading. Only evidence that survives all of that can move a strategy forward, and
even then the highest rung this build can reach is paper trading (simulated
money), never real money.

This README is the front door. It explains what the platform is for, how the
project is laid out, what exists today, and how to run the foundation tests.

---

## The disciplined-rejection philosophy

Most trading-research software is built to help you discover a strategy that
looks profitable. That is exactly backwards and exactly dangerous: if you try
enough ideas, something will look profitable by pure chance. ATRP treats the
whole research program as one big multiple-testing problem. Every strategy, every
parameter set, every symbol filter, every time window, every regime test, every
touch of held-back data, and every machine-learning choice is one of many
attempts - and the more attempts there are, the higher the bar any single
survivor must clear.

The platform can only hold that bar if it can see every attempt that was ever
made. That is why its shared logbook (the Global Trial Registry) is a hard
dependency, not optional infrastructure: unregistered experiments are impossible
by design, so the true count of attempts is always known and the statistical
corrections downstream have honest inputs. Promotion is further throttled by a
fixed family-wise error budget that is spent every time a strategy is promoted or
the held-back data is touched, so the system cannot keep peeking until something
passes.

---

## Research-only scope (and no real-money trading)

This build is research and discipline only. Its output is evidence and verdicts,
not orders. Paper trading is the ceiling, and even paper trading is treated as an
engineering check that the signal-to-order-to-fill plumbing works - never as
proof that a strategy has an edge.

Two safety flags default to their safe values and are enforced in code:

- Real-money trading is off. The live layer declares
  `LIVE_TRADING_ENABLED = False` and provides `assert_live_disabled()`, which
  fails closed (raises) so any code path that ever tries to reach live trading
  hits a hard stop with a clear message. There are intentionally no live-trading
  API keys in `.env.example`.
- Machine learning is off (`ML_ENABLED = False`) until it proves it beats the
  simpler non-ML walk-forward system on genuinely new or held-back data.

Short-selling strategies are blocked from promotion until their real costs
(borrow, locate, financing, pattern-day-trader constraints) are modeled. The full
disabled-live policy and what flipping it would require is in
`docs/architecture.md`.

---

## How the repo and docs are organized

Top-level layout:

```
finsys/
  README.md            # this file
  pyproject.toml       # packaging + pytest config (Python >= 3.11)
  .env.example         # example environment file (no live keys, on purpose)
  docs/                # all policy + architecture documents
  configs/             # YAML config files (base + experiment overrides)
  scripts/             # entrypoints (later stages)
  dashboard/           # monitoring UI (later stages)
  data/snapshots/      # content-hashed data snapshots (gitignored)
  tests/               # pytest suite
  src/                 # the platform source, organized by domain
```

The documents in `docs/` (read in roughly this order):

- `docs/foundation_charter.md` - the seed contract that fixes the cross-cutting
  decisions (layout, schemas, gates, key interfaces). It is the single source of
  truth; every other doc and module must agree with it.
- `docs/architecture.md` - the system design: service boundaries, the package
  map, the high-level decision flow, the configuration strategy, the research-only
  scope, and the disabled-live policy.
- `docs/data_flow.md` - the end-to-end pipeline, station by station, from raw
  data to a GO/NO-GO verdict, marking what exists now versus later.
- `docs/config_contracts.md` - how an experiment's settings are written, frozen,
  fingerprinted, and logged, and the frozen-before-search discipline.
- `docs/glossary.md` - one plain-English sentence per load-bearing term.
- `docs/global_trial_registry.md` - the shared logbook's full schema, API, and
  fail-closed guarantees.
- `docs/module_interfaces.md` - the contracts for modules that are documented now
  and built in later stages.
- `docs/stage_gates.md` - the four promotion gates and their pass conditions.
- `docs/no_go_log.md` - the non-negotiable rejection rules and the record of
  rejected strategies.

The source tree under `src/` is organized by domain (reproducibility spine,
config, the shared logbook, data, features, strategies, backtest, execution,
optimization, validation, portfolio, risk, machine learning, live, monitoring);
see `docs/architecture.md` for what each domain does.

---

## Current status: Stage 0 (foundation)

The project is at its foundation stage. Following the foundation altitude rule in
`docs/architecture.md`, only some packages carry authored code today; the rest are
specified as documented contracts and will be built when their stage arrives.

- Real, tested code now: the reproducibility spine (`src/core/`), the config
  freeze-and-hash layer (`src/config/`), and the shared logbook with its
  fail-closed guard and error budget (`src/registry/`). These are stdlib-only on
  their tested paths, so the foundation suite runs with nothing installed but
  `pytest`.
- Interface-level code now: the data source guard and snapshot contract
  (`src/data/`), the no-future feature interface (`src/features/`), and the
  strategy base class and registry (`src/strategies/`).
- Documented contract only now: backtest, execution, optimization, validation,
  portfolio, risk, machine learning, live, and monitoring.

---

## How to run the foundation tests

The foundation suite is stdlib-only and needs no install step - the source tree
is imported directly via the test path configured in `pyproject.toml`. From the
repo root, set the source path and run pytest:

```
cd finsys
PYTHONPATH=src python3 -m pytest -q
```

(If you have installed the dev extras, `pytest -q` alone also works, since
`pyproject.toml` already sets `pythonpath = ["src"]`. Heavier dependencies such as
numpy, pandas, and PyYAML are for later stages and are not needed to run the
foundation tests.)

---

## Where to resume

Start with `docs/foundation_charter.md` for the binding contract, then
`docs/architecture.md` for the system map and `docs/data_flow.md` for the
pipeline. The next concrete action for a contributor is to run the foundation
test suite above and read `docs/global_trial_registry.md` to understand the
shared logbook that everything else depends on.
