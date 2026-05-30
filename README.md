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
project is laid out, what exists today, and how to set up and run its tests.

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
atrp/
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

## Current status: built through the paper-trading ceiling

The platform is now built and tested end to end, all the way up to its highest
permitted rung (paper trading). A candidate strategy can be run through the entire
disciplined pipeline and receive an honest GO / NO-GO verdict backed by logged
evidence.

What carries real, tested code today:

- The reproducibility spine, the config freeze-and-hash layer, and the shared
  logbook with its fail-closed guard and family-wise error budget (`src/core/`,
  `src/config/`, `src/registry/`).
- Data ingestion with a content-hashed snapshot contract, point-in-time features,
  and the strategy base class and registry (`src/data/`, `src/features/`,
  `src/strategies/`).
- The honest backtest engine with realistic costs and no-fantasy fills, the
  walk-forward optimizer, and the capacity / market-impact layer (`src/backtest/`,
  `src/optimization/`, `src/execution/`).
- The rejection machinery: leakage / shuffle / pure-noise canaries, probability of
  backtest overfitting (PBO), the deflated Sharpe ratio on correlation-aware
  effective trials, parameter-neighborhood robustness, realistic-cost survival,
  and the locked holdout with its pay-to-peek budget (`src/validation/`,
  `src/backtest/`).
- Portfolio construction under hard constraints, the pre-trade risk gate and kill
  switch, and paper trading with signal parity behind the live-disabled guard
  (`src/portfolio/`, `src/risk/`, `src/live/`).
- The promotion gates and the end-to-end orchestrator (`src/evaluation/`): a
  research gate and a statistical paper gate that fold all the evidence into one
  verdict, and `run_gauntlet()` in `src/evaluation/gauntlet.py`, which runs a
  single candidate through the whole pipeline in disciplined order. The capstone
  test (`tests/test_end_to_end_capstone.py`) proves a planted edge clears both
  gates while pure noise is refused.

Not yet built or off by design: machine learning stays off until it beats the
non-ML walk-forward system (`src/ml/`, `ML_ENABLED = False`), real-money trading
is disabled (`src/live/`, `LIVE_TRADING_ENABLED = False`), and the monitoring UI
(`src/monitoring/`, `dashboard/`) is still a placeholder.

---

## How to set up and run the tests

The platform now spans every stage through paper trading, so the full test suite
needs numpy, pandas, and PyYAML (the original foundation modules remain
stdlib-only). From the repo root, create a virtual environment, install the
project with its dev extras, and run pytest:

```
cd atrp
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The source tree is imported directly via `pythonpath = ["src"]` in
`pyproject.toml`, so no separate `PYTHONPATH` is needed once the package is
installed. Many guards are also exercised under assertion-stripping mode
(`python -O -m pytest`) to prove they raise real errors instead of relying on
`assert`.

---

## Where to start reading

Start with `docs/foundation_charter.md` for the binding contract, then
`docs/architecture.md` for the system map and `docs/data_flow.md` for the
pipeline. To see the whole thing work, read `run_gauntlet()` in
`src/evaluation/gauntlet.py` and the end-to-end capstone in
`tests/test_end_to_end_capstone.py`, which runs one candidate through every gate.
`docs/global_trial_registry.md` explains the shared logbook that all the
downstream statistics depend on.

---

## License

Released under the MIT License; see `LICENSE`. This is research and educational
software for evaluating trading strategies in simulation only - it is not
financial advice, and by design it cannot place real-money orders.
