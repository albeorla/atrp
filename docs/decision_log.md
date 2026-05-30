# ATRP v3.0 - Decision Log

## What this is and why it matters

This document is the permanent, append-only memory of every important choice
made about how the platform is built and governed. When someone later asks "why
on earth did we do it this way?", the answer is here, dated, with the reasoning
that was true at the time. Nothing in this file is ever edited or deleted; new
decisions are added to the bottom. If a past decision is reversed, that reversal
is a new dated entry, not an edit of the old one.

This log records design and governance decisions about the PLATFORM. It is not
the record of GO/NO-GO verdicts on individual strategies - those live in the
shared experiment database (the `decisions` table in `registry.db`) and in
`docs/no_go_log.md`. This file is the human-readable trail behind the platform's
own architecture.

Charter reference: `docs/foundation_charter.md` is the source these decisions
implement. Where this log and the charter ever appear to disagree, the charter
wins and a correcting entry is added here.

## Entry format

Each entry uses this shape, newest at the bottom:

```
### DEC-<n> - <short title>
- Date: <YYYY-MM-DD>
- Decision: <what was decided, plain English first>
- Rationale: <why, including what we rejected and the tradeoff accepted>
- Reversible?: <yes/no and what reversing would cost>
```

---

## Seed decisions (foundation)

### DEC-1 - Research-only scope, real-money trading disabled
- Date: 2026-05-29
- Decision: The platform is for research and disciplined rejection only.
  Simulated paper trading is the highest level it can reach. Real-money order
  submission is switched off in code: the live package
  (`src/live/`) exposes `LIVE_TRADING_ENABLED = False` and an
  `assert_live_disabled()` guard that raises on any attempt to trade live.
- Rationale: The purpose of this build is to prove that a rejection-first
  research discipline works, not to risk capital. Disabling live trading at the
  code level removes the temptation and the accident risk of a real order ever
  being sent. The two real-money stages (small-live, scale) are designed on
  paper but kept unreachable.
- Reversible?: No, not in this build. Enabling live trading would be a separate,
  later program with its own gates, risk verification, and human approval.

### DEC-2 - The experiment database is a single SQLite file
- Date: 2026-05-29
- Decision: The Global Trial Registry - the shared ledger that records every
  experiment, pre-registration, decision, and budget spend - is stored as one
  SQLite file (`registry.db` by default, with an in-memory option for tests).
- Rationale: We need a store that is queryable, transactional (all-or-nothing
  writes), reproducible, and easy to ship as a single artifact. SQLite gives us
  ACID guarantees and SQL queries with zero server to run and one file to hash,
  back up, or attach to a report. A heavier database server would add operational
  burden with no benefit at research scale. A flat file (CSV/JSON) would lose
  query power and transactional safety.
- Reversible?: Yes, with migration cost. The registry API
  (`src/registry/trial_registry.py`) hides the storage choice, so a future move
  to another store would touch the implementation, not callers.

### DEC-3 - Foundation code is standard-library only
- Date: 2026-05-29
- Decision: The foundation packages (`src/core`, `src/config`, `src/registry`)
  import only the Python standard library in their tested paths (`sqlite3`,
  `dataclasses`, `hashlib`, `json`, `datetime`, `subprocess`,
  `importlib.metadata`). Heavier libraries (numpy, pandas, PyYAML) belong to
  later stages and must not be imported by foundation modules' tested paths.
- Rationale: The registry and its discipline are the load-bearing core. Keeping
  them dependency-free means they run with nothing installed but the test
  runner, which keeps the most important part of the system simple, fast to
  test, and impossible to break with a dependency upgrade. YAML parsing happens
  only at config load time; the freezing and hashing API works on plain
  dictionaries so its tests need no third-party libraries.
- Reversible?: Yes in principle, but we will resist it. The dependency-free core
  is a deliberate quality boundary.

### DEC-4 - Source layout is src/<domain>
- Date: 2026-05-29
- Decision: Code is organized by domain under `src/` (for example `src/core`,
  `src/registry`, `src/backtest`, `src/validation`), with tests importing via
  `pythonpath = ["src"]` and no install step.
- Rationale: A domain-per-package layout makes the system's parts and their
  responsibilities obvious from the tree alone, keeps imports clean, and lets
  each stage own its package. Running tests against `src` directly avoids an
  install step and keeps the loop fast.
- Reversible?: Yes, but it would churn imports across the whole tree; not worth
  doing without a strong reason.

### DEC-5 - Foundation altitude rule: document later stages, do not stub them
- Date: 2026-05-29
- Decision: Only the foundation domains (`core`, `config`, `registry`, `data`,
  `features`, `strategies`) get authored code this stage. Every other package
  exists as an `__init__.py` carrying a docstring contract; its interface is
  specified in `docs/module_interfaces.md`, not stubbed as empty
  `NotImplementedError` files.
- Rationale: Speculative stubs for stages weeks away rot, mislead, and create
  busywork. Documenting the contract now keeps the design honest while letting
  each stage build its real code when it arrives. The interface signatures are
  fixed in docs so near-term code and later code agree.
- Reversible?: Yes; stubs would be added when a stage is actually started.

### DEC-6 - Machine learning is OFF by default
- Date: 2026-05-29
- Decision: Machine learning is disabled by default (`ML_ENABLED = False`). It
  may be turned on only after it beats the non-machine-learning walk-forward
  baseline on genuinely new or held-out data.
- Rationale: Machine learning multiplies the ways to overfit and the size of the
  search space. Forcing it to first beat a simple, transparent baseline on unseen
  data prevents us from adopting a complicated model that merely memorized the
  past. If it cannot beat the simple optimizer on new data, it is removed.
- Reversible?: Yes, by passing the baseline-beating bar; that is the intended
  path, not a reversal of the decision.

---

### DEC-7 - Idea generator is loose-coupled via a file, and the wall is physical
- Date: 2026-05-30
- Decision: The outside idea generator and the platform talk only through an idea
  file on disk. The platform (`src/intake/`) imports nothing from the generator,
  calls no model, and makes no network calls. Intake reads the file, rejects any
  idea that does not name its losing counterparty, its persistence reason, and a
  falsifier, and locks the rest into the registry as OPEN pre-registrations. The
  file format is specified in `docs/idea_generator_design.md`.
- Rationale: If the system that invents ideas can see backtest results, it can
  quietly reshape the story until the numbers look good - the most insidious way
  research fools itself. Keeping the two sides physically apart, with a file as
  the only contact point, means the generator can never read back a result. The
  mechanism-first completeness check blocks fluent-but-empty ideas at the door.
  We rejected importing the generator as a library (it would couple results back
  into idea creation) and rejected a network/API call (a live channel the
  generator could probe). The accepted tradeoff is a slightly more manual handoff
  in exchange for a wall that cannot be quietly crossed in code.
- Reversible?: Yes for the file contract and intake code; no for the wall itself.
  The no-import, no-model, no-network constraint is a deliberate quality boundary
  we intend to keep.

---

## Where to resume and next action

The foundation decisions above are seeded. The next decisions to record will
come from Stage 1 (data ingestion): specifically the data vendor choice and the
snapshot validation rules. When those are made, append them as DEC-8 onward.
Until then this log is current as of 2026-05-30.
