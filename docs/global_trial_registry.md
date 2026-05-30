# ATRP v3.0 - Global Trial Registry (deep-dive)

## What this document does and why it matters

This document explains the platform's permanent memory and why that memory is the
single most important safeguard against fooling ourselves. The platform exists to
reject bad trading strategies. The biggest way a research platform fools itself is
not one bad backtest; it is running thousands of backtests, parameter sweeps,
symbol filters, time windows, and tweaks, and then celebrating the handful that
looked good purely by chance. Try enough coin-flip strategies and some will show a
beautiful equity curve for no reason at all. The Global Trial Registry is the one
place that remembers every single thing the platform ever tried, so that when one
strategy finally looks good, we can ask the only honest question: good relative to
how many attempts? It turns a pile of disconnected experiments into one accountable
research history.

This is what statisticians call the multiple-testing or false-discovery problem,
and it is the reason per-strategy validation is not enough. A single strategy can
pass every test it is given and still be a fluke, because those tests do not know
about the other nine hundred strategies that were tried and discarded along the
way. Validation that only looks at one strategy in isolation is blind to the search
that produced it. The registry is the thing that sees the whole search.

This document governs the registry package (`src/registry/`). It is the
authoritative expansion of Foundation Charter section 4; where this doc and the
charter ever disagree, the charter is the seed and this doc is the bug. It covers:
the problem the registry solves, the SQLite storage and every recorded field of
every table, the fail-closed guard that makes unregistered experiments impossible,
the family-wise error budget and effective-trial accounting that price every
discovery against the whole search, pre-registration, holdout-touch logging, and
the strategy lineage graph. Read it before touching anything that writes to or
reads from the registry.

## Why per-strategy validation is insufficient

Imagine the platform tests one strategy and that strategy clears every gate: no
leakage, survives realistic costs, positive walk-forward performance, stable
parameter neighborhood. In isolation this looks like a discovery. But suppose the
platform tried that strategy as candidate number 847 in a long sweep. The same
luck that produces one good-looking backtest out of a thousand random tries is
exactly what we just observed. A test applied to one strategy cannot correct for
the 846 that came before, because the strategy does not carry the history of the
search in its own results.

The standard tools for honest evaluation all need a number that no single strategy
has on its own: how many independent things were really tried. The deflated Sharpe
ratio deflates an observed Sharpe by the number of trials. The probability of
backtest overfitting compares the best configuration against the field of all
configurations tried. A family-wise error budget allocates a fixed amount of
acceptable false-discovery risk across the entire research program, not per
experiment. Every one of these requires platform-level bookkeeping. That
bookkeeping is the registry. Without it, the corrections silently use a trial count
of one and the platform lies to itself by default.

## Storage: one queryable, transactional, single-file source of truth

The registry is a single SQLite database (`registry.db` by default; the path is
configurable, and tests use an in-memory database). SQLite was chosen on purpose:
it is queryable with plain SQL so "how many trials touched this symbol?" is a
one-line question; it is transactional (ACID) so a half-written trial cannot leave
the books inconsistent; and it is a single file, so the entire research history of
a decision is one reproducible artifact a reviewer can carry away and inspect. The
schema lives in `src/registry/schema.py`; the access class is `TrialRegistry` in
`src/registry/trial_registry.py`.

## The tables and every recorded field

The registry has six tables (plus the budget ledger that pairs with the error
budget). Each is described in plain terms first, then field by field.

### trials - every research action the platform ever took

This is the master log. One row per attempt: every backtest, search,
walk-forward run, robustness check, regime test, holdout touch, ML trial,
portfolio test, and reality check. If the platform did it, there is a row here.

Fields:

- `trial_id` (primary key): unique id for this attempt.
- `experiment_id`: the experiment this trial belongs to
  (`exp_<YYYYMMDD>_<shortslug>_<8hexconfighash>`).
- `prereg_id` (nullable): the pre-registration this trial answers, if any.
- `kind` (enum): the type of attempt, one of `backtest`, `search`,
  `walk_forward`, `robustness`, `regime`, `holdout_touch`, `ml`, `portfolio`,
  `reality_check`, `other`. This is what lets the registry count how many of each
  kind of test were run.
- `strategy_name`: which strategy was tested.
- `params_json`: the exact parameter set used, as JSON.
- `symbol_set_json`: which symbols were in play.
- `window_json`: the train/test/step/anchored window specification (the
  walk-forward configuration is itself a recorded search dimension).
- `data_source`: which data feed (yahoo, alpaca, polygon, databento).
- `data_hash`: the content hash of the exact data snapshot used.
- `code_version`: the git commit that produced this trial.
- `code_dirty`: whether the working tree had uncommitted edits.
- `seed`: the random seed.
- `config_hash`: the fingerprint of the frozen config.
- `ranking_metric`: the metric used to rank (the platform default is the
  deflated-Sharpe-adjusted Sharpe net of realistic costs).
- `objective`: what the trial was optimizing or testing.
- `thresholds_json`: the pass/fail thresholds applied.
- `result_json`: the outcome metrics produced.
- `created_at`: ISO-8601 UTC timestamp, supplied by the caller.
- `notes`: free text, including the failure reason when a run raised.

Mandatory non-null on every trial: `data_source`, `data_hash`, `code_version`,
`seed`, `config_hash`. A trial missing any of these is rejected at write time by
`register_trial`, which raises `RegistryError`. This is deliberate: a result that
cannot say which code, data, seed, and config produced it is not reproducible, so
it is not allowed onto the books at all.

### pre_registrations - what an experiment promised to test before it saw results

Pre-registration is the act of writing down, in advance, exactly what you are
testing and what would count as success, so you cannot move the goalposts after
seeing the numbers. One row per declared hypothesis.

Fields:

- `prereg_id` (primary key): `prereg_<YYYYMMDD>_<shortslug>_<6hex>`.
- `experiment_id`: the experiment this declaration belongs to.
- `hypothesis`: the claim being tested, in words.
- `candidate_desc`: a description of the candidate strategy or change.
- `metric`: the single metric the decision will rest on.
- `threshold_json`: the pre-committed pass threshold.
- `symbol_set_json`: the universe fixed in advance.
- `window_json`: the windows fixed in advance.
- `gate` (enum): which promotion gate this targets, one of `research`, `paper`,
  `small_live`, `scale`.
- `created_at`: ISO-8601 UTC timestamp.
- `status` (enum): `open`, `consumed`, or `rejected`.
- `consumed_by_trial_id` (nullable): the trial that fulfilled this
  pre-registration once it ran.

### decisions - every go / no-go / hold verdict

One row per promotion decision, with the evidence and the cost.

Fields:

- `decision_id` (primary key): `dec_<YYYYMMDD>_<6hex>`.
- `experiment_id`: the experiment decided on.
- `prereg_id` (nullable): the declaration this decision answers.
- `verdict` (enum): `GO`, `NO_GO`, or `HOLD`. The platform default is `NO_GO`.
- `gate`: which gate the decision is for.
- `rationale`: the reasoning, in words.
- `evidence_json`: the trial ids and metrics the decision rests on.
- `alpha_spent`: how much of the error budget this decision consumed.
- `created_at`: ISO-8601 UTC timestamp.

### error_budget and budget_ledger - the running tally of false-discovery risk

The error budget is a fixed allowance of acceptable false-positive risk for the
entire research program, spent down over time. The ledger records every spend so
the balance is auditable.

`error_budget` fields:

- `budget_id` (primary key).
- `name`: the budget's name (the platform has a family-wise default).
- `alpha_total`: the total allowance (default `0.05`).
- `alpha_spent`: how much has been consumed so far.
- `created_at`, `updated_at`: ISO-8601 UTC timestamps.

`budget_ledger` fields:

- `entry_id` (primary key).
- `budget_id`: which budget this entry belongs to.
- `decision_id` (nullable): the decision that caused this spend, if any.
- `holdout_touch_id` (nullable): the holdout touch that caused this spend, if any.
- `alpha_delta`: the amount spent in this entry.
- `reason`: why it was spent, in words.
- `created_at`: ISO-8601 UTC timestamp.

### holdout_touches - every time the locked-away data was looked at

The holdout is data the platform keeps sealed so it can serve as a final, honest
test. Every single look costs budget and is recorded, because a holdout that has
been peeked at repeatedly is no longer a clean test.

Fields:

- `holdout_touch_id` (primary key).
- `prereg_id`: the declaration that authorized this touch.
- `candidate_desc`: what was being checked against the holdout.
- `metric`: the metric evaluated.
- `threshold_json`: the pre-committed threshold.
- `as_of_start`, `as_of_end`: the date range of holdout data touched.
- `result_json`: the outcome.
- `alpha_spent`: the budget consumed by this touch.
- `created_at`: ISO-8601 UTC timestamp.

The foundation build provides this table's schema and an append API; the engine
that decides how much each touch costs and enforces the touch policy is filled in
Stage 11.

### lineage_edges - the family tree of strategies

Strategies are rarely independent. A new candidate is usually a tweak of an old
one, sometimes motivated by a failed result or by what was learned from a holdout
look. The lineage graph records those parent-child links so the effective-trial
estimator can later discount near-duplicate attempts instead of treating each
tweak as a fresh independent trial.

Fields:

- `edge_id` (primary key).
- `parent_strategy`: the strategy this one descends from.
- `child_strategy`: the descendant.
- `reason`: why the child was created, in words.
- `motivation` (enum): `theory`, `failed_result`, `post_holdout`, or `other`.
- `param_changes_json`: what changed between parent and child.
- `created_at`: ISO-8601 UTC timestamp.

The foundation build provides this table's schema and an append API; the graph
analysis that powers the real effective-trial haircut is filled in Stage 9.

## The fail-closed guard (charter 4.3)

A registry no one is forced to use is useless. The platform makes running an
unregistered experiment impossible by default, through a context manager in
`src/registry/guard.py`:

```python
with registered_experiment(registry, prereg_id, run_metadata) as trial_ctx:
    # run the backtest; on success: trial_ctx.record_result(result)
```

The rules it enforces (these are the Stage-6 gate, previewed now):

- Entering requires an existing OPEN pre-registration whose id matches the one
  passed in. If there is none, it raises `UnregisteredExperimentError`. You
  cannot run an experiment you never declared.
- The `run_metadata` must carry all mandatory fields (data source, data hash,
  code version, seed, config hash). If any is missing, it raises. An experiment
  that cannot prove how it was run does not get to run.
- On a clean exit, a trial row is written and the pre-registration is marked
  consumed. The declaration and the result are linked.
- If the body raises, no result is recorded, but the attempt is still logged
  (its kind and notes capture the failure). Experiments cannot run "off the
  books" by crashing; even a failed attempt leaves a footprint, so the trial
  count the statistics rely on is never silently understated.

Fail-closed means the safe state is the default. The absence of registration is
not a warning; it is a hard stop.

## Pre-registration

Pre-registration is how the platform stops itself from moving the goalposts.
Before an experiment runs, the researcher writes down the hypothesis, the single
metric the decision will rest on, the pass threshold, the symbol universe, the
windows, and which gate is being targeted, via
`create_preregistration(p: PreRegistration) -> str`. That declaration sits in the
`open` state. When the matching experiment runs through the guard and succeeds,
`consume_preregistration(prereg_id, trial_id)` flips it to `consumed` and links it
to the trial that fulfilled it. A declaration can also be `rejected`.

This connects to the config layer's frozen-before-search rule: the ranking metric,
any composite-score weights, the hard constraints, the windows, and the universe
must be fixed and hashed before results are seen. Pre-registration is the registry
side of that same discipline. Changing a pre-committed input after seeing results
is not an edit; it is a new declaration and a new trial that spends budget.

## The error budget and effective-trial accounting

The error budget is the family-wise alpha allowance for the whole platform,
implemented as `ErrorBudget` in `src/registry/error_budget.py` with a default
`alpha_total = 0.05`. "Family-wise" is the key word: the 5 percent is not per
strategy and not per experiment; it is the total acceptable false-discovery risk
across the entire research program. Every promotion decision and every holdout
touch spends from it.

Interface:

- `spend(alpha_delta, reason, decision_id=None, holdout_touch_id=None) -> None`
  records a spend and writes a ledger entry.
- `remaining() -> float` returns the unspent balance.
- `is_exhausted() -> bool` is true when the remaining balance is at or below zero.
- `require_available(alpha_delta) -> None` raises `BudgetExhaustedError` if the
  proposed spend would overdraw.

When the budget is exhausted, no further promotion is allowed without an explicit,
logged reset or re-derivation protocol. You cannot quietly keep promoting once the
platform has spent its allowance; reopening the budget is itself a recorded,
deliberate act.

Effective-trial accounting is the other half of honest correction. The raw number
of trials overstates how much independent searching happened, because many trials
are near-duplicates (the same strategy with one parameter nudged, the same idea on
an overlapping window). The honest corrections need the effective number of
independent trials, which is smaller. This lives in
`src/registry/effective_trials.py`:

```python
def estimate_effective_trials(trials, correlation_haircut: float | None = None) -> float
```

In the foundation build this returns the raw count, with no haircut, and its
docstring states plainly that it is a conservative placeholder, not the real
estimator. Conservative is the safe direction here: assuming every trial is fully
independent inflates the trial count, which makes the deflated-Sharpe and
overfitting corrections harsher, which makes the platform reject more, not less.
The real correlation-aware estimator is filled in Stage 9 using the lineage graph
and the parameter/window correlations to discount near-duplicates. It must never
pretend to already be that real estimator.

## Holdout-touch logging

The locked holdout is the platform's final clean test, and its cleanliness is
spent the moment it is looked at. Every touch writes a `holdout_touches` row
recording what was checked, against which metric and threshold, over which date
range, with what result, and how much budget it cost. The budget spend for a
touch is recorded in the ledger with the `holdout_touch_id` set, so the holdout's
contribution to total alpha spent is auditable on its own. A strategy that needs
many holdout looks to pass is a strategy whose holdout is already contaminated,
and the touch log is what makes that visible. The foundation build ships the
schema and the append path; Stage 11 fills in the policy engine that prices each
touch and enforces the limits.

## Lineage

The lineage graph (`lineage_edges`) is how the platform knows that candidate 848
is really candidate 847 with one knob turned, rather than a fresh independent
idea. Each edge links a parent strategy to a child, records why the child was
created and what motivated it (a theory, a failed result, a post-holdout
observation, or other), and captures the parameter changes. This is what later
lets the effective-trial estimator discount correlated attempts instead of
counting each tweak as a new coin flip. The foundation build ships the schema and
the append API; Stage 9 fills in the graph analysis that turns these edges into
the correlation haircut.

## How the registry accounts for the whole research history

Putting the pieces together: the trials table is the complete record of what was
tried; pre-registrations bind each experiment to a claim made in advance;
decisions record the verdicts and what they cost; the error budget caps total
false-discovery risk across everything; the holdout touches account for every use
of the final clean test; the lineage graph captures how attempts are related; and
the effective-trial estimator turns the raw history into the honest independent
count the statistics need. Per-strategy validation looks at one row. The registry
looks at the whole table, and only from the whole table can the platform answer
the question that actually matters: given everything we have ever tried, is this
result still surprising?

## Where to resume and the next concrete action

Resume by confirming the foundation build's registry implementation matches this
doc and Foundation Charter section 4 exactly: the six tables and the budget
ledger with every field above, the `TrialRegistry` API, the fail-closed guard,
the `ErrorBudget`, and the conservative `estimate_effective_trials` placeholder.
The next concrete action is to verify, with tests, that `register_trial` rejects a
record missing any mandatory field and that `registered_experiment` raises without
a matching open pre-registration. The later-stage work named here (the holdout
policy engine in Stage 11, the lineage graph analysis and the real
effective-trial haircut in Stage 9) is scheduled, not built; when those stages
arrive, build them against the schema and APIs this doc fixes, and reflect any
refinement back into the Foundation Charter so the two never drift.
