# ATRP v3.0 - Configuration Contracts

## What this document is, in plain English

This document is the rulebook for how an experiment's settings are written down,
locked, and fingerprinted before anything runs. In trading research, the most
common way to fool yourself is to quietly change the rules after you have seen
the results - move the goalposts, reweight the score, swap the test window, drop
the symbols that did not work. This document exists to make that cheating
impossible to do by accident and obvious if done on purpose.

The core idea is simple: you decide your choices up front, you freeze them so
they cannot change, and you record a short fingerprint of those frozen choices.
Every result the experiment produces is stamped with that fingerprint. If anyone
later changes a choice, the fingerprint changes, and the result is treated as a
brand-new experiment that costs from a fixed budget - not a free re-run of the
old one.

A non-technical reader should come away understanding three things: settings live
in plain text files you can read and review; once an experiment starts searching,
its settings are frozen and cannot be edited mid-flight; and the fingerprint of
those settings is what lets a reviewer tie any result back to the exact rules that
produced it.

After this plain-English framing, the doc uses code shorthand (file paths,
function names, field names). This is the authoritative expansion of section 5 of
the seed contract in `docs/foundation_charter.md`; it must not contradict the
charter. Related docs: `docs/architecture.md` for where config sits in the
system, `docs/data_flow.md` for when configs are frozen in the pipeline, and
`docs/global_trial_registry.md` for how the fingerprint lands on trials.

Why this doc exists: to govern the settings lifecycle (write, merge, freeze,
hash, log) and the discipline that keeps results honest. What it governs: the
YAML file layout, the freeze-and-hash mechanism, the frozen-before-search rule,
the caution around composite scores, and how the config fingerprint feeds run
metadata and the shared logbook. Where to resume: this is a Stage 0 foundation
document; the next concrete action is in the final section.

---

## 1. YAML layout: base plus overrides

Settings live as human-readable YAML files under `configs/`. There is one shared
foundation file and any number of per-experiment override files:

- `configs/base.yaml` - the shared defaults every experiment inherits (for
  example the default ranking metric, default hard constraints, default
  walk-forward window shape, and the default symbol universe).
- `configs/<experiment>.yaml` - a per-experiment override that changes only what
  this experiment needs to change. It is deep-merged on top of the base.

Deep merge means the override is layered onto the base key by key, all the way
down nested structures: keys present only in the base are kept, keys present in
the override replace the base value, and nested dictionaries merge recursively
rather than the whole branch being wiped out. The result is one fully resolved
settings dictionary for the experiment.

Code surface: `load_config(path) -> dict` in `src/config/` performs the
deep-merge of base plus override using PyYAML. PyYAML is used at load time only;
everything downstream operates on a plain Python dictionary so the freezing and
hashing logic - and its unit tests - need no third-party libraries.

---

## 2. Freeze and hash

Once the resolved settings dictionary is built, it is frozen and fingerprinted
before the experiment is allowed to search.

Freeze means the settings become read-only: no code may mutate them after the
freeze point. This guarantees that the choices that were fingerprinted are
exactly the choices the experiment runs under, with no silent drift mid-run.

Code surface: `freeze(config: dict)` in `src/config/` returns a frozen mapping (a
read-only view, for example a `MappingProxyType`-backed structure) that rejects
mutation.

The fingerprint is a short hash of the frozen settings. It is computed by
canonicalizing the settings into a deterministic JSON string - keys sorted, UTF-8
encoded - and taking the SHA-256 of that string, then keeping the first 12
hexadecimal characters. Sorting keys is what makes the fingerprint deterministic:
two settings dictionaries with the same content but different key order produce
the same fingerprint.

Code surface: `config_hash(config: dict) -> str` in `src/config/` (canonical
sorted-key JSON, SHA-256, first 12 hex). This mirrors the same primitive in the
reproducibility spine (`config_hash(...)` in `src/core/repro.py`); the
foundation charter fixes `config_hash` as the first 12 hex characters of the
SHA-256 of the canonicalized frozen config. The identifier naming convention uses
this value: an experiment id has the shape
`exp_<YYYYMMDD>_<shortslug>_<8hexconfighash>`.

---

## 3. The frozen-before-search rule

This is the central discipline of the whole configuration system. Certain choices
must be fixed and fingerprinted before any results are seen, because letting them
change after the fact is exactly how a researcher manufactures a false positive.

The choices that must be frozen before search:

- the ranking metric (what counts as "better");
- any composite-score weights (see section 4);
- the hard constraints (the pass/fail limits on drawdown, turnover,
  concentration, trade count, and so on);
- the walk-forward windows (train length, test length, step, anchored versus
  rolling);
- the symbol universe (which instruments are in scope).

The rule: changing any of these after seeing results is not an edit to the same
experiment. It is a new experiment. It produces a new config fingerprint, it is
logged as a new trial, and it spends from the family-wise error budget like any
other attempt. This is what stops the silent goalpost-moving that inflates
multiple-testing luck. The platform is a multiple-testing machine; the only way
the statistical corrections downstream (the Deflated Sharpe Ratio, the
Probability of Backtest Overfitting, the effective-trial count) can be honest is
if every change of the rules is counted as another attempt.

In the pipeline, the freeze happens after the resolved settings are built and
before the search and backtest stages run; see `docs/data_flow.md`.

---

## 4. Composite-score caution

A composite score is a single number that blends several metrics together with
weights (for example "0.6 times Sharpe plus 0.4 times something else"). They are
discouraged, because blended weights are an easy place to hide overfitting: nudge
the weights until your favorite candidate wins, and you have manufactured a result
without anyone noticing.

The rule when a composite score is used at all:

- its weights are frozen before search like any other ranking choice;
- the weighting scheme is versioned, so a change to the weights is a visible,
  named change and a new experiment;
- the weights are logged with the trial so a reviewer can see exactly how the
  score was computed.

Even with a composite score, the platform's primary ranking metric everywhere is
the DSR-adjusted Sharpe ratio, net of realistic costs. The hard constraints
(maximum drawdown, turnover, concentration, trade count, profit factor, exposure,
cost survival) are pass/fail gates, not addends folded into a score, and raw
return may never be the sole ranking metric (see `docs/foundation_charter.md`
section 7).

---

## 5. How the config fingerprint feeds run metadata and trials

The config fingerprint is not just an internal detail; it is one of the load-
bearing fields that makes a result re-derivable and a trial valid.

It feeds the run metadata. Every experiment records a `RunMetadata` record
(`src/core/metadata.py`) that pins the experiment's full context, including the
`config_hash` field alongside the code version, code-dirty flag, data source,
data hash, random seed, Python version, platform, key package versions, creation
timestamp, and any pre-registration id. The reproducibility standard the platform
holds is decision-reproducibility: a reviewer must be able to re-derive the same
GO/NO-GO verdict from the logs even if floating-point values differ slightly. The
config fingerprint is what ties a verdict back to the exact frozen choices.

It feeds the shared logbook. Every trial written to the registry carries
`config_hash` as a mandatory, non-null field (`src/registry/schema.py`,
`src/registry/trial_registry.py`). A trial missing its config hash - or its data
source, data hash, code version, or seed - is rejected at write time. This is how
the freeze-and-hash discipline is enforced at the storage boundary: a result with
no fingerprint of its rules cannot be recorded, so it cannot count as evidence.

---

## 6. Where to resume

This is a Stage 0 foundation document. The config layer
(`load_config`, `freeze`, `config_hash` in `src/config/`) is authored and tested
this stage and is stdlib-only on its tested paths; PyYAML is touched only at file
load time.

Next concrete actions for a contributor:

1. Read `docs/global_trial_registry.md` to see how `config_hash` is enforced as a
   mandatory field on every trial.
2. Read `docs/data_flow.md` to see exactly where in the pipeline the freeze
   happens (after settings are resolved, before search).
3. Run the foundation test suite from the repo root - set the source path and run
   pytest: `PYTHONPATH=src python3 -m pytest -q`.
