# ATRP v3.0 - NO-GO Log

## What this is and why it matters

This document is the trophy case of rejected strategies. Every time the platform
says "no" to a strategy - which is the platform working as designed - we record
why, here, in plain language and with pointers to the evidence. A rejection is
not a failure to be hidden; it is the product. The whole point of this platform
is disciplined rejection, and this log is the running proof that the discipline
is real.

Recording rejections does three jobs. It stops us from quietly re-testing a dead
idea and forgetting it already failed. It builds a library of HOW strategies die,
which sharpens our intuition for what to reject faster next time. And it keeps us
honest: if a strategy that was once rejected is later revived, the log forces us
to confront what changed.

This log is the human-readable companion to the formal verdict records in the
shared experiment database (the `decisions` table in `registry.db`, where each
NO-GO verdict carries its `evidence_json` and the trials referenced). Every entry
here should point back to the registry decision and the trials that justified the
rejection.

Charter reference: `docs/foundation_charter.md` section 8 (rejection rules) and
section 7 (promotion gates). The default verdict for every strategy is NO-GO; an
entry is logged here whenever a strategy is rejected against one or more of the
rules below.

## The non-negotiable rejection rules (the criteria)

A strategy is REJECTED if ANY one of the following is true. These are not
weighted and they are not tradeable; a single failure is sufficient for NO-GO.

1. A leakage canary fails (the strategy can see information it should not).
2. Shuffled labels still retain an edge (the "signal" survives even when the
   answer key is scrambled, which means it was never real signal).
3. Pure-noise data yields survivors (random data produces apparent winners, so
   the pipeline is finding patterns that are not there).
4. The probability of backtest overfitting (PBO) is high.
5. The deflated-Sharpe-adjusted Sharpe is not positive after accounting for the
   effective number of trials.
6. Performance dies under the realistic cost model.
7. The result depends on a single trade, a single symbol, or a single month.
8. The result lives only in a tiny island of parameter values (no stable
   neighborhood).
9. The data source changed without re-validation.
10. The holdout (final-exam dataset) was reused improperly.
11. Registry logging is incomplete (a required field is missing, so the trial is
    not trustworthy).
12. Signal parity fails (the same strategy produces different signals across
    backtest and paper).
13. Paper or live results diverge from the backtest.
14. The risk gate can be bypassed.
15. The strategy is not reproducible within the documented tolerance.
16. The decision cannot be re-derived from the logs alone.

## Entry template for a logged rejection

Copy this block for each rejection and fill it in. Newest entries go at the
bottom. Entries are append-only; a later revival or reversal is a new entry, not
an edit.

```
### NO-GO <decision_id> - <strategy name / short slug>
- Date: <YYYY-MM-DD>
- Experiment: <experiment_id>
- Pre-registration: <prereg_id or "none">
- Gate at which it was rejected: <research | paper | small_live | scale>
- Rule(s) triggered: <one or more numbers from the list above, with a one-line
  plain-English explanation of each>
- What we observed: <the concrete numbers or behavior that triggered the rule,
  e.g. "deflated Sharpe -0.4 on 312 effective trials" or "edge survived label
  shuffle">
- Evidence (registry artifacts): <trial_ids referenced; the decision row's
  evidence_json; any holdout_touch_id>
- Alpha spent: <amount charged to the family-wise error budget, if any>
- Verdict: NO-GO
- Notes / can it be revived?: <what, if anything, would have to change before
  this idea could be re-tested as a genuinely new trial>
```

---

## Logged rejections

(None yet. No strategies have been run or rejected in this build. This section
fills in as strategies are tested and rejected from Stage 7 onward. The empty
state is expected: at Stage 0 the foundation is still being built and no search
has occurred.)

---

## Where to resume and next action

This log is empty by design at Stage 0. The next concrete action that will
produce entries is the first walk-forward search and validation run (Stage 7-8),
where most candidate strategies are expected to be rejected. When that happens,
log each rejection here using the template above and link it to its `decisions`
row in `registry.db`. This document is current as of 2026-05-29.
