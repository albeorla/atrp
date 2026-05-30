# ATRP v3.0 - Pre-Registration Template

## What this is and why it matters

This document is the form a researcher must fill in BEFORE running any search or
touching the final-exam holdout data. It is the platform's commitment device. By
writing down - in advance - what you are testing, what would count as success,
which symbols and dates you will use, and which gate you are aiming at, you make
it impossible to quietly move the goalposts after seeing the results.

Why this matters: the easiest way to fool yourself in trading research is to
test many things, then decide after the fact which result to believe and what
"success" meant. Pre-registration removes that freedom. Once you fill in this
form and register it, the success criteria are frozen and hashed. If you later
change the metric, the threshold, the symbol set, or the window after seeing
results, that is a brand-new test that spends fresh budget - not a free re-roll
of the old one.

The filled-in form is stored as a row in the shared experiment database (the
`pre_registrations` table in `registry.db`). It starts life OPEN. A trial cannot
run unless an OPEN pre-registration with a matching id exists; the registry guard
enforces this and raises `UnregisteredExperimentError` otherwise. On a successful
run the pre-registration is marked CONSUMED and linked to the trial that used it.

Charter reference: `docs/foundation_charter.md` sections 4.1 (the
`pre_registrations` schema), 4.3 (the fail-closed guard), and 5 (the
frozen-before-search rule).

## How to use this template

1. Copy the FORM block below into a new pre-registration (one per hypothesis you
   intend to test).
2. Fill in every field. Blank fields are not allowed; if a value is genuinely
   "all symbols" or "none," write that explicitly.
3. Register it via the registry API (`create_preregistration`). The platform
   assigns the `prereg_id` (shape `prereg_<YYYYMMDD>_<shortslug>_<6hex>`) and
   sets `status = open`.
4. Run your search or holdout touch INSIDE the registry guard, referencing the
   `prereg_id`. On success the trial is written and the pre-registration is
   consumed.
5. If you abandon the test, the pre-registration can be marked rejected rather
   than consumed. Do not delete it; the record of what you intended to test
   stays on the books.

## The form (copy this)

```
PRE-REGISTRATION
- experiment_id: <exp_<YYYYMMDD>_<shortslug>_<8hexconfighash>; assign when the
  frozen config is hashed>
- hypothesis: <the claim in plain English. What real-world effect do you believe
  exists, and why? e.g. "Stocks that gapped down on high volume tend to revert
  over the next 3 days.">
- candidate_desc: <the strategy or family being tested, in plain English, plus
  enough detail to reconstruct it. What signal, what entry/exit, long-only or
  short-enabled. Note: short-enabled candidates are BLOCKED from promotion until
  borrow/locate/financing/PDT are modeled.>
- metric: <the SINGLE primary ranking metric, frozen now. Default and expected:
  deflated-Sharpe-adjusted Sharpe, net of realistic costs. Raw return alone is
  never a valid ranking metric.>
- threshold_json: <the exact bar for success, as a machine-checkable object. The
  primary threshold (e.g. {"dsr_sharpe_min": 0.0}) PLUS the hard constraints that
  must all hold: max drawdown, minimum trade count, max concentration, max
  turnover, cost-survival. State numbers, not adjectives.>
- symbol_set_json: <the exact, frozen universe of symbols. List them or name a
  pre-registered universe id. Include how delistings/survivorship are handled. No
  adding or dropping symbols after results are seen.>
- window_json: <the exact, frozen time windows: train start/end, test start/end,
  step size, and whether anchored. For a holdout touch, the as-of start/end of
  the holdout slice being touched.>
- gate: <which promotion gate this aims at: research | paper | small_live |
  scale. Note: small_live and scale are DESIGN-ONLY and unreachable in this
  research-only build.>
- created_at: <ISO-8601 UTC timestamp, caller-supplied>
- status: open   (set by the platform; do not edit by hand)
```

## Field-to-schema mapping

Each form field maps directly to a column in the `pre_registrations` table so the
form and the database never drift apart:

- hypothesis -> `hypothesis`
- candidate_desc -> `candidate_desc`
- metric -> `metric`
- threshold_json -> `threshold_json`
- symbol_set_json -> `symbol_set_json`
- window_json -> `window_json`
- gate -> `gate` (research | paper | small_live | scale)
- experiment_id -> `experiment_id`
- created_at -> `created_at`
- status -> `status` (open | consumed | rejected)
- (on consumption) -> `consumed_by_trial_id` is filled with the trial id that
  used this pre-registration

The `prereg_id` primary key is assigned by the platform, not written by hand.

## The frozen-before-search rule (do not violate)

The metric, the success threshold, the composite-score weights (if any are used,
which is discouraged), the hard constraints, the walk-forward windows, and the
symbol universe must ALL be fixed and hashed BEFORE any result is seen. Changing
any of them after seeing results is not an edit - it is a new trial with a new
pre-registration that spends fresh budget. The whole value of this form
evaporates if it is filled in (or amended) after looking at the answer.

## Where to resume and next action

At Stage 0 no pre-registrations exist yet; the schema and the create/consume API
are in place (`src/registry/`). The next concrete action that uses this template
is the first walk-forward search (Stage 7), where a researcher copies the form
above, registers it, and runs the search inside the registry guard. This template
is current as of 2026-05-29.
