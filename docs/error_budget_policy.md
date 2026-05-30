# ATRP v3.0 - Error Budget Policy

## What this is and why it matters

This document explains the platform's single most important defense against
fooling itself: a shared, finite allowance of statistical luck. Imagine you flip
enough coins and some will come up heads ten times in a row by pure chance. If
you test enough trading strategies, some will look brilliant for the same reason
- pure luck, not skill. The error budget is how we refuse to be fooled by that.

We start with one fixed allowance of "acceptable chance of a false positive"
(the family-wise alpha budget, default total 0.05, meaning a 5 percent overall
tolerance for being wrong by luck across the entire program). Every time we
promote a strategy or peek at the final-exam holdout data, we spend a slice of
that allowance. When it runs out, we are not allowed to promote anything new
until we go through a deliberate, logged reset. This forces us to be choosy: each
promotion is a real cost, so we cannot spray-and-pray.

This policy is the human-readable contract behind the budget machinery in the
shared experiment database (the `error_budget` and `budget_ledger` tables in
`registry.db`, driven by the `ErrorBudget` class in
`src/registry/error_budget.py`).

Charter reference: `docs/foundation_charter.md` sections 4.4 (error budget API)
and 7 (promotion gates spend budget). Related: `docs/stage_gates.md` notes which
gates charge alpha.

## The budget itself

- There is ONE family-wise alpha budget for the whole program. Its default total
  is 0.05. This is the total amount of luck-driven false-positive risk we are
  willing to accept across every promotion and holdout touch combined.
- The budget is stored as a row in the `error_budget` table with `alpha_total`
  and a running `alpha_spent`. The remaining allowance is
  `alpha_total - alpha_spent`.
- Every spend is itemized in the `budget_ledger` table: how much
  (`alpha_delta`), why (`reason`), and what it was tied to (a `decision_id`, a
  `holdout_touch_id`, or neither).

## What spends the budget

Two kinds of events spend alpha. Nothing else does.

1. PROMOTIONS. Every promotion decision through a gate (research gate, paper
   gate, and the design-only small-live and scale gates) spends alpha. The amount
   reflects the statistical claim being made at that gate. The spend is recorded
   as a `budget_ledger` entry tied to the `decision_id` of that promotion. A
   promotion that fails its gate produces a NO-GO and does not spend a promotion
   slice, but the underlying trials still count toward how many things we tried
   (which raises the effective-trial count and thus the bar for future claims).

2. HOLDOUT TOUCHES. Every time the locked final-exam holdout is touched, it
   spends alpha. Touching the holdout reveals information about unseen data, so it
   is expensive on purpose - it discourages casual peeking. The spend is recorded
   as a `budget_ledger` entry tied to the `holdout_touch_id`, and the
   `holdout_touches` row itself records the `alpha_spent`.

Before any spend, the caller checks `require_available(alpha_delta)`. If the
spend would overdraw the budget, it raises `BudgetExhaustedError` and the spend
does not happen. You cannot promote or touch the holdout on credit.

## Exhaustion behavior

The budget is exhausted when the remaining allowance reaches zero or below
(`is_exhausted()` returns true when `remaining() <= 0`).

When exhausted:

- No further promotions are allowed. Any attempt to spend more alpha raises
  `BudgetExhaustedError`.
- No further holdout touches are allowed.
- Strategies already promoted are unaffected; exhaustion blocks NEW claims, it
  does not retroactively reject past ones.
- The only way forward is the reset/re-derivation protocol below. There is no
  quiet workaround, no "just this once," and no second hidden budget.

This is intended. Running out of budget is a signal that we have made as many
honest statistical claims as our luck allowance permits, and that continuing
without a reset would mean lying to ourselves about how many things we tried.

## Reset and re-derivation protocol

A reset is a deliberate, logged event, never an automatic top-up. It is allowed
only when we can honestly justify a fresh allowance - for example because a
materially new and independent body of data has accrued (so new claims are not
just re-mining the same evidence), or because the program's scope has been
formally re-defined.

To reset:

1. Record the reason in `docs/decision_log.md` as a new dated decision: what
   changed, why a fresh allowance is justified, and what new total is set.
2. Write a `budget_ledger` entry documenting the reset (the `reason` field states
   it is a reset and references the decision-log entry).
3. Re-derive the budget: either create a new `error_budget` row for the new
   family of tests, or adjust `alpha_total` with a ledger entry explaining the
   re-derivation. Do not silently zero out `alpha_spent`.
4. The previous spending history stays in the ledger. Resets are append-only
   accounting, not erasure - the full trail of every prior spend remains
   auditable.

A reset that cannot point to genuinely new evidence or a genuine scope change is
not a reset; it is cheating, and it is forbidden.

## Where to resume and next action

At Stage 0 the budget row is created with the default total (0.05) and nothing is
spent yet (`alpha_spent = 0`). The next concrete action that touches this policy
is the first promotion decision (Stage 7 research gate), which will write the
first `budget_ledger` entry. Until then, the ledger is empty by design. This
policy is current as of 2026-05-29.
