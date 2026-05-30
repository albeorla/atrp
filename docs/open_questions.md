# ATRP v3.0 - Open Questions

## What this is and why it matters

This document is the honest list of things we have NOT yet decided. Every item
here is a real, unresolved question whose answer will shape a later stage. We
write them down now so they are not quietly forgotten, not papered over with a
guess, and not decided by accident inside some line of code. An open question
stays open until a dated entry in `docs/decision_log.md` closes it.

These are genuine unknowns, not invented facts. Where we do not know an answer,
this document says so plainly. Nothing here should be treated as a decision; a
question is resolved only when it moves to the decision log with a date and
rationale.

Charter reference: `docs/foundation_charter.md`. Several of these questions are
explicitly left open by the charter (the effective-trial haircut, the holdout
behavior, the data source), which marks them as deliberately deferred to their
stage, not overlooked.

## Entry format

```
### OQ-<n> - <short question title>
- Question: <the unresolved question in plain English>
- Why it matters: <what downstream work depends on the answer>
- Blocks: <which stage or gate cannot be trusted until this is resolved>
- Status: OPEN
```

---

### OQ-1 - What is the realistic cost model calibrated against?
- Question: When we model commissions, spreads, slippage, and financing, what
  real-world source do we calibrate those numbers against so they are realistic
  rather than optimistic guesses?
- Why it matters: A strategy's entire verdict can flip on cost assumptions. If
  our costs are too low, we promote strategies that would lose money in reality;
  too high and we reject good ones. The deflated-Sharpe ranking metric is always
  net of these costs, so their calibration is load-bearing.
- Blocks: Stage 5 (realistic cost model) and every promotion gate that requires
  "survives realistic costs."
- Status: OPEN

### OQ-2 - How often does the holdout dataset accrue new data?
- Question: The locked final-exam holdout should grow over time so we are not
  forever testing on the same frozen slice. At what cadence does it accrue new
  market data, and what triggers an accrual?
- Why it matters: Touch the holdout too often and it stops being a true unseen
  exam; let it go stale and our final verdicts test on outdated regimes. The
  cadence interacts directly with how much budget each touch costs.
- Blocks: Stage 11 (holdout engine) and the paper/small-live gates that depend
  on a credible holdout.
- Status: OPEN

### OQ-3 - What method computes the effective-trial haircut?
- Question: The foundation uses a conservative placeholder that returns the raw
  count of trials with no haircut. What is the real method for discounting
  correlated variants down to an honest count of independent bets - and what
  inputs does it use (the lineage graph, parameter correlations, window
  overlap)?
- Why it matters: The deflated-Sharpe check is computed on the EFFECTIVE trial
  count. Overstate the count and we reject good strategies; understate it and we
  let overfit ones through. This is the single biggest lever on statistical
  honesty.
- Blocks: Stage 9 (lineage and effective trials) and the paper gate, which
  requires deflated Sharpe positive on the effective count.
- Status: OPEN (the charter explicitly leaves
  `estimate_effective_trials` as a documented placeholder until Stage 9).

### OQ-4 - How is the symbol universe pre-registered?
- Question: Before any search, the set of symbols we will trade must be fixed
  and hashed so we cannot cherry-pick symbols after seeing results. What is the
  exact procedure for pre-registering a symbol universe, and how do we handle
  delistings, additions, and survivorship over the test window?
- Why it matters: Choosing symbols after seeing which ones worked is a classic
  way to fool yourself. The frozen-before-search rule depends on a concrete
  pre-registration procedure for the universe.
- Blocks: Stage 1 (data ingestion universe definition), Stage 3 (strategy
  framework), and the research/paper gates' majority-symbol pass requirement.
- Status: OPEN

### OQ-5 - Which market data vendor do we use?
- Question: Which data source do we standardize on first - and in what priority
  order for later? The charter names Yahoo, Alpaca, Polygon, and Databento as
  recognized sources but does not pick one.
- Why it matters: Vendor choice affects data quality, point-in-time correctness,
  cost, coverage, and the realism of everything downstream. The data-source guard
  forbids comparing metrics across vendors, so switching vendors later forces
  re-validation.
- Blocks: Stage 1 (data ingestion). Until chosen, snapshots cannot be produced.
- Status: OPEN

### OQ-6 - What reproducibility tolerance counts as "the same verdict"?
- Question: We require decision-reproducibility, not bit-for-bit reproducibility:
  a reviewer must re-derive the same GO/NO-GO verdict even if floating-point
  numbers differ slightly. What numeric tolerance defines "slightly," and how do
  we test that a verdict is stable within it?
- Why it matters: Without a defined tolerance, "reproducible" is subjective, and
  the reality-check stage cannot pass or fail anything objectively.
- Blocks: Stage 12 (reality check and reproducibility audit).
- Status: OPEN

---

## Where to resume and next action

The most urgent open questions for the next stage are the data vendor choice
(OQ-5) and the symbol-universe pre-registration procedure (OQ-4), because both
block Stage 1. When either is decided, move it to `docs/decision_log.md` with a
date and rationale and mark it resolved here by appending a closing note (do not
delete the entry). This list is current as of 2026-05-29.
