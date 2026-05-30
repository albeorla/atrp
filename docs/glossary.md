# ATRP v3.0 - Glossary

## What this document is, in plain English

This is the plain-English dictionary for the platform's load-bearing terms. The
field is full of jargon, and most of that jargon hides a simple idea. This
glossary gives each term one clear sentence a non-specialist can understand, so
that nobody has to be a quant to follow what the platform is doing or why a
strategy was rejected.

Use it as a reference, not a read-through. When a doc, a log entry, or a verdict
uses one of these terms, look it up here. The single source of truth for how
these terms are wired into the system is `docs/foundation_charter.md`; this
glossary explains what they mean, not how they are implemented.

Why this doc exists: to remove the jargon tax on anyone reading the platform's
docs and decisions. What it governs: shared vocabulary only. Where to resume:
after a term is clear, return to the doc that sent you here (often
`docs/architecture.md`, `docs/data_flow.md`, or `docs/stage_gates.md`).

---

## Terms

ATRP - the Adaptive Trading Research Platform, a research-only system whose job
is to reject bad trading strategies with discipline, not to discover winners.

GO / NO-GO / HOLD - the three possible verdicts on a strategy at a given gate;
the honest default is NO-GO, meaning "not proven, do not promote."

Disciplined rejection - the platform's guiding philosophy: assume every strategy
is worthless until it survives a gauntlet of tests designed to catch
self-deception.

Research-only scope - the rule that this build produces evidence and verdicts,
never real-money orders; paper trading is the highest rung it can reach.

Multiple-testing machine - the recognition that every idea, parameter, window,
and filter we try is one of many attempts, so any single good-looking result must
be discounted for how many attempts came before it.

Leakage - any way that information from the future sneaks into a strategy's
inputs, making a backtest look better than reality ever could.

Leakage canary - a deliberate test that probes for leakage; if it trips, the
strategy is rejected because its edge is an illusion from peeking at the future.

Point-in-time - using only the information that actually existed at or before a
given moment, never information that only became available later.

No-future interface - the coding contract that makes peeking at the future
impossible by construction, by only ever handing a strategy past-and-present data.

Walk-forward - testing a strategy the way you would actually run it: fit or pick
parameters on a past window, test on the next window it has never seen, then step
forward and repeat.

Anchored vs rolling window - two walk-forward styles; anchored keeps the training
window's start fixed and grows it, while rolling slides a fixed-length window
forward.

Backtest - a simulated replay of a strategy over historical data to estimate how
it would have performed.

Realistic costs - the trading frictions a backtest must include to be believable:
commissions, spreads, slippage, and market impact, not zero-cost fantasy trading.

Same-bar fantasy fill - the unrealistic assumption that you can trade at a price
in the same bar you decided to trade; ATRP forbids it by default because it
overstates results.

Market impact - the price movement your own trading causes; the bigger your order
relative to the market, the worse the price you actually get.

Capacity - the largest amount of capital a strategy can deploy before its own
market impact eats the edge.

Sharpe ratio - a measure of return earned per unit of risk taken; higher is
better, but it is easy to inflate by trying many strategies.

DSR (Deflated Sharpe Ratio) - a Sharpe ratio shrunk down to account for how many
strategies were tried, so a result that only looks good because of many attempts
is correctly deflated toward zero.

DSR-adjusted Sharpe, net of realistic costs - the platform's primary ranking
metric everywhere: the Sharpe ratio after subtracting realistic costs and then
deflating for multiple testing.

PBO (Probability of Backtest Overfitting) - the estimated chance that the chosen
configuration looks best only by luck and would underperform out-of-sample;
ATRP's paper gate requires it to be below 20 percent.

Effective trials - an honest count of how many genuinely independent attempts were
made, since many trials are near-duplicates; a smaller effective count means a
gentler multiple-testing penalty.

Correlation haircut - the reduction applied to a raw trial count to estimate
effective trials, recognizing that highly correlated attempts should not each
count as a full independent test.

Robustness - the property that an edge survives small changes - nearby parameters,
different symbols, different time periods - rather than living in one fragile spot.

Parameter island - a tiny isolated region of parameter settings where a strategy
works but its neighbors fail, a classic sign of overfitting.

Regime - a market environment (for example trending, choppy, high-volatility); a
strategy that only works in one regime is fragile.

Pure-noise pipeline - a sanity test that feeds the system random data with no real
edge; if any strategy "survives," the pipeline itself is broken.

Shuffled-label test - a test that randomizes the outcomes a strategy is graded on;
a real edge should vanish, and if it survives the pipeline is leaking.

Holdout - a slice of data deliberately locked away and never used during research,
so it can serve as a final, genuinely unseen test.

Accruing holdout - a holdout that grows as new data arrives over time, which keeps
a steady supply of genuinely out-of-sample data for final checks.

Holdout touch - any time the locked holdout is actually used; each touch is
pre-registered, logged, and charged against the error budget so it cannot be
peeked at repeatedly.

Family-wise error budget - a fixed total tolerance for false positives across the
whole research program (default 0.05), debited each time a promotion decision is
made or the holdout is touched.

Alpha - in this statistical sense, the probability of a false positive you are
willing to accept; spending alpha means using up part of the error budget.

Budget ledger - the running record of every debit against the error budget, so a
reviewer can see exactly what was spent and why.

Budget exhausted - the state where the error budget is used up; no further
promotion is allowed without an explicit, logged reset protocol.

Pre-registration - committing in writing to a hypothesis, metric, threshold, and
test plan before running it, so you cannot rationalize a result after the fact.

Global Trial Registry - the platform's shared logbook (a single SQLite file) that
records every experiment, pre-registration, verdict, and budget change; it is a
hard dependency, and unregistered experiments are impossible by design.

Trial - one logged attempt (a backtest, search, walk-forward run, robustness test,
holdout touch, and so on), recorded with full metadata in the shared logbook.

Fail-closed - a safety stance where, if something required is missing, the system
refuses to proceed rather than guessing; here, an unregistered experiment is
blocked rather than allowed to run off the books.

Lineage edge - a recorded relationship between a parent strategy and a child
strategy derived from it, so the platform can see how ideas evolved and avoid
counting close relatives as independent.

config_hash - a short fingerprint of an experiment's frozen settings; it stamps
every result so a reviewer can tie it back to the exact rules that produced it.

data_hash - a fingerprint of the exact data bytes an experiment ran on, so a
result is always pinned to the precise dataset.

Snapshot - a frozen, content-hashed copy of the historical data an experiment
used, stored so the run can be traced to exact bytes.

Frozen-before-search rule - the requirement that ranking metric, score weights,
hard constraints, windows, and symbol universe are fixed and fingerprinted before
any results are seen; changing them afterward is a new, budget-spending
experiment.

Composite score - a single number blending several metrics with weights;
discouraged because the weights are an easy place to hide overfitting, and if used
must be frozen, versioned, and logged.

Hard constraint - a pass/fail limit (on drawdown, turnover, concentration, trade
count, and so on) that a strategy must satisfy outright; it is never blended into
a ranking score.

Maximum drawdown - the largest peak-to-trough drop in account value, a key
hard-constraint measure of downside pain.

Turnover - how much trading a strategy does; high turnover means more cost and
more sensitivity to realistic frictions.

Concentration - how much a result depends on a few positions, trades, symbols, or
months; high concentration is fragile and a rejection trigger.

Signal parity - the check that the live or paper system produces the same signals
the backtest did; if they diverge, the strategy is rejected.

Paper trading - trading with simulated money to validate plumbing (signals,
orders, fills, reconciliation); in this build it is engineering proof only, never
evidence of edge.

Kill switch - the hard safety control that can stop new orders, cancel open
orders, flatten positions, or disable a strategy or the whole platform.

Pre-trade risk gate - the mandatory check every order must pass before it could be
sent; no order may bypass it.

ML enabled - the off-by-default flag for the machine-learning selection layer,
which must beat the non-ML walk-forward system on new data before it may be turned
on.

Live trading disabled - the policy, enforced in code, that real-money order
submission is off in this build and fails closed if anything tries to reach it.

Promotion gate - one of four checkpoints (research, paper, small-live, scale) a
strategy must clear to advance; the default is NO-GO until all of a gate's
conditions pass.

Baseline - a simple reference a strategy must beat to be interesting (cash,
buy-and-hold, a fixed-parameter version, a simple moving-average crossover, and
the non-ML walk-forward optimizer).
