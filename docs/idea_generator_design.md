# Idea Generator Design

Plain-English purpose: this doc explains how trading ideas get into finsys from an outside
idea generator without ever letting that generator see results. A non-technical reader
should take away one thing: the generator dreams up ideas and writes each one to a small
text file; finsys reads that file, checks the idea is real (it must say who loses money on
the other side and why the edge survives), and locks it in. The generator and the results
live on opposite sides of a physical wall.

What this governs: the file format an idea must be written in, and how finsys wires that
file into its registry. Where to resume: the code lives in src/intake/. Next concrete
action: point the generator at this format and have it emit files into ideas/.

ASCII only. No em dashes, smart quotes, or emojis.

---

## Why the wall exists

If the same system that invents an idea can also see how the idea performed in a backtest,
it can quietly reshape the story until the numbers look good. That is how research fools
itself. So idea generation and results are kept physically apart: finsys imports nothing
from the generator, calls no model, and makes no network calls. The only thing that
crosses the wall is a file on disk. The generator can never read back a result.

---

## Idea file format (the contract)

An idea is a TOML file (read with the standard-library tomllib; Python >= 3.11). A
complete, real example ships at ideas/example_idea.toml and doubles as the format spec.

Required mechanism-first fields (an idea missing any of these is REJECTED before anything
is written to the registry):

- `hypothesis` -- the real-world effect being claimed, in plain English. Without it there
  is nothing to test.
- `losing_counterparty` -- who systematically loses money on the other side of the trade.
  An edge with no loser is a story, not a trade.
- `why_persists` -- why the edge is not competed away, as a structural reason (a mandate,
  a constraint, a deadline), not "others have not noticed yet."
- `candidate_desc` -- enough detail to reconstruct the strategy and backtest it.
- `metric` -- the single primary ranking metric, fixed before any search (charter
  section 5). Default is a deflated, cost-aware Sharpe.
- `falsifier` -- one observation that would prove the idea wrong. An unfalsifiable idea
  can never fail, so it can never be trusted.
- `threshold` -- a non-empty table of machine-checkable numbers (state numbers, not
  adjectives). An empty threshold counts as "not fixed" and is rejected.

Optional fields:

- `id`, `created_at` (ISO-8601 UTC; finsys prefers a caller-supplied timestamp), `source`
  (e.g. "alphaagent+opus", "opus-direct").
- `why_not_arbitraged` -- the capacity/risk reason arbitrageurs do not fully close the gap.
- `symbol_set` -- the frozen universe, as a list.
- `window` -- the frozen train/test/step walk-forward or holdout window, as a table.
- `notes` -- free-form context.

---

## Wiring into finsys

The intake code lives in src/intake/ (see docs/module_interfaces.md). The flow:

1. `load_idea_file(path)` parses the TOML into an `Idea` dataclass.
2. `validate_idea(idea)` raises `IdeaIncompleteError` if any mechanism-first field is
   blank, naming exactly what to fix.
3. `ingest_idea(registry, idea, experiment_id, gate="research")` validates, then calls the
   registry's pre-registration write-door and returns the prereg_id. The idea is now an
   OPEN pre-registration and the validation gauntlet owns it.

The registry's pre-registration table has no dedicated columns for the mechanism fields
(losing_counterparty, why_persists, why_not_arbitraged, falsifier), so intake folds them
into the pre-registration's hypothesis text as labeled lines. Nothing from the idea is
lost on the way in, and no registry field is invented.
