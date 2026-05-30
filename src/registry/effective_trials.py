"""Effective number of trials: a CONSERVATIVE PLACEHOLDER for foundation stage.

Plain-English purpose: when you run hundreds of related backtests, they are not
hundreds of truly independent bets; many are near-duplicates of each other, so
the real "number of independent tries" is smaller than the raw count. That
smaller number is what the statistics (deflated Sharpe, multiple-testing
corrections) should use. Computing it properly requires the lineage graph and
parameter/window correlations, which arrive in Stage 9.

Until then this function deliberately returns the RAW count (no haircut). That
is the conservative choice: it assumes every trial was independent, which makes
the multiple-testing penalty as harsh as possible and never flatters a strategy.
This is a placeholder, NOT the real estimator. See docs/foundation_charter.md
section 4.5.

Stdlib-only.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sized


def estimate_effective_trials(
    trials: Iterable | int,
    correlation_haircut: Optional[float] = None,
) -> float:
    """Return the effective number of trials. PLACEHOLDER: returns the raw count.

    Foundation behavior: ``effective == raw`` (no haircut applied). The
    ``correlation_haircut`` hook is accepted so that callers can already pass it,
    but it is intentionally IGNORED at foundation altitude; Stage 9 fills in the
    real correlation-based estimator using the lineage graph.

    Args:
        trials: either a collection of trial records / ids (its length is used)
            or an already-computed integer count.
        correlation_haircut: reserved hook for the Stage-9 estimator. Accepted
            and ignored here. A value passed now does NOT change the result.

    Returns:
        The raw trial count as a float (so callers get a consistent numeric type
        once the real fractional estimator lands).

    TODO(Stage 9): replace the raw count with a correlation-aware effective
    count. Use the lineage graph (parent/child derivations) plus parameter and
    window correlations to discount near-duplicate trials. Until then, returning
    the raw count keeps the multiple-testing penalty maximally conservative.
    """
    if isinstance(trials, bool):  # guard: bool is an int subclass
        raise TypeError("trials must be a count or a collection, not a bool")
    if isinstance(trials, int):
        raw_count = trials
    elif isinstance(trials, Sized):
        raw_count = len(trials)
    else:
        # Fall back to consuming a generic iterable.
        raw_count = sum(1 for _ in trials)
    return float(raw_count)
