"""The expensive, fail-closed holdout touch: peeking at the final-exam data costs alpha.

Plain English: the holdout is the platform's one clean slice of data -- the final
exam a strategy must pass on data it was never tuned on. This module is the only
sanctioned way to look at it. Every single peek costs a slice of the platform's
finite "chances to be wrong" budget (its family-wise error allowance) and is
written down, so a strategy cannot be quietly re-tested over and over until it
passes by luck. When the budget runs dry, no more peeks are allowed at all.

The touch is FAIL-CLOSED and ATOMIC, in this exact order:
  1. Ask the budget if there is room for this peek's cost FIRST. If not, raise and
     write NOTHING -- no holdout-touch record, no ledger entry, budget untouched.
  2. Split the data at the locked boundary and run the strategy on the HOLDOUT
     slice ONLY (bars at/after the cutoff), net of realistic trading costs. No
     research bars -- nothing strictly before the cutoff -- ever enters the score.
  3. Read off the named metric and decide pass/fail against the pre-committed
     threshold (higher-is-better for the Sharpe ratio).
  4. Write exactly ONE holdout-touch record carrying the result and the boundary's
     fingerprint.
  5. Spend exactly the peek's cost from the budget, writing exactly ONE ledger
     entry linked back to that touch.

There is NO code path that scores the holdout without first requiring and then
spending budget and logging the touch: the holdout cannot be peeked for free.

This module imports the locked-split discipline from ``validation.holdout``
(Builder A): the boundary, the disjoint research/holdout split, and the
fingerprint of the locking rule. The import is done lazily inside the touch so
this module imports cleanly even before that sibling lands.

Guards RAISE (``ValueError`` / ``BudgetExhaustedError``), never a bare ``assert``
(``python -O`` strips asserts and the suite is gated under ``-O``). Determinism:
synthetic data + an in-memory registry mean identical inputs yield identical
outputs. ASCII-only docstrings, plain-English first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from backtest.engine import BacktestEngine
from backtest.metrics import METRIC_KEYS
from registry.error_budget import ErrorBudget
from registry.holdout_touch_log import append_holdout_touch
from registry.schema import HoldoutTouch

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

    from backtest.costs import CostModel
    from registry.trial_registry import TrialRegistry
    from strategies.base import Strategy
    from validation.holdout import HoldoutSplit

__all__ = [
    "HoldoutTouchResult",
    "touch_holdout",
    "holdout_audit",
]

# The default reason text stamped on the budget-ledger row for a holdout peek, so
# the spend history reads as what it is: a charge for looking at the final exam.
_TOUCH_REASON = "holdout_touch"

# Metrics where a HIGHER number is better, so passing means metric_value >= threshold.
# The Sharpe ratio net of realistic costs is the canonical higher-is-better metric;
# the touch documents this direction explicitly (see ``touch_holdout``).
_HIGHER_IS_BETTER = frozenset({"sharpe_net_costs", "profit_factor", "exposure"})


@dataclass(frozen=True)
class HoldoutTouchResult:
    """The full record of one holdout peek (frozen, JSON-safe).

    Plain English: everything a reviewer needs to know about one look at the final
    exam -- which candidate was tested, on what metric, how it scored on the
    holdout bars only, whether it cleared the pre-committed bar, how much of the
    platform's error budget the peek cost, the exact holdout window it was scored
    on, how much budget is left after, and the fingerprint of the locked boundary
    (so the same peek can be tied back to the rule that fixed the split).

    ``metric_value is None`` is the HONEST report when the holdout produced no
    computable number for the named metric; the verdict is then a fail (you cannot
    pass an exam you did not measurably clear). We never fabricate a number.

    Fields:
        holdout_touch_id: the id of the logged holdout-touch row this result came
            from (links the result to its audit trail).
        candidate_desc: plain-English description of what was tested.
        metric: the metric name scored (e.g. "sharpe_net_costs").
        metric_value: the metric value over HOLDOUT bars only, or ``None`` if not
            computable.
        threshold: the pre-committed bar the metric had to clear.
        passed: True iff ``metric_value`` is not None and clears the threshold in
            the metric's direction (higher-is-better for the Sharpe ratio).
        alpha_spent: how much error budget this peek cost (== alpha_cost > 0).
        as_of_start: timestamp of the FIRST holdout bar scored (ISO-8601 str).
        as_of_end: timestamp of the LAST holdout bar scored (ISO-8601 str).
        budget_remaining_after: error budget left after the spend.
        fingerprint: the locked boundary's fingerprint (from the split rule).
    """

    holdout_touch_id: str
    candidate_desc: str
    metric: str
    metric_value: Optional[float]
    threshold: float
    passed: bool
    alpha_spent: float
    as_of_start: str
    as_of_end: str
    budget_remaining_after: float
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-floats/ints/strings/bools dict (``json.dumps`` round-trips it).

        ``metric_value`` may be ``None`` (the honest value when not computable);
        JSON encodes that as ``null``. Everything else is cast off any numpy scalar
        to a built-in so the persisted result is portable.
        """
        return {
            "holdout_touch_id": str(self.holdout_touch_id),
            "candidate_desc": str(self.candidate_desc),
            "metric": str(self.metric),
            "metric_value": (
                None if self.metric_value is None else float(self.metric_value)
            ),
            "threshold": float(self.threshold),
            "passed": bool(self.passed),
            "alpha_spent": float(self.alpha_spent),
            "as_of_start": str(self.as_of_start),
            "as_of_end": str(self.as_of_end),
            "budget_remaining_after": float(self.budget_remaining_after),
            "fingerprint": str(self.fingerprint),
        }


def _coerce_metric_value(raw: Any) -> Optional[float]:
    """Turn a metric-bundle entry into a plain float, or ``None`` if not a real number.

    Plain English: the metric bundle may carry ``None`` (a metric the platform
    refuses to fabricate, like the deflated Sharpe at this layer) or a non-finite
    value (e.g. ``+inf`` profit factor with no losses yet). Either of those is not
    a real score we can pass an exam on, so we report ``None`` -- which forces a
    fail rather than a flattering free pass. A real finite number is cast to a
    built-in float so the result is JSON-portable off any numpy scalar.
    """
    if raw is None:
        return None
    value = float(raw)
    if not math.isfinite(value):
        return None
    return value


def touch_holdout(
    registry: "TrialRegistry",
    budget: ErrorBudget,
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    split: "HoldoutSplit",
    *,
    prereg_id: str,
    candidate_desc: str,
    metric: str = "sharpe_net_costs",
    threshold: float,
    alpha_cost: float,
    initial_capital: float = 100_000.0,
    seed: int = 0,
    cost_model: Optional["CostModel"] = None,
) -> HoldoutTouchResult:
    """Peek at the locked holdout ONCE for a candidate, fail-closed and atomic.

    Plain English: this is the only sanctioned way to look at the final-exam data.
    It charges the platform's error budget for the privilege, scores the strategy
    on the holdout bars ONLY (never on the research bars used to tune it), and
    writes the whole thing down so no strategy can be quietly re-tested until it
    passes by luck.

    FAIL-CLOSED order (the heart of the gate):
      1. ``budget.require_available(alpha_cost)`` FIRST. If the peek would overdraw
         the budget, this raises :class:`BudgetExhaustedError` and NOTHING is
         written: no holdout-touch row, no ledger entry, the budget is unchanged.
      2. Split the data at the locked cutoff and run the backtest on the HOLDOUT
         slice ONLY (bars at/after the cutoff). Costs default to the engine's
         realistic model so the holdout score is net of real trading frictions; no
         research bar contributes to the score.
      3. Read the named metric off the holdout-only bundle into ``metric_value``,
         and decide ``passed``. Direction: higher-is-better for the Sharpe ratio
         (``passed = metric_value is not None and metric_value >= threshold``).
      4. Append exactly ONE holdout-touch row (``alpha_spent == alpha_cost > 0``)
         whose window is the holdout's first/last bar timestamps and whose
         ``result_json`` carries the metric bundle plus the boundary fingerprint.
      5. Spend exactly ``alpha_cost`` from the budget, writing exactly ONE ledger
         entry linked by ``holdout_touch_id`` to the row from step 4.

    Args:
        registry: the in-memory or on-disk Global Trial Registry to log into.
        budget: the family-wise error budget this peek is charged against.
        strategy: the candidate strategy instance.
        params: the single parameter set to score on the holdout.
        data: a canonical OHLCV frame that straddles the locked cutoff.
        split: the locked :class:`HoldoutSplit` (boundary + fingerprint) from
            ``validation.holdout.lock_holdout``.
        prereg_id: the pre-registration this candidate committed to.
        candidate_desc: plain-English description of the candidate.
        metric: which metric to score (default the Sharpe ratio net of costs).
        threshold: the pre-committed bar the metric must clear (must be finite).
        alpha_cost: how much error budget this peek costs (must be > 0).
        initial_capital: starting cash for the holdout backtest.
        seed: recorded for reproducibility; the replay is deterministic.
        cost_model: optional cheaper/zero model. ``None`` (default) charges the
            engine's realistic costs -- the only costs a holdout score is honest on.

    Returns:
        A frozen :class:`HoldoutTouchResult` with ``budget_remaining_after`` read
        AFTER the spend.

    Raises:
        ValueError: if ``alpha_cost <= 0``, ``threshold`` is non-finite, or
            ``metric`` is not a known metric-bundle key.
        BudgetExhaustedError: if charging ``alpha_cost`` would overdraw the budget;
            in that case NOTHING is written and the budget is unchanged.
    """
    # --- Cheap guards FIRST (no budget, no I/O): a misconfigured touch must never
    #     reach the holdout. RAISE (never bare assert) so they survive ``python -O``.
    if not isinstance(alpha_cost, (int, float)) or isinstance(alpha_cost, bool):
        raise ValueError(f"alpha_cost must be a number, got {alpha_cost!r}.")
    if not (alpha_cost > 0.0):
        raise ValueError(
            f"alpha_cost must be positive (a free peek is not allowed), got {alpha_cost!r}."
        )
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}.")
    if not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")
    if metric not in METRIC_KEYS:
        raise ValueError(
            f"unknown metric {metric!r}; expected one of {sorted(METRIC_KEYS)}."
        )

    # Tamper-evidence: refuse a split whose stored fingerprint does not match its
    # own rule/cutoff/fraction, so a hand-forged boundary can never be logged as if
    # it were the locked one. Cheap and lazy-imported (the sibling may land later).
    from validation.holdout import verify_split_fingerprint

    verify_split_fingerprint(split)

    threshold = float(threshold)
    alpha_cost = float(alpha_cost)

    # --- (1) FAIL-CLOSED: require budget BEFORE touching the holdout at all. -----
    # On overdraw this raises BudgetExhaustedError and we have written nothing yet:
    # no holdout-touch row, no ledger entry, the budget total is untouched.
    budget.require_available(alpha_cost)

    # --- (2) Score on the HOLDOUT slice ONLY. ----------------------------------
    # Imported lazily so this module imports cleanly even before the sibling lands.
    from validation.holdout import split_research_holdout

    _research_df, holdout_df = split_research_holdout(data, split)

    engine = BacktestEngine()
    result = engine.run(
        strategy,
        params,
        holdout_df,
        cost_model,
        initial_capital=initial_capital,
        seed=seed,
        allow_unregistered=True,
    )

    # --- (3) Read the named metric (holdout bars only) and decide pass/fail. -----
    metrics_bundle = dict(result.metrics)
    metric_value = _coerce_metric_value(metrics_bundle.get(metric))
    if metric in _HIGHER_IS_BETTER or metric not in METRIC_KEYS:
        passed = metric_value is not None and metric_value >= threshold
    else:  # pragma: no cover - all default-used metrics here are higher-is-better
        passed = metric_value is not None and metric_value <= threshold

    # The holdout window is exactly the first/last bar of the holdout slice. The
    # engine marks one equity point per holdout bar, so the equity curve's index
    # ends mirror the holdout frame's first/last timestamps.
    holdout_index = holdout_df.index
    as_of_start = str(holdout_index[0])
    as_of_end = str(holdout_index[-1])

    # --- (4) Write exactly ONE holdout-touch row (carrying fingerprint + bundle).
    result_json: dict[str, Any] = {
        "metric": metric,
        "metric_value": metric_value,
        "threshold": threshold,
        "passed": bool(passed),
        "metrics": _jsonable_metrics(metrics_bundle),
        "fingerprint": str(split.fingerprint),
        "initial_capital": float(result.initial_capital),
        "final_equity": float(result.final_equity),
        "trade_count": int(len(result.trades)),
        "seed": int(seed),
    }
    touch = HoldoutTouch(
        prereg_id=prereg_id,
        candidate_desc=candidate_desc,
        metric=metric,
        threshold_json={"threshold": threshold},
        as_of_start=as_of_start,
        as_of_end=as_of_end,
        result_json=result_json,
        alpha_spent=alpha_cost,
    )
    holdout_touch_id = append_holdout_touch(registry, touch)

    # --- (5) Spend exactly alpha_cost, linked to the touch by id. ---------------
    # require_available already passed in step (1); spend re-checks (still safe)
    # and writes exactly ONE ledger row carrying holdout_touch_id == the touch id.
    budget.spend(
        alpha_cost,
        _TOUCH_REASON,
        holdout_touch_id=holdout_touch_id,
    )

    return HoldoutTouchResult(
        holdout_touch_id=holdout_touch_id,
        candidate_desc=candidate_desc,
        metric=metric,
        metric_value=metric_value,
        threshold=threshold,
        passed=bool(passed),
        alpha_spent=alpha_cost,
        as_of_start=as_of_start,
        as_of_end=as_of_end,
        budget_remaining_after=budget.remaining(),
        fingerprint=str(split.fingerprint),
    )


def _jsonable_metrics(bundle: dict[str, Any]) -> dict[str, Any]:
    """Cast a metric bundle to plain JSON-safe scalars, preserving ``None``/non-finite.

    Plain English: the persisted holdout-touch record must round-trip through
    JSON. Real numbers become built-in floats (off any numpy scalar); ``None``
    stays ``None`` (an honestly-uncomputed metric); a non-finite value (e.g. an
    infinite profit factor) is kept as ``None`` because JSON has no infinity and
    an infinite score is not a real exam result. Integer counts stay ints.
    """
    out: dict[str, Any] = {}
    for key, raw in bundle.items():
        if raw is None:
            out[key] = None
            continue
        if key == "trade_count":
            out[key] = int(raw)
            continue
        value = float(raw)
        out[key] = value if math.isfinite(value) else None
    return out


def holdout_audit(registry: "TrialRegistry", budget: ErrorBudget) -> dict[str, Any]:
    """Summarize how much of the holdout's credibility has been spent (JSON-safe).

    Plain English: a reviewer needs to see, at a glance, how many times the final
    exam has been peeked at, how much error budget those peeks burned in total, how
    much is left, and the one-line story of each peek (what was tested, on what
    window, what it cost, whether it passed). This reads the logged holdout touches
    and the live budget; it spends nothing and touches the holdout not at all.

    Returns:
        A dict with ``n_touches`` (how many peeks), ``total_alpha_spent`` (summed
        cost across peeks), ``remaining`` (budget left), and ``touches`` (a list of
        per-peek summaries, oldest first). Every value is a plain float / int / str
        / bool so ``json.dumps`` round-trips it.
    """
    from registry.holdout_touch_log import list_holdout_touches

    touches = list_holdout_touches(registry)
    summaries: list[dict[str, Any]] = []
    total_alpha = 0.0
    for t in touches:
        total_alpha += float(t.alpha_spent)
        result = t.result_json or {}
        summaries.append(
            {
                "holdout_touch_id": str(t.holdout_touch_id),
                "prereg_id": str(t.prereg_id),
                "candidate_desc": str(t.candidate_desc),
                "metric": str(t.metric),
                "metric_value": _audit_metric_value(result.get("metric_value")),
                "passed": bool(result.get("passed", False)),
                "alpha_spent": float(t.alpha_spent),
                "as_of_start": str(t.as_of_start),
                "as_of_end": str(t.as_of_end),
                "fingerprint": str(result.get("fingerprint", "")),
            }
        )
    return {
        "n_touches": int(len(touches)),
        "total_alpha_spent": float(total_alpha),
        "remaining": float(budget.remaining()),
        "touches": summaries,
    }


def _audit_metric_value(raw: Any) -> Optional[float]:
    """Cast a stored metric value to a float for the audit, preserving ``None``."""
    if raw is None:
        return None
    return float(raw)
