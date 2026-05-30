"""Research-gate evaluator: the eight charter conditions aggregated into one verdict.

Plain English: this is the platform's FIRST promotion gate -- the one that decides
whether a candidate strategy is even worth taking seriously, or is just an artifact
of leakage, luck, or free-money assumptions. It does NOT re-run any backtest or any
canary; it EVALUATES evidence the caller already produced (the walk-forward metrics,
the three rejection canaries, and the ids of the logged trials) and applies the
eight checklist items from the Research gate (docs/stage_gates.md l226-234) as a
STRICT conjunction. The verdict is GO only when ALL EIGHT pass; the default and the
answer to any doubt is NO_GO -- this whole platform is a disciplined-rejection
machine, so a strong number can never buy a pass on a failed condition.

Three of the eight are HARD CONSTRAINTS (drawdown, minimum trade count, single-name
concentration). Hardness means a violation forces NO_GO no matter how good the
Sharpe is: they are pass/fail conjuncts, never traded off against return. A stellar
risk-adjusted return paired with a drawdown breach is still NO_GO.

Every numeric read is defended: a missing key, ``None``, ``NaN``, or any
non-finite value makes its condition FAIL (never silently pass), so a bad metric
can never sneak a GO past the gate.

On every evaluation the function logs exactly ONE decision row at ``gate='research'``
carrying the full eight-condition breakdown and references to the three required
trials, and -- on a GO against a supplied family-wise error budget -- spends the
declared ``alpha_cost``, linked to that decision (charter section 4.4 / 7). It reuses
the EXACT SC3 budget discipline already proven in the paper gate
(``run_paper_gate`` in ``live.signal_parity``): no budget-tracked GO promotes for
free, a GO that would overdraw the budget is downgraded to NO_GO before the decision
is built (so the logged verdict is NO_GO and nothing is spent), and the decision is
always logged FIRST so the ledger row can reference its id.

Stdlib only here: this module needs no numpy/pandas. Guards RAISE ``ValueError``
(never a bare ``assert``, which ``python -O`` strips and would silently bypass).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from registry.schema import Decision

if TYPE_CHECKING:
    from registry.error_budget import ErrorBudget
    from registry.trial_registry import TrialRegistry
    from validation.canaries import CanaryResult

__all__ = [
    "ResearchConstraints",
    "ConditionResult",
    "ResearchGateResult",
    "evaluate_research_gate",
]

# The three logged trials the Research gate requires as evidence
# (docs/stage_gates.md l235-237). All three ids must be present and non-empty.
REQUIRED_TRIAL_KEYS: tuple[str, ...] = ("walk_forward", "robustness", "reality_check")


# ---------------------------------------------------------------------------
# Frozen result/contract dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResearchConstraints:
    """The three hard-constraint limits the Research gate checks pass/fail.

    Plain English: these are the worst-case lines the strategy may not cross --
    they come from the candidate's PRE-REGISTRATION thresholds, not invented at the
    gate. ``max_drawdown_limit`` is a POSITIVE magnitude (e.g. ``0.25`` means the
    deepest loss may be no worse than ``-0.25``); ``min_trade_count`` is the fewest
    trades that count as a real sample; ``max_concentration_by_symbol`` is the most
    of the activity allowed to sit in a single name (0..1).
    """

    max_drawdown_limit: float
    min_trade_count: int
    max_concentration_by_symbol: float


@dataclass(frozen=True)
class ConditionResult:
    """One of the eight checklist items: did it pass, is it hard, and why.

    Plain English: a single line of the gate's report card. ``passed`` says whether
    this condition held; ``is_hard_constraint`` flags the three drawdown/trade/
    concentration conjuncts that can never be offset by a good metric; ``detail`` is
    a sentence a reviewer reads to see exactly why it passed or failed.
    """

    name: str
    passed: bool
    is_hard_constraint: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of this condition."""
        return {
            "name": str(self.name),
            "passed": bool(self.passed),
            "is_hard_constraint": bool(self.is_hard_constraint),
            "detail": str(self.detail),
        }


@dataclass(frozen=True)
class ResearchGateResult:
    """The Research gate's single verdict plus the full eight-condition breakdown.

    Plain English: the gate's answer. ``verdict`` is ``GO`` only when every one of
    the eight conditions passed, else ``NO_GO``. ``conditions`` is always the full
    set of eight report-card lines (no short-circuit); ``failed_conditions`` names
    exactly the ones that failed. ``evidence`` is the JSON-safe bundle written to the
    logged decision; ``decision_id`` is the id of that logged row; ``alpha_spent`` is
    how much family-wise error budget the GO consumed (0.0 unless a final GO against
    a positive-cost budget).
    """

    verdict: str
    conditions: tuple[ConditionResult, ...]
    failed_conditions: tuple[str, ...]
    evidence: dict
    decision_id: Optional[str]
    alpha_spent: float

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the whole result."""
        return {
            "verdict": str(self.verdict),
            "conditions": [c.to_dict() for c in self.conditions],
            "failed_conditions": list(self.failed_conditions),
            "evidence": dict(self.evidence),
            "decision_id": self.decision_id,
            "alpha_spent": float(self.alpha_spent),
        }


# ---------------------------------------------------------------------------
# Defended numeric read
# ---------------------------------------------------------------------------


def _finite(value: Any) -> Optional[float]:
    """Return ``value`` as a finite float, or ``None`` if it cannot be one.

    Plain English: a guarded read for any metric a condition depends on. A missing
    key (passed in as ``None``), a string, a bool, ``NaN``, or an infinity all come
    back as ``None`` so the calling condition FAILS rather than silently passing on a
    bad number. Booleans are explicitly refused -- a ``True`` masquerading as ``1.0``
    must never satisfy a numeric threshold.
    """
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _json_scalar(value: Any) -> Any:
    """Cast a metric value to a JSON-safe scalar; non-finite numbers become None."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


# ---------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------


def evaluate_research_gate(
    registry: "TrialRegistry",
    experiment_id: str,
    *,
    walk_forward_metrics: dict,
    leakage_canary: "CanaryResult",
    shuffle_canary: "CanaryResult",
    noise_canary: "CanaryResult",
    constraints: ResearchConstraints,
    trial_ids: dict,
    prereg_id: Optional[str] = None,
    run_metadata: Any = None,
    budget: Optional["ErrorBudget"] = None,
    alpha_cost: float = 0.0,
) -> ResearchGateResult:
    """Aggregate the eight Research-gate conditions into one GO/NO_GO and log it.

    Plain English: take evidence the caller already computed and decide whether the
    candidate clears the FIRST promotion gate. The eight conditions
    (docs/stage_gates.md l226-234) are checked as a strict conjunction -- GO only if
    ALL pass, else NO_GO (the default). Three of them (drawdown, minimum trades,
    single-name concentration) are HARD CONSTRAINTS that a good Sharpe can never buy
    back. Every condition is evaluated and recorded even when an earlier one already
    failed, so the result always carries the full eight-line breakdown. Exactly one
    decision row is logged at ``gate='research'`` with that breakdown and references
    to the three required trials; on a GO against a positive-cost budget the
    ``alpha_cost`` is spent and linked to the decision.

    This function does NOT re-run any backtest or canary -- it EVALUATES evidence.
    Wiring the real runs into it is the capstone stage's job.

    Family-wise error budget rules (identical to the paper gate):
      - A budget-tracked gate must declare a positive ``alpha_cost``; a budget with
        ``alpha_cost <= 0`` is refused (ValueError) so a GO can never promote for
        free and silently undercut the multiple-testing budget.
      - If a GO's ``alpha_cost`` would overdraw the budget, the GO is DOWNGRADED to
        NO_GO (room is checked first), nothing is spent, no ledger row is written,
        and the budget is left untouched. The downgrade happens BEFORE the evidence
        and decision are built, so the logged decision verdict is NO_GO. No
        ``BudgetExhaustedError`` escapes.
      - When ``budget`` is None, no budget tracking happens and ``alpha_spent`` stays
        0.0.

    Args:
        registry: the platform logbook the decision is written to.
        experiment_id: the experiment this verdict belongs to (stamped on the row).
        walk_forward_metrics: the stitched out-of-sample metric bundle (must carry
            ``sharpe_net_costs``, ``max_drawdown``, ``trade_count``,
            ``concentration_by_symbol``). A missing/None/NaN/non-finite value fails
            its condition.
        leakage_canary: the planted-leak canary's result (``.rejected`` True == it
            caught its leak == healthy).
        shuffle_canary: the candidate-under-shuffled-data canary (``.rejected`` True
            == the edge collapsed == not a leakage artifact).
        noise_canary: the pure-noise pipeline canary (``.rejected`` True AND
            ``metrics['survivor_count'] == 0`` == zero noise winners).
        constraints: the three hard-constraint limits (from the pre-registration).
        trial_ids: maps each required trial name to its logged id; must carry
            non-empty string ids for ``walk_forward``, ``robustness``,
            ``reality_check``.
        prereg_id: the matching pre-registration id, stamped on the decision.
        run_metadata: provenance; ``created_at`` is read off it for the decision.
        budget: optional family-wise error budget; spent only on a GO.
        alpha_cost: how much budget a GO spends (must be > 0 when a budget is given).

    Returns:
        A :class:`ResearchGateResult`.

    Raises:
        ValueError: a budget supplied with ``alpha_cost <= 0`` (no free GO).
    """
    # --- No free GO: a budget-tracked research gate must declare a positive cost. -
    # If a budget is supplied but alpha_cost <= 0, a GO would promote for FREE and
    # silently undercut the family-wise multiple-testing budget. Refuse up front so
    # "a GO against a budget always spends" holds by construction.
    if budget is not None and alpha_cost <= 0.0:
        raise ValueError(
            "evaluate_research_gate was given a budget but alpha_cost="
            f"{alpha_cost!r}; a budget-tracked research gate must declare a POSITIVE "
            "promotion cost (a GO against a budget must always spend, never promote "
            "for free)."
        )

    wf = walk_forward_metrics if isinstance(walk_forward_metrics, dict) else {}
    tids = trial_ids if isinstance(trial_ids, dict) else {}

    # --- Evaluate all eight conditions independently (full breakdown, no short-
    # circuit). Each records pass/fail + a plain-English detail even if an earlier
    # condition already failed. ----------------------------------------------------
    conditions: list[ConditionResult] = []

    # 1. leakage_canary_healthy (soft): the leakage machinery caught its planted leak.
    leak_ok = bool(getattr(leakage_canary, "rejected", False))
    conditions.append(
        ConditionResult(
            name="leakage_canary_healthy",
            passed=leak_ok,
            is_hard_constraint=False,
            detail=(
                "leakage canary rejected its planted leak (machinery healthy)."
                if leak_ok
                else "leakage canary did NOT reject its planted leak -- the leakage "
                "detector failed to fire, so leakage cannot be ruled out."
            ),
        )
    )

    # 2. no_candidate_leakage (soft): the candidate's edge collapses under shuffle.
    shuffle_ok = bool(getattr(shuffle_canary, "rejected", False))
    conditions.append(
        ConditionResult(
            name="no_candidate_leakage",
            passed=shuffle_ok,
            is_hard_constraint=False,
            detail=(
                "candidate edge COLLAPSED under shuffled data (no look-ahead "
                "artifact)."
                if shuffle_ok
                else "candidate edge SURVIVED shuffled data -- the edge looks like a "
                "look-ahead / leakage artifact, not real signal."
            ),
        )
    )

    # 3. noise_pipeline_clean (soft): noise rejected AND zero survivors.
    noise_rejected = bool(getattr(noise_canary, "rejected", False))
    noise_metrics = getattr(noise_canary, "metrics", None)
    survivor_count = (
        noise_metrics.get("survivor_count")
        if isinstance(noise_metrics, dict)
        else None
    )
    noise_ok = noise_rejected and survivor_count == 0
    conditions.append(
        ConditionResult(
            name="noise_pipeline_clean",
            passed=noise_ok,
            is_hard_constraint=False,
            detail=(
                "pure-noise pipeline produced zero survivors (no winners from noise)."
                if noise_ok
                else "pure-noise pipeline was NOT clean (rejected="
                f"{noise_rejected}, survivor_count={survivor_count!r}); noise "
                "produced winners or the canary did not reject."
            ),
        )
    )

    # 4. positive_walk_forward (soft): finite OOS sharpe_net_costs > 0.
    sharpe = _finite(wf.get("sharpe_net_costs"))
    sharpe_ok = sharpe is not None and sharpe > 0.0
    conditions.append(
        ConditionResult(
            name="positive_walk_forward",
            passed=sharpe_ok,
            is_hard_constraint=False,
            detail=(
                f"walk-forward sharpe_net_costs={sharpe} > 0 (positive net of costs)."
                if sharpe_ok
                else "walk-forward sharpe_net_costs="
                f"{wf.get('sharpe_net_costs')!r} is not a finite positive number; no "
                "out-of-sample edge net of realistic costs."
            ),
        )
    )

    # 5. drawdown_within_limit (HARD): finite max_drawdown >= -limit.
    drawdown = _finite(wf.get("max_drawdown"))
    dd_limit = -abs(float(constraints.max_drawdown_limit))
    dd_ok = drawdown is not None and drawdown >= dd_limit
    conditions.append(
        ConditionResult(
            name="drawdown_within_limit",
            passed=dd_ok,
            is_hard_constraint=True,
            detail=(
                f"max_drawdown={drawdown} within hard limit {dd_limit} "
                f"(magnitude <= {constraints.max_drawdown_limit})."
                if dd_ok
                else "max_drawdown="
                f"{wf.get('max_drawdown')!r} breaches (or is unreadable against) the "
                f"hard limit {dd_limit}; HARD CONSTRAINT failed."
            ),
        )
    )

    # 6. min_trades_met (HARD): finite trade_count >= min.
    trade_count = _finite(wf.get("trade_count"))
    min_trades = int(constraints.min_trade_count)
    trades_ok = trade_count is not None and trade_count >= min_trades
    conditions.append(
        ConditionResult(
            name="min_trades_met",
            passed=trades_ok,
            is_hard_constraint=True,
            detail=(
                f"trade_count={trade_count} meets minimum {min_trades}."
                if trades_ok
                else "trade_count="
                f"{wf.get('trade_count')!r} below minimum {min_trades} (or "
                "unreadable); HARD CONSTRAINT failed -- sample too small to trust."
            ),
        )
    )

    # 7. concentration_ok (HARD): finite concentration_by_symbol <= max.
    concentration = _finite(wf.get("concentration_by_symbol"))
    conc_limit = float(constraints.max_concentration_by_symbol)
    conc_ok = concentration is not None and concentration <= conc_limit
    conditions.append(
        ConditionResult(
            name="concentration_ok",
            passed=conc_ok,
            is_hard_constraint=True,
            detail=(
                f"concentration_by_symbol={concentration} within hard limit "
                f"{conc_limit} (no major single-name concentration)."
                if conc_ok
                else "concentration_by_symbol="
                f"{wf.get('concentration_by_symbol')!r} exceeds (or is unreadable "
                f"against) the hard limit {conc_limit}; HARD CONSTRAINT failed."
            ),
        )
    )

    # 8. registry_logging_complete (soft): all three required trial ids present.
    missing_trials = [
        key
        for key in REQUIRED_TRIAL_KEYS
        if not (isinstance(tids.get(key), str) and tids.get(key).strip())
    ]
    logging_ok = not missing_trials
    conditions.append(
        ConditionResult(
            name="registry_logging_complete",
            passed=logging_ok,
            is_hard_constraint=False,
            detail=(
                "all required trials logged: "
                + ", ".join(REQUIRED_TRIAL_KEYS)
                + "."
                if logging_ok
                else "missing/empty required trial id(s): "
                + ", ".join(missing_trials)
                + " (the gate requires non-empty walk_forward, robustness, and "
                "reality_check trials as evidence)."
            ),
        )
    )

    failed = tuple(c.name for c in conditions if not c.passed)

    # --- The PROVISIONAL verdict: GO only when every condition passed. ------------
    # This is PROVISIONAL: it may still be downgraded below if the family-wise error
    # budget cannot cover the promotion cost (exhaustion downgrade).
    go = not failed

    rationale_parts: list[str] = []
    if go:
        rationale_parts.append(
            "research gate: all 8 charter conditions passed (no leakage, noise "
            "rejected, positive walk-forward, hard constraints met, registry "
            "logging complete)."
        )
    else:
        rationale_parts.append(
            "research gate NO_GO: failed condition(s): " + ", ".join(failed) + "."
        )

    # --- Budget-exhaustion downgrade (decided BEFORE evidence/decision are built). -
    # When the provisional verdict is GO and a positive-cost budget is supplied, the
    # promotion must fit inside the family-wise error budget. We CHECK room first
    # (never letting budget.spend raise out of the gate). If there is not enough
    # left, we DOWNGRADE the GO to NO_GO, spend nothing, and write no ledger row.
    # This happens before the evidence is built so the logged decision verdict is
    # NO_GO -- no "GO in the result / NO_GO in the log" split.
    budget_exhausted = False
    if go and budget is not None and alpha_cost > 0.0:
        if budget.remaining() < float(alpha_cost):
            go = False
            budget_exhausted = True
            rationale_parts.append(
                f"GO REFUSED: family-wise error budget exhausted "
                f"(remaining {budget.remaining()} < required {alpha_cost}); "
                "downgraded to NO_GO and nothing spent."
            )

    # --- The FINAL verdict drives both the result and the logged decision. --------
    verdict = "GO" if go else "NO_GO"

    # A final GO against a positive-cost budget always spends alpha_cost; every other
    # path spends nothing. (The provisional GO was already downgraded above if the
    # budget could not cover it, so this is exact.)
    will_spend = go and budget is not None and alpha_cost > 0.0
    alpha_spent = float(alpha_cost) if will_spend else 0.0
    if will_spend:
        rationale_parts.append(
            f"spent alpha {alpha_cost} of the family-wise error budget on GO."
        )

    # --- Build the JSON-safe evidence bundle written to the decision. -------------
    evidence: dict[str, Any] = {
        "conditions": [c.to_dict() for c in conditions],
        "failed_conditions": list(failed),
        "walk_forward_metrics": {k: _json_scalar(v) for k, v in wf.items()},
        "leakage_canary": leakage_canary.to_dict(),
        "shuffle_canary": shuffle_canary.to_dict(),
        "noise_canary": noise_canary.to_dict(),
        "trial_ids": dict(tids),
        "constraints": {
            "max_drawdown_limit": float(constraints.max_drawdown_limit),
            "min_trade_count": int(constraints.min_trade_count),
            "max_concentration_by_symbol": float(
                constraints.max_concentration_by_symbol
            ),
        },
        "alpha_spent": alpha_spent,
        "budget_exhausted": bool(budget_exhausted),
    }

    # --- Log the research-gate decision FIRST, then spend against it. -------------
    # The decision is logged BEFORE the budget spend so we obtain decision_id and can
    # link the ledger row to the exact decision that caused the spend.
    decision = Decision(
        experiment_id=experiment_id,
        verdict=verdict,
        gate="research",
        rationale=" ".join(rationale_parts),
        prereg_id=prereg_id,
        evidence_json=evidence,
        alpha_spent=alpha_spent,
        created_at=getattr(run_metadata, "created_at", None),
    )
    decision_id = registry.log_decision(decision)

    # --- Spend the budget LAST, linked to the decision that caused it. ------------
    # Room was pre-checked above, so this spend cannot raise BudgetExhaustedError.
    if will_spend:
        budget.spend(
            float(alpha_cost),
            reason=f"research-gate GO for experiment {experiment_id}",
            decision_id=decision_id,
        )

    return ResearchGateResult(
        verdict=verdict,
        conditions=tuple(conditions),
        failed_conditions=failed,
        evidence=evidence,
        decision_id=decision_id,
        alpha_spent=alpha_spent,
    )
