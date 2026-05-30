"""Statistical paper-gate evaluator: the seven charter conditions into one verdict.

Plain English: this is the platform's SECOND promotion gate -- the statistical
half of the paper gate. It decides whether a candidate strategy has earned the
right to run on SIMULATED live money, once we honestly account for how many
things we tried, whether it survives realistic costs, whether it holds up across
the pre-registered symbols and the parameter neighborhood, and whether anyone
casually peeked at the locked holdout before promotion. It does NOT re-run any of
the heavy validation work -- the probability-of-overfitting estimate, the
deflated-Sharpe significance check, the robustness sweep, and the cost-survival
comparison are all computed UPSTREAM and PASSED IN as already-finished results.
This function only AGGREGATES that evidence into a single GO / NO_GO, mirroring
the research-gate evaluator (``evaluation.research_gate``).

The seven conditions (docs/stage_gates.md l245-253) are a STRICT conjunction:
GO only when ALL seven pass; the default and the answer to any doubt is NO_GO --
this whole platform is a disciplined-rejection machine, so a strong number can
never buy a pass on a failed condition. Unlike the research gate, none of the
seven is singled out as a "hard constraint" here (so ``is_hard_constraint`` is
False on every line), but EVERY one is mandatory: a single failure is NO_GO.

Every result object and numeric field is defended: a ``None``/missing result, or
a ``None``/``NaN``/non-finite numeric field, makes ITS condition FAIL (never
silently pass, never crash), so a missing or bad piece of evidence can never
sneak a GO past the gate.

On every evaluation the function logs exactly ONE decision row at ``gate='paper'``
carrying the full seven-condition breakdown, and -- on a GO against a supplied
family-wise error budget -- spends the declared ``alpha_cost``, linked to that
decision. It reuses the EXACT SC3 budget discipline already proven in the paper
gate (``run_paper_gate`` in ``live.signal_parity``) and the research gate
(``evaluate_research_gate``): no budget-tracked GO promotes for free, and the
budget-room check IS one of the seven conditions, so a candidate that would
overdraw the budget fails that condition and the conjunction yields NO_GO.

Stdlib only here: the heavy result objects are passed in, so this module needs no
numpy/pandas. Guards RAISE ``ValueError`` (never a bare ``assert``, which
``python -O`` strips and would silently bypass).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from evaluation.research_gate import ConditionResult, _finite
from registry.schema import Decision

if TYPE_CHECKING:
    from registry.error_budget import ErrorBudget
    from registry.trial_registry import TrialRegistry

__all__ = [
    "StatisticalPaperGateResult",
    "evaluate_statistical_paper_gate",
]


@dataclass(frozen=True)
class StatisticalPaperGateResult:
    """The statistical paper gate's verdict plus the full seven-condition breakdown.

    Plain English: the gate's answer. ``verdict`` is ``GO`` only when every one of
    the seven conditions passed, else ``NO_GO``. ``conditions`` is always the full
    set of seven report-card lines (no short-circuit); ``failed_conditions`` names
    exactly the ones that failed. ``evidence`` is the JSON-safe bundle written to
    the logged decision; ``decision_id`` is the id of that logged row;
    ``alpha_spent`` is how much family-wise error budget the GO consumed (0.0
    unless a final GO against a positive-cost budget).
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


def evaluate_statistical_paper_gate(
    registry: "TrialRegistry",
    experiment_id: str,
    *,
    pbo_result: Any,
    dsr_result: Any,
    robustness_result: Any,
    cost_result: Any,
    symbol_results: dict,
    prereg_symbols: list,
    holdout_touch_count: int,
    trial_ids: dict,
    pbo_threshold: float = 0.20,
    dsr_threshold: float = 0.95,
    max_holdout_touches: int = 0,
    prereg_id: Optional[str] = None,
    run_metadata: Any = None,
    budget: Optional["ErrorBudget"] = None,
    alpha_cost: float = 0.0,
) -> StatisticalPaperGateResult:
    """Aggregate the seven statistical paper-gate conditions into one GO/NO_GO.

    Plain English: take statistical evidence the caller already computed and decide
    whether the candidate clears the statistical half of the paper gate. The seven
    conditions (docs/stage_gates.md l245-253) are checked as a strict conjunction --
    GO only if ALL pass, else NO_GO (the default). Every condition is evaluated and
    recorded even when an earlier one already failed, so the result always carries
    the full seven-line breakdown. Exactly one decision row is logged at
    ``gate='paper'`` with that breakdown; on a GO against a positive-cost budget the
    ``alpha_cost`` is spent and linked to the decision.

    This function does NOT re-run PBO, the deflated-Sharpe check, the robustness
    sweep, or the cost comparison -- those are computed upstream and PASSED IN.
    Wiring the real runs into it is the capstone stage's job.

    The seven conditions:
      1. pbo_below_threshold: probability of backtest overfitting < ``pbo_threshold``
         (lower is better; at/above the threshold means overfit).
      2. dsr_positive_on_effective_trials: the deflated Sharpe is positive after
         deflation AND clears ``dsr_threshold``, computed on the EFFECTIVE (honest,
         correlation-aware) trial count -- recorded so the audit shows it was not
         the naive count.
      3. symbol_majority_pass: a STRICT majority of the PRE-REGISTERED symbols pass.
      4. parameter_stable: the robustness sweep did not flag the edge as fragile.
      5. survives_realistic_costs: the cost comparison says the edge survives a
         realistic cost model (not a zero-cost fantasy).
      6. error_budget_has_room: there is enough family-wise error budget left to pay
         the promotion cost (untracked when no budget is supplied).
      7. holdout_not_casually_touched: the locked holdout was touched no more than
         ``max_holdout_touches`` times before promotion.

    Family-wise error budget rules (identical to the research/paper gates):
      - A budget-tracked gate must declare a positive ``alpha_cost``; a budget with
        ``alpha_cost <= 0`` is refused (ValueError) so a GO can never promote for
        free and silently undercut the multiple-testing budget.
      - The budget-room check IS condition 6, so a candidate that would overdraw the
        budget fails that condition and the conjunction yields NO_GO; nothing is
        spent and no ledger row is written. The decision is logged FIRST so the
        ledger row can reference its id; the spend happens LAST and -- because a
        final GO requires condition 6 to have passed (remaining >= alpha_cost) --
        it cannot raise ``BudgetExhaustedError``.
      - When ``budget`` is None, no budget tracking happens, condition 6 passes
        (recorded ``budget_tracking=False``), and ``alpha_spent`` stays 0.0.

    Args:
        registry: the platform logbook the decision is written to.
        experiment_id: the experiment this verdict belongs to (stamped on the row).
        pbo_result: the already-computed ``validation.pbo.PBOResult`` (or None).
        dsr_result: the already-computed
            ``validation.significance.EffectiveSignificanceResult`` (or None).
        robustness_result: the already-computed
            ``validation.robustness.RobustnessResult`` (or None).
        cost_result: the already-computed
            ``backtest.cost_sensitivity.CostSensitivityResult`` (or None).
        symbol_results: maps each symbol to whether it passed (True/False); a
            pre-registered symbol missing from this dict counts as NOT passing.
        prereg_symbols: the pre-committed symbol universe (a non-empty list); empty
            or None fails condition 3 (no pre-registered majority can be established).
        holdout_touch_count: how many times the locked holdout was touched (the
            CALLER counts the touches and passes the number in).
        trial_ids: maps trial names to their logged ids (recorded as evidence).
        pbo_threshold: the PBO level at/above which the candidate is overfit
            (default 0.20).
        dsr_threshold: the deflated-Sharpe confidence bar (default 0.95).
        max_holdout_touches: the most holdout touches allowed before promotion
            (default 0 -- the locked holdout was not peeked at).
        prereg_id: the matching pre-registration id, stamped on the decision.
        run_metadata: provenance; ``created_at`` is read off it for the decision.
        budget: optional family-wise error budget; spent only on a GO.
        alpha_cost: how much budget a GO spends (must be > 0 when a budget is given).

    Returns:
        A :class:`StatisticalPaperGateResult`.

    Raises:
        ValueError: a budget supplied with ``alpha_cost <= 0`` (no free GO).
    """
    # --- No free GO: a budget-tracked paper gate must declare a positive cost. ----
    # If a budget is supplied but alpha_cost <= 0, a GO would promote for FREE and
    # silently undercut the family-wise multiple-testing budget. Refuse up front so
    # "a GO against a budget always spends" holds by construction.
    if budget is not None and alpha_cost <= 0.0:
        raise ValueError(
            "evaluate_statistical_paper_gate was given a budget but alpha_cost="
            f"{alpha_cost!r}; a budget-tracked paper gate must declare a POSITIVE "
            "promotion cost (a GO against a budget must always spend, never promote "
            "for free)."
        )

    syms = symbol_results if isinstance(symbol_results, dict) else {}
    prereg = list(prereg_symbols) if isinstance(prereg_symbols, (list, tuple)) else []
    tids = trial_ids if isinstance(trial_ids, dict) else {}

    # --- Evaluate all seven conditions independently (full breakdown, no short-
    # circuit). Each records pass/fail + a plain-English detail even if an earlier
    # condition already failed. None/missing result or None/NaN/non-finite numeric
    # field makes its condition FAIL (never silently pass, never crash). ----------
    conditions: list[ConditionResult] = []

    # 1. pbo_below_threshold: PBO is a finite number strictly below the threshold.
    pbo_value = _finite(getattr(pbo_result, "pbo", None)) if pbo_result is not None else None
    pbo_ok = pbo_value is not None and pbo_value < float(pbo_threshold)
    conditions.append(
        ConditionResult(
            name="pbo_below_threshold",
            passed=pbo_ok,
            is_hard_constraint=False,
            detail=(
                f"probability of backtest overfitting {pbo_value} is below the "
                f"{pbo_threshold} threshold (selection winner persists out of sample)."
                if pbo_ok
                else "probability of backtest overfitting "
                f"{getattr(pbo_result, 'pbo', None)!r} is not a finite number below "
                f"the {pbo_threshold} threshold (overfit, missing, or unreadable); "
                "the selection process is chasing luck."
            ),
        )
    )

    # 2. dsr_positive_on_effective_trials: deflated Sharpe POSITIVE after deflation
    # AND a finite value clearing the threshold, computed on the EFFECTIVE count.
    dsr_verdict = getattr(dsr_result, "verdict", None) if dsr_result is not None else None
    dsr_value = _finite(getattr(dsr_result, "dsr", None)) if dsr_result is not None else None
    effective_trials = getattr(dsr_result, "effective_trials", None) if dsr_result is not None else None
    dsr_ok = (
        dsr_result is not None
        and dsr_verdict == "POSITIVE_AFTER_DEFLATION"
        and dsr_value is not None
        and dsr_value >= float(dsr_threshold)
    )
    conditions.append(
        ConditionResult(
            name="dsr_positive_on_effective_trials",
            passed=dsr_ok,
            is_hard_constraint=False,
            detail=(
                f"deflated Sharpe {dsr_value} is POSITIVE after deflation and clears "
                f"the {dsr_threshold} bar on the effective (honest) trial count "
                f"{effective_trials} -- not the naive count."
                if dsr_ok
                else "deflated Sharpe did NOT clear the bar on the effective trial "
                f"count: verdict={dsr_verdict!r}, dsr="
                f"{getattr(dsr_result, 'dsr', None)!r}, threshold={dsr_threshold}, "
                f"effective_trials={effective_trials!r}; the edge does not survive "
                "the multiple-testing penalty on the honest count."
            ),
        )
    )

    # 3. symbol_majority_pass: STRICT majority of the PRE-REGISTERED symbols pass.
    # A pre-registered symbol missing from symbol_results counts as NOT passing.
    # Empty/None prereg_symbols -> FAIL (no pre-registered majority can be set).
    n_required = len(prereg)
    passed_symbols = [s for s in prereg if syms.get(s) is True]
    n_passed = len(passed_symbols)
    majority_ok = n_required > 0 and n_passed > n_required / 2.0
    conditions.append(
        ConditionResult(
            name="symbol_majority_pass",
            passed=majority_ok,
            is_hard_constraint=False,
            detail=(
                f"{n_passed} of {n_required} pre-registered symbols pass, a strict "
                f"majority (> {n_required / 2.0})."
                if majority_ok
                else (
                    "no pre-registered symbols supplied, so no pre-registered "
                    "majority can be established."
                    if n_required == 0
                    else f"only {n_passed} of {n_required} pre-registered symbols "
                    f"pass; a strict majority (> {n_required / 2.0}) is required "
                    "(missing symbols count as NOT passing)."
                )
            ),
        )
    )

    # 4. parameter_stable: the robustness sweep did not flag the edge as fragile.
    robustness_fragile = (
        getattr(robustness_result, "fragile", None)
        if robustness_result is not None
        else None
    )
    parameter_stable_ok = robustness_result is not None and robustness_fragile is False
    conditions.append(
        ConditionResult(
            name="parameter_stable",
            passed=parameter_stable_ok,
            is_hard_constraint=False,
            detail=(
                "the robustness sweep found the edge stable (not fragile): the edge "
                "persists across the neighborhood, not just a lone parameter island."
                if parameter_stable_ok
                else "the robustness sweep did NOT confirm a stable edge (fragile="
                f"{robustness_fragile!r}, verdict="
                f"{getattr(robustness_result, 'verdict', None)!r}); the chosen "
                "parameters may be a lone island."
            ),
        )
    )

    # 5. survives_realistic_costs: the cost comparison says the edge survives.
    cost_survives = (
        getattr(cost_result, "survives_realistic_costs", None)
        if cost_result is not None
        else None
    )
    cost_ok = cost_result is not None and cost_survives is True
    conditions.append(
        ConditionResult(
            name="survives_realistic_costs",
            passed=cost_ok,
            is_hard_constraint=False,
            detail=(
                "the edge survives the realistic cost model (not a zero-cost "
                "fantasy)."
                if cost_ok
                else "the edge does NOT survive the realistic cost model "
                f"(survives_realistic_costs={cost_survives!r}, verdict="
                f"{getattr(cost_result, 'verdict', None)!r}); it may only have looked "
                "good because trading was assumed free."
            ),
        )
    )

    # 6. error_budget_has_room: there is room to pay the promotion cost. This
    # UNIFIES with the SC3 discipline. With a budget: pass iff remaining >=
    # alpha_cost. Without a budget: untracked/mechanics invocation -> pass (no
    # budget constraint), recorded budget_tracking=False.
    budget_exhausted = False
    if budget is not None:
        remaining = float(budget.remaining())
        budget_ok = remaining >= float(alpha_cost)
        if not budget_ok:
            budget_exhausted = True
        budget_detail = (
            f"family-wise error budget has room: remaining {remaining} >= required "
            f"{alpha_cost}."
            if budget_ok
            else f"family-wise error budget exhausted: remaining {remaining} < "
            f"required {alpha_cost}; no room to pay the promotion cost."
        )
    else:
        budget_ok = True
        budget_detail = (
            "no family-wise error budget supplied (untracked mechanics invocation); "
            "no budget constraint applies (budget_tracking=False)."
        )
    conditions.append(
        ConditionResult(
            name="error_budget_has_room",
            passed=budget_ok,
            is_hard_constraint=False,
            detail=budget_detail,
        )
    )

    # 7. holdout_not_casually_touched: a non-negative int touch count at/below the
    # policy max (default 0 -- the locked holdout was not peeked at).
    touch_count_valid = (
        isinstance(holdout_touch_count, int)
        and not isinstance(holdout_touch_count, bool)
        and holdout_touch_count >= 0
    )
    holdout_ok = touch_count_valid and holdout_touch_count <= int(max_holdout_touches)
    conditions.append(
        ConditionResult(
            name="holdout_not_casually_touched",
            passed=holdout_ok,
            is_hard_constraint=False,
            detail=(
                f"the locked holdout was touched {holdout_touch_count} time(s), at or "
                f"below the policy max of {max_holdout_touches}."
                if holdout_ok
                else "the locked holdout touch count "
                f"{holdout_touch_count!r} is not a non-negative int at or below the "
                f"policy max of {max_holdout_touches}; the holdout was casually "
                "touched before paper promotion (or the count is unreadable)."
            ),
        )
    )

    failed = tuple(c.name for c in conditions if not c.passed)

    # --- The verdict: GO only when every condition passed (default NO_GO). --------
    # The budget-room check is condition 6, so an exhausted budget already shows up
    # as a failed condition here -- no separate downgrade step is needed.
    go = not failed
    verdict = "GO" if go else "NO_GO"

    # A final GO against a positive-cost budget always spends alpha_cost; every other
    # path spends nothing. Because a final GO requires condition 6 to have passed
    # (remaining >= alpha_cost), this spend cannot raise BudgetExhaustedError.
    will_spend = go and budget is not None and alpha_cost > 0.0
    alpha_spent = float(alpha_cost) if will_spend else 0.0

    rationale_parts: list[str] = []
    if go:
        rationale_parts.append(
            "statistical paper gate: all 7 charter conditions passed (PBO below "
            "threshold, deflated Sharpe positive on the effective trial count, "
            "pre-registered symbol majority, parameters stable, survives realistic "
            "costs, error budget has room, holdout not casually touched)."
        )
    else:
        rationale_parts.append(
            "statistical paper gate NO_GO: failed condition(s): "
            + ", ".join(failed)
            + "."
        )
    if budget_exhausted:
        rationale_parts.append(
            "GO REFUSED on the budget-room condition: the family-wise error budget "
            "could not cover the promotion cost; nothing spent."
        )
    if will_spend:
        rationale_parts.append(
            f"spent alpha {alpha_cost} of the family-wise error budget on GO."
        )

    # --- Build the JSON-safe evidence bundle written to the decision. -------------
    evidence: dict[str, Any] = {
        "conditions": [c.to_dict() for c in conditions],
        "failed_conditions": list(failed),
        "pbo": _result_evidence(
            pbo_result, ("pbo", "verdict", "threshold")
        ),
        "dsr_on_effective_trials": _result_evidence(
            dsr_result, ("dsr", "verdict", "effective_trials")
        ),
        "robustness": _result_evidence(
            robustness_result, ("fragile", "verdict", "tripped_signatures")
        ),
        "cost_survival": _result_evidence(
            cost_result, ("survives_realistic_costs", "verdict")
        ),
        "symbol_majority": {
            "prereg_symbols": [str(s) for s in prereg],
            "n_required": int(n_required),
            "n_passed": int(n_passed),
            "passed_symbols": [str(s) for s in passed_symbols],
        },
        "holdout_touch_count": (
            int(holdout_touch_count) if touch_count_valid else holdout_touch_count
        ),
        "max_holdout_touches": int(max_holdout_touches),
        "error_budget_remaining": (
            float(budget.remaining()) if budget is not None else None
        ),
        "trial_ids": dict(tids),
        "alpha_spent": alpha_spent,
        "budget_exhausted": bool(budget_exhausted),
    }

    # --- Log the paper-gate decision FIRST, then spend against it. ----------------
    # The decision is logged BEFORE the budget spend so we obtain decision_id and can
    # link the ledger row to the exact decision that caused the spend.
    decision = Decision(
        experiment_id=experiment_id,
        verdict=verdict,
        gate="paper",
        rationale=" ".join(rationale_parts),
        prereg_id=prereg_id,
        evidence_json=evidence,
        alpha_spent=alpha_spent,
        created_at=getattr(run_metadata, "created_at", None),
    )
    decision_id = registry.log_decision(decision)

    # --- Spend the budget LAST, linked to the decision that caused it. ------------
    # A final GO required condition 6 (remaining >= alpha_cost) to pass, so this
    # spend cannot raise BudgetExhaustedError.
    if will_spend:
        budget.spend(
            float(alpha_cost),
            reason=f"statistical-paper-gate GO for experiment {experiment_id}",
            decision_id=decision_id,
        )

    return StatisticalPaperGateResult(
        verdict=verdict,
        conditions=tuple(conditions),
        failed_conditions=failed,
        evidence=evidence,
        decision_id=decision_id,
        alpha_spent=alpha_spent,
    )


def _result_evidence(result: Any, key_fields: tuple[str, ...]) -> Any:
    """JSON-safe evidence for an upstream result object (or None).

    Plain English: prefer the result object's own ``to_dict()`` (every upstream
    result type has one that already produces a portable, numpy-free snapshot); if
    it has none, fall back to reading just the named key fields off the object.
    Returns None when the result itself is None (a missing piece of evidence).
    """
    if result is None:
        return None
    to_dict = getattr(result, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return {field: getattr(result, field, None) for field in key_fields}
