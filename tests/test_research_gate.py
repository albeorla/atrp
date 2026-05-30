"""Tests for the Research-gate evaluator (Stage SC4).

These tests exercise the eight charter conditions as a strict conjunction, prove
each hard constraint forces NO_GO on its own even with a stellar Sharpe, prove each
soft condition fails the gate alone, and prove the SC3 family-wise budget discipline
(no free GO, exhaustion downgrade, exactly-one linked ledger row, determinism).

Every test is non-vacuous: it would fail if the evaluated feature were removed or
broken.
"""

from __future__ import annotations

import pytest

from evaluation.research_gate import (
    ConditionResult,
    ResearchConstraints,
    ResearchGateResult,
    evaluate_research_gate,
)
from registry.error_budget import ErrorBudget
from registry.trial_registry import TrialRegistry
from validation.canaries import NOT_REJECTED, REJECTED, CanaryResult


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _canary(name: str, *, rejected: bool, survivor_count=None) -> CanaryResult:
    """Build a CanaryResult; ``rejected=True`` is the healthy/PASS state."""
    metrics: dict = {}
    if survivor_count is not None:
        metrics["survivor_count"] = int(survivor_count)
    return CanaryResult(
        name=name,
        verdict=REJECTED if rejected else NOT_REJECTED,
        rejected=rejected,
        expected_rejection=True,
        healthy=rejected,
        metrics=metrics,
        threshold=0.0,
        reason=f"{name}: rejected={rejected}",
    )


def _healthy_canaries():
    """All three canaries in the healthy/PASS state (noise survivor_count == 0)."""
    return (
        _canary("leakage_canary", rejected=True),
        _canary("shuffle_canary", rejected=True),
        _canary("pure_noise_pipeline", rejected=True, survivor_count=0),
    )


def _good_metrics():
    """A walk-forward metric bundle that passes conditions 4-7."""
    return {
        "sharpe_net_costs": 1.4,
        "max_drawdown": -0.12,
        "trade_count": 120,
        "concentration_by_symbol": 0.30,
    }


def _constraints():
    """Pre-registration hard limits used across the suite."""
    return ResearchConstraints(
        max_drawdown_limit=0.25,
        min_trade_count=30,
        max_concentration_by_symbol=0.5,
    )


def _trial_ids():
    """All three required logged-trial ids present and non-empty."""
    return {
        "walk_forward": "trial_wf_1",
        "robustness": "trial_rob_1",
        "reality_check": "trial_rc_1",
    }


def _evaluate(registry, **overrides) -> ResearchGateResult:
    """Run the gate with healthy defaults, overriding only what a test needs."""
    leak, shuffle, noise = _healthy_canaries()
    kwargs = dict(
        walk_forward_metrics=_good_metrics(),
        leakage_canary=leak,
        shuffle_canary=shuffle,
        noise_canary=noise,
        constraints=_constraints(),
        trial_ids=_trial_ids(),
        prereg_id="prereg_x",
    )
    kwargs.update(overrides)
    return evaluate_research_gate(registry, "exp_x", **kwargs)


def _failed_names(result: ResearchGateResult) -> set[str]:
    return set(result.failed_conditions)


# ---------------------------------------------------------------------------
# All-pass GO + full breakdown
# ---------------------------------------------------------------------------


def test_all_pass_go_logs_decision_with_eight_conditions_and_trials():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry)

    assert result.verdict == "GO"
    assert result.failed_conditions == ()
    assert len(result.conditions) == 8
    assert all(c.passed for c in result.conditions)

    # A decision row is logged at gate='research'.
    decisions = registry.list_decisions(gate="research")
    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.verdict == "GO"
    assert dec.decision_id == result.decision_id

    # Evidence lists all 8 conditions and references the three trial ids.
    ev = dec.evidence_json
    assert len(ev["conditions"]) == 8
    assert all(c["passed"] for c in ev["conditions"])
    assert ev["trial_ids"] == _trial_ids()
    names = {c["name"] for c in ev["conditions"]}
    assert names == {
        "leakage_canary_healthy",
        "no_candidate_leakage",
        "noise_pipeline_clean",
        "positive_walk_forward",
        "drawdown_within_limit",
        "min_trades_met",
        "concentration_ok",
        "registry_logging_complete",
    }


def test_result_always_lists_all_eight_conditions_even_on_failure():
    registry = TrialRegistry(db_path=None)
    # Break one soft condition; the breakdown must still carry all eight.
    leak, shuffle, noise = _healthy_canaries()
    result = _evaluate(
        registry, leakage_canary=_canary("leakage_canary", rejected=False)
    )
    assert result.verdict == "NO_GO"
    assert len(result.conditions) == 8
    assert result.failed_conditions == ("leakage_canary_healthy",)


# ---------------------------------------------------------------------------
# Hard constraints: each forces NO_GO ON ITS OWN even with a stellar Sharpe
# ---------------------------------------------------------------------------


def test_drawdown_breach_forces_no_go_despite_stellar_sharpe():
    registry = TrialRegistry(db_path=None)
    metrics = _good_metrics()
    metrics["sharpe_net_costs"] = 9.9  # stellar
    metrics["max_drawdown"] = -0.40  # breaches 0.25 limit
    result = _evaluate(registry, walk_forward_metrics=metrics)

    assert result.verdict == "NO_GO"
    assert "drawdown_within_limit" in _failed_names(result)
    # positive_walk_forward still passed -- proving the hard constraint was not
    # traded off against the strong Sharpe.
    assert "positive_walk_forward" not in _failed_names(result)
    dd = next(c for c in result.conditions if c.name == "drawdown_within_limit")
    assert dd.is_hard_constraint is True


def test_too_few_trades_forces_no_go_despite_stellar_sharpe():
    registry = TrialRegistry(db_path=None)
    metrics = _good_metrics()
    metrics["sharpe_net_costs"] = 9.9
    metrics["trade_count"] = 3  # below min 30
    result = _evaluate(registry, walk_forward_metrics=metrics)

    assert result.verdict == "NO_GO"
    assert "min_trades_met" in _failed_names(result)
    assert "positive_walk_forward" not in _failed_names(result)


def test_concentration_breach_forces_no_go_despite_stellar_sharpe():
    registry = TrialRegistry(db_path=None)
    metrics = _good_metrics()
    metrics["sharpe_net_costs"] = 9.9
    metrics["concentration_by_symbol"] = 0.9  # exceeds 0.5 limit
    result = _evaluate(registry, walk_forward_metrics=metrics)

    assert result.verdict == "NO_GO"
    assert "concentration_ok" in _failed_names(result)
    assert "positive_walk_forward" not in _failed_names(result)


# ---------------------------------------------------------------------------
# Soft conditions: each failing alone -> NO_GO
# ---------------------------------------------------------------------------


def test_leakage_canary_not_rejected_fails():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(
        registry, leakage_canary=_canary("leakage_canary", rejected=False)
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"leakage_canary_healthy"}


def test_shuffle_canary_not_rejected_fails():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(
        registry, shuffle_canary=_canary("shuffle_canary", rejected=False)
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"no_candidate_leakage"}


def test_noise_survivors_fail_even_if_rejected_flag_true():
    registry = TrialRegistry(db_path=None)
    # rejected True but survivor_count > 0 -> condition 3 must still fail.
    result = _evaluate(
        registry,
        noise_canary=_canary("pure_noise_pipeline", rejected=True, survivor_count=2),
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"noise_pipeline_clean"}


def test_non_positive_sharpe_fails():
    registry = TrialRegistry(db_path=None)
    metrics = _good_metrics()
    metrics["sharpe_net_costs"] = 0.0  # not strictly positive
    result = _evaluate(registry, walk_forward_metrics=metrics)
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"positive_walk_forward"}


def test_missing_metric_fails_not_passes():
    registry = TrialRegistry(db_path=None)
    metrics = _good_metrics()
    del metrics["max_drawdown"]  # missing key
    result = _evaluate(registry, walk_forward_metrics=metrics)
    assert result.verdict == "NO_GO"
    assert "drawdown_within_limit" in _failed_names(result)


def test_none_metric_fails_not_passes():
    registry = TrialRegistry(db_path=None)
    metrics = _good_metrics()
    metrics["trade_count"] = None
    result = _evaluate(registry, walk_forward_metrics=metrics)
    assert result.verdict == "NO_GO"
    assert "min_trades_met" in _failed_names(result)


def test_nan_metric_fails_not_passes():
    registry = TrialRegistry(db_path=None)
    metrics = _good_metrics()
    metrics["concentration_by_symbol"] = float("nan")
    result = _evaluate(registry, walk_forward_metrics=metrics)
    assert result.verdict == "NO_GO"
    assert "concentration_ok" in _failed_names(result)


def test_inf_sharpe_fails_not_passes():
    registry = TrialRegistry(db_path=None)
    metrics = _good_metrics()
    metrics["sharpe_net_costs"] = float("inf")
    result = _evaluate(registry, walk_forward_metrics=metrics)
    assert result.verdict == "NO_GO"
    assert "positive_walk_forward" in _failed_names(result)


def test_missing_trial_id_fails():
    registry = TrialRegistry(db_path=None)
    tids = _trial_ids()
    del tids["robustness"]
    result = _evaluate(registry, trial_ids=tids)
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"registry_logging_complete"}


def test_empty_trial_id_fails():
    registry = TrialRegistry(db_path=None)
    tids = _trial_ids()
    tids["reality_check"] = "   "  # whitespace-only is empty
    result = _evaluate(registry, trial_ids=tids)
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"registry_logging_complete"}


# ---------------------------------------------------------------------------
# Budget discipline (SC3)
# ---------------------------------------------------------------------------


def _ledger_rows(budget: ErrorBudget) -> list:
    """Return the budget_ledger rows for this budget, oldest first."""
    return budget.conn.execute(
        "SELECT entry_id, decision_id, alpha_delta FROM budget_ledger "
        "WHERE budget_id = ? ORDER BY created_at",
        (budget.budget_id,),
    ).fetchall()


def test_budget_go_spends_exactly_once_linked_to_decision():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry, name="research_go", alpha_total=0.05)
    before = budget.remaining()

    result = _evaluate(registry, budget=budget, alpha_cost=0.01)

    assert result.verdict == "GO"
    assert result.alpha_spent == 0.01
    # Exactly one ledger row, linked to the returned decision id.
    rows = _ledger_rows(budget)
    assert len(rows) == 1
    assert rows[0]["decision_id"] == result.decision_id
    assert rows[0]["alpha_delta"] == pytest.approx(0.01)
    # Remaining dropped by exactly alpha_cost.
    assert budget.remaining() == pytest.approx(before - 0.01)
    # The logged decision carries the spend.
    dec = registry.get_decision(result.decision_id)
    assert dec.alpha_spent == pytest.approx(0.01)


def test_budget_exhaustion_downgrades_go_to_no_go_and_spends_nothing():
    registry = TrialRegistry(db_path=None)
    # Budget too small to cover the cost.
    budget = ErrorBudget(registry, name="research_exhausted", alpha_total=0.005)
    before = budget.remaining()

    result = _evaluate(registry, budget=budget, alpha_cost=0.01)

    assert result.verdict == "NO_GO"
    assert result.alpha_spent == 0.0
    # No ledger row, budget untouched.
    assert _ledger_rows(budget) == []
    assert budget.remaining() == pytest.approx(before)
    # The logged decision verdict is NO_GO with a budget-exhausted note.
    dec = registry.get_decision(result.decision_id)
    assert dec.verdict == "NO_GO"
    assert dec.evidence_json["budget_exhausted"] is True
    assert "exhausted" in dec.rationale.lower()
    # The eight conditions themselves all passed -- only the budget downgraded it.
    assert result.failed_conditions == ()


def test_budget_with_non_positive_alpha_cost_raises():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry, name="research_free", alpha_total=0.05)
    with pytest.raises(ValueError):
        _evaluate(registry, budget=budget, alpha_cost=0.0)
    # And nothing was logged.
    assert registry.list_decisions(gate="research") == []


def test_no_budget_means_zero_spend_and_no_ledger_row():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry)  # budget=None
    assert result.verdict == "GO"
    assert result.alpha_spent == 0.0
    # No budget object, so no error_budget / ledger rows exist at all.
    rows = registry.conn.execute("SELECT * FROM budget_ledger").fetchall()
    assert rows == []


def test_no_go_with_budget_spends_nothing():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry, name="research_no_go", alpha_total=0.05)
    before = budget.remaining()
    metrics = _good_metrics()
    metrics["max_drawdown"] = -0.40  # hard breach -> NO_GO
    result = _evaluate(
        registry, walk_forward_metrics=metrics, budget=budget, alpha_cost=0.01
    )
    assert result.verdict == "NO_GO"
    assert result.alpha_spent == 0.0
    assert _ledger_rows(budget) == []
    assert budget.remaining() == pytest.approx(before)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_determinism_two_fresh_registries_agree():
    reg1 = TrialRegistry(db_path=None)
    reg2 = TrialRegistry(db_path=None)
    r1 = _evaluate(reg1)
    r2 = _evaluate(reg2)
    assert r1.verdict == r2.verdict
    assert r1.failed_conditions == r2.failed_conditions
    assert r1.alpha_spent == r2.alpha_spent


# ---------------------------------------------------------------------------
# Dataclass shape
# ---------------------------------------------------------------------------


def test_condition_result_to_dict_shape():
    c = ConditionResult(
        name="drawdown_within_limit",
        passed=False,
        is_hard_constraint=True,
        detail="breach",
    )
    d = c.to_dict()
    assert d == {
        "name": "drawdown_within_limit",
        "passed": False,
        "is_hard_constraint": True,
        "detail": "breach",
    }
