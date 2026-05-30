"""Tests for the statistical paper-gate evaluator (Stage SC5).

These tests exercise the seven charter paper-gate conditions
(docs/stage_gates.md l245-253) as a strict conjunction: GO only when ALL seven
pass, default NO_GO otherwise. They prove each condition fails the gate alone,
prove the defensive None/NaN handling never silently passes or crashes, prove the
strict-majority symbol rule, and prove the SC3 family-wise budget discipline
(no free GO, budget-room IS condition 6, exactly-one linked ledger row,
determinism).

Every test is non-vacuous: it would fail if the evaluated feature were removed or
broken. The upstream result objects are lightweight stubs carrying exactly the
fields the evaluator reads (mirroring the real PBOResult /
EffectiveSignificanceResult / RobustnessResult / CostSensitivityResult shapes),
so these tests aggregate already-computed evidence -- which is the evaluator's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from evaluation.statistical_paper_gate import (
    StatisticalPaperGateResult,
    evaluate_statistical_paper_gate,
)
from registry.error_budget import ErrorBudget
from registry.trial_registry import TrialRegistry


# ---------------------------------------------------------------------------
# Stub upstream results (same field shapes the real result types expose)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PBO:
    pbo: Any
    verdict: str = "NOT_OVERFIT"
    threshold: float = 0.20

    def to_dict(self) -> dict:
        return {"pbo": self.pbo, "verdict": self.verdict, "threshold": self.threshold}


@dataclass(frozen=True)
class _DSR:
    dsr: Any
    verdict: str = "POSITIVE_AFTER_DEFLATION"
    effective_trials: float = 4.7

    def to_dict(self) -> dict:
        return {
            "dsr": self.dsr,
            "verdict": self.verdict,
            "effective_trials": self.effective_trials,
        }


@dataclass(frozen=True)
class _Robust:
    fragile: bool
    verdict: str = "ROBUST"
    tripped_signatures: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "fragile": self.fragile,
            "verdict": self.verdict,
            "tripped_signatures": list(self.tripped_signatures),
        }


@dataclass(frozen=True)
class _Cost:
    survives_realistic_costs: bool
    verdict: str = "SURVIVES_REALISTIC_COSTS"

    def to_dict(self) -> dict:
        return {
            "survives_realistic_costs": self.survives_realistic_costs,
            "verdict": self.verdict,
        }


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _good_pbo() -> _PBO:
    return _PBO(pbo=0.05, verdict="NOT_OVERFIT")


def _good_dsr() -> _DSR:
    return _DSR(dsr=0.97, verdict="POSITIVE_AFTER_DEFLATION", effective_trials=4.7)


def _good_robust() -> _Robust:
    return _Robust(fragile=False, verdict="ROBUST")


def _good_cost() -> _Cost:
    return _Cost(survives_realistic_costs=True)


def _prereg_symbols() -> list:
    return ["AAA", "BBB", "CCC"]


def _good_symbol_results() -> dict:
    # Strict majority: all three pass (3 of 3 > 1.5).
    return {"AAA": True, "BBB": True, "CCC": True}


def _trial_ids() -> dict:
    return {"pbo": "trial_pbo_1", "dsr": "trial_dsr_1"}


def _evaluate(registry, **overrides) -> StatisticalPaperGateResult:
    """Run the gate with all-pass defaults, overriding only what a test needs."""
    kwargs: dict[str, Any] = dict(
        pbo_result=_good_pbo(),
        dsr_result=_good_dsr(),
        robustness_result=_good_robust(),
        cost_result=_good_cost(),
        symbol_results=_good_symbol_results(),
        prereg_symbols=_prereg_symbols(),
        holdout_touch_count=0,
        trial_ids=_trial_ids(),
        prereg_id="prereg_x",
    )
    kwargs.update(overrides)
    return evaluate_statistical_paper_gate(registry, "exp_x", **kwargs)


def _failed_names(result: StatisticalPaperGateResult) -> set[str]:
    return set(result.failed_conditions)


_ALL_SEVEN = {
    "pbo_below_threshold",
    "dsr_positive_on_effective_trials",
    "symbol_majority_pass",
    "parameter_stable",
    "survives_realistic_costs",
    "error_budget_has_room",
    "holdout_not_casually_touched",
}


# ---------------------------------------------------------------------------
# All-pass GO + full breakdown
# ---------------------------------------------------------------------------


def test_all_pass_go_logs_paper_decision_with_seven_conditions_and_effective_trials():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry)

    assert result.verdict == "GO"
    assert result.failed_conditions == ()
    assert len(result.conditions) == 7
    assert all(c.passed for c in result.conditions)
    # No condition is treated as a hard constraint here.
    assert all(c.is_hard_constraint is False for c in result.conditions)

    # Exactly one decision row, logged at gate='paper'.
    decisions = registry.list_decisions(gate="paper")
    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.verdict == "GO"
    assert dec.gate == "paper"
    assert dec.decision_id == result.decision_id

    ev = dec.evidence_json
    assert len(ev["conditions"]) == 7
    assert all(c["passed"] for c in ev["conditions"])
    assert {c["name"] for c in ev["conditions"]} == _ALL_SEVEN
    # The audit records the EFFECTIVE (honest) trial count, not the naive count.
    assert ev["dsr_on_effective_trials"]["effective_trials"] == 4.7
    assert ev["symbol_majority"]["n_passed"] == 3
    assert ev["symbol_majority"]["n_required"] == 3


def test_result_always_lists_all_seven_conditions_even_on_failure():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry, cost_result=_Cost(survives_realistic_costs=False))
    assert result.verdict == "NO_GO"
    assert len(result.conditions) == 7
    assert result.failed_conditions == ("survives_realistic_costs",)


# ---------------------------------------------------------------------------
# Each condition fails ALONE -> NO_GO with exactly that condition named
# ---------------------------------------------------------------------------


def test_pbo_overfit_fails_alone():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry, pbo_result=_PBO(pbo=0.25, verdict="OVERFIT"))
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"pbo_below_threshold"}


def test_dsr_not_significant_verdict_fails_alone():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(
        registry,
        dsr_result=_DSR(dsr=0.97, verdict="NOT_SIGNIFICANT_AFTER_DEFLATION"),
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"dsr_positive_on_effective_trials"}


def test_dsr_below_threshold_fails_alone():
    registry = TrialRegistry(db_path=None)
    # Positive verdict but dsr 0.80 < 0.95 threshold.
    result = _evaluate(
        registry, dsr_result=_DSR(dsr=0.80, verdict="POSITIVE_AFTER_DEFLATION")
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"dsr_positive_on_effective_trials"}


def test_symbol_minority_fails_alone():
    registry = TrialRegistry(db_path=None)
    # Only 1 of 3 pass -> not a strict majority.
    result = _evaluate(
        registry, symbol_results={"AAA": True, "BBB": False, "CCC": False}
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"symbol_majority_pass"}


def test_missing_prereg_symbol_counts_as_not_passing():
    registry = TrialRegistry(db_path=None)
    # CCC and DDD are pre-registered but absent from symbol_results -> they count as
    # NOT passing, so only 2 of 4 pass -- exactly half, not a strict majority of 4.
    # This proves a missing symbol is treated as a fail, not silently ignored.
    result = _evaluate(
        registry,
        prereg_symbols=["AAA", "BBB", "CCC", "DDD"],
        symbol_results={"AAA": True, "BBB": True},
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"symbol_majority_pass"}
    ev = registry.get_decision(result.decision_id).evidence_json
    # Only the two present-and-True symbols count as passed.
    assert ev["symbol_majority"]["n_passed"] == 2
    assert ev["symbol_majority"]["n_required"] == 4


def test_fragile_parameters_fail_alone():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(
        registry,
        robustness_result=_Robust(
            fragile=True, verdict="FRAGILE", tripped_signatures=["parameter_island"]
        ),
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"parameter_stable"}


def test_zero_cost_fantasy_fails_alone():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(
        registry,
        cost_result=_Cost(
            survives_realistic_costs=False, verdict="ZERO_COST_FANTASY"
        ),
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"survives_realistic_costs"}


def test_holdout_touched_fails_alone():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry, holdout_touch_count=1)  # default max is 0
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"holdout_not_casually_touched"}


# ---------------------------------------------------------------------------
# Strict majority is STRICT
# ---------------------------------------------------------------------------


def test_exactly_half_symbols_fails_strict_majority():
    registry = TrialRegistry(db_path=None)
    # 2 of 4 passing == exactly half == NOT a strict majority -> FAIL.
    result = _evaluate(
        registry,
        prereg_symbols=["AAA", "BBB", "CCC", "DDD"],
        symbol_results={"AAA": True, "BBB": True, "CCC": False, "DDD": False},
    )
    assert result.verdict == "NO_GO"
    assert _failed_names(result) == {"symbol_majority_pass"}


def test_three_of_four_symbols_passes_strict_majority():
    registry = TrialRegistry(db_path=None)
    # 3 of 4 > 2.0 == strict majority -> this condition PASSES (whole gate GO).
    result = _evaluate(
        registry,
        prereg_symbols=["AAA", "BBB", "CCC", "DDD"],
        symbol_results={"AAA": True, "BBB": True, "CCC": True, "DDD": False},
    )
    assert result.verdict == "GO"
    assert "symbol_majority_pass" not in _failed_names(result)


def test_empty_prereg_symbols_fails():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry, prereg_symbols=[], symbol_results={})
    assert result.verdict == "NO_GO"
    assert "symbol_majority_pass" in _failed_names(result)


# ---------------------------------------------------------------------------
# Defensive: None / NaN / missing never silently passes and never crashes
# ---------------------------------------------------------------------------


def test_none_result_objects_fail_their_conditions_no_crash():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(
        registry,
        pbo_result=None,
        dsr_result=None,
        robustness_result=None,
        cost_result=None,
    )
    assert result.verdict == "NO_GO"
    assert {
        "pbo_below_threshold",
        "dsr_positive_on_effective_trials",
        "parameter_stable",
        "survives_realistic_costs",
    } <= _failed_names(result)
    # Evidence records the missing results as null rather than crashing.
    ev = registry.get_decision(result.decision_id).evidence_json
    assert ev["pbo"] is None
    assert ev["dsr_on_effective_trials"] is None
    assert ev["robustness"] is None
    assert ev["cost_survival"] is None


def test_nan_pbo_fails_not_silently_passes():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry, pbo_result=_PBO(pbo=float("nan")))
    assert result.verdict == "NO_GO"
    assert "pbo_below_threshold" in _failed_names(result)


def test_none_pbo_value_fails():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry, pbo_result=_PBO(pbo=None))
    assert result.verdict == "NO_GO"
    assert "pbo_below_threshold" in _failed_names(result)


def test_nan_dsr_fails_not_silently_passes():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(
        registry,
        dsr_result=_DSR(dsr=float("nan"), verdict="POSITIVE_AFTER_DEFLATION"),
    )
    assert result.verdict == "NO_GO"
    assert "dsr_positive_on_effective_trials" in _failed_names(result)


def test_none_dsr_value_fails():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(
        registry, dsr_result=_DSR(dsr=None, verdict="POSITIVE_AFTER_DEFLATION")
    )
    assert result.verdict == "NO_GO"
    assert "dsr_positive_on_effective_trials" in _failed_names(result)


def test_negative_holdout_count_fails():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry, holdout_touch_count=-1)
    assert result.verdict == "NO_GO"
    assert "holdout_not_casually_touched" in _failed_names(result)


# ---------------------------------------------------------------------------
# Budget discipline (SC3) -- budget-room IS condition 6
# ---------------------------------------------------------------------------


def _ledger_rows(budget: ErrorBudget) -> list:
    return budget.conn.execute(
        "SELECT entry_id, decision_id, alpha_delta FROM budget_ledger "
        "WHERE budget_id = ? ORDER BY created_at",
        (budget.budget_id,),
    ).fetchall()


def test_budget_go_spends_exactly_once_linked_to_decision():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry, name="paper_go", alpha_total=0.05)
    before = budget.remaining()

    result = _evaluate(registry, budget=budget, alpha_cost=0.01)

    assert result.verdict == "GO"
    assert result.alpha_spent == 0.01
    rows = _ledger_rows(budget)
    assert len(rows) == 1
    assert rows[0]["decision_id"] == result.decision_id
    assert rows[0]["alpha_delta"] == pytest.approx(0.01)
    assert budget.remaining() == pytest.approx(before - 0.01)
    dec = registry.get_decision(result.decision_id)
    assert dec.alpha_spent == pytest.approx(0.01)


def test_budget_room_is_condition_six_exhaustion_yields_no_go_spends_nothing():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry, name="paper_exhausted", alpha_total=0.005)
    before = budget.remaining()

    result = _evaluate(registry, budget=budget, alpha_cost=0.01)

    assert result.verdict == "NO_GO"
    assert result.alpha_spent == 0.0
    # The failing condition is the budget-room check itself (condition 6).
    assert _failed_names(result) == {"error_budget_has_room"}
    # Nothing spent, no ledger row, budget untouched.
    assert _ledger_rows(budget) == []
    assert budget.remaining() == pytest.approx(before)
    dec = registry.get_decision(result.decision_id)
    assert dec.verdict == "NO_GO"
    assert dec.evidence_json["budget_exhausted"] is True


def test_budget_with_non_positive_alpha_cost_raises_and_logs_nothing():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry, name="paper_free", alpha_total=0.05)
    with pytest.raises(ValueError):
        _evaluate(registry, budget=budget, alpha_cost=0.0)
    assert registry.list_decisions(gate="paper") == []


def test_no_budget_means_condition_six_passes_zero_spend_no_ledger():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry)  # budget=None
    assert result.verdict == "GO"
    assert result.alpha_spent == 0.0
    cond6 = next(c for c in result.conditions if c.name == "error_budget_has_room")
    assert cond6.passed is True
    assert "budget_tracking=false" in cond6.detail.lower()
    # No budget object -> no ledger rows at all.
    assert registry.conn.execute("SELECT * FROM budget_ledger").fetchall() == []
    # And the recorded remaining is None (untracked).
    ev = registry.get_decision(result.decision_id).evidence_json
    assert ev["error_budget_remaining"] is None


def test_no_go_with_budget_spends_nothing():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry, name="paper_no_go", alpha_total=0.05)
    before = budget.remaining()
    # A non-budget condition fails (overfit), so verdict is NO_GO and nothing spends.
    result = _evaluate(
        registry,
        pbo_result=_PBO(pbo=0.25, verdict="OVERFIT"),
        budget=budget,
        alpha_cost=0.01,
    )
    assert result.verdict == "NO_GO"
    assert result.alpha_spent == 0.0
    assert _ledger_rows(budget) == []
    assert budget.remaining() == pytest.approx(before)


# ---------------------------------------------------------------------------
# Gate string + determinism
# ---------------------------------------------------------------------------


def test_gate_string_is_exactly_paper():
    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry)
    dec = registry.get_decision(result.decision_id)
    assert dec.gate == "paper"


def test_determinism_two_fresh_registries_agree():
    reg1 = TrialRegistry(db_path=None)
    reg2 = TrialRegistry(db_path=None)
    r1 = _evaluate(reg1)
    r2 = _evaluate(reg2)
    assert r1.verdict == r2.verdict
    assert r1.failed_conditions == r2.failed_conditions
    assert r1.alpha_spent == r2.alpha_spent


def test_determinism_holds_on_a_no_go_too():
    reg1 = TrialRegistry(db_path=None)
    reg2 = TrialRegistry(db_path=None)
    bad = dict(robustness_result=_Robust(fragile=True, verdict="FRAGILE"))
    r1 = _evaluate(reg1, **bad)
    r2 = _evaluate(reg2, **bad)
    assert r1.verdict == r2.verdict == "NO_GO"
    assert r1.failed_conditions == r2.failed_conditions
    assert r1.alpha_spent == r2.alpha_spent == 0.0


# ---------------------------------------------------------------------------
# Result dataclass shape
# ---------------------------------------------------------------------------


def test_result_to_dict_is_json_safe_and_complete():
    import json

    registry = TrialRegistry(db_path=None)
    result = _evaluate(registry)
    d = result.to_dict()
    assert d["verdict"] == "GO"
    assert len(d["conditions"]) == 7
    assert d["failed_conditions"] == []
    # The whole result round-trips through json.dumps (no numpy scalars leak in).
    json.dumps(d)
