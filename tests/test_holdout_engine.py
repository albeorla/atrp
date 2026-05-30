"""Tests for the expensive, fail-closed holdout touch engine (Stage 11, Builder B).

These prove the load-bearing discipline of peeking at the final-exam data:
  - FAIL-CLOSED: budget is required BEFORE the holdout is touched; an overdraw
    writes NOTHING and leaves the budget unchanged.
  - ATOMIC: one successful peek writes exactly one holdout-touch row AND exactly
    one budget-ledger row, linked by holdout_touch_id, costing exactly alpha_cost.
  - HOLDOUT-ONLY: the score is over holdout bars only; the as_of window equals the
    holdout slice's first/last timestamps.
  - EXPENSIVE: N peeks spend N * alpha_cost and eventually exhaust the budget, at
    which point the next peek is refused.
  - Guards RAISE (and survive ``python -O``); results are frozen + JSON-safe;
    everything is deterministic on synthetic data + an in-memory registry.

The sibling locked-split discipline (``validation.holdout``) may not have landed
yet, so its import is guarded with ``pytest.importorskip`` per the Stage 11 brief.
The cheap-guard tests use a tiny stub split because the guards fire BEFORE any
split work, so they do not need the real sibling.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from registry.error_budget import ErrorBudget
from registry.holdout_touch_log import list_holdout_touches
from registry.schema import BudgetExhaustedError
from registry.trial_registry import TrialRegistry
from strategies.library import MovingAverageCrossover
from validation.holdout_engine import (
    HoldoutTouchResult,
    holdout_audit,
    touch_holdout,
)

# The real locked-split discipline (Builder A). Skip the integration tests if it
# has not landed yet; the cheap-guard tests below do not need it.
holdout = pytest.importorskip("validation.holdout")
lock_holdout = holdout.lock_holdout


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StubSplit:
    """Minimal HoldoutSplit stand-in for guard tests that never reach the split.

    The engine's cheap guards (alpha_cost, threshold, metric) raise BEFORE the
    budget is required and BEFORE any split work, so a guard test only needs an
    object with a ``fingerprint`` attribute to satisfy the signature.
    """

    fingerprint: str = "deadbeefcafe"


def _data(seed: int = 0, start: str = "2018-01-01", end: str = "2020-12-31") -> pd.DataFrame:
    """A deterministic synthetic OHLCV frame long enough to straddle a holdout cutoff."""
    return SyntheticAdapter(seed=seed, annual_drift=0.12, annual_vol=0.18).fetch(
        ["AAA"], start, end
    )


def _ledger_rows(registry: TrialRegistry) -> list:
    return registry.conn.execute(
        "SELECT * FROM budget_ledger ORDER BY created_at ASC, entry_id ASC"
    ).fetchall()


def _setup():
    """A fresh in-memory registry, a default budget, a strategy/params, and a locked split."""
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry, name="default", alpha_total=0.05)
    data = _data()
    split = lock_holdout(data, holdout_fraction=0.25)
    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}
    return registry, budget, data, split, strategy, params


# ---------------------------------------------------------------------------
# Happy path: a real strategy touched on a locked holdout
# ---------------------------------------------------------------------------


def test_forged_split_fingerprint_is_refused_and_writes_nothing():
    """A split whose fingerprint does not match its own cutoff is rejected at the
    touch, before any budget is spent or any row is written (tamper-evidence)."""
    registry, budget, data, split, strategy, params = _setup()
    forged = replace(split, fingerprint="0" * 12)  # cutoff unchanged, hash now lies
    before_remaining = budget.remaining()
    with pytest.raises(ValueError):
        touch_holdout(
            registry,
            budget,
            strategy,
            params,
            data,
            forged,
            prereg_id="prereg_forged",
            candidate_desc="forged-fingerprint split",
            threshold=0.0,
            alpha_cost=0.01,
        )
    # Nothing was written and no budget was spent: the forged boundary never touched
    # the holdout.
    assert len(list_holdout_touches(registry)) == 0
    assert len(_ledger_rows(registry)) == 0
    assert budget.remaining() == before_remaining


def test_touch_returns_holdout_touch_result():
    registry, budget, data, split, strategy, params = _setup()
    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="MA crossover 10/50",
        threshold=0.0,
        alpha_cost=0.01,
    )
    assert isinstance(res, HoldoutTouchResult)
    assert res.candidate_desc == "MA crossover 10/50"
    assert res.metric == "sharpe_net_costs"
    assert res.alpha_spent == 0.01
    assert res.fingerprint == split.fingerprint
    # metric_value is either a real float or honestly None.
    assert res.metric_value is None or isinstance(res.metric_value, float)


def test_metric_value_is_holdout_only():
    """The scored metric must come from the holdout slice, not the whole frame."""
    registry, budget, data, split, strategy, params = _setup()
    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="holdout-only check",
        threshold=-10.0,
        alpha_cost=0.01,
    )
    # Recompute the holdout-only Sharpe directly via the same engine path and
    # confirm the touch scored the holdout slice, not the full-frame backtest.
    from backtest.engine import BacktestEngine

    _research, holdout_df = holdout.split_research_holdout(data, split)
    holdout_only = BacktestEngine().run(
        strategy, params, holdout_df, allow_unregistered=True
    )
    full = BacktestEngine().run(strategy, params, data, allow_unregistered=True)
    expected = holdout_only.metrics["sharpe_net_costs"]
    if res.metric_value is not None and math.isfinite(expected):
        assert res.metric_value == pytest.approx(expected)
    # The holdout window is strictly shorter than the full frame.
    assert len(holdout_df) < len(data)
    # And the two scores generally differ (different windows): not a hard equality,
    # but the touch must not have used the full-frame number.
    assert res.metric_value is None or res.metric_value != pytest.approx(
        full.metrics["sharpe_net_costs"]
    ) or holdout_only.metrics["sharpe_net_costs"] == pytest.approx(
        full.metrics["sharpe_net_costs"]
    )


def test_as_of_window_equals_holdout_slice():
    """as_of_start/end must equal the holdout slice's first/last timestamps."""
    registry, budget, data, split, strategy, params = _setup()
    _research, holdout_df = holdout.split_research_holdout(data, split)
    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="window check",
        threshold=0.0,
        alpha_cost=0.01,
    )
    assert res.as_of_start == str(holdout_df.index[0])
    assert res.as_of_end == str(holdout_df.index[-1])


def test_no_research_bars_enter_holdout_window():
    """Every holdout bar is at/after the cutoff; the window starts at/after it."""
    registry, budget, data, split, strategy, params = _setup()
    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="boundary check",
        threshold=0.0,
        alpha_cost=0.01,
    )
    cutoff = pd.Timestamp(split.as_of_cutoff)
    assert pd.Timestamp(res.as_of_start) >= cutoff


# ---------------------------------------------------------------------------
# ATOMIC logging: exactly one touch row + one linked ledger row per peek
# ---------------------------------------------------------------------------


def test_one_touch_row_and_one_linked_ledger_row():
    registry, budget, data, split, strategy, params = _setup()
    assert len(list_holdout_touches(registry)) == 0
    assert len(_ledger_rows(registry)) == 0

    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="atomic check",
        threshold=0.0,
        alpha_cost=0.01,
    )

    touches = list_holdout_touches(registry)
    ledger = _ledger_rows(registry)
    assert len(touches) == 1
    assert len(ledger) == 1

    # The touch row carries alpha_spent == alpha_cost > 0.
    assert touches[0].alpha_spent == 0.01
    assert touches[0].holdout_touch_id == res.holdout_touch_id

    # The ledger row is linked by holdout_touch_id and carries alpha_delta == cost.
    assert ledger[0]["holdout_touch_id"] == res.holdout_touch_id
    assert ledger[0]["alpha_delta"] == 0.01


def test_budget_decreases_by_exactly_alpha_cost():
    registry, budget, data, split, strategy, params = _setup()
    before = budget.remaining()
    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="spend check",
        threshold=0.0,
        alpha_cost=0.01,
    )
    assert budget.remaining() == pytest.approx(before - 0.01)
    assert res.budget_remaining_after == pytest.approx(before - 0.01)


def test_touch_result_carries_fingerprint_into_logged_row():
    registry, budget, data, split, strategy, params = _setup()
    touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="fingerprint check",
        threshold=0.0,
        alpha_cost=0.01,
    )
    logged = list_holdout_touches(registry)[0]
    assert logged.result_json["fingerprint"] == split.fingerprint


# ---------------------------------------------------------------------------
# FAIL-CLOSED: exhausted budget refuses the peek and writes NOTHING
# ---------------------------------------------------------------------------


def test_exhausted_budget_refuses_and_writes_nothing():
    registry, budget, data, split, strategy, params = _setup()
    # Spend the whole budget directly so nothing is left.
    budget.spend(0.05, "drain")
    assert budget.is_exhausted()

    touches_before = len(list_holdout_touches(registry))
    ledger_before = len(_ledger_rows(registry))
    remaining_before = budget.remaining()

    with pytest.raises(BudgetExhaustedError):
        touch_holdout(
            registry,
            budget,
            strategy,
            params,
            data,
            split,
            prereg_id="prereg_x",
            candidate_desc="refused peek",
            threshold=0.0,
            alpha_cost=0.01,
        )

    # NOTHING written, budget unchanged: no holdout row, no ledger row added.
    assert len(list_holdout_touches(registry)) == touches_before
    assert len(_ledger_rows(registry)) == ledger_before
    assert budget.remaining() == pytest.approx(remaining_before)


def test_overdraw_partial_budget_refuses_and_writes_nothing():
    """A peek bigger than what's left is refused without partial writes."""
    registry, budget, data, split, strategy, params = _setup()
    # Leave only 0.005 of room.
    budget.spend(0.045, "drain_most")
    assert budget.remaining() == pytest.approx(0.005)

    touches_before = len(list_holdout_touches(registry))
    ledger_before = len(_ledger_rows(registry))

    with pytest.raises(BudgetExhaustedError):
        touch_holdout(
            registry,
            budget,
            strategy,
            params,
            data,
            split,
            prereg_id="prereg_x",
            candidate_desc="too-expensive peek",
            threshold=0.0,
            alpha_cost=0.01,
        )
    assert len(list_holdout_touches(registry)) == touches_before
    assert len(_ledger_rows(registry)) == ledger_before
    assert budget.remaining() == pytest.approx(0.005)


# ---------------------------------------------------------------------------
# EXPENSIVE: repeated peeks accumulate spend and eventually refuse
# ---------------------------------------------------------------------------


def test_repeated_touches_accumulate_spend_then_refuse():
    registry, budget, data, split, strategy, params = _setup()
    alpha_cost = 0.01
    # 0.05 / 0.01 = 5 successful peeks, then the 6th is refused.
    for i in range(5):
        touch_holdout(
            registry,
            budget,
            strategy,
            params,
            data,
            split,
            prereg_id="prereg_x",
            candidate_desc=f"peek {i}",
            threshold=-10.0,
            alpha_cost=alpha_cost,
        )
    assert len(list_holdout_touches(registry)) == 5
    assert len(_ledger_rows(registry)) == 5
    assert budget.remaining() == pytest.approx(0.0)

    with pytest.raises(BudgetExhaustedError):
        touch_holdout(
            registry,
            budget,
            strategy,
            params,
            data,
            split,
            prereg_id="prereg_x",
            candidate_desc="peek 6 refused",
            threshold=-10.0,
            alpha_cost=alpha_cost,
        )
    # Still exactly 5 rows: the holdout cannot be peeked indefinitely.
    assert len(list_holdout_touches(registry)) == 5
    assert len(_ledger_rows(registry)) == 5


def test_n_touches_spend_n_times_alpha_cost():
    registry, budget, data, split, strategy, params = _setup()
    alpha_cost = 0.01
    n = 3
    for i in range(n):
        touch_holdout(
            registry,
            budget,
            strategy,
            params,
            data,
            split,
            prereg_id="prereg_x",
            candidate_desc=f"peek {i}",
            threshold=-10.0,
            alpha_cost=alpha_cost,
        )
    assert budget.remaining() == pytest.approx(0.05 - n * alpha_cost)


# ---------------------------------------------------------------------------
# holdout_audit: totals consistent with the budget
# ---------------------------------------------------------------------------


def test_holdout_audit_totals_consistent():
    registry, budget, data, split, strategy, params = _setup()
    alpha_cost = 0.01
    for i in range(3):
        touch_holdout(
            registry,
            budget,
            strategy,
            params,
            data,
            split,
            prereg_id="prereg_x",
            candidate_desc=f"peek {i}",
            threshold=0.0,
            alpha_cost=alpha_cost,
        )
    audit = holdout_audit(registry, budget)
    assert audit["n_touches"] == 3
    assert audit["total_alpha_spent"] == pytest.approx(0.03)
    assert audit["remaining"] == pytest.approx(0.02)
    assert audit["remaining"] == pytest.approx(budget.remaining())
    assert len(audit["touches"]) == 3
    # Audit is JSON-safe.
    json.dumps(audit)


def test_holdout_audit_empty_when_no_touches():
    registry, budget, _data2, _split, _strat, _params = _setup()
    audit = holdout_audit(registry, budget)
    assert audit["n_touches"] == 0
    assert audit["total_alpha_spent"] == pytest.approx(0.0)
    assert audit["remaining"] == pytest.approx(0.05)
    assert audit["touches"] == []


# ---------------------------------------------------------------------------
# passed direction: higher-is-better for sharpe_net_costs
# ---------------------------------------------------------------------------


def test_passed_direction_higher_is_better():
    registry, budget, data, split, strategy, params = _setup()
    # A very low threshold should pass (the metric clears it from above).
    res_low = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="low bar",
        threshold=-100.0,
        alpha_cost=0.01,
    )
    assert res_low.metric_value is not None
    assert res_low.passed is True

    # A very high threshold should fail (no real Sharpe clears +100).
    res_high = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="high bar",
        threshold=100.0,
        alpha_cost=0.01,
    )
    assert res_high.passed is False


def test_passed_is_false_when_metric_value_none():
    """An uncomputable metric (None) must fail the exam, never pass it."""
    registry, budget, data, split, strategy, params = _setup()
    # dsr_adjusted_sharpe is always None at this layer (the engine refuses to
    # fabricate it). A touch on it must therefore fail regardless of threshold.
    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="uncomputable metric",
        metric="dsr_adjusted_sharpe",
        threshold=-100.0,
        alpha_cost=0.01,
    )
    assert res.metric_value is None
    assert res.passed is False


# ---------------------------------------------------------------------------
# Guards RAISE (and survive python -O)
# ---------------------------------------------------------------------------


def test_guard_alpha_cost_zero_raises():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry)
    with pytest.raises(ValueError):
        touch_holdout(
            registry,
            budget,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            _data(),
            _StubSplit(),
            prereg_id="p",
            candidate_desc="bad alpha",
            threshold=0.0,
            alpha_cost=0.0,
        )


def test_guard_alpha_cost_negative_raises():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry)
    with pytest.raises(ValueError):
        touch_holdout(
            registry,
            budget,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            _data(),
            _StubSplit(),
            prereg_id="p",
            candidate_desc="negative alpha",
            threshold=0.0,
            alpha_cost=-0.01,
        )


def test_guard_non_finite_threshold_raises():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry)
    for bad in (math.inf, -math.inf, math.nan):
        with pytest.raises(ValueError):
            touch_holdout(
                registry,
                budget,
                MovingAverageCrossover(),
                {"fast": 10, "slow": 50},
                _data(),
                _StubSplit(),
                prereg_id="p",
                candidate_desc="bad threshold",
                threshold=bad,
                alpha_cost=0.01,
            )


def test_guard_unknown_metric_raises():
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry)
    with pytest.raises(ValueError):
        touch_holdout(
            registry,
            budget,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            _data(),
            _StubSplit(),
            prereg_id="p",
            candidate_desc="bad metric",
            metric="not_a_real_metric",
            threshold=0.0,
            alpha_cost=0.01,
        )


def test_guards_write_nothing():
    """A guard failure must not touch the registry or the budget at all."""
    registry = TrialRegistry(db_path=None)
    budget = ErrorBudget(registry)
    remaining_before = budget.remaining()
    with pytest.raises(ValueError):
        touch_holdout(
            registry,
            budget,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            _data(),
            _StubSplit(),
            prereg_id="p",
            candidate_desc="guard fails before any write",
            threshold=0.0,
            alpha_cost=0.0,
        )
    assert len(list_holdout_touches(registry)) == 0
    assert len(_ledger_rows(registry)) == 0
    assert budget.remaining() == pytest.approx(remaining_before)


# ---------------------------------------------------------------------------
# Result object: frozen + JSON-safe
# ---------------------------------------------------------------------------


def test_result_is_frozen():
    registry, budget, data, split, strategy, params = _setup()
    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="frozen check",
        threshold=0.0,
        alpha_cost=0.01,
    )
    with pytest.raises(Exception):
        res.passed = True  # type: ignore[misc]


def test_result_to_dict_is_json_safe():
    registry, budget, data, split, strategy, params = _setup()
    res = touch_holdout(
        registry,
        budget,
        strategy,
        params,
        data,
        split,
        prereg_id="prereg_x",
        candidate_desc="json check",
        threshold=0.0,
        alpha_cost=0.01,
    )
    d = res.to_dict()
    text = json.dumps(d)  # must not raise
    loaded = json.loads(text)
    assert loaded["holdout_touch_id"] == res.holdout_touch_id
    assert loaded["alpha_spent"] == 0.01
    assert loaded["fingerprint"] == split.fingerprint


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_determinism_identical_inputs_identical_result():
    # Two independent registries/budgets with identical inputs -> identical scores.
    def run_once():
        registry = TrialRegistry(db_path=None)
        budget = ErrorBudget(registry, alpha_total=0.05)
        data = _data(seed=7)
        split = lock_holdout(data, holdout_fraction=0.25)
        return touch_holdout(
            registry,
            budget,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            data,
            split,
            prereg_id="prereg_x",
            candidate_desc="determinism",
            threshold=0.0,
            alpha_cost=0.01,
        )

    a = run_once()
    b = run_once()
    assert a.metric_value == b.metric_value
    assert a.passed == b.passed
    assert a.as_of_start == b.as_of_start
    assert a.as_of_end == b.as_of_end
    assert a.fingerprint == b.fingerprint
