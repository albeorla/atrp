"""Tests for the walk-forward optimizer (Builder B): the honest rolling baseline.

What these tests defend, in plain English:

  * End to end, the rolling optimizer actually rolls. Over a multi-year synthetic
    price history it produces several learn-then-judge windows, picks a real
    parameter set per window, and reports an out-of-sample metric bundle that
    keeps the deflated-Sharpe slot honestly empty (it lands in a later stage).

  * The window schedule is frozen BEFORE any result is seen. The fingerprint the
    optimizer reports is byte-identical to one computed independently from just the
    calendar of bar dates and the spec -- proof the schedule did not bend to a
    backtest result.

  * No look-ahead across windows (the load-bearing canary). Corrupting the prices
    INSIDE the LAST test window cannot reach back and change an EARLIER window's
    chosen settings or out-of-sample number. A later window's data is invisible to
    an earlier window's search and test.

  * The out-of-sample number is genuinely out-of-sample. On at least one window the
    settings that won the train search do NOT reproduce their in-sample score on
    the strictly-later test stretch -- walk-forward measures honest performance,
    not the optimistic in-sample figure.

  * Costs bite. The optimizer defaults to the pessimistic realistic cost model, so
    a window's out-of-sample equity ends no higher than the same window run under
    the free-trading fantasy baseline.

  * Registration is fail-closed. A fully registered run logs exactly one
    walk_forward trial whose result carries the frozen schedule, its fingerprint,
    and the out-of-sample metrics; an unregistered run without the explicit opt-out
    is refused.

All data is offline and deterministic (the synthetic adapter). Builder A's windows
module may build in parallel; this file SKIPS (never ERRORS) if it is briefly
absent.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

# Sibling modules may build in parallel; SKIP (not ERROR) if briefly absent.
# The windows module must import first because the optimizer imports it at top
# level -- skipping here means a missing sibling is a SKIP, never a collection
# ERROR.
ww = pytest.importorskip("optimization.walk_forward_windows")
wf = pytest.importorskip("optimization.walk_forward")
pytest.importorskip("backtest.engine")
pytest.importorskip("backtest.cost_sensitivity")

from core.metadata import capture_run_metadata  # noqa: E402
from core.repro import config_hash as _config_hash  # noqa: E402
from core.repro import make_experiment_id  # noqa: E402
from data.downloader import SyntheticAdapter  # noqa: E402
from data.snapshot import make_snapshot  # noqa: E402
from data.storage import snapshot_ref  # noqa: E402
from registry.schema import (  # noqa: E402
    PreRegistration,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry  # noqa: E402
from strategies.library import MovingAverageCrossover, RSIMeanReversion  # noqa: E402

from backtest.cost_sensitivity import ZeroCostModel  # noqa: E402

WalkForwardSpec = ww.WalkForwardSpec
freeze_window_plan = ww.freeze_window_plan
WalkForwardOptimizer = wf.WalkForwardOptimizer
WalkForwardResult = wf.WalkForwardResult


SYMBOLS = ["AAA", "BBB"]
START = "2022-01-01"
END = "2024-12-31"
SEED = 7
CREATED_AT = "2025-01-02T00:00:00+00:00"


def _data(seed: int = SEED) -> pd.DataFrame:
    """A multi-year deterministic synthetic series (comfortably > one window)."""
    return SyntheticAdapter(seed=seed, annual_drift=0.10, annual_vol=0.25).fetch(
        SYMBOLS, START, END
    )


def _spec() -> WalkForwardSpec:
    """Train comfortably exceeds the largest indicator window (slow MA = 100)."""
    return WalkForwardSpec(train_size=150, test_size=40, step_size=40, mode="rolling")


# ---------------------------------------------------------------------------
# 1) END TO END
# ---------------------------------------------------------------------------


def test_end_to_end_rolling_optimizer_produces_oos_result():
    """The optimizer rolls over multiple windows and reports an honest OOS bundle."""
    data = _data()
    spec = _spec()
    strategy = MovingAverageCrossover()
    grid = strategy.parameter_grid()

    result = WalkForwardOptimizer().run(
        strategy, data, spec, seed=SEED, allow_unregistered=True
    )

    assert isinstance(result, WalkForwardResult)
    # Several learn-then-judge windows over three years of daily bars.
    assert result.n_windows >= 2
    assert len(result.window_results) == result.n_windows

    # Each window picked a real parameter set drawn from the grid.
    for wr in result.window_results:
        assert wr.selected_params in grid
        assert wr.n_combos_evaluated == len(grid)

    # The headline out-of-sample bundle carries a real Sharpe and keeps the
    # deflated-Sharpe slot honestly empty (it lands in a later stage).
    oos = result.out_of_sample_metrics
    assert "sharpe_net_costs" in oos
    assert oos["sharpe_net_costs"] is not None
    assert math.isfinite(oos["sharpe_net_costs"])
    assert oos["dsr_adjusted_sharpe"] is None

    # The frozen window schedule and its fingerprint are present and non-empty.
    assert result.window_json and result.window_json.strip()
    assert result.config_hash and result.config_hash.strip()

    # Counts are self-consistent.
    assert result.n_param_combos == len(grid)
    assert result.n_in_sample_evaluations == result.n_windows * len(grid)
    assert result.ranking_metric == "sharpe_net_costs"

    # to_dict() is JSON-safe and preserves the honest None.
    payload = result.to_dict()
    assert payload["out_of_sample_metrics"]["dsr_adjusted_sharpe"] is None
    assert payload["config_hash"] == result.config_hash


# ---------------------------------------------------------------------------
# 2) WINDOWS FROZEN BEFORE RESULTS
# ---------------------------------------------------------------------------


def test_window_schedule_frozen_independent_of_any_result():
    """The result's fingerprint matches one computed purely from (timestamps, spec)."""
    data = _data()
    spec = _spec()

    # Independently freeze the schedule from JUST the calendar of bar dates + spec,
    # touching no backtest at all.
    timestamps = pd.DatetimeIndex(data.index).unique().sort_values()
    independent = freeze_window_plan(timestamps, spec)

    result = WalkForwardOptimizer().run(
        MovingAverageCrossover(), data, spec, seed=SEED, allow_unregistered=True
    )

    # Byte-identical fingerprint and serialized schedule: the optimizer's schedule
    # did not depend on any result.
    assert result.config_hash == independent.config_hash
    assert result.window_json == independent.window_json
    assert result.n_windows == len(independent.windows)


# ---------------------------------------------------------------------------
# 3) NO LOOK-AHEAD CANARY (load-bearing)
# ---------------------------------------------------------------------------


def test_no_look_ahead_later_window_cannot_change_earlier_windows():
    """Mutating the LAST test window's prices leaves EARLIER windows byte-identical."""
    data = _data()
    spec = _spec()

    timestamps = pd.DatetimeIndex(data.index).unique().sort_values()
    plan = freeze_window_plan(timestamps, spec)
    assert len(plan.windows) >= 2  # need an "earlier" and a "last" window

    # Baseline run on clean data.
    baseline = WalkForwardOptimizer().run(
        MovingAverageCrossover(), data, spec, seed=SEED, allow_unregistered=True
    )

    # Build a SECOND dataset identical except the prices INSIDE the LAST test
    # window are multiplied by a large factor (a flagrant corruption of the
    # future). If any of that leaked backward, an earlier window's pick or
    # out-of-sample number would shift.
    last = plan.windows[-1]
    last_test_start = pd.Timestamp(last.test_start_ts)
    last_test_end = pd.Timestamp(last.test_end_ts)
    corrupted = data.copy()
    in_last_test = (corrupted.index >= last_test_start) & (
        corrupted.index <= last_test_end
    )
    for col in ("open", "high", "low", "close", "adj_close"):
        corrupted.loc[in_last_test, col] = corrupted.loc[in_last_test, col] * 5.0

    mutated = WalkForwardOptimizer().run(
        MovingAverageCrossover(), corrupted, spec, seed=SEED, allow_unregistered=True
    )

    # Every window BEFORE the last must be byte-identical between the two runs:
    # selection and out-of-sample score cannot reach back in time.
    assert mutated.n_windows == baseline.n_windows
    for base_wr, mut_wr in zip(
        baseline.window_results[:-1], mutated.window_results[:-1], strict=True
    ):
        assert base_wr.selected_params == mut_wr.selected_params
        assert base_wr.in_sample_score == mut_wr.in_sample_score
        assert base_wr.out_of_sample_score == mut_wr.out_of_sample_score

    # And the corruption DID reach the last window (otherwise the canary proves
    # nothing): its out-of-sample slice saw the mutated prices.
    assert (
        baseline.window_results[-1].out_of_sample_score
        != mutated.window_results[-1].out_of_sample_score
    )


# ---------------------------------------------------------------------------
# 4) OUT-OF-SAMPLE != IN-SAMPLE (non-vacuity)
# ---------------------------------------------------------------------------


def test_out_of_sample_differs_from_in_sample_for_some_window():
    """The OOS estimate is genuinely out-of-sample, not the optimistic train number.

    The settings that win the train search are not guaranteed to reproduce their
    in-sample score on the strictly-later test stretch; on at least one window the
    two numbers differ, which is the whole point of walk-forward.
    """
    data = _data()
    spec = _spec()

    result = WalkForwardOptimizer().run(
        RSIMeanReversion(), data, spec, seed=SEED, allow_unregistered=True
    )

    differ = [
        wr
        for wr in result.window_results
        if wr.in_sample_score != wr.out_of_sample_score
    ]
    assert differ, (
        "every window reproduced its in-sample score out-of-sample, which would "
        "mean the OOS estimate is not actually out-of-sample."
    )


# ---------------------------------------------------------------------------
# 5) NET OF REALISTIC COSTS
# ---------------------------------------------------------------------------


def test_realistic_costs_bite_versus_zero_cost_baseline():
    """A realistic-cost run ends no higher out-of-sample than the free-trading run.

    The optimizer defaults to the pessimistic realistic cost model. Running the
    same walk-forward under the free-trading fantasy baseline (ZeroCostModel) must
    not produce a LOWER stitched out-of-sample equity -- costs only ever subtract,
    so realistic <= zero-cost. (ZeroCostModel is a counterfactual measuring rod,
    never admissible promotion evidence.)
    """
    data = _data()
    spec = _spec()
    strategy = MovingAverageCrossover()

    realistic = WalkForwardOptimizer().run(
        strategy, data, spec, seed=SEED, allow_unregistered=True
    )
    zero = WalkForwardOptimizer().run(
        strategy, data, spec, cost_model=ZeroCostModel(), seed=SEED,
        allow_unregistered=True,
    )

    # Same frozen schedule either way (the cost model never touches the schedule).
    assert realistic.config_hash == zero.config_hash

    # On at least one window the realistic out-of-sample Sharpe is strictly worse
    # than the cost-free one, and it is never strictly better -- costs bite.
    per_window_worse_or_equal = [
        r.out_of_sample_score <= z.out_of_sample_score + 1e-9
        for r, z in zip(
            realistic.window_results, zero.window_results, strict=True
        )
    ]
    assert all(per_window_worse_or_equal), (
        "a realistic-cost window beat its own free-trading baseline, which is "
        "impossible if costs only subtract."
    )
    assert any(
        r.out_of_sample_score < z.out_of_sample_score - 1e-9
        for r, z in zip(realistic.window_results, zero.window_results, strict=True)
    ), "costs never bit on any window; the realistic model is not subtracting."


# ---------------------------------------------------------------------------
# 6) REGISTRY (fail-closed)
# ---------------------------------------------------------------------------


def _make_run_context(data: pd.DataFrame):
    """Build a real snapshot + run-metadata + an OPEN pre-registration.

    Mirrors the construction pattern in ``test_backtest_registry.py`` so the
    provenance fields are genuine. Returns ``(registry, prereg_id, run_metadata)``.
    """
    adapter = SyntheticAdapter(seed=SEED, annual_drift=0.10, annual_vol=0.25)
    snap = make_snapshot(
        data,
        source=adapter.source,
        symbols=SYMBOLS,
        start=START,
        end=END,
        created_at=CREATED_AT,
    )
    data_source, data_hash = snapshot_ref(snap)

    config = {"strategy": "ma_crossover", "symbols": sorted(SYMBOLS), "seed": SEED}
    cfg_hash = _config_hash(config)
    experiment_id = make_experiment_id("ma_crossover_wf", cfg_hash, "20250102")

    run_metadata = capture_run_metadata(
        experiment_id=experiment_id,
        created_at=CREATED_AT,
        seed=SEED,
        data_source=data_source,
        data_hash=data_hash,
        config_hash=cfg_hash,
    )

    registry = TrialRegistry(db_path=None)  # in-memory
    prereg_id = registry.create_preregistration(
        PreRegistration(
            experiment_id=experiment_id,
            candidate_desc="ma_crossover walk-forward on AAA/BBB synthetic",
            metric="sharpe_net_costs",
            threshold_json={"sharpe_net_costs": 0.0},
            symbol_set_json=sorted(SYMBOLS),
            window_json={"start": START, "end": END},
            gate="research",
            created_at=CREATED_AT,
        )
    )
    return registry, prereg_id, run_metadata


def test_registered_walk_forward_logs_one_trial_with_frozen_schedule():
    """A fully registered run logs exactly one walk_forward trial carrying evidence."""
    data = _data()
    spec = _spec()
    registry, prereg_id, run_metadata = _make_run_context(data)

    result = WalkForwardOptimizer().run(
        MovingAverageCrossover(),
        data,
        spec,
        seed=SEED,
        registry=registry,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
    )

    # Exactly one walk_forward trial.
    assert registry.count_trials(kind="walk_forward") == 1
    trials = registry.list_trials(kind="walk_forward")
    assert len(trials) == 1
    trial = trials[0]

    # The result payload carries the Stage 7 evidence: the frozen window schedule,
    # its fingerprint, and the out-of-sample metrics.
    assert trial.result_json is not None
    assert trial.result_json["window_json"] == result.window_json
    assert trial.result_json["config_hash"] == result.config_hash
    assert "out_of_sample_metrics" in trial.result_json
    # Honesty preserved through serialization: the deflated Sharpe stays None.
    assert (
        trial.result_json["out_of_sample_metrics"]["dsr_adjusted_sharpe"] is None
    )
    assert trial.result_json["n_in_sample_evaluations"] == (
        result.n_windows * result.n_param_combos
    )

    # The five mandatory provenance fields are present and non-null.
    assert trial.data_source and trial.data_source.strip()
    assert trial.data_hash and trial.data_hash.strip()
    assert trial.code_version and trial.code_version.strip()
    assert trial.seed == SEED
    assert trial.config_hash and trial.config_hash.strip()

    # The pre-registration was consumed (open -> consumed), linked to the trial.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id


def test_unregistered_walk_forward_without_opt_out_is_refused():
    """A bare run with no registry wiring and no opt-out cannot run off the books."""
    data = _data()
    spec = _spec()
    with pytest.raises(UnregisteredExperimentError):
        WalkForwardOptimizer().run(MovingAverageCrossover(), data, spec, seed=SEED)
