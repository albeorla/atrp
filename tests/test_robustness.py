"""Tests for the robustness sweeps (Builder D): catch an edge that lives on an island.

What these tests defend, in plain English:

  * An edge that lives in ONE symbol is caught. When the whole universe only makes
    money because of one lucky stock, dropping that stock kills the edge and the
    sweep flags single-symbol dependence.

  * A genuinely broad edge passes. When several stocks each carry the edge,
    dropping any one of them leaves a positive edge, every time chunk is positive,
    and every neighboring parameter setting still works, so the verdict is ROBUST.

  * An edge concentrated in ONE stretch of time is caught. When only one of the
    contiguous time chunks carries the edge, the sweep flags single-window /
    one-month concentration.

  * An edge that lives on a tiny parameter island is caught. When the chosen
    parameter setting works but every neighbor one grid-step away collapses, the
    sweep flags the parameter island.

  * An edge that lives in ONE market regime is caught. With a point-in-time regime
    labeler wired in, an edge that is positive in only one regime and dead in the
    others is flagged regime-dependent.

  * The default posture is NO-GO. A single-symbol universe with no positive edge,
    or inputs that cannot be assessed on any dimension, never returns an accidental
    ROBUST.

  * Registration is fail-closed and mirrors the engine contract. A fully registered
    run logs exactly ONE robustness trial (and ZERO standalone backtest trials,
    because the interior per-slice backtests are throwaway mechanics); the partial,
    unregistered, and incoherent branches all raise.

  * Determinism: identical inputs produce identical outputs.

  * Discipline guards survive ``python -O`` (they RAISE, never ``assert``).

All data is offline and deterministic (the synthetic adapter or hand-built
deterministic paths). The registry is in-memory (no temp files).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.metadata import capture_run_metadata
from core.repro import config_hash as _config_hash
from core.repro import make_experiment_id
from data.downloader import SyntheticAdapter, to_canonical_frame
from data.snapshot import make_snapshot
from data.storage import snapshot_ref
from registry.schema import (
    PreRegistration,
    RegistryError,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry
from strategies.library import MovingAverageCrossover

from validation.robustness import (
    FRAGILE,
    ROBUST,
    SIGNATURE_PARAMETER_ISLAND,
    SIGNATURE_SINGLE_REGIME,
    SIGNATURE_SINGLE_SYMBOL,
    SIGNATURE_SINGLE_WINDOW,
    RobustnessResult,
    robustness_sweep,
    run_robustness_check,
)

START = "2021-01-01"
END = "2023-12-31"


# ---------------------------------------------------------------------------
# Deterministic data builders
# ---------------------------------------------------------------------------


def _one_symbol(seed: int, drift: float, vol: float, symbol: str) -> pd.DataFrame:
    """A single-symbol synthetic frame (deterministic given the inputs)."""
    return SyntheticAdapter(seed=seed, annual_drift=drift, annual_vol=vol).fetch(
        [symbol], START, END
    )


def _combine(*frames: pd.DataFrame) -> pd.DataFrame:
    """Stack per-symbol frames into one canonical multi-symbol frame."""
    return to_canonical_frame(pd.concat(frames, axis=0).sort_index())


def _manual_path(
    symbol: str,
    returns: np.ndarray,
    start_price: float = 100.0,
) -> pd.DataFrame:
    """Build a canonical single-symbol frame from an explicit daily-return path.

    Deterministic: the close path is the cumulative product of the supplied
    returns, so a hand-crafted return sequence produces a known price shape (used
    to engineer single-window concentration precisely).
    """
    days = pd.bdate_range(START, END, tz="UTC")
    n = len(days)
    assert len(returns) == n, "returns must match the trading-day calendar length"
    close = start_price * np.exp(np.cumsum(returns))
    open_ = np.empty(n, dtype="float64")
    open_[0] = start_price
    open_[1:] = close[:-1]
    high = np.maximum(open_, close) * 1.004
    low = np.minimum(open_, close) * 0.996
    rng = np.random.default_rng(12345)
    volume = rng.integers(1_000_000, 3_000_000, n).astype("float64")
    df = pd.DataFrame(
        {
            "symbol": symbol,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "adj_close": close,
            "volume": volume,
            "dividends": 0.0,
            "splits": 1.0,
        },
        index=days,
    )
    df.index.name = "timestamp"
    return to_canonical_frame(df)


# ---------------------------------------------------------------------------
# 1) SINGLE-SYMBOL DEPENDENCE -> FRAGILE
# ---------------------------------------------------------------------------


def test_single_symbol_dependence_is_flagged_fragile():
    """An edge that lives in one stock is flagged single_symbol when it is dropped."""
    winner = _one_symbol(1, 0.40, 0.18, "WIN")  # strong uptrend: real edge here
    loser = _one_symbol(2, -0.40, 0.20, "LOSE")  # downtrend: no edge for a long-only MA
    data = _combine(winner, loser)
    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}

    result = robustness_sweep(strategy, params, data, time_windows=4)

    assert isinstance(result, RobustnessResult)
    # Full-sample edge is positive (the winner carries it).
    assert result.base_edge is not None and result.base_edge > 0
    # Dropping the winner turns the remaining edge non-positive -> single-symbol.
    assert result.per_symbol["WIN"] is not None and result.per_symbol["WIN"] <= 0
    assert result.verdict == FRAGILE
    assert result.fragile is True
    assert SIGNATURE_SINGLE_SYMBOL in result.tripped_signatures


# ---------------------------------------------------------------------------
# 2) BROAD MULTI-SYMBOL EDGE -> ROBUST
# ---------------------------------------------------------------------------


def test_broad_multi_symbol_edge_passes_robust():
    """When several stocks each carry the edge, the verdict is ROBUST."""
    frames = [
        _one_symbol(10 + i, 0.35, 0.18, sym)
        for i, sym in enumerate(["AAA", "BBB", "CCC", "DDD"])
    ]
    data = _combine(*frames)
    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}

    result = robustness_sweep(strategy, params, data, time_windows=4)

    assert result.verdict == ROBUST
    assert result.fragile is False
    assert result.tripped_signatures == []
    # Dropping ANY single symbol still leaves a positive edge.
    for dropped, edge in result.per_symbol.items():
        assert edge is not None and edge > 0, f"dropping {dropped} killed the edge"
    # Every time chunk carried a positive edge.
    assert result.positive_window_fraction == 1.0
    # Every parameter neighbor kept a positive edge.
    assert result.neighborhood is not None
    assert result.neighborhood["n_positive"] == result.neighborhood["n_neighbors"]


# ---------------------------------------------------------------------------
# 3) SINGLE-WINDOW / ONE-MONTH CONCENTRATION -> FRAGILE
# ---------------------------------------------------------------------------


def _single_window_path() -> pd.DataFrame:
    """A path whose edge is concentrated in only the final time chunk.

    Choppy/flat returns for the first three quarters, then a strong rally only in
    the final quarter, so a long-only trend follower makes money only in the last
    contiguous time chunk.
    """
    days = pd.bdate_range(START, END, tz="UTC")
    n = len(days)
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.012, n)
    q = n * 3 // 4
    returns[q:] = rng.normal(0.004, 0.008, n - q)  # rally only in the last quarter
    return _manual_path("ONE", returns)


def test_single_window_concentration_is_flagged_fragile():
    """An edge carried by only one time chunk is flagged single_window."""
    data = _single_window_path()
    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}

    result = robustness_sweep(
        strategy, params, data, time_windows=4, min_positive_fraction=0.5
    )

    assert result.base_edge is not None and result.base_edge > 0
    # Most chunks are non-positive; only a minority carried the edge.
    assert result.positive_window_fraction is not None
    assert result.positive_window_fraction < 0.5
    assert result.verdict == FRAGILE
    assert SIGNATURE_SINGLE_WINDOW in result.tripped_signatures
    # The worst slice is genuinely negative (the edge was absent there).
    assert result.worst_slice_edge is not None and result.worst_slice_edge < 0


# ---------------------------------------------------------------------------
# 4) TINY PARAMETER ISLAND -> FRAGILE
# ---------------------------------------------------------------------------


def test_parameter_island_is_flagged_when_neighbors_collapse():
    """An edge that only survives at the chosen setting is flagged parameter_island.

    On this dataset only ``{fast: 10, slow: 100}`` has a positive edge across the
    moving-average grid; every neighbor collapses to non-positive, so the chosen
    point sits on a tiny island.
    """
    data = _one_symbol(3, 0.05, 0.45, "ONE")
    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 100}  # the lone positive grid point
    # Neighbors = the rest of the strategy's grid.
    neighbor_grid = [p for p in strategy.parameter_grid() if p != params]

    result = robustness_sweep(
        strategy,
        params,
        data,
        time_windows=2,
        neighbor_grid=neighbor_grid,
    )

    assert result.base_edge is not None and result.base_edge > 0
    assert result.neighborhood is not None
    # Not one neighbor kept a positive edge.
    assert result.neighborhood["n_positive"] == 0
    assert result.verdict == FRAGILE
    assert SIGNATURE_PARAMETER_ISLAND in result.tripped_signatures


def test_parameter_neighbors_default_to_strategy_grid():
    """With no explicit neighbor_grid the sweep falls back to the strategy grid.

    The same lone-positive-point dataset still trips the parameter island even when
    the caller does not hand in a neighbor grid, proving the fallback to
    ``strategy.parameter_grid()`` (minus the chosen point) is wired.
    """
    data = _one_symbol(3, 0.05, 0.45, "ONE")
    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 100}

    result = robustness_sweep(strategy, params, data, time_windows=2)

    assert result.neighborhood is not None
    # The chosen point itself is excluded from its own neighborhood.
    assert all(n["params"] != params for n in result.neighborhood["neighbors"])
    assert result.neighborhood["n_neighbors"] == len(strategy.parameter_grid()) - 1
    assert SIGNATURE_PARAMETER_ISLAND in result.tripped_signatures


# ---------------------------------------------------------------------------
# 5) SINGLE-REGIME DEPENDENCE -> FRAGILE (regime dimension wired)
# ---------------------------------------------------------------------------


class _CutoffLabeler:
    """A deterministic, point-in-time stub regime labeler for testing.

    Labels a bar ``A_regime`` while the count of bars at/<= that bar is within the
    cutoff, and ``B_regime`` afterwards. The label depends ONLY on the past-only
    snapshot length handed back by ``source.as_of`` (a point-in-time count), so it
    respects the no-future contract while giving the test full control over which
    bars fall in which regime.
    """

    def __init__(self, cutoff: int) -> None:
        self._cutoff = int(cutoff)

    def label(self, source, as_of) -> str:
        snapshot = source.as_of(as_of)
        return "A_regime" if len(snapshot) <= self._cutoff else "B_regime"


def test_single_regime_dependence_is_flagged_fragile():
    """An edge positive in one regime and dead in the others is flagged single_regime."""
    days = pd.bdate_range(START, END, tz="UTC")
    n = len(days)
    rng = np.random.default_rng(7)
    returns = np.empty(n)
    cut = n // 2
    returns[:cut] = rng.normal(0.004, 0.008, cut)  # rally in the first regime
    returns[cut:] = rng.normal(-0.001, 0.012, n - cut)  # drift down/chop after
    data = _manual_path("ONE", returns)

    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}
    labeler = _CutoffLabeler(cut)

    result = robustness_sweep(
        strategy, params, data, time_windows=4, regime_labeler=labeler
    )

    assert result.per_regime is not None
    # Exactly the two stub regimes show up, the edge living in only one of them.
    assert set(result.per_regime) == {"A_regime", "B_regime"}
    assert result.per_regime["A_regime"] is not None and result.per_regime["A_regime"] > 0
    assert result.per_regime["B_regime"] is not None and result.per_regime["B_regime"] <= 0
    assert result.verdict == FRAGILE
    assert SIGNATURE_SINGLE_REGIME in result.tripped_signatures


def test_regime_dimension_not_assessed_when_no_labeler():
    """With no regime labeler the per_regime dimension is honestly left as None."""
    frames = [
        _one_symbol(10 + i, 0.35, 0.18, sym)
        for i, sym in enumerate(["AAA", "BBB", "CCC", "DDD"])
    ]
    data = _combine(*frames)
    result = robustness_sweep(
        MovingAverageCrossover(), {"fast": 10, "slow": 50}, data, time_windows=4
    )
    assert result.per_regime is None


# ---------------------------------------------------------------------------
# 6) DEFAULT NO-GO POSTURE
# ---------------------------------------------------------------------------


def test_single_symbol_universe_with_no_edge_is_not_accidentally_robust():
    """A one-symbol universe with no positive edge is FRAGILE, never an accidental ROBUST.

    There is no symbol breadth to assess, and the base edge is non-positive, so the
    conservative default NO-GO posture applies: there is no demonstrated edge to be
    robust about.
    """
    data = _one_symbol(2, -0.40, 0.20, "ONE")  # downtrend: no long-only MA edge
    result = robustness_sweep(
        MovingAverageCrossover(), {"fast": 10, "slow": 50}, data, time_windows=4
    )
    # No symbol breadth was assessable (single-symbol universe).
    assert result.per_symbol == {}
    # No positive edge to defend.
    assert result.base_edge is None or result.base_edge <= 0
    assert result.verdict == FRAGILE
    assert result.fragile is True


def test_degenerate_short_history_returns_fragile_not_robust():
    """Too little history to assess any dimension returns the conservative FRAGILE.

    A handful of bars cannot fill out time chunks or judge the edge honestly, so the
    sweep must not hand back an accidental ROBUST.
    """
    short = SyntheticAdapter(seed=1, annual_drift=0.30, annual_vol=0.18).fetch(
        ["ONE"], "2021-01-01", "2021-01-08"
    )
    result = robustness_sweep(
        MovingAverageCrossover(), {"fast": 10, "slow": 50}, short, time_windows=4
    )
    assert result.verdict == FRAGILE
    assert result.fragile is True


# ---------------------------------------------------------------------------
# 7) DETERMINISM
# ---------------------------------------------------------------------------


def test_identical_inputs_produce_identical_outputs():
    """Two sweeps over identical inputs produce byte-identical serialized results."""
    frames = [
        _one_symbol(10 + i, 0.35, 0.18, sym)
        for i, sym in enumerate(["AAA", "BBB", "CCC"])
    ]
    data = _combine(*frames)
    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}

    a = robustness_sweep(strategy, params, data, time_windows=4, seed=5)
    b = robustness_sweep(strategy, params, data, time_windows=4, seed=5)

    assert a.to_dict() == b.to_dict()
    assert a.verdict == b.verdict
    assert a.base_edge == b.base_edge


# ---------------------------------------------------------------------------
# 8) to_dict() is JSON-safe and honest
# ---------------------------------------------------------------------------


def test_to_dict_is_json_safe_and_preserves_none():
    """The serialized result is plain JSON types (no numpy scalars) and keeps None."""
    import json

    data = _one_symbol(1, 0.40, 0.18, "WIN")  # single symbol -> no symbol breadth
    result = robustness_sweep(
        MovingAverageCrossover(), {"fast": 10, "slow": 50}, data, time_windows=4
    )
    payload = result.to_dict()

    # Round-trips through JSON with no custom encoder (proves no numpy scalars).
    encoded = json.dumps(payload)
    assert json.loads(encoded) == payload
    # Single-symbol frame: no leave-one-symbol-out edges, regime not assessed.
    assert payload["per_symbol"] == {}
    assert payload["per_regime"] is None
    assert payload["edge_metric"] == "sharpe_net_costs"


# ---------------------------------------------------------------------------
# 9) INPUT GUARDS RAISE (survive python -O)
# ---------------------------------------------------------------------------


def test_input_guards_raise_value_error():
    """The discipline guards RAISE ValueError (never bare assert) so -O cannot strip them."""
    data = _one_symbol(1, 0.40, 0.18, "WIN")
    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}

    with pytest.raises(ValueError):
        robustness_sweep(strategy, params, data, time_windows=0)
    with pytest.raises(ValueError):
        robustness_sweep(strategy, params, data, min_positive_fraction=0.0)
    with pytest.raises(ValueError):
        robustness_sweep(strategy, params, data, min_positive_fraction=1.5)
    # Missing the 'symbol' column: cannot stress-test an edge without it.
    no_symbol = data.drop(columns=["symbol"])
    with pytest.raises(ValueError):
        robustness_sweep(strategy, params, no_symbol, time_windows=4)


# ---------------------------------------------------------------------------
# 10) REGISTERED RUN (fail-closed, mirrors the engine contract)
# ---------------------------------------------------------------------------

SYMBOLS = ["AAA", "BBB", "CCC"]
SEED = 9
CREATED_AT = "2024-01-02T00:00:00+00:00"


def _broad_data() -> pd.DataFrame:
    """A broad, deterministic multi-symbol frame for the registry tests."""
    frames = [
        SyntheticAdapter(seed=SEED + i, annual_drift=0.35, annual_vol=0.18).fetch(
            [sym], START, END
        )
        for i, sym in enumerate(SYMBOLS)
    ]
    return _combine(*frames)


def _make_run_context(data: pd.DataFrame):
    """Build a real snapshot + run-metadata + an OPEN pre-registration (in-memory).

    Mirrors the construction pattern in the walk-forward and backtest registry
    tests so the five provenance fields are genuine. Returns
    ``(registry, prereg_id, run_metadata)``.
    """
    adapter = SyntheticAdapter(seed=SEED, annual_drift=0.35, annual_vol=0.18)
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
    experiment_id = make_experiment_id("ma_robustness", cfg_hash, "20240102")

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
            candidate_desc="ma_crossover robustness on AAA/BBB/CCC synthetic",
            metric="sharpe_net_costs",
            threshold_json={"sharpe_net_costs": 0.0},
            symbol_set_json=sorted(SYMBOLS),
            window_json={"start": START, "end": END},
            gate="research",
            created_at=CREATED_AT,
        )
    )
    return registry, prereg_id, run_metadata


def test_registered_run_logs_exactly_one_robustness_trial_and_no_backtests():
    """A fully registered check logs ONE robustness trial; interior backtests are not logged."""
    data = _broad_data()
    registry, prereg_id, run_metadata = _make_run_context(data)

    result = run_robustness_check(
        MovingAverageCrossover(),
        {"fast": 10, "slow": 50},
        data,
        registry=registry,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        time_windows=4,
        seed=SEED,
    )

    # Exactly one robustness trial, and zero standalone backtest trials (the
    # per-slice interior backtests ran as throwaway mechanics).
    assert registry.count_trials(kind="robustness") == 1
    assert registry.count_trials(kind="backtest") == 0
    assert registry.count_trials() == 1

    trial = registry.list_trials(kind="robustness")[0]
    # The five mandatory provenance fields are present and non-null.
    assert trial.data_source and trial.data_source.strip()
    assert trial.data_hash and trial.data_hash.strip()
    assert trial.code_version and trial.code_version.strip()
    assert trial.seed == SEED
    assert trial.config_hash and trial.config_hash.strip()

    # The result payload carries the sweep summary, and the verdict matches.
    assert trial.result_json is not None
    assert "robustness" in trial.result_json
    assert trial.result_json["robustness"]["verdict"] == result.verdict
    assert trial.result_json["robustness"]["edge_metric"] == "sharpe_net_costs"

    # The pre-registration was consumed (open -> consumed), linked to the trial.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id


def test_unregistered_without_opt_out_is_refused():
    """A bare check with no registry wiring and no opt-out cannot run off the books."""
    data = _broad_data()
    with pytest.raises(UnregisteredExperimentError):
        run_robustness_check(MovingAverageCrossover(), {"fast": 10, "slow": 50}, data)


def test_partial_registry_args_raise_rather_than_downgrade():
    """Supplying only SOME of the three registry args raises RegistryError."""
    data = _broad_data()
    registry, prereg_id, _run_metadata = _make_run_context(data)
    with pytest.raises(RegistryError):
        run_robustness_check(
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            data,
            registry=registry,
            prereg_id=prereg_id,
            run_metadata=None,
        )
    assert registry.count_trials() == 0
    assert registry.get_preregistration(prereg_id).status == "open"


def test_full_registry_args_plus_opt_out_is_incoherent():
    """Asking to both register AND skip registration raises ValueError."""
    data = _broad_data()
    registry, prereg_id, run_metadata = _make_run_context(data)
    with pytest.raises(ValueError):
        run_robustness_check(
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            data,
            registry=registry,
            prereg_id=prereg_id,
            run_metadata=run_metadata,
            allow_unregistered=True,
        )
    # Nothing was logged and the pre-registration is untouched.
    assert registry.count_trials() == 0
    assert registry.get_preregistration(prereg_id).status == "open"


def test_unregistered_mechanics_path_runs_and_logs_nothing():
    """The explicit opt-out runs the sweep mechanically and writes no trial."""
    data = _broad_data()
    registry, _prereg_id, _run_metadata = _make_run_context(data)
    result = run_robustness_check(
        MovingAverageCrossover(),
        {"fast": 10, "slow": 50},
        data,
        allow_unregistered=True,
        time_windows=4,
        seed=SEED,
    )
    assert isinstance(result, RobustnessResult)
    # No registry was supplied to the call, so the in-memory registry stays empty.
    assert registry.count_trials() == 0
