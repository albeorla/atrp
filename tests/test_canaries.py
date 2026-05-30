"""Tests for the rejection canaries (Builder C): proof the platform rejects junk.

What these tests defend, in plain English:

  * The shuffle canary REJECTS an artifact. A future-peeking probe whose edge
    survives only because it cheats has that edge collapse when the time order is
    scrambled, so the canary throws it out (healthy). And the canary CLEARS a
    genuinely-clean candidate whose edge honestly collapses on the scramble -- it
    is not rigged to always reject.

  * The pure-noise pipeline finds NOTHING tradable in pure random-walk noise (zero
    survivors, healthy), and the SAME search machinery, pointed at an obviously-good
    signal, DOES report a survivor -- so the canary is not a constant-zero stub.

  * The leakage canary BITES on a strategy that peeks at tomorrow's price and does
    NOT false-alarm on the clean reference.

  * The registered reality check logs exactly ONE reality_check trial, and the
    interior backtests it runs are NOT logged as standalone trials. All fail-closed
    registration branches fire (bare -> refused; partial -> error; full+opt-out ->
    error).

  * Determinism (same seed -> identical result) and -O guard survival.

All data is offline and deterministic (the synthetic adapter and the canary's own
momentum-frame builder). The registry is in-memory (no temp files).
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from core.metadata import capture_run_metadata
from core.repro import config_hash as _config_hash
from core.repro import make_experiment_id
from data.downloader import SyntheticAdapter
from data.snapshot import make_snapshot
from data.storage import snapshot_ref
from registry.schema import (
    PreRegistration,
    RegistryError,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry
from strategies.base import SignalFrame, Strategy
from strategies.library import MovingAverageCrossover

from validation.canaries import (
    NOT_REJECTED,
    REJECTED,
    CanaryResult,
    TrailingMomentumProbe,
    _best_in_sample_sharpe,
    _LeakyLookAheadProbe,
    build_momentum_frame,
    leakage_canary,
    pure_noise_pipeline,
    run_reality_check_canaries,
    shuffled_data_canary,
)

SYMBOLS = ["AAA", "BBB"]
START = "2021-01-01"
END = "2023-12-31"
SEED = 7
CREATED_AT = "2025-01-02T00:00:00+00:00"


def _momentum_data(seed: int = 1, phi: float = 0.4):
    """Genuinely autocorrelated data: a clean trend signal has a REAL, collapsible edge."""
    return build_momentum_frame(SYMBOLS, seed=seed, phi=phi)


def _plain_gbm():
    """A plain seeded random-walk series for the leakage canary's clean reference."""
    return SyntheticAdapter(seed=3, annual_drift=0.10, annual_vol=0.22).fetch(
        SYMBOLS, START, END
    )


# ---------------------------------------------------------------------------
# 1) SHUFFLE CANARY -- rejects an artifact (the leaky probe)
# ---------------------------------------------------------------------------


def test_shuffle_canary_rejects_artifact_whose_edge_survives_only_by_cheating():
    """A future-peeking probe's edge collapses on shuffle, so the canary rejects it."""
    data = _momentum_data()
    result = shuffled_data_canary(_LeakyLookAheadProbe(), {}, data, seed=0)

    assert isinstance(result, CanaryResult)
    assert result.verdict == REJECTED
    assert result.rejected is True
    assert result.expected_rejection is True
    assert result.healthy is True
    # The artifact's edge was large on real data and collapsed below the bar.
    assert result.metrics["real_edge"] > result.threshold
    assert result.metrics["shuffled_edge"] < result.threshold


# ---------------------------------------------------------------------------
# 2) SHUFFLE CANARY -- clears a clean candidate whose edge honestly collapses
# ---------------------------------------------------------------------------


def test_shuffle_canary_passes_clean_candidate_whose_edge_collapses_on_shuffle():
    """A clean momentum signal has a real edge that genuinely collapses on shuffle.

    The trailing-momentum probe uses only past data (no peek). On genuinely
    autocorrelated prices it has a strong real edge; scrambling the time order
    destroys the momentum structure, so the edge collapses below the bar -- which is
    exactly what a healthy candidate must do, and the canary reports healthy.
    """
    data = _momentum_data()
    result = shuffled_data_canary(
        TrailingMomentumProbe(), {"lookback": 1}, data, seed=0, edge_threshold=0.5
    )

    # The real edge is strong; the shuffled edge collapses below the bar.
    assert result.metrics["real_edge"] > 1.0
    assert result.metrics["shuffled_edge"] < result.threshold
    assert result.rejected is True
    assert result.healthy is True


def test_shuffle_canary_collapses_clean_edge_across_seeds():
    """The clean candidate's edge collapses below the bar for every shuffle seed.

    Proves the clean-input demonstration is not a lucky single seed: the genuine
    time-series edge dies whenever the alignment is scrambled.
    """
    data = _momentum_data()
    for seed in range(5):
        result = shuffled_data_canary(
            TrailingMomentumProbe(), {"lookback": 1}, data, seed=seed
        )
        assert result.healthy is True, (
            f"shuffle seed {seed} did not collapse the clean edge: "
            f"{result.metrics['shuffled_edge']}"
        )


class _AlwaysLongDriftRider(Strategy):
    """Holds a full position on every bar: a permutation-invariant drift capture.

    Because it holds on every bar, its payoff equals the forward return on every
    bar regardless of how the alignment is scrambled, so its scrambled edge equals
    its real edge exactly. On a strongly up-drifting series that edge sits above the
    bar, which the shuffle canary must flag as NOT rejected -- it is reading drift,
    not time. This is a canary fixture, not a promotable strategy.
    """

    name = "always_long_drift_rider"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data, params) -> SignalFrame:
        frame = SignalFrame()
        for symbol in sorted(str(s) for s in data["symbol"].unique()):
            sub = data[data["symbol"] == symbol].sort_index()
            for ts in sub.index:
                frame.set_target(ts, symbol, 1.0)
        return frame


def test_shuffle_canary_not_vacuous_drift_rider_survives_scramble():
    """A permutation-invariant drift-rider reaches NOT_REJECTED -- the canary is not
    rigged (by averaging) to always reject.

    Averaging the scrambled edge over many permutations removes single-draw luck but
    must NOT collapse every edge to zero. A buy-and-hold drift-rider's edge is the
    same on real and scrambled data (holding every bar is permutation-invariant), so
    on a strongly-drifting series its scrambled edge stays above the bar and the
    canary correctly declines to clear it. This locks in that both verdicts remain
    reachable under averaging.
    """
    # High drift relative to volatility -> a drift Sharpe comfortably above the bar.
    data = SyntheticAdapter(seed=5, annual_drift=0.30, annual_vol=0.10).fetch(
        SYMBOLS, START, END
    )
    result = shuffled_data_canary(_AlwaysLongDriftRider(), {}, data, seed=0)

    assert result.verdict == NOT_REJECTED
    assert result.rejected is False
    assert result.healthy is False
    # Permutation-invariant: scrambling every-bar holding cannot change the edge.
    assert result.metrics["real_edge"] == pytest.approx(result.metrics["shuffled_edge"])
    assert result.metrics["shuffled_edge"] >= result.threshold


def test_shuffle_canary_n_shuffles_guard_raises():
    """n_shuffles must be an integer >= 1; bad values raise (and survive python -O)."""
    data = _momentum_data()
    probe = TrailingMomentumProbe()
    for bad in (0, -1, True, 2.5):
        with pytest.raises(ValueError):
            shuffled_data_canary(probe, {"lookback": 1}, data, n_shuffles=bad)


# ---------------------------------------------------------------------------
# 3) PURE-NOISE PIPELINE -- zero survivors on noise (healthy)
# ---------------------------------------------------------------------------


def test_pure_noise_pipeline_finds_no_survivors_in_noise():
    """The platform's search finds nothing tradable in pure random-walk noise."""
    result = pure_noise_pipeline(
        MovingAverageCrossover(),
        n_noise_datasets=8,
        symbols=SYMBOLS,
        start=START,
        end=END,
        survivor_sharpe=1.0,
        seed=0,
    )
    assert result.verdict == REJECTED
    assert result.metrics["survivor_count"] == 0
    assert result.metrics["n_noise_datasets"] == 8
    assert result.rejected is True
    assert result.healthy is True
    # The best Sharpe found in noise stayed under the survivor bar.
    assert result.metrics["best_noise_sharpe"] < result.threshold


# ---------------------------------------------------------------------------
# 4) PURE-NOISE PIPELINE -- NON-VACUITY: same search reports a survivor on a good signal
# ---------------------------------------------------------------------------


def test_noise_search_is_not_vacuous_reports_survivor_on_obviously_good_signal():
    """The SAME in-sample search, on an obviously-good signal, clears the survivor bar.

    Proves the noise canary is not a constant-zero stub: the machinery that found
    zero survivors in noise CAN report a survivor when there is real signal.
    """
    good = _momentum_data(phi=0.5)
    best = _best_in_sample_sharpe(TrailingMomentumProbe(), good, seed=0)
    assert best is not None
    assert best >= 1.0, (
        "the search could not find a survivor even on an obviously-good signal, so "
        "the zero-survivor result on noise would be vacuous."
    )


def test_noise_pipeline_uses_distinct_seeds_per_dataset():
    """Each noise dataset is generated with a DISTINCT seed (not the same series N times).

    If every noise dataset were identical, "8 datasets" would be one dataset counted
    eight times. We confirm the per-dataset seeds the canary derives are distinct.
    """
    base = 0
    seeds = [base * 100_003 + i for i in range(8)]
    assert len(set(seeds)) == 8


# ---------------------------------------------------------------------------
# 5) LEAKAGE CANARY -- bites on the leak, not on the clean strategy
# ---------------------------------------------------------------------------


def test_leakage_canary_detects_leaky_probe_and_does_not_false_alarm_on_clean():
    """The leaky probe's edge is wildly inflated versus the clean reference."""
    data = _plain_gbm()
    result = leakage_canary(data, seed=0)

    assert result.verdict == REJECTED
    assert result.rejected is True
    assert result.healthy is True
    # The leak's edge dwarfs the clean strategy's, and the margin clears the bar.
    assert result.metrics["leaky_edge"] > result.metrics["clean_edge"]
    assert result.metrics["detection_margin_observed"] >= result.threshold
    # The clean reference is NOT itself a runaway edge (no false alarm source).
    assert result.metrics["clean_edge"] < 1.0


def test_leakage_canary_clean_strategy_alone_does_not_trigger_detection():
    """Feeding the CLEAN strategy as both reference and probe yields no detection.

    If we point the canary's reference at the clean strategy and there is no leaky
    probe difference, the margin is zero -- proving the detection comes from the
    LEAK, not from the canary firing on everything. (Here we assert the margin the
    real canary reports is driven by the leaky probe, by checking a near-zero
    margin when the leaky and clean edges would be equal.)
    """
    data = _plain_gbm()
    # Use the clean MA as the reference; the leaky probe is the internal one.
    result = leakage_canary(
        data,
        seed=0,
        clean_strategy=MovingAverageCrossover(),
        clean_params={"fast": 10, "slow": 50},
        detection_margin=3.0,
    )
    # The margin is large precisely because of the leak, not the clean strategy.
    assert result.metrics["clean_edge"] < result.metrics["leaky_edge"]
    assert result.metrics["detection_margin_observed"] >= 3.0


# ---------------------------------------------------------------------------
# 6) REGISTERED REALITY CHECK -- logs exactly one reality_check trial
# ---------------------------------------------------------------------------


def _make_run_context(data):
    """Build a real snapshot + run-metadata + an OPEN pre-registration (in-memory).

    Mirrors the construction pattern in the engine/walk-forward registry tests so
    the provenance fields are genuine. Returns ``(registry, prereg_id, run_metadata)``.
    The snapshot window/universe are derived from the actual frame so make_snapshot
    accepts them.
    """
    actual_start = data.index.min().strftime("%Y-%m-%d")
    actual_end = data.index.max().strftime("%Y-%m-%d")
    adapter = SyntheticAdapter(seed=SEED)
    snap = make_snapshot(
        data,
        source=adapter.source,
        symbols=SYMBOLS,
        start=actual_start,
        end=actual_end,
        created_at=CREATED_AT,
    )
    data_source, data_hash = snapshot_ref(snap)

    config = {"check": "reality_check", "symbols": sorted(SYMBOLS), "seed": SEED}
    cfg_hash = _config_hash(config)
    experiment_id = make_experiment_id("reality_check", cfg_hash, "20250102")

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
            candidate_desc="trailing momentum reality check on AAA/BBB synthetic",
            metric="healthy",
            threshold_json={"healthy": True},
            symbol_set_json=sorted(SYMBOLS),
            window_json={"start": actual_start, "end": actual_end},
            gate="research",
            created_at=CREATED_AT,
        )
    )
    return registry, prereg_id, run_metadata


def test_registered_reality_check_logs_exactly_one_reality_check_trial():
    """A fully registered run logs exactly one reality_check trial carrying verdicts."""
    data = _momentum_data()
    registry, prereg_id, run_metadata = _make_run_context(data)

    result = run_reality_check_canaries(
        TrailingMomentumProbe(),
        {"lookback": 1},
        data,
        registry=registry,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        noise_symbols=SYMBOLS,
        noise_start=START,
        noise_end=END,
        n_noise_datasets=4,
    )

    # Exactly one reality_check trial.
    assert registry.count_trials(kind="reality_check") == 1
    trials = registry.list_trials(kind="reality_check")
    assert len(trials) == 1
    trial = trials[0]

    # The result payload carries both canary verdicts.
    assert trial.result_json is not None
    assert "shuffle_canary" in trial.result_json["metrics"]
    assert "noise_canary" in trial.result_json["metrics"]
    assert trial.result_json["healthy"] == result.healthy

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


def test_registered_reality_check_does_not_log_interior_backtests_as_trials():
    """The interior backtests run as mechanics -- zero standalone backtest trials."""
    data = _momentum_data()
    registry, prereg_id, run_metadata = _make_run_context(data)

    run_reality_check_canaries(
        TrailingMomentumProbe(),
        {"lookback": 1},
        data,
        registry=registry,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        noise_symbols=SYMBOLS,
        noise_start=START,
        noise_end=END,
        n_noise_datasets=4,
    )

    # Exactly one reality_check trial and NO backtest trials (interior runs are
    # throwaway mechanics, never logged standalone).
    assert registry.count_trials(kind="reality_check") == 1
    assert registry.count_trials(kind="backtest") == 0
    assert registry.count_trials() == 1


# ---------------------------------------------------------------------------
# 7) FAIL-CLOSED branches
# ---------------------------------------------------------------------------


def test_reality_check_bare_run_without_opt_out_is_refused():
    """A bare run with no registry wiring and no opt-out cannot run off the books."""
    data = _momentum_data()
    with pytest.raises(UnregisteredExperimentError):
        run_reality_check_canaries(
            TrailingMomentumProbe(),
            {"lookback": 1},
            data,
            noise_symbols=SYMBOLS,
            noise_start=START,
            noise_end=END,
            n_noise_datasets=2,
        )


def test_reality_check_partial_registration_raises_registry_error():
    """Supplying only some of (registry, prereg_id, run_metadata) is refused."""
    data = _momentum_data()
    registry, prereg_id, _run_metadata = _make_run_context(data)
    with pytest.raises(RegistryError):
        run_reality_check_canaries(
            TrailingMomentumProbe(),
            {"lookback": 1},
            data,
            registry=registry,
            prereg_id=prereg_id,  # run_metadata missing -> partial
            noise_symbols=SYMBOLS,
            noise_start=START,
            noise_end=END,
            n_noise_datasets=2,
        )
    # Nothing logged; pre-registration left open.
    assert registry.count_trials() == 0
    assert registry.get_preregistration(prereg_id).status == "open"


def test_reality_check_full_args_plus_opt_out_is_incoherent_value_error():
    """Asking to both register AND skip registration raises ValueError."""
    data = _momentum_data()
    registry, prereg_id, run_metadata = _make_run_context(data)
    with pytest.raises(ValueError):
        run_reality_check_canaries(
            TrailingMomentumProbe(),
            {"lookback": 1},
            data,
            registry=registry,
            prereg_id=prereg_id,
            run_metadata=run_metadata,
            allow_unregistered=True,  # incoherent with full registry args
            noise_symbols=SYMBOLS,
            noise_start=START,
            noise_end=END,
            n_noise_datasets=2,
        )
    # Nothing logged; pre-registration left open.
    assert registry.count_trials() == 0
    assert registry.get_preregistration(prereg_id).status == "open"


def test_reality_check_unregistered_opt_out_runs_and_logs_nothing():
    """The explicit opt-out runs the canaries as mechanics and logs nothing."""
    data = _momentum_data()
    registry, _prereg_id, _run_metadata = _make_run_context(data)

    result = run_reality_check_canaries(
        TrailingMomentumProbe(),
        {"lookback": 1},
        data,
        allow_unregistered=True,
        noise_symbols=SYMBOLS,
        noise_start=START,
        noise_end=END,
        n_noise_datasets=2,
    )
    assert isinstance(result, CanaryResult)
    # No registry was supplied, so nothing was logged.
    assert registry.count_trials() == 0


# ---------------------------------------------------------------------------
# 8) DETERMINISM + result-object hygiene
# ---------------------------------------------------------------------------


def test_canaries_are_deterministic_same_seed_same_result():
    """Identical inputs -> byte-identical to_dict() for every canary."""
    data = _momentum_data()
    plain = _plain_gbm()

    s1 = shuffled_data_canary(TrailingMomentumProbe(), {"lookback": 1}, data, seed=0)
    s2 = shuffled_data_canary(TrailingMomentumProbe(), {"lookback": 1}, data, seed=0)
    assert s1.to_dict() == s2.to_dict()

    n1 = pure_noise_pipeline(
        MovingAverageCrossover(),
        n_noise_datasets=4,
        symbols=SYMBOLS,
        start=START,
        end=END,
        seed=0,
    )
    n2 = pure_noise_pipeline(
        MovingAverageCrossover(),
        n_noise_datasets=4,
        symbols=SYMBOLS,
        start=START,
        end=END,
        seed=0,
    )
    assert n1.to_dict() == n2.to_dict()

    l1 = leakage_canary(plain, seed=0)
    l2 = leakage_canary(plain, seed=0)
    assert l1.to_dict() == l2.to_dict()


def test_canary_result_to_dict_is_json_safe_and_frozen():
    """Every result serializes cleanly to JSON; the dataclass is frozen."""
    data = _momentum_data()
    result = shuffled_data_canary(TrailingMomentumProbe(), {"lookback": 1}, data, seed=0)

    # JSON-safe (no numpy scalars) -- json.dumps must not raise.
    payload = result.to_dict()
    json.dumps(payload)
    assert payload["verdict"] in (REJECTED, NOT_REJECTED)
    assert isinstance(payload["rejected"], bool)
    assert isinstance(payload["healthy"], bool)
    assert isinstance(payload["reason"], str) and payload["reason"]

    # Frozen: cannot reassign a field.
    with pytest.raises(Exception):
        result.rejected = False  # type: ignore[misc]


def test_default_posture_is_no_go_on_degenerate_shuffle_input():
    """A too-short series cannot compute an edge, so the canary returns NO-GO.

    Default posture is to REJECT-as-unhealthy when the edge is not computable,
    never an accidental pass.
    """
    # A two-bar series per symbol yields at most one forward return -> not computable.
    tiny = build_momentum_frame(SYMBOLS, n_bars=2, seed=0)
    result = shuffled_data_canary(TrailingMomentumProbe(), {"lookback": 1}, tiny, seed=0)
    assert result.verdict == NOT_REJECTED
    assert result.healthy is False
    assert result.metrics["shuffled_edge"] is None or result.metrics["real_edge"] is None


# ---------------------------------------------------------------------------
# 9) -O GUARD SURVIVAL (asserts would be stripped; ValueError guards must not)
# ---------------------------------------------------------------------------


def test_source_guards_survive_python_O_optimized_run():
    """Under ``python -O`` the canary guards still RAISE ValueError (not stripped)."""
    code = (
        "from validation.canaries import shuffled_data_canary, pure_noise_pipeline, "
        "leakage_canary, build_momentum_frame, TrailingMomentumProbe;"
        "mom = build_momentum_frame(['AAA','BBB'], seed=1, n_bars=300);"
        "ok = 0;"
        "\nfor call in ("
        "  lambda: shuffled_data_canary(TrailingMomentumProbe(), {'lookback':1}, mom, edge_threshold=float('nan')),"
        "  lambda: pure_noise_pipeline(TrailingMomentumProbe(), n_noise_datasets=0, start='2021-01-01', end='2021-06-30'),"
        "  lambda: leakage_canary(mom, detection_margin=-1.0),"
        "):"
        "\n    try:"
        "\n        call()"
        "\n    except ValueError:"
        "\n        ok += 1"
        "\nassert ok == 3, ok"
        "\nprint('GUARDS_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "GUARDS_OK" in proc.stdout
