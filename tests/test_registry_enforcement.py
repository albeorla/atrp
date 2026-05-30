"""Stage 6 enforcement: experiments may NOT run off the books (fail-closed).

What these tests defend, in plain English:

  * You cannot run an experiment without first committing to it. Entering the
    platform's experiment gate requires an existing, still-open up-front
    declaration (a pre-registration) whose id matches; otherwise the gate refuses
    and logs nothing. A declaration that was already used up is just as refused.

  * You cannot run without the facts that make a result re-derivable. If the run's
    provenance fingerprint is missing any mandatory field (which data source,
    which data fingerprint, which code version, which seed, which config
    fingerprint), the gate refuses BEFORE the experiment body runs at all.

  * A clean run is logged exactly once and the declaration is marked used up. On a
    clean finish, one trial row is written, the pre-registration flips from open to
    consumed, and the two are linked to each other. THIS IS THE STAGE 6 EVIDENCE
    ARTIFACT: a consumed pre-registration tied to its trial.

  * A crash is still logged, and the declaration stays open. If the experiment body
    raises, the attempt is STILL written as a trial (with a FAILED note, no result)
    so nobody can quietly retry until they get a number they like; the
    pre-registration is left open and the original error propagates.

  * The backtest engine enforces all of this at its own door. A bare ``run()`` with
    no registry wiring is refused; a partial (misconfigured) registration is
    refused; the only way to run unregistered is the explicit, loud,
    never-admissible ``allow_unregistered=True`` opt-out; a fully registered run
    lands as one logged backtest trial with all five provenance facts and consumes
    its pre-registration; and asking to both register AND skip registration at once
    is incoherent and refused.

These tests prove the gate at BOTH layers: directly against the guard context
manager, and through the engine's public ``run`` entry point. The run-metadata and
data snapshot are built from the REAL Stage 0/1 helpers (the same pattern as
``test_backtest_registry.py``), so the provenance plumbing is genuinely exercised.
All data is offline and deterministic; nothing touches the network or wall clock.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from core.metadata import capture_run_metadata
from core.repro import config_hash as _config_hash
from core.repro import make_experiment_id
from data.downloader import SyntheticAdapter
from data.snapshot import make_snapshot
from data.storage import snapshot_ref
from registry.guard import registered_experiment
from registry.schema import (
    PreRegistration,
    RegistryError,
    TrialKind,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry
from strategies.base import SignalFrame, Strategy

# Sibling Stage 4 modules may build in parallel; SKIP (not ERROR) if briefly absent.
backtest_engine = pytest.importorskip("backtest.engine")
backtest_costs = pytest.importorskip("backtest.costs")
pytest.importorskip("backtest.result")
pytest.importorskip("backtest.metrics")

BacktestEngine = backtest_engine.BacktestEngine
RealisticCostModel = backtest_costs.RealisticCostModel


SYMBOLS = ["AAA", "BBB"]
START = "2022-01-01"
END = "2022-06-30"
SEED = 11
CREATED_AT = "2022-07-01T00:00:00+00:00"


class _AlwaysOn(Strategy):
    """Hold a full long position in every symbol from the first bar onward.

    A deliberately simple long-only strategy so the enforcement tests have real
    trades to summarize without depending on indicator warmup specifics.
    """

    name = "always_on"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        bars = pd.DatetimeIndex(data.index).unique().sort_values()
        frame = SignalFrame()
        for sym in sorted(str(s) for s in data["symbol"].unique()):
            for ts in bars:
                frame.set_target(ts, sym, 1.0)
        return frame


def _data() -> pd.DataFrame:
    return SyntheticAdapter(seed=SEED).fetch(SYMBOLS, START, END)


def _make_run_context():
    """Build a real data snapshot + run-metadata + an OPEN pre-registration.

    Returns ``(registry, prereg_id, run_metadata, data)`` ready for either the
    guard or the engine. Mirrors the construction pattern in
    ``test_backtest_registry.py`` so the provenance fields are genuine.
    """
    data = _data()
    adapter = SyntheticAdapter(seed=SEED)

    snap = make_snapshot(
        data,
        source=adapter.source,
        symbols=SYMBOLS,
        start=START,
        end=END,
        created_at=CREATED_AT,
    )
    data_source, data_hash = snapshot_ref(snap)

    config = {"strategy": "always_on", "symbols": sorted(SYMBOLS), "seed": SEED}
    cfg_hash = _config_hash(config)
    experiment_id = make_experiment_id("always_on", cfg_hash, "20220701")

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
            candidate_desc="always_on long-only on AAA/BBB synthetic",
            metric="sharpe_net_costs",
            threshold_json={"sharpe_net_costs": 0.0},
            symbol_set_json=sorted(SYMBOLS),
            window_json={"start": START, "end": END},
            gate="research",
            created_at=CREATED_AT,
        )
    )
    return registry, prereg_id, run_metadata, data


# ===========================================================================
# Layer 1: the guard contract (registry.guard.registered_experiment directly)
# ===========================================================================


def test_guard_no_matching_prereg_raises_and_logs_nothing():
    """Entering the guard with an unknown prereg id is refused; nothing is logged."""
    registry, _prereg_id, run_metadata, _data = _make_run_context()
    before = registry.count_trials()

    with pytest.raises(UnregisteredExperimentError):
        with registered_experiment(
            registry, "prereg_does_not_exist", run_metadata, kind=TrialKind.BACKTEST
        ):
            pass  # pragma: no cover - entry guard raises before the body

    # No trial was written: the gate refused at the door.
    assert registry.count_trials() == before


def test_guard_consumed_prereg_is_refused_on_reentry():
    """A pre-registration that is no longer open cannot be entered again."""
    registry, prereg_id, run_metadata, _data = _make_run_context()

    # First clean run consumes the pre-registration (open -> consumed).
    with registered_experiment(
        registry, prereg_id, run_metadata, kind=TrialKind.BACKTEST
    ) as ctx:
        ctx.record_result({"ok": True})
    assert registry.get_preregistration(prereg_id).status == "consumed"

    after_first = registry.count_trials()

    # Re-entering the now-consumed pre-registration is refused.
    with pytest.raises(UnregisteredExperimentError):
        with registered_experiment(
            registry, prereg_id, run_metadata, kind=TrialKind.BACKTEST
        ):
            pass  # pragma: no cover - entry guard raises before the body

    # The refused re-entry logged nothing.
    assert registry.count_trials() == after_first


def test_guard_missing_mandatory_metadata_raises_before_body_runs():
    """Missing a mandatory provenance field raises before the body executes."""
    registry, prereg_id, run_metadata, _data = _make_run_context()
    # Strip the data fingerprint: a mandatory field is now missing.
    bad_metadata = dataclasses.replace(run_metadata, data_hash=None)

    body_ran = {"flag": False}

    with pytest.raises(RegistryError):
        with registered_experiment(
            registry, prereg_id, bad_metadata, kind=TrialKind.BACKTEST
        ):
            body_ran["flag"] = True  # pragma: no cover - must never run

    # The body never executed: the metadata guard fired first.
    assert body_ran["flag"] is False
    # Nothing was logged and the pre-registration is untouched (still open).
    assert registry.count_trials() == 0
    assert registry.get_preregistration(prereg_id).status == "open"


def test_guard_clean_exit_writes_one_trial_and_consumes_prereg():
    """EVIDENCE ARTIFACT: a clean run logs one trial and consumes its prereg.

    On a clean exit exactly one trial is written, the pre-registration flips
    open -> consumed, and the two are linked both ways: the prereg names the trial
    that consumed it, and the trial names the prereg it was declared under.
    """
    registry, prereg_id, run_metadata, _data = _make_run_context()
    assert registry.count_trials() == 0

    with registered_experiment(
        registry, prereg_id, run_metadata, kind=TrialKind.BACKTEST
    ) as ctx:
        ctx.record_result({"metrics": {"sharpe_net_costs": 0.5}})

    # Exactly one trial written.
    assert registry.count_trials() == 1
    trials = registry.list_trials()
    assert len(trials) == 1
    trial = trials[0]

    # The pre-registration flipped open -> consumed and points at this trial.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id

    # The trial points back at the pre-registration it ran under.
    assert trial.prereg_id == prereg_id
    # And the recorded result survived onto the trial.
    fetched = registry.get_trial(trial.trial_id)
    assert fetched.prereg_id == prereg_id
    assert fetched.result_json == {"metrics": {"sharpe_net_costs": 0.5}}


def test_guard_body_failure_is_logged_prereg_stays_open_and_error_propagates():
    """A crashing body is still logged (no result), prereg stays open, error raised."""
    registry, prereg_id, run_metadata, _data = _make_run_context()

    class _Boom(RuntimeError):
        pass

    with pytest.raises(_Boom):
        with registered_experiment(
            registry, prereg_id, run_metadata, kind=TrialKind.BACKTEST
        ):
            raise _Boom("body blew up mid-run")

    # The failed attempt was logged exactly once...
    assert registry.count_trials() == 1
    trial = registry.list_trials()[0]
    # ...with a FAILED note and NO result (so a re-run-until-you-like-it is visible).
    assert trial.result_json is None
    assert trial.notes is not None and "FAILED" in trial.notes
    # The pre-registration was NOT consumed: the run did not legitimately complete.
    assert registry.get_preregistration(prereg_id).status == "open"


# ===========================================================================
# Layer 2: the engine enforces the gate at its public run() door
# ===========================================================================


def test_engine_bare_run_with_no_registry_args_is_refused():
    """A bare run() with no registry wiring and no opt-out cannot run off the books."""
    data = _data()
    engine = BacktestEngine()
    with pytest.raises(UnregisteredExperimentError):
        engine.run(
            _AlwaysOn(),
            params={},
            data=data,
            cost_model=RealisticCostModel(),
            initial_capital=100_000.0,
        )


def test_engine_partial_registry_args_raise_registry_error():
    """A partial (misconfigured) registration is refused, never silently downgraded."""
    registry, _prereg_id, _run_metadata, data = _make_run_context()
    engine = BacktestEngine()
    # registry supplied but prereg_id (and run_metadata) missing -> partial.
    with pytest.raises(RegistryError):
        engine.run(
            _AlwaysOn(),
            params={},
            data=data,
            cost_model=RealisticCostModel(),
            initial_capital=100_000.0,
            registry=registry,
            prereg_id=None,
        )
    # Nothing was logged on the refused partial run.
    assert registry.count_trials() == 0


def test_engine_explicit_opt_out_runs_and_logs_nothing():
    """allow_unregistered=True is the ONLY way to run unregistered; it logs nothing.

    No registry is passed, so there is nothing to log to. The run must produce a
    real result purely mechanically -- this path is a throwaway mechanics run, never
    admissible as research or promotion evidence.
    """
    data = _data()
    engine = BacktestEngine()
    result = engine.run(
        _AlwaysOn(),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )
    # A real result came back, with no registry touched at all.
    assert result.final_equity > 0


def test_engine_fully_registered_run_logs_one_backtest_trial_and_consumes_prereg():
    """End-to-end: a registered run logs one backtest trial with all provenance.

    Through the engine's public door: a fully registered run lands as exactly one
    kind="backtest" trial carrying the five non-null provenance facts, and consumes
    its pre-registration linked to that trial.
    """
    registry, prereg_id, run_metadata, data = _make_run_context()
    engine = BacktestEngine()
    result = engine.run(
        _AlwaysOn(),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        seed=SEED,
        registry=registry,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
    )

    # Exactly one backtest trial with the five mandatory provenance fields.
    assert registry.count_trials(kind="backtest") == 1
    trials = registry.list_trials(kind="backtest")
    assert len(trials) == 1
    trial = trials[0]
    assert trial.data_source and trial.data_source.strip()
    assert trial.data_hash and trial.data_hash.strip()
    assert trial.code_version and trial.code_version.strip()
    assert trial.seed == SEED
    assert trial.config_hash and trial.config_hash.strip()

    # The trial carries the run's result and is tied to its pre-registration.
    assert trial.prereg_id == prereg_id
    assert trial.result_json is not None
    assert trial.result_json["final_equity"] == pytest.approx(result.final_equity)

    # The pre-registration was consumed (open -> consumed), linked to the trial.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id


def test_engine_full_registry_args_with_opt_out_is_incoherent():
    """Asking to both register AND skip registration at once raises ValueError."""
    registry, prereg_id, run_metadata, data = _make_run_context()
    engine = BacktestEngine()
    with pytest.raises(ValueError):
        engine.run(
            _AlwaysOn(),
            params={},
            data=data,
            cost_model=RealisticCostModel(),
            initial_capital=100_000.0,
            registry=registry,
            prereg_id=prereg_id,
            run_metadata=run_metadata,
            allow_unregistered=True,
        )
    # The contradictory request was refused before logging anything.
    assert registry.count_trials() == 0
    assert registry.get_preregistration(prereg_id).status == "open"
