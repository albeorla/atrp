"""Registry-wiring tests for the backtest engine (Builder BE).

What these tests defend, in plain English:

  * Every real backtest is logged, on the books, once. When the engine is handed a
    registry, a matching open pre-registration, and a run-metadata fingerprint, the
    run is wrapped in the platform's fail-closed gate and lands as exactly ONE
    "backtest" entry in the trial registry -- carrying the five provenance facts
    that make a result re-derivable (which data source, which data fingerprint,
    which code version, which random seed, which frozen-config fingerprint). A run
    that could happen off the books is exactly what the registry exists to prevent.

  * The pre-registration is consumed by the run. After a clean backtest, the
    up-front declaration of what was being tested flips from "open" to "consumed,"
    so it cannot be silently reused.

  * The unregistered path behaves as documented. With no registry supplied, the
    engine still runs (for pure-mechanics use) and writes nothing to any registry.

The run-metadata and the data snapshot are built from the REAL Stage 0 and Stage 1
helpers (``core.metadata.capture_run_metadata``, ``data.snapshot.make_snapshot``
plus ``data.storage.snapshot_ref``), not hand-faked, so the test exercises the
genuine provenance plumbing. All data is offline and deterministic.
"""

from __future__ import annotations

import pandas as pd
import pytest

from core.metadata import capture_run_metadata
from core.repro import config_hash as _config_hash
from core.repro import make_experiment_id
from data.downloader import SyntheticAdapter
from data.snapshot import make_snapshot
from data.storage import snapshot_ref
from registry.schema import PreRegistration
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
    """Hold a full position in every symbol from the first decision bar onward.

    A deliberately simple long-only strategy so the registry test has real trades
    to summarize without depending on indicator warmup specifics.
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

    Returns ``(registry, prereg_id, run_metadata, data)`` ready to feed the engine.
    Uses the genuine Stage 0/1 helpers so the provenance fields are real.
    """
    data = _data()
    adapter = SyntheticAdapter(seed=SEED)

    # Freeze the exact data this run saw into a content-hashed snapshot, then read
    # back the (source string, data fingerprint) the backtest must pin.
    snap = make_snapshot(
        data,
        source=adapter.source,
        symbols=SYMBOLS,
        start=START,
        end=END,
        created_at=CREATED_AT,
    )
    data_source, data_hash = snapshot_ref(snap)

    # A small frozen config -> its fingerprint (charter section 2 / 5).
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


def test_registered_backtest_logs_exactly_one_backtest_trial_with_provenance():
    """A registered run lands as one kind="backtest" trial with all provenance."""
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

    # Exactly one backtest trial.
    assert registry.count_trials(kind="backtest") == 1
    trials = registry.list_trials(kind="backtest")
    assert len(trials) == 1
    trial = trials[0]

    # The five mandatory provenance fields are present and non-null.
    assert trial.data_source and trial.data_source.strip()
    assert trial.data_hash and trial.data_hash.strip()
    assert trial.code_version and trial.code_version.strip()
    assert trial.seed == SEED  # seed of 0 would be valid too; here it is 11
    assert trial.config_hash and trial.config_hash.strip()

    # The trial is tied to its pre-registration and carries the run's result.
    assert trial.prereg_id == prereg_id
    assert trial.result_json is not None
    assert "metrics" in trial.result_json
    # Honesty preserved through serialization: the primary ranking metric is None.
    assert trial.result_json["metrics"]["dsr_adjusted_sharpe"] is None
    assert trial.result_json["final_equity"] == pytest.approx(result.final_equity)

    # The pre-registration was consumed (open -> consumed), linked to the trial.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id


def test_unregistered_run_requires_explicit_opt_out_and_logs_nothing():
    """The unregistered mechanics path runs ONLY with the explicit, loud opt-out.

    A registry exists in this test, but it is NOT passed to ``run``. Under the
    Stage 6 fail-closed contract the engine refuses an off-the-books run unless the
    caller sets ``allow_unregistered=True`` (the throwaway mechanics opt-out, never
    admissible research evidence). With that opt-out it runs purely mechanically and
    leaves the registry empty.
    """
    registry, _prereg_id, _run_metadata, data = _make_run_context()

    engine = BacktestEngine()
    result = engine.run(
        _AlwaysOn(),
        params={},
        data=data,
        cost_model=RealisticCostModel(),
        initial_capital=100_000.0,
        allow_unregistered=True,
    )

    # The engine produced a real result...
    assert result.final_equity > 0
    # ...but nothing was logged to the registry (no registry was supplied).
    assert registry.count_trials() == 0


def test_partial_registry_args_raise_rather_than_downgrade():
    """Supplying only some of (registry, prereg_id, run_metadata) is refused.

    The registry path requires ALL THREE. With any missing, the engine raises a
    ``RegistryError`` rather than silently downgrading to an unregistered run --
    a partial registration is a misconfiguration, and a half-logged experiment is
    exactly what the Stage 6 gate forbids. Nothing is logged and the
    pre-registration is left open.
    """
    from registry.schema import RegistryError

    registry, prereg_id, _run_metadata, data = _make_run_context()

    engine = BacktestEngine()
    # registry + prereg_id but NO run_metadata -> partial -> RegistryError.
    with pytest.raises(RegistryError):
        engine.run(
            _AlwaysOn(),
            params={},
            data=data,
            cost_model=RealisticCostModel(),
            registry=registry,
            prereg_id=prereg_id,
            run_metadata=None,
        )
    assert registry.count_trials() == 0
    # The pre-registration was never consumed.
    assert registry.get_preregistration(prereg_id).status == "open"
