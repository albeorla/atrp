"""Tests for the reproducibility + reality-check audit (Builder B, Stage 12).

What these tests defend, in plain English:

  * The GO/NO-GO verdict is a PURE FUNCTION of the logged evidence. A real
    significance decision -- one a GO, one a NO_GO -- re-derives from its own
    stored numbers to the SAME verdict the registry recorded. TAMPERED evidence
    (a deflated Sharpe quietly pushed below its bar) re-derives to the OPPOSITE
    verdict and is caught as a mismatch. MISSING evidence fields make the verdict
    NOT re-derivable, which fails the audit -- we never assume a missing number.

  * Reproduction is within a DOCUMENTED tolerance, not bit-for-bit. The SAME seed
    on the SAME synthetic data reproduces a backtest's metrics within tolerance. A
    difference just BEYOND the tolerance fails while one just WITHIN passes -- the
    tolerance absorbs float jitter, never a real divergence. A None-where-a-number
    was, and a key present in only one bundle, both mismatch.

  * The same-snapshot proof bites. A differing data_hash fails the audit even when
    the metrics look identical -- close numbers on different data are not a
    reproduction.

  * The audit is fail-closed and logs exactly ONE reality_check trial carrying its
    outcome, readable back; partial registration, bare runs, and the
    register-and-skip contradiction all raise.

All data is offline and deterministic (the synthetic adapter); the registry is
in-memory. Builder A's typed decision read-back may land mid-session, so the one
test that uses ``registry.get_decision`` skips (never errors) when it is absent.
"""

from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from registry.schema import (
    Decision,
    PreRegistration,
    RegistryError,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry
from validation.deflated_sharpe import (
    NOT_SIGNIFICANT,
    POSITIVE_AFTER_DEFLATION,
)
from validation.reproducibility import (
    GO_VERDICT,
    NOGO_VERDICT,
    AuditResult,
    RederivationResult,
    ReproResult,
    audit_reproducibility,
    rederive_decision_verdict,
    reproduce_within_tolerance,
)
from validation.significance import (
    assess_effective_significance,
    log_significance_decision,
)

SYMBOLS = ["AAA", "BBB"]
START = "2022-01-01"
END = "2023-06-30"
SEED = 7
CREATED_AT = "2023-07-01T00:00:00+00:00"


# ---------------------------------------------------------------------------
# Helpers: build REAL significance decisions (GO and NO_GO) via the canonical path
# ---------------------------------------------------------------------------


def _go_result():
    """A significance result that survives deflation (GO): strong Sharpe, few bets.

    A high annual Sharpe over a long track record with a single effective bet and
    low cross-trial variance clears the deflated-Sharpe bar.
    """
    return assess_effective_significance(
        observed_annual_sharpe=3.0,
        n_observations=1000,
        raw_trials=2,
        effective_trials=1.0,
        sharpe_variance=0.01,
    )


def _nogo_result():
    """A significance result that does NOT survive deflation (NO_GO)."""
    return assess_effective_significance(
        observed_annual_sharpe=0.4,
        n_observations=300,
        raw_trials=200,
        effective_trials=150.0,
        sharpe_variance=0.5,
    )


def _logged_decision(registry: TrialRegistry, result, experiment_id: str) -> str:
    """Log a real significance decision and return its decision_id."""
    return log_significance_decision(
        registry, experiment_id=experiment_id, result=result, gate="research"
    )


# ---------------------------------------------------------------------------
# 1) Re-derive a REAL GO decision to the same verdict
# ---------------------------------------------------------------------------


def test_real_go_decision_rederives_to_go():
    """A real surviving-deflation decision re-derives to GO from its evidence alone."""
    result = _go_result()
    assert result.verdict == POSITIVE_AFTER_DEFLATION  # the input really is a pass

    evidence = result.to_dict()
    rd = rederive_decision_verdict(GO_VERDICT, evidence)

    assert isinstance(rd, RederivationResult)
    assert rd.rederived_verdict == GO_VERDICT
    assert rd.recorded_verdict == GO_VERDICT
    assert rd.matched is True
    assert rd.evidence_complete is True
    assert rd.missing_fields == []


# ---------------------------------------------------------------------------
# 2) Re-derive a REAL NO_GO decision to the same verdict
# ---------------------------------------------------------------------------


def test_real_nogo_decision_rederives_to_nogo():
    """A real not-significant decision re-derives to NO_GO from its evidence alone."""
    result = _nogo_result()
    assert result.verdict == NOT_SIGNIFICANT  # the input really is a reject

    evidence = result.to_dict()
    rd = rederive_decision_verdict(NOGO_VERDICT, evidence)

    assert rd.rederived_verdict == NOGO_VERDICT
    assert rd.matched is True
    assert rd.evidence_complete is True


def test_rederive_reads_back_a_logged_decision_from_the_registry():
    """End to end: a decision logged to the registry re-derives from what was stored.

    Reads the decision back through Builder A's typed read-back when present;
    SKIPS (never errors) if ``get_decision`` has not landed yet.
    """
    if not hasattr(TrialRegistry, "get_decision"):
        pytest.skip("registry.get_decision (Builder A) not present yet")

    registry = TrialRegistry(db_path=None)
    result = _go_result()
    decision_id = _logged_decision(registry, result, "exp_rederive_readback")

    decision = registry.get_decision(decision_id)
    assert decision.verdict == GO_VERDICT  # significance set this from the result

    rd = rederive_decision_verdict(decision.verdict, decision.evidence_json)
    assert rd.matched is True
    assert rd.rederived_verdict == GO_VERDICT


# ---------------------------------------------------------------------------
# 3) Tampered evidence is caught
# ---------------------------------------------------------------------------


def test_tampered_evidence_flips_rederivation_and_is_caught():
    """Pushing dsr below its threshold flips the re-derived verdict to NO_GO.

    The recorded verdict still claims GO, so the audit catches the mismatch: the
    recorded verdict is no longer a pure function of its (tampered) evidence.
    """
    result = _go_result()
    evidence = result.to_dict()
    assert evidence["dsr"] is not None and evidence["dsr"] >= evidence["threshold"]

    # Tamper: drop the deflated Sharpe just below its bar (evidence now fails the
    # rule) while leaving the recorded verdict claiming GO.
    evidence["dsr"] = evidence["threshold"] - 0.01

    rd = rederive_decision_verdict(GO_VERDICT, evidence)
    assert rd.evidence_complete is True
    assert rd.rederived_verdict == NOGO_VERDICT
    assert rd.matched is False  # recorded GO no longer follows from the numbers


def test_tampered_verdict_string_alone_is_caught():
    """Flipping only the recorded verdict (not the numbers) is caught as a mismatch."""
    result = _nogo_result()
    evidence = result.to_dict()
    # The numbers say NO_GO; someone records GO anyway.
    rd = rederive_decision_verdict(GO_VERDICT, evidence)
    assert rd.rederived_verdict == NOGO_VERDICT
    assert rd.matched is False


# ---------------------------------------------------------------------------
# 4) Missing / unusable evidence -> not re-derivable -> audit fails
# ---------------------------------------------------------------------------


def test_missing_evidence_field_is_not_rederivable():
    """Dropping a required field makes the verdict not re-derivable (default-fail)."""
    result = _go_result()
    evidence = result.to_dict()
    del evidence["dsr"]  # the field the rule needs is gone

    rd = rederive_decision_verdict(GO_VERDICT, evidence)
    assert rd.evidence_complete is False
    assert rd.rederived_verdict is None
    assert rd.matched is False
    assert "dsr" in rd.missing_fields


def test_none_evidence_is_not_rederivable():
    """Evidence absent entirely (None) is not re-derivable and fails."""
    rd = rederive_decision_verdict(GO_VERDICT, None)
    assert rd.evidence_complete is False
    assert rd.rederived_verdict is None
    assert rd.matched is False
    assert set(rd.missing_fields) == {"verdict", "dsr", "threshold"}


def test_present_but_none_dsr_is_complete_and_resolves_nogo():
    """A present-but-None dsr is the honest 'not computable' case: complete -> NO_GO.

    The field IS present, so the evidence is complete; a None dsr cannot clear any
    threshold, so the rule resolves to NO_GO (never an accidental pass).
    """
    evidence = {
        "verdict": POSITIVE_AFTER_DEFLATION,
        "dsr": None,
        "threshold": 0.95,
    }
    rd = rederive_decision_verdict(NOGO_VERDICT, evidence)
    assert rd.evidence_complete is True
    assert rd.rederived_verdict == NOGO_VERDICT
    assert rd.matched is True


def test_nonnumeric_threshold_is_treated_as_missing():
    """A non-numeric threshold is unusable as a bar -> not re-derivable."""
    evidence = {
        "verdict": POSITIVE_AFTER_DEFLATION,
        "dsr": 0.99,
        "threshold": "high",
    }
    rd = rederive_decision_verdict(GO_VERDICT, evidence)
    assert rd.evidence_complete is False
    assert "threshold" in rd.missing_fields


# ---------------------------------------------------------------------------
# 5) Same-seed backtest reproduces within tolerance
# ---------------------------------------------------------------------------


def _run_backtest_metrics(seed: int, data: pd.DataFrame) -> dict:
    """Run one MA-crossover backtest and return its metric bundle (unregistered).

    Uses the real Stage 4 engine on offline synthetic data; the run is a throwaway
    mechanics run (allow_unregistered=True) so it needs no registry wiring.
    """
    engine = pytest.importorskip("backtest.engine")
    pytest.importorskip("backtest.metrics")
    from strategies.library import MovingAverageCrossover

    strategy = MovingAverageCrossover()
    params = {"fast": 10, "slow": 50}
    result = engine.BacktestEngine().run(
        strategy, params, data, seed=seed, allow_unregistered=True
    )
    return dict(result.metrics)


def _synthetic_data(seed: int = SEED) -> pd.DataFrame:
    from data.downloader import SyntheticAdapter

    return SyntheticAdapter(seed=seed, annual_drift=0.10, annual_vol=0.25).fetch(
        SYMBOLS, START, END
    )


def test_same_seed_backtest_reproduces_within_tolerance():
    """A re-run from the same seed on the same data reproduces the metrics."""
    pytest.importorskip("backtest.engine")
    data = _synthetic_data()
    first = _run_backtest_metrics(SEED, data)
    second = _run_backtest_metrics(SEED, data)

    repro = reproduce_within_tolerance(first, second)
    assert isinstance(repro, ReproResult)
    assert repro.reproduced is True
    assert repro.mismatched_keys == []
    # The honest empty deflated-Sharpe slot reproduces (None agrees with None).
    assert first["dsr_adjusted_sharpe"] is None
    assert second["dsr_adjusted_sharpe"] is None


# ---------------------------------------------------------------------------
# 6) Just-beyond fails, just-within passes
# ---------------------------------------------------------------------------


def test_just_within_tolerance_passes_just_beyond_fails():
    """The tolerance absorbs jitter but never a real difference."""
    base = {"sharpe_net_costs": 1.0}

    # rel_tol = 1e-6 -> max allowed abs diff at magnitude 1.0 is 1e-6.
    just_within = {"sharpe_net_costs": 1.0 + 9e-7}
    just_beyond = {"sharpe_net_costs": 1.0 + 2e-6}

    assert reproduce_within_tolerance(base, just_within).reproduced is True
    beyond = reproduce_within_tolerance(base, just_beyond)
    assert beyond.reproduced is False
    assert "sharpe_net_costs" in beyond.mismatched_keys


def test_material_divergence_fails_reproduction():
    """A metric that moved materially is never swallowed by the tolerance."""
    logged = {"sharpe_net_costs": 1.2, "max_drawdown": -0.1}
    recomputed = {"sharpe_net_costs": 0.3, "max_drawdown": -0.1}  # Sharpe collapsed

    repro = reproduce_within_tolerance(logged, recomputed)
    assert repro.reproduced is False
    assert repro.mismatched_keys == ["sharpe_net_costs"]


# ---------------------------------------------------------------------------
# 7) None-vs-number and extra-key mismatches fail
# ---------------------------------------------------------------------------


def test_none_vs_number_mismatches():
    """A metric that was None and is now a number (or vice versa) fails reproduction."""
    logged = {"dsr_adjusted_sharpe": None}
    recomputed = {"dsr_adjusted_sharpe": 0.5}

    repro = reproduce_within_tolerance(logged, recomputed)
    assert repro.reproduced is False
    assert "dsr_adjusted_sharpe" in repro.mismatched_keys


def test_extra_key_in_one_bundle_mismatches():
    """A key present in only one bundle is a mismatch (the runs reported differently)."""
    logged = {"sharpe_net_costs": 1.0}
    recomputed = {"sharpe_net_costs": 1.0, "turnover": 2.0}

    repro = reproduce_within_tolerance(logged, recomputed)
    assert repro.reproduced is False
    assert repro.mismatched_keys == ["turnover"]


def test_nonfinite_values_match_only_their_identical_form():
    """inf matches inf, nan matches nan (documented); inf-vs-finite fails."""
    # profit_factor can be +inf (no losing trades); a faithful re-run reproduces it.
    assert reproduce_within_tolerance(
        {"profit_factor": math.inf}, {"profit_factor": math.inf}
    ).reproduced is True
    assert reproduce_within_tolerance(
        {"x": math.nan}, {"x": math.nan}
    ).reproduced is True
    # A real divergence: inf became a finite number.
    assert reproduce_within_tolerance(
        {"profit_factor": math.inf}, {"profit_factor": 3.0}
    ).reproduced is False
    # +inf vs -inf must NOT agree.
    assert reproduce_within_tolerance(
        {"x": math.inf}, {"x": -math.inf}
    ).reproduced is False


# ---------------------------------------------------------------------------
# 8) Differing data_hash fails the audit even when metrics look identical
# ---------------------------------------------------------------------------


def _make_run_context(data: pd.DataFrame):
    """Build a real snapshot + run-metadata + an OPEN reality-check pre-registration.

    Mirrors the provenance plumbing used in the walk-forward/backtest registry
    tests so the logged trial carries genuine fingerprints. Returns
    ``(registry, prereg_id, run_metadata, data_hash)``.
    """
    from core.metadata import capture_run_metadata
    from core.repro import config_hash as _config_hash
    from core.repro import make_experiment_id
    from data.downloader import SyntheticAdapter
    from data.snapshot import make_snapshot
    from data.storage import snapshot_ref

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
    experiment_id = make_experiment_id("ma_crossover_repro", cfg_hash, "20230701")

    run_metadata = capture_run_metadata(
        experiment_id=experiment_id,
        created_at=CREATED_AT,
        seed=SEED,
        data_source=data_source,
        data_hash=data_hash,
        config_hash=cfg_hash,
    )

    registry = TrialRegistry(db_path=None)
    prereg_id = registry.create_preregistration(
        PreRegistration(
            experiment_id=experiment_id,
            candidate_desc="reproducibility reality-check on AAA/BBB synthetic",
            metric="sharpe_net_costs",
            threshold_json={"sharpe_net_costs": 0.0},
            symbol_set_json=sorted(SYMBOLS),
            window_json={"start": START, "end": END},
            gate="research",
            created_at=CREATED_AT,
        )
    )
    return registry, prereg_id, run_metadata, data_hash, experiment_id


def test_differing_data_hash_fails_audit_even_when_metrics_match():
    """Different inputs are not a reproduction: a hash mismatch fails the audit."""
    metrics = {"sharpe_net_costs": 1.0, "dsr_adjusted_sharpe": None}
    result = audit_reproducibility(
        TrialRegistry(db_path=None),
        original_metrics=metrics,
        recomputed_metrics=dict(metrics),  # byte-identical metrics
        original_data_hash="hash_AAAA",
        recomputed_data_hash="hash_BBBB",  # but a DIFFERENT snapshot
        experiment_id="exp_hash_mismatch",
        allow_unregistered=True,
    )
    assert result.data_hash_match is False
    assert result.reproduced is True  # the numbers themselves matched
    assert result.passed is False  # ...but it is still NOT a reproduction


# ---------------------------------------------------------------------------
# 9) A full registered audit logs exactly one reality_check trial, readable back
# ---------------------------------------------------------------------------


def test_registered_audit_logs_one_reality_check_trial_with_outcome():
    """A fully registered passing audit logs exactly one reality_check trial."""
    pytest.importorskip("backtest.engine")
    data = _synthetic_data()
    registry, prereg_id, run_metadata, data_hash, experiment_id = _make_run_context(
        data
    )

    original = _run_backtest_metrics(SEED, data)
    recomputed = _run_backtest_metrics(SEED, data)  # same seed, same data

    # A real GO decision to re-derive alongside the metric reproduction.
    go_result = _go_result()
    decision = Decision(
        experiment_id=experiment_id,
        verdict=GO_VERDICT,
        gate="research",
        rationale=go_result.reason,
        evidence_json=go_result.to_dict(),
    )

    result = audit_reproducibility(
        registry,
        original_metrics=original,
        recomputed_metrics=recomputed,
        original_data_hash=data_hash,
        recomputed_data_hash=data_hash,
        decision=decision,
        experiment_id=experiment_id,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
    )

    assert isinstance(result, AuditResult)
    assert result.passed is True
    assert result.reproduced is True
    assert result.data_hash_match is True
    assert result.verdict_rederivation is not None
    assert result.verdict_rederivation["matched"] is True
    assert result.reality_check_trial_id is not None

    # Exactly one reality_check trial.
    assert registry.count_trials(kind="reality_check") == 1
    trials = registry.list_trials(kind="reality_check")
    assert len(trials) == 1
    trial = trials[0]

    # The audit outcome is carried in result_json, readable back.
    assert trial.result_json is not None
    assert trial.result_json["passed"] is True
    assert trial.result_json["data_hash_match"] is True
    assert trial.result_json["reproduced"] is True
    assert trial.result_json["verdict_rederivation"]["matched"] is True
    assert trial.result_json["mismatched_keys"] == []

    # The five mandatory provenance fields are present and non-null.
    assert trial.data_source and trial.data_source.strip()
    assert trial.data_hash and trial.data_hash.strip()
    assert trial.code_version and trial.code_version.strip()
    assert trial.seed == SEED
    assert trial.config_hash and trial.config_hash.strip()

    # The reality-check pre-registration was consumed.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id


def test_registered_audit_with_failing_repro_logs_failure_outcome():
    """A registered audit whose metrics diverge logs a failed outcome (still one trial)."""
    data = _synthetic_data()
    registry, prereg_id, run_metadata, data_hash, experiment_id = _make_run_context(
        data
    )

    result = audit_reproducibility(
        registry,
        original_metrics={"sharpe_net_costs": 1.2},
        recomputed_metrics={"sharpe_net_costs": 0.1},  # materially different
        original_data_hash=data_hash,
        recomputed_data_hash=data_hash,
        experiment_id=experiment_id,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
    )

    assert result.passed is False
    assert result.reproduced is False
    assert "sharpe_net_costs" in result.mismatched_keys
    assert registry.count_trials(kind="reality_check") == 1
    trial = registry.list_trials(kind="reality_check")[0]
    assert trial.result_json["passed"] is False
    assert trial.result_json["reproduced"] is False


# ---------------------------------------------------------------------------
# 10) Fail-closed branches fire
# ---------------------------------------------------------------------------


def test_partial_registration_raises():
    """Some-but-not-all registry args is a misconfiguration that raises."""
    data = _synthetic_data()
    registry, prereg_id, run_metadata, data_hash, experiment_id = _make_run_context(
        data
    )
    metrics = {"sharpe_net_costs": 1.0}
    with pytest.raises(RegistryError):
        audit_reproducibility(
            registry,
            original_metrics=metrics,
            recomputed_metrics=dict(metrics),
            original_data_hash=data_hash,
            recomputed_data_hash=data_hash,
            experiment_id=experiment_id,
            prereg_id=prereg_id,  # run_metadata deliberately omitted
        )


def test_bare_audit_without_opt_out_is_refused():
    """No registry wiring and no opt-out cannot run off the books."""
    metrics = {"sharpe_net_costs": 1.0}
    with pytest.raises(UnregisteredExperimentError):
        audit_reproducibility(
            TrialRegistry(db_path=None),
            original_metrics=metrics,
            recomputed_metrics=dict(metrics),
            original_data_hash="h",
            recomputed_data_hash="h",
            experiment_id="exp_bare",
        )


def test_register_and_skip_is_incoherent():
    """Full registry args AND allow_unregistered=True is contradictory -> ValueError."""
    data = _synthetic_data()
    registry, prereg_id, run_metadata, data_hash, experiment_id = _make_run_context(
        data
    )
    metrics = {"sharpe_net_costs": 1.0}
    with pytest.raises(ValueError):
        audit_reproducibility(
            registry,
            original_metrics=metrics,
            recomputed_metrics=dict(metrics),
            original_data_hash=data_hash,
            recomputed_data_hash=data_hash,
            experiment_id=experiment_id,
            prereg_id=prereg_id,
            run_metadata=run_metadata,
            allow_unregistered=True,  # incoherent with full registration
        )


# ---------------------------------------------------------------------------
# 11) Guards RAISE (survive -O) and to_dict is JSON-safe; determinism
# ---------------------------------------------------------------------------


def test_tolerance_guards_raise_not_assert():
    """Bad tolerances / non-dict metrics RAISE ValueError (survives python -O)."""
    with pytest.raises(ValueError):
        reproduce_within_tolerance({"a": 1.0}, {"a": 1.0}, rel_tol=-1.0)
    with pytest.raises(ValueError):
        reproduce_within_tolerance({"a": 1.0}, {"a": 1.0}, abs_tol=math.inf)
    with pytest.raises(ValueError):
        reproduce_within_tolerance(["not", "a", "dict"], {"a": 1.0})


def test_to_dict_is_json_safe_for_all_results():
    """Every result object round-trips through json.dumps (inf/nan rendered safely)."""
    rd = rederive_decision_verdict(GO_VERDICT, _go_result().to_dict())
    json.dumps(rd.to_dict())

    repro = reproduce_within_tolerance(
        {"profit_factor": math.inf, "x": math.nan, "s": 1.0},
        {"profit_factor": math.inf, "x": math.nan, "s": 1.0},
    )
    payload = json.loads(json.dumps(repro.to_dict()))
    assert payload["reproduced"] is True

    audit = audit_reproducibility(
        TrialRegistry(db_path=None),
        original_metrics={"sharpe_net_costs": 1.0},
        recomputed_metrics={"sharpe_net_costs": 1.0},
        original_data_hash="h",
        recomputed_data_hash="h",
        experiment_id="exp_json",
        allow_unregistered=True,
    )
    json.dumps(audit.to_dict())
    assert audit.reality_check_trial_id is None  # opt-out logs nothing


def test_rederivation_is_deterministic():
    """Identical evidence re-derives identically every call."""
    evidence = _go_result().to_dict()
    a = rederive_decision_verdict(GO_VERDICT, evidence).to_dict()
    b = rederive_decision_verdict(GO_VERDICT, dict(evidence)).to_dict()
    assert a == b
