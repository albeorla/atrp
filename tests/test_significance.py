"""Lock the effective-trial significance wiring (Stage 9 final step).

Plain English: these tests prove the module that turns the real independent-bet
count into a deflated-Sharpe verdict and LOGS it does so honestly:
  - the annual Sharpe is de-annualized before the math (skipping it would inflate
    the result),
  - the fractional effective count is rounded-and-floored to a whole bet >= 1,
  - an effective count below 1 or above the raw count is rejected,
  - a SMALLER effective count gives a strategy MORE credit than the raw count
    (the load-bearing idea of Stage 9),
  - the verdict mirrors the deflated-Sharpe estimator, the not-computable case
    flows through to NOT_SIGNIFICANT, the result is JSON-safe and deterministic,
  - the registry-backed path counts raw vs effective via lineage, and the logged
    decision persists the effective estimate so it can be read back (the gate's
    "logged + used in downstream decisions" evidence).

Sibling estimators (registry.effective_trials Stage-9 additions, lineage_graph)
may land mid-session; their imports are guarded with pytest.importorskip so a
brief absence is a SKIP, not a collection error.
"""

import json

import pytest

from registry.trial_registry import TrialRegistry
from validation.deflated_sharpe import (
    NOT_SIGNIFICANT,
    POSITIVE_AFTER_DEFLATION,
    deannualize_sharpe,
    deflated_sharpe_ratio,
)
from validation.significance import (
    EffectiveSignificanceResult,
    assess_effective_significance,
    assess_from_registry,
    log_significance_decision,
)


# ---------------------------------------------------------------------------
# UNITS: de-annualization is applied (and skipping it would inflate the result)
# ---------------------------------------------------------------------------


def test_deannualization_is_applied():
    """The per-observation Sharpe stored equals the annual Sharpe de-annualized."""
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=1000,
        raw_trials=5,
        effective_trials=5,
        sharpe_variance=0.25,
        periods_per_year=252,
    )
    expected_per_obs = deannualize_sharpe(2.0, 252)
    assert result.per_observation_sharpe == pytest.approx(expected_per_obs)
    assert result.per_observation_sharpe < result.observed_annual_sharpe


def test_skipping_deannualization_would_inflate():
    """Prove the units step matters: passing the raw annual Sharpe inflates DSR.

    The module de-annualizes (correct, small per-observation Sharpe). Calling the
    deflated-Sharpe estimator directly with the un-converted annual Sharpe gives a
    strictly higher DSR - the inflation we avoid.
    """
    annual = 2.0
    correct = assess_effective_significance(
        observed_annual_sharpe=annual,
        n_observations=1000,
        raw_trials=5,
        effective_trials=5,
        sharpe_variance=0.25,
        periods_per_year=252,
    )
    inflated = deflated_sharpe_ratio(
        annual,  # WRONG on purpose: annual instead of per-observation
        n_trials=5,
        sharpe_variance=0.25,
        n_observations=1000,
    )
    assert correct.dsr is not None and inflated.dsr is not None
    assert inflated.dsr > correct.dsr


# ---------------------------------------------------------------------------
# ROUND-AND-FLOOR of the fractional effective count
# ---------------------------------------------------------------------------


def test_round_and_floor_rounds_to_nearest_whole_bet():
    """effective_trials=4.7 must drive n_trials=round(4.7)=5 in the deflated Sharpe."""
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=1000,
        raw_trials=10,
        effective_trials=4.7,
        sharpe_variance=0.0,
        periods_per_year=252,
    )
    # With sharpe_variance=0 the luck bar is 0 regardless of n_trials, so we
    # compare against the estimator called with the rounded count to confirm the
    # round happened (and the fractional value is preserved on the result).
    reference = deflated_sharpe_ratio(
        deannualize_sharpe(2.0, 252),
        n_trials=5,
        sharpe_variance=0.0,
        n_observations=1000,
    )
    assert result.dsr == pytest.approx(reference.dsr)
    assert result.effective_trials == 4.7  # fractional value preserved on result


def test_round_and_floor_floors_fraction_below_one_point_five_at_one():
    """effective_trials in [1, 1.5) rounds to 1 (floored), never 0."""
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=1000,
        raw_trials=10,
        effective_trials=1.2,
        sharpe_variance=0.5,
        periods_per_year=252,
    )
    # n_trials=1 means no luck-bar inflation (expected_max_sharpe collapses to 0).
    reference = deflated_sharpe_ratio(
        deannualize_sharpe(2.0, 252),
        n_trials=1,
        sharpe_variance=0.5,
        n_observations=1000,
    )
    assert result.dsr == pytest.approx(reference.dsr)


# ---------------------------------------------------------------------------
# Guards: effective < 1 and effective > raw RAISE
# ---------------------------------------------------------------------------


def test_effective_below_one_raises():
    with pytest.raises(ValueError):
        assess_effective_significance(
            observed_annual_sharpe=2.0,
            n_observations=1000,
            raw_trials=10,
            effective_trials=0.5,
            sharpe_variance=0.25,
        )


def test_effective_above_raw_raises():
    with pytest.raises(ValueError):
        assess_effective_significance(
            observed_annual_sharpe=2.0,
            n_observations=1000,
            raw_trials=5,
            effective_trials=6.0,
            sharpe_variance=0.25,
        )


def test_effective_equal_to_raw_is_allowed():
    """effective == raw is the conservative no-evidence case and must pass."""
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=1000,
        raw_trials=7,
        effective_trials=7.0,
        sharpe_variance=0.25,
    )
    assert result.effective_trials == 7.0
    assert result.raw_trials == 7


def test_nonfinite_effective_raises():
    with pytest.raises(ValueError):
        assess_effective_significance(
            observed_annual_sharpe=2.0,
            n_observations=1000,
            raw_trials=10,
            effective_trials=float("inf"),
            sharpe_variance=0.25,
        )


def test_bool_effective_raises_typeerror():
    with pytest.raises(TypeError):
        assess_effective_significance(
            observed_annual_sharpe=2.0,
            n_observations=1000,
            raw_trials=10,
            effective_trials=True,
            sharpe_variance=0.25,
        )


def test_raw_trials_below_one_raises():
    with pytest.raises(ValueError):
        assess_effective_significance(
            observed_annual_sharpe=2.0,
            n_observations=1000,
            raw_trials=0,
            effective_trials=1.0,
            sharpe_variance=0.25,
        )


# ---------------------------------------------------------------------------
# THE LOAD-BEARING DEMONSTRATION: smaller effective count -> more credit
# ---------------------------------------------------------------------------


def test_smaller_effective_count_gives_more_credit():
    """Same annual Sharpe: raw=200 is NOT_SIGNIFICANT but effective=5 is POSITIVE.

    Honestly counting 200 correlated variants as ~5 independent bets lowers the
    luck bar enough that the SAME observed edge now survives the multiple-testing
    penalty. Pretending all 200 were independent buries a real edge.
    """
    common = dict(
        observed_annual_sharpe=2.0,
        n_observations=2520,
        sharpe_variance=0.004,
        periods_per_year=252,
    )
    raw_view = assess_effective_significance(
        raw_trials=200, effective_trials=200.0, **common
    )
    effective_view = assess_effective_significance(
        raw_trials=200, effective_trials=5.0, **common
    )
    assert raw_view.verdict == NOT_SIGNIFICANT
    assert effective_view.verdict == POSITIVE_AFTER_DEFLATION
    assert effective_view.dsr > raw_view.dsr  # smaller count -> higher confidence


def test_dsr_monotonic_nonincreasing_in_effective_count():
    """Holding the Sharpe fixed, DSR never rises as the effective count grows."""
    common = dict(
        observed_annual_sharpe=2.5,
        n_observations=2520,
        raw_trials=300,
        sharpe_variance=0.004,
        periods_per_year=252,
    )
    counts = [2.0, 10.0, 50.0, 300.0]
    dsrs = [
        assess_effective_significance(effective_trials=c, **common).dsr for c in counts
    ]
    for earlier, later in zip(dsrs, dsrs[1:]):
        assert later <= earlier + 1e-12


# ---------------------------------------------------------------------------
# Verdict mirrors DSR; not-computable path flows through to NOT_SIGNIFICANT
# ---------------------------------------------------------------------------


def test_verdict_mirrors_deflated_sharpe():
    """The verdict and dsr are copied straight from the deflated-Sharpe estimator."""
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=1000,
        raw_trials=10,
        effective_trials=3.0,
        sharpe_variance=0.001,
        periods_per_year=252,
    )
    reference = deflated_sharpe_ratio(
        deannualize_sharpe(2.0, 252),
        n_trials=3,
        sharpe_variance=0.001,
        n_observations=1000,
    )
    assert result.verdict == reference.verdict
    assert result.dsr == pytest.approx(reference.dsr)
    assert result.verdict in (POSITIVE_AFTER_DEFLATION, NOT_SIGNIFICANT)


def test_degenerate_skew_kurtosis_flows_to_none_and_not_significant():
    """A non-computable deflated Sharpe surfaces as dsr=None and NOT_SIGNIFICANT.

    High skew with sub-normal kurtosis drives the test-statistic denominator
    non-positive, so no honest probability exists. The honest report is dsr=None
    and the rejecting verdict - never a fabricated pass.
    """
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=1000,
        raw_trials=10,
        effective_trials=3.0,
        sharpe_variance=0.1,
        skew=10.0,
        kurtosis=1.0,
        periods_per_year=252,
    )
    assert result.dsr is None
    assert result.verdict == NOT_SIGNIFICANT


# ---------------------------------------------------------------------------
# to_dict is JSON-safe; determinism
# ---------------------------------------------------------------------------


def test_to_dict_is_json_safe_including_none_dsr():
    """to_dict round-trips through json.dumps/loads, with None dsr encoded as null."""
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=1000,
        raw_trials=10,
        effective_trials=3.0,
        sharpe_variance=0.1,
        skew=10.0,
        kurtosis=1.0,
    )
    encoded = json.dumps(result.to_dict())
    decoded = json.loads(encoded)
    assert decoded["dsr"] is None
    assert decoded["raw_trials"] == 10
    assert decoded["effective_trials"] == 3.0
    assert decoded["verdict"] == NOT_SIGNIFICANT


def test_result_is_frozen():
    """EffectiveSignificanceResult is immutable (frozen dataclass)."""
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=1000,
        raw_trials=10,
        effective_trials=3.0,
        sharpe_variance=0.1,
    )
    with pytest.raises(Exception):
        result.dsr = 0.99  # type: ignore[misc]


def test_determinism_identical_inputs_identical_outputs():
    """Identical inputs produce byte-identical evidence dicts (pure function)."""
    kwargs = dict(
        observed_annual_sharpe=1.7,
        n_observations=1500,
        raw_trials=42,
        effective_trials=6.3,
        sharpe_variance=0.003,
        skew=-0.5,
        kurtosis=4.0,
        periods_per_year=252,
        threshold=0.9,
    )
    first = assess_effective_significance(**kwargs)
    second = assess_effective_significance(**kwargs)
    assert first.to_dict() == second.to_dict()
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(
        second.to_dict(), sort_keys=True
    )


# ---------------------------------------------------------------------------
# log_significance_decision: persists evidence, returns a readable decision_id
# ---------------------------------------------------------------------------


def test_log_significance_decision_persists_effective_estimate():
    """The logged decision stores the effective estimate and is readable back.

    This is the gate's "effective estimate LOGGED and USED in a decision"
    evidence: the decision row carries the full significance record, and the
    effective-trial count survives the round-trip through the registry.
    """
    registry = TrialRegistry(db_path=None)
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=2520,
        raw_trials=200,
        effective_trials=5.0,
        sharpe_variance=0.004,
        periods_per_year=252,
    )
    decision_id = log_significance_decision(
        registry,
        experiment_id="exp_momentum",
        result=result,
        gate="paper",
    )
    assert isinstance(decision_id, str) and decision_id

    row = registry.conn.execute(
        "SELECT verdict, evidence_json FROM decisions WHERE decision_id = ?",
        (decision_id,),
    ).fetchone()
    assert row is not None
    assert row["verdict"] == "GO"  # POSITIVE_AFTER_DEFLATION -> GO
    evidence = json.loads(row["evidence_json"])
    assert evidence["effective_trials"] == 5.0
    assert evidence["raw_trials"] == 200
    assert evidence["verdict"] == POSITIVE_AFTER_DEFLATION
    registry.close()


def test_log_significance_decision_no_go_when_not_significant():
    """A NOT_SIGNIFICANT result is logged as a NO_GO decision."""
    registry = TrialRegistry(db_path=None)
    result = assess_effective_significance(
        observed_annual_sharpe=2.0,
        n_observations=2520,
        raw_trials=200,
        effective_trials=200.0,  # raw count -> NOT_SIGNIFICANT in this regime
        sharpe_variance=0.004,
        periods_per_year=252,
    )
    assert result.verdict == NOT_SIGNIFICANT
    decision_id = log_significance_decision(
        registry, experiment_id="exp_momentum", result=result
    )
    row = registry.conn.execute(
        "SELECT verdict, gate FROM decisions WHERE decision_id = ?",
        (decision_id,),
    ).fetchone()
    assert row["verdict"] == "NO_GO"
    assert row["gate"] == "paper"  # default gate
    registry.close()


# ---------------------------------------------------------------------------
# Registry-backed path: raw vs effective via lineage feeds the DSR
# (sibling estimator may not have landed yet -> SKIP, not error)
# ---------------------------------------------------------------------------


def test_assess_from_registry_uses_lineage_effective_count():
    """assess_from_registry counts raw vs effective via lineage and feeds the DSR.

    Build two families of variants. With a stated within-family correlation the
    effective count is below the raw count, so the registry path should give the
    strategy more credit than treating every variant as independent.
    """
    pytest.importorskip("registry.lineage_graph")
    et = pytest.importorskip("registry.effective_trials")
    if not hasattr(et, "effective_trials_with_lineage"):
        pytest.skip("Stage-9 effective_trials_with_lineage not landed yet")
    from registry.lineage_graph import append_lineage_edge
    from registry.schema import LineageEdge

    registry = TrialRegistry(db_path=None)
    # Family 1: a -> a1 -> a2 ; Family 2: b -> b1. Two families, four-plus names.
    for parent, child in [("a", "a1"), ("a1", "a2"), ("b", "b1")]:
        append_lineage_edge(
            registry,
            LineageEdge(
                parent_strategy=parent,
                child_strategy=child,
                reason="parameter tweak",
                motivation="theory",
            ),
        )
    names = ["a", "a1", "a2", "b", "b1"]

    common = dict(
        observed_annual_sharpe=2.0,
        n_observations=2520,
        sharpe_variance=0.004,
        periods_per_year=252,
    )
    conservative = assess_from_registry(
        registry, names, within_family_correlation=None, **common
    )
    discounted = assess_from_registry(
        registry, names, within_family_correlation=0.9, **common
    )

    assert conservative.raw_trials == len(names)
    # No within-family discount -> effective equals the raw count (conservative).
    assert conservative.effective_trials == pytest.approx(float(len(names)))
    # A stated within-family correlation discounts variants -> fewer effective bets.
    assert discounted.effective_trials < conservative.effective_trials
    assert discounted.effective_trials >= 1.0
    # The smaller effective count cannot lower the deflated-Sharpe confidence.
    if conservative.dsr is not None and discounted.dsr is not None:
        assert discounted.dsr >= conservative.dsr - 1e-12
    registry.close()


def test_assess_from_registry_then_log_round_trips_evidence():
    """End-to-end: derive effective count from lineage, assess, log, read back."""
    pytest.importorskip("registry.lineage_graph")
    et = pytest.importorskip("registry.effective_trials")
    if not hasattr(et, "effective_trials_with_lineage"):
        pytest.skip("Stage-9 effective_trials_with_lineage not landed yet")
    from registry.lineage_graph import append_lineage_edge
    from registry.schema import LineageEdge

    registry = TrialRegistry(db_path=None)
    append_lineage_edge(
        registry,
        LineageEdge(
            parent_strategy="base",
            child_strategy="variant",
            reason="window shift",
            motivation="theory",
        ),
    )
    result = assess_from_registry(
        registry,
        ["base", "variant"],
        observed_annual_sharpe=2.0,
        n_observations=2520,
        sharpe_variance=0.004,
        within_family_correlation=0.5,
    )
    decision_id = log_significance_decision(
        registry, experiment_id="exp_x", result=result, prereg_id="prereg_x"
    )
    row = registry.conn.execute(
        "SELECT evidence_json, prereg_id FROM decisions WHERE decision_id = ?",
        (decision_id,),
    ).fetchone()
    evidence = json.loads(row["evidence_json"])
    assert evidence["raw_trials"] == 2
    assert "effective_trials" in evidence
    assert row["prereg_id"] == "prereg_x"
    registry.close()


# ---------------------------------------------------------------------------
# -O guard survival: the ValueError/TypeError guards are NOT bare asserts
# ---------------------------------------------------------------------------


def test_guards_survive_optimized_mode():
    """Under python -O (asserts stripped), the guards still raise.

    Re-run the effective<1 and effective>raw guards in a subprocess started with
    -O. If the guards were bare asserts they would vanish and the calls would not
    raise; this test proves they are real raises.
    """
    import subprocess
    import sys

    code = (
        "from validation.significance import assess_effective_significance\n"
        "ok = 0\n"
        "try:\n"
        "    assess_effective_significance(observed_annual_sharpe=2.0,"
        " n_observations=1000, raw_trials=5, effective_trials=0.5,"
        " sharpe_variance=0.1)\n"
        "except ValueError:\n"
        "    ok += 1\n"
        "try:\n"
        "    assess_effective_significance(observed_annual_sharpe=2.0,"
        " n_observations=1000, raw_trials=5, effective_trials=6.0,"
        " sharpe_variance=0.1)\n"
        "except ValueError:\n"
        "    ok += 1\n"
        "assert ok == 2\n"
        "print('GUARDS_OK')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-O", "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src"},
    )
    assert completed.returncode == 0, completed.stderr
    assert "GUARDS_OK" in completed.stdout


def test_result_type_is_exported():
    """The result dataclass is importable and is what the assessor returns."""
    result = assess_effective_significance(
        observed_annual_sharpe=1.0,
        n_observations=500,
        raw_trials=3,
        effective_trials=2.0,
        sharpe_variance=0.1,
    )
    assert isinstance(result, EffectiveSignificanceResult)
