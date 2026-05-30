"""Tests for the typed decision read-back API on the Global Trial Registry.

Plain-English purpose: the reproducibility audit can only re-derive a GO/NO-GO
verdict if it can read the decision row back out of the registry with the stored
evidence intact. These tests cover that read side: fetch one decision by id,
list all decisions oldest-first, narrow the list by each supported filter, and
confirm the stored evidence (a nested dict) and a NULL evidence both round-trip
unchanged. We use an in-memory registry so the tests are deterministic and
offline.

The decisions read-back is the foundation the audit reads; the write side
(``log_decision``) is exercised here only as a regression smoke test to prove
adding the read methods did not disturb it.
"""

from __future__ import annotations

import pytest

from registry.schema import Decision, RegistryError
from registry.trial_registry import TrialRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _registry() -> TrialRegistry:
    """A fresh in-memory registry."""
    return TrialRegistry(db_path=None)


def _decision(
    experiment_id: str = "exp_alpha",
    verdict: str = "GO",
    gate: str = "research",
    *,
    evidence_json=None,
    prereg_id=None,
    created_at: str | None = None,
    decision_id: str | None = None,
    alpha_spent: float = 0.0,
) -> Decision:
    """Build a Decision with a canonical-shaped evidence bundle by default."""
    if evidence_json is None:
        evidence_json = {
            "verdict": "POSITIVE_AFTER_DEFLATION",
            "dsr": 0.91,
            "threshold": 0.5,
            "effective_trials": 12,
            "raw_trials": 30,
            "observed_annual_sharpe": 1.4,
            "nested": {"window": {"start": "2020-01-01", "end": "2021-01-01"}},
        }
    return Decision(
        experiment_id=experiment_id,
        verdict=verdict,
        gate=gate,
        rationale="significance check after deflation",
        decision_id=decision_id,
        prereg_id=prereg_id,
        evidence_json=evidence_json,
        alpha_spent=alpha_spent,
        created_at=created_at,
    )


# ---------------------------------------------------------------------------
# get_decision round-trip
# ---------------------------------------------------------------------------


def test_get_decision_round_trips_nested_evidence():
    reg = _registry()
    dec = _decision()
    decision_id = reg.log_decision(dec)

    fetched = reg.get_decision(decision_id)

    assert fetched.decision_id == decision_id
    assert fetched.experiment_id == "exp_alpha"
    assert fetched.verdict == "GO"
    assert fetched.gate == "research"
    assert fetched.rationale == "significance check after deflation"
    # The nested evidence dict must survive serialization byte-for-shape.
    assert fetched.evidence_json == {
        "verdict": "POSITIVE_AFTER_DEFLATION",
        "dsr": 0.91,
        "threshold": 0.5,
        "effective_trials": 12,
        "raw_trials": 30,
        "observed_annual_sharpe": 1.4,
        "nested": {"window": {"start": "2020-01-01", "end": "2021-01-01"}},
    }
    reg.close()


def test_get_decision_casts_alpha_spent_to_float():
    reg = _registry()
    decision_id = reg.log_decision(_decision(alpha_spent=0.025))

    fetched = reg.get_decision(decision_id)

    assert isinstance(fetched.alpha_spent, float)
    assert fetched.alpha_spent == 0.025
    reg.close()


def test_get_decision_unknown_id_raises_registry_error():
    reg = _registry()
    with pytest.raises(RegistryError):
        reg.get_decision("dec_does_not_exist")
    reg.close()


def test_get_decision_none_evidence_round_trips_as_none():
    reg = _registry()
    decision_id = reg.log_decision(
        _decision(verdict="HOLD", evidence_json={}),
    )
    # Overwrite with an explicit None-evidence decision to confirm NULL handling.
    none_id = reg.log_decision(
        Decision(
            experiment_id="exp_none",
            verdict="NO_GO",
            gate="research",
            rationale="no evidence recorded",
            evidence_json=None,
            created_at="2026-01-02T00:00:00+00:00",
        )
    )

    assert reg.get_decision(decision_id).evidence_json == {}
    assert reg.get_decision(none_id).evidence_json is None
    reg.close()


# ---------------------------------------------------------------------------
# list_decisions ordering + filtering
# ---------------------------------------------------------------------------


def test_list_decisions_empty_registry_returns_empty_list():
    reg = _registry()
    assert reg.list_decisions() == []
    reg.close()


def test_list_decisions_returns_all_oldest_first():
    reg = _registry()
    # Supply explicit, strictly increasing created_at so ordering is deterministic.
    first = reg.log_decision(
        _decision(experiment_id="exp_a", created_at="2026-01-01T00:00:00+00:00")
    )
    second = reg.log_decision(
        _decision(experiment_id="exp_b", created_at="2026-01-02T00:00:00+00:00")
    )
    third = reg.log_decision(
        _decision(experiment_id="exp_c", created_at="2026-01-03T00:00:00+00:00")
    )

    ids = [d.decision_id for d in reg.list_decisions()]
    assert ids == [first, second, third]
    reg.close()


def test_list_decisions_filter_by_experiment_id():
    reg = _registry()
    reg.log_decision(
        _decision(experiment_id="exp_a", created_at="2026-01-01T00:00:00+00:00")
    )
    keep = reg.log_decision(
        _decision(experiment_id="exp_b", created_at="2026-01-02T00:00:00+00:00")
    )

    results = reg.list_decisions(experiment_id="exp_b")
    assert [d.decision_id for d in results] == [keep]
    assert results[0].experiment_id == "exp_b"
    reg.close()


def test_list_decisions_filter_by_verdict():
    reg = _registry()
    go = reg.log_decision(
        _decision(verdict="GO", created_at="2026-01-01T00:00:00+00:00")
    )
    reg.log_decision(
        _decision(verdict="NO_GO", created_at="2026-01-02T00:00:00+00:00")
    )
    reg.log_decision(
        _decision(verdict="HOLD", created_at="2026-01-03T00:00:00+00:00")
    )

    results = reg.list_decisions(verdict="GO")
    assert [d.decision_id for d in results] == [go]
    reg.close()


def test_list_decisions_filter_by_gate():
    reg = _registry()
    reg.log_decision(
        _decision(gate="research", created_at="2026-01-01T00:00:00+00:00")
    )
    paper = reg.log_decision(
        _decision(gate="paper", created_at="2026-01-02T00:00:00+00:00")
    )

    results = reg.list_decisions(gate="paper")
    assert [d.decision_id for d in results] == [paper]
    reg.close()


def test_list_decisions_filter_by_prereg_id():
    reg = _registry()
    reg.log_decision(
        _decision(prereg_id=None, created_at="2026-01-01T00:00:00+00:00")
    )
    linked = reg.log_decision(
        _decision(prereg_id="prereg_xyz", created_at="2026-01-02T00:00:00+00:00")
    )

    results = reg.list_decisions(prereg_id="prereg_xyz")
    assert [d.decision_id for d in results] == [linked]
    assert results[0].prereg_id == "prereg_xyz"
    reg.close()


def test_list_decisions_combined_filters_narrow_further():
    reg = _registry()
    reg.log_decision(
        _decision(
            experiment_id="exp_a",
            verdict="GO",
            created_at="2026-01-01T00:00:00+00:00",
        )
    )
    target = reg.log_decision(
        _decision(
            experiment_id="exp_a",
            verdict="NO_GO",
            created_at="2026-01-02T00:00:00+00:00",
        )
    )
    reg.log_decision(
        _decision(
            experiment_id="exp_b",
            verdict="NO_GO",
            created_at="2026-01-03T00:00:00+00:00",
        )
    )

    results = reg.list_decisions(experiment_id="exp_a", verdict="NO_GO")
    assert [d.decision_id for d in results] == [target]
    reg.close()


def test_list_decisions_unknown_filter_raises_registry_error():
    reg = _registry()
    with pytest.raises(RegistryError):
        reg.list_decisions(strategy_name="oops")
    reg.close()


def test_list_decisions_parses_evidence_json_on_each_row():
    reg = _registry()
    reg.log_decision(
        _decision(experiment_id="exp_a", created_at="2026-01-01T00:00:00+00:00")
    )
    reg.log_decision(
        _decision(experiment_id="exp_b", created_at="2026-01-02T00:00:00+00:00")
    )

    for d in reg.list_decisions():
        # Each row's evidence is reconstructed as a dict, not raw TEXT.
        assert isinstance(d.evidence_json, dict)
        assert d.evidence_json["verdict"] == "POSITIVE_AFTER_DEFLATION"
    reg.close()


# ---------------------------------------------------------------------------
# Regression smoke test: log_decision behavior is unchanged
# ---------------------------------------------------------------------------


def test_log_decision_still_returns_generated_id_and_persists():
    reg = _registry()
    decision_id = reg.log_decision(_decision(created_at="2026-01-01T00:00:00+00:00"))

    # Auto-generated id shape: dec_<YYYYMMDD>_<6 hex>.
    assert decision_id.startswith("dec_20260101_")
    assert len(decision_id.split("_")[-1]) == 6
    # The row is actually present and countable via the new read-back.
    assert len(reg.list_decisions()) == 1
    assert reg.get_decision(decision_id).decision_id == decision_id
    reg.close()


def test_log_decision_respects_caller_supplied_decision_id():
    reg = _registry()
    decision_id = reg.log_decision(
        _decision(decision_id="dec_custom_001", created_at="2026-01-01T00:00:00+00:00")
    )
    assert decision_id == "dec_custom_001"
    assert reg.get_decision("dec_custom_001").experiment_id == "exp_alpha"
    reg.close()
