"""Fail-closed guard tests (charter section 4.3).

Proves the platform's hardest rule: experiments cannot run off the books.
- Entering the guard with no matching OPEN pre-registration raises
  UnregisteredExperimentError.
- With a valid pre-registration, a clean run writes a trial row and consumes
  the pre-registration.
- A body that raises still logs the attempt (a trial row exists with no result)
  and leaves the pre-registration open.

Stdlib-only; uses an in-memory SQLite registry.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from registry.guard import registered_experiment
from registry.schema import (
    PreRegistration,
    TrialKind,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry


@dataclass
class FakeRunMetadata:
    """Duck-typed stand-in for src/core RunMetadata (charter section 3)."""

    experiment_id: str
    data_source: str
    data_hash: str
    code_version: str
    seed: int
    config_hash: str
    code_dirty: bool = False
    created_at: str = "2026-05-29T00:00:00+00:00"
    strategy_name: str = "macd_rsi"


def _make_metadata(experiment_id: str = "exp_20260529_macd_rsi_a1b2c3d4") -> FakeRunMetadata:
    return FakeRunMetadata(
        experiment_id=experiment_id,
        data_source="yahoo",
        data_hash="a" * 64,
        code_version="deadbeef",
        seed=7,
        config_hash="0123456789ab",
    )


def _make_prereg(experiment_id: str = "exp_20260529_macd_rsi_a1b2c3d4") -> PreRegistration:
    return PreRegistration(
        experiment_id=experiment_id,
        candidate_desc="MACD+RSI long-only on liquid US equities",
        metric="dsr_adjusted_sharpe",
        threshold_json={"dsr_adjusted_sharpe": 0.5},
    )


def test_guard_without_prereg_raises_unregistered():
    """No matching OPEN pre-registration -> UnregisteredExperimentError on entry."""
    reg = TrialRegistry()
    md = _make_metadata()
    with pytest.raises(UnregisteredExperimentError):
        with registered_experiment(reg, "prereg_does_not_exist", md):
            pass
    # Nothing was logged because entry itself failed.
    assert reg.count_trials() == 0


def test_guard_clean_run_writes_trial_and_consumes_prereg():
    """A clean run writes one trial and flips the pre-registration to consumed."""
    reg = TrialRegistry()
    prereg_id = reg.create_preregistration(_make_prereg())
    md = _make_metadata()

    with registered_experiment(reg, prereg_id, md, kind=TrialKind.BACKTEST) as ctx:
        ctx.record_result({"dsr_adjusted_sharpe": 0.9})

    # A trial row was written, carrying the recorded result and provenance.
    trials = reg.list_trials(experiment_id=md.experiment_id)
    assert len(trials) == 1
    trial = trials[0]
    assert trial.prereg_id == prereg_id
    assert trial.result_json == {"dsr_adjusted_sharpe": 0.9}
    assert trial.data_source == "yahoo"
    assert ctx.trial_id == trial.trial_id

    # The pre-registration is now consumed and linked to that trial.
    prereg = reg.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id


def test_guard_consumed_prereg_cannot_be_reused():
    """Once consumed, the same pre-registration cannot be entered again."""
    reg = TrialRegistry()
    prereg_id = reg.create_preregistration(_make_prereg())
    md = _make_metadata()
    with registered_experiment(reg, prereg_id, md) as ctx:
        ctx.record_result({"ok": True})
    with pytest.raises(UnregisteredExperimentError):
        with registered_experiment(reg, prereg_id, md):
            pass


def test_guard_body_raises_logs_attempt_no_result():
    """A failing body still logs the attempt with no result; prereg stays open."""
    reg = TrialRegistry()
    prereg_id = reg.create_preregistration(_make_prereg())
    md = _make_metadata()

    class Boom(RuntimeError):
        pass

    with pytest.raises(Boom):
        with registered_experiment(reg, prereg_id, md) as ctx:
            ctx.record_result({"never": "persisted"})
            raise Boom("backtest blew up")

    # The attempt is on the books: one trial row, but with NO result recorded.
    trials = reg.list_trials(experiment_id=md.experiment_id)
    assert len(trials) == 1
    assert trials[0].result_json is None
    assert "FAILED" in (trials[0].notes or "")

    # The pre-registration was NOT consumed (the run did not legitimately finish).
    prereg = reg.get_preregistration(prereg_id)
    assert prereg.status == "open"


def test_guard_missing_metadata_field_raises():
    """run_metadata missing a mandatory field is rejected (fail closed)."""
    reg = TrialRegistry()
    prereg_id = reg.create_preregistration(_make_prereg())
    md = _make_metadata()
    md.config_hash = ""  # blank out a mandatory field

    with pytest.raises(Exception) as excinfo:
        with registered_experiment(reg, prereg_id, md):
            pass
    # It is a RegistryError (base) about run_metadata.
    assert "run_metadata" in str(excinfo.value)
    # Nothing logged; prereg untouched.
    assert reg.count_trials() == 0
    assert reg.get_preregistration(prereg_id).status == "open"
