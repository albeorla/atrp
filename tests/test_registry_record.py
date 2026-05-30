"""register_trial mandatory-field tests (charter section 4.1).

Proves that the registry rejects a trial missing any of the five mandatory
non-null provenance fields (data_source, data_hash, code_version, seed,
config_hash) and accepts a complete one. Stdlib-only; in-memory SQLite.
"""

from __future__ import annotations

import pytest

from registry.schema import RegistryError, TrialKind, TrialRecord
from registry.trial_registry import TrialRegistry

MANDATORY = ("data_source", "data_hash", "code_version", "seed", "config_hash")


def _complete_record(**overrides) -> TrialRecord:
    base = dict(
        experiment_id="exp_20260529_sma_cross_0a1b2c3d",
        kind=TrialKind.BACKTEST,
        strategy_name="sma_cross",
        data_source="yahoo",
        data_hash="f" * 64,
        code_version="cafebabe",
        seed=42,
        config_hash="0011223344ff",
    )
    base.update(overrides)
    return TrialRecord(**base)


def test_register_trial_accepts_complete_record():
    """A record with all five provenance fields inserts and returns a trial id."""
    reg = TrialRegistry()
    trial_id = reg.register_trial(_complete_record())
    assert isinstance(trial_id, str) and trial_id
    assert reg.count_trials() == 1
    fetched = reg.get_trial(trial_id)
    assert fetched.data_source == "yahoo"
    assert fetched.seed == 42
    assert fetched.config_hash == "0011223344ff"
    assert fetched.kind == TrialKind.BACKTEST.value


@pytest.mark.parametrize("field", MANDATORY)
def test_register_trial_rejects_missing_field(field):
    """Setting any mandatory field to None is rejected at write time."""
    reg = TrialRegistry()
    record = _complete_record(**{field: None})
    with pytest.raises(RegistryError) as excinfo:
        reg.register_trial(record)
    assert field in str(excinfo.value)
    assert reg.count_trials() == 0


@pytest.mark.parametrize("field", ("data_source", "data_hash", "code_version", "config_hash"))
def test_register_trial_rejects_blank_text_field(field):
    """An empty/whitespace text provenance field counts as missing."""
    reg = TrialRegistry()
    record = _complete_record(**{field: "   "})
    with pytest.raises(RegistryError):
        reg.register_trial(record)
    assert reg.count_trials() == 0


def test_register_trial_accepts_seed_zero():
    """seed == 0 is a valid seed, not 'missing'."""
    reg = TrialRegistry()
    trial_id = reg.register_trial(_complete_record(seed=0))
    assert reg.get_trial(trial_id).seed == 0
