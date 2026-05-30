"""Write-door integrity guards for the Global Trial Registry (Stage SC1).

Plain-English purpose: the registry is the platform's source-of-truth logbook,
so its three write-doors must never record a malformed or forbidden row. These
tests prove that:
- ``register_trial`` rejects any kind that is not an exact TrialKind value and
  accepts both the enum member and the exact lowercase string.
- ``log_decision`` stores only the canonical uppercase verdicts (no trimming or
  casing) and only at the research/paper gates, refusing the two real-money
  gates by name; a rejected write leaves NO row.
- ``create_preregistration`` applies the same gate guard and likewise leaves NO
  row when it refuses.

Every test is non-vacuous: removing the guard under test makes the test fail.
Stdlib-only; uses an in-memory SQLite registry like the other registry tests.
"""

from __future__ import annotations

import pytest

from registry.schema import (
    Decision,
    PreRegistration,
    RegistryError,
    TrialKind,
    TrialRecord,
)
from registry.trial_registry import TrialRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _registry() -> TrialRegistry:
    """A fresh in-memory registry."""
    return TrialRegistry(db_path=None)


def _trial(kind, experiment_id: str = "exp_alpha") -> TrialRecord:
    """A valid trial record except for the caller-chosen ``kind``."""
    return TrialRecord(
        experiment_id=experiment_id,
        kind=kind,
        strategy_name="macd_rsi",
        data_source="yahoo",
        data_hash="a" * 64,
        code_version="deadbeef",
        seed=0,  # seed=0 is a valid seed, not "missing"
        config_hash="0123456789ab",
    )


def _decision(verdict: str = "GO", gate: str = "research") -> Decision:
    """A decision with caller-chosen verdict/gate; everything else valid."""
    return Decision(
        experiment_id="exp_alpha",
        verdict=verdict,
        gate=gate,
        rationale="write-door guard test",
    )


def _prereg(gate: str = "research") -> PreRegistration:
    """A complete pre-registration with caller-chosen ``gate``."""
    return PreRegistration(
        experiment_id="exp_alpha",
        candidate_desc="MACD+RSI long-only on liquid US equities",
        metric="dsr_adjusted_sharpe",
        threshold_json={"dsr_adjusted_sharpe": 0.5},
        gate=gate,
    )


def _count(reg: TrialRegistry, table: str) -> int:
    """Raw row count of a registry table."""
    return int(reg.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])


# ---------------------------------------------------------------------------
# register_trial kind guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_kind", ["bogus", "stable", "Backtest", ""])
def test_register_trial_rejects_bad_kind(bad_kind):
    """An unknown name, wrong case, or empty kind is rejected and writes no row."""
    reg = _registry()
    with pytest.raises(RegistryError) as excinfo:
        reg.register_trial(_trial(bad_kind))
    # Message names the bad kind so the writer can see what was wrong.
    assert repr(bad_kind) in str(excinfo.value)
    assert _count(reg, "trials") == 0
    reg.close()


def test_register_trial_accepts_enum_member_and_stores_value():
    """A TrialKind member is accepted and stored as its .value."""
    reg = _registry()
    trial_id = reg.register_trial(_trial(TrialKind.BACKTEST))
    assert reg.get_trial(trial_id).kind == "backtest"
    assert _count(reg, "trials") == 1
    reg.close()


def test_register_trial_accepts_exact_lowercase_string():
    """The exact lowercase value string 'backtest' is accepted and stored."""
    reg = _registry()
    trial_id = reg.register_trial(_trial("backtest"))
    assert reg.get_trial(trial_id).kind == "backtest"
    assert _count(reg, "trials") == 1
    reg.close()


def test_register_trial_kind_guard_does_not_break_seed_zero():
    """seed=0 stays a valid seed; the kind guard does not regress that rule."""
    reg = _registry()
    trial_id = reg.register_trial(_trial(TrialKind.SEARCH))
    assert reg.get_trial(trial_id).seed == 0
    reg.close()


# ---------------------------------------------------------------------------
# log_decision verdict guard (exact canonical match, no normalization)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_verdict", ["go", "Go", " GO ", "PASS", "YES", ""])
def test_log_decision_rejects_noncanonical_verdict(bad_verdict):
    """Lowercase, mixed-case, whitespace-padded, aliases, and empty are rejected."""
    reg = _registry()
    with pytest.raises(RegistryError):
        reg.log_decision(_decision(verdict=bad_verdict))
    assert _count(reg, "decisions") == 0
    reg.close()


@pytest.mark.parametrize("good_verdict", ["GO", "NO_GO", "HOLD"])
@pytest.mark.parametrize("gate", ["research", "paper"])
def test_log_decision_accepts_canonical_verdict_at_allowed_gate(good_verdict, gate):
    """Canonical verdicts at research/paper succeed and persist byte-identically."""
    reg = _registry()
    decision_id = reg.log_decision(_decision(verdict=good_verdict, gate=gate))
    fetched = reg.get_decision(decision_id)
    assert fetched.verdict == good_verdict
    assert fetched.gate == gate
    assert _count(reg, "decisions") == 1
    reg.close()


# ---------------------------------------------------------------------------
# log_decision gate guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("forbidden_gate", ["small_live", "scale"])
def test_log_decision_refuses_real_money_gate(forbidden_gate):
    """Real-money gates are refused with a research-only message and write no row."""
    reg = _registry()
    with pytest.raises(RegistryError) as excinfo:
        reg.log_decision(_decision(gate=forbidden_gate))
    msg = str(excinfo.value).lower()
    # The refusal explicitly ties to the research-only / real-money-disabled build.
    assert "research-only" in msg
    assert "real money" in msg
    assert _count(reg, "decisions") == 0
    reg.close()


def test_log_decision_rejects_unknown_gate():
    """An unrecognized gate name raises an unknown-gate error and writes no row."""
    reg = _registry()
    with pytest.raises(RegistryError) as excinfo:
        reg.log_decision(_decision(gate="foo"))
    assert "unknown gate" in str(excinfo.value).lower()
    assert _count(reg, "decisions") == 0
    reg.close()


# ---------------------------------------------------------------------------
# create_preregistration gate guard (same as log_decision)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("forbidden_gate", ["small_live", "scale"])
def test_create_preregistration_refuses_real_money_gate(forbidden_gate):
    """Real-money gates are refused for pre-registrations too; no row is written."""
    reg = _registry()
    with pytest.raises(RegistryError) as excinfo:
        reg.create_preregistration(_prereg(gate=forbidden_gate))
    msg = str(excinfo.value).lower()
    assert "research-only" in msg
    assert "real money" in msg
    assert _count(reg, "pre_registrations") == 0
    reg.close()


def test_create_preregistration_rejects_unknown_gate():
    """An unrecognized gate name raises an unknown-gate error and writes no row."""
    reg = _registry()
    with pytest.raises(RegistryError) as excinfo:
        reg.create_preregistration(_prereg(gate="foo"))
    assert "unknown gate" in str(excinfo.value).lower()
    assert _count(reg, "pre_registrations") == 0
    reg.close()


@pytest.mark.parametrize("gate", ["research", "paper"])
def test_create_preregistration_accepts_allowed_gate(gate):
    """research and paper gates succeed for pre-registrations and persist a row."""
    reg = _registry()
    prereg_id = reg.create_preregistration(_prereg(gate=gate))
    assert reg.get_preregistration(prereg_id).gate == gate
    assert _count(reg, "pre_registrations") == 1
    reg.close()
