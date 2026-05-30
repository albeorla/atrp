"""Tests for the kill switch (Builder A): the platform's emergency brake.

What these tests defend, in plain English:

  * The brake's whole job is deciding, per order, what is allowed RIGHT NOW. The
    load-bearing distinction is opening/increasing risk versus REDUCING risk:
    under the milder brake states you may always cut risk but you may not put on
    new risk; the most severe state blocks everything.

  * The five intervention states form an escalation ladder; ACTIVE is normal.
    Each state allows/denies new and risk-reducing orders exactly as charter-fixed.

  * Every transition is recorded (from/to/reason) so the operator can audit when
    and why the brake was pulled, and the snapshot is JSON-safe and deterministic.

  * Guards RAISE (ValueError) on an empty reason or unknown input and SURVIVE
    ``python -O`` (no bare asserts in the module under test).

All logic is plain Python: deterministic, offline, no network.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from risk.kill_switch import (
    INTERVENTION_LADDER,
    KillSwitch,
    KillSwitchState,
)


# ---------------------------------------------------------------------------
# 1) DEFAULT: ACTIVE allows new AND reducing
# ---------------------------------------------------------------------------


def test_default_state_is_active_and_allows_new_and_reducing():
    """A fresh controller is ACTIVE: both new and risk-reducing orders flow."""
    ks = KillSwitch()
    assert ks.state is KillSwitchState.ACTIVE
    assert ks.allows_new_order("alpha") is True
    assert ks.allows_reducing_order("alpha") is True
    # No brake-side obligations in normal operation.
    assert ks.requires_cancel_open() is False
    assert ks.requires_flatten() is False
    assert ks.is_platform_disabled() is False
    assert ks.is_strategy_disabled("alpha") is False
    # Nothing has happened yet, so the audit trail is empty.
    assert ks.transitions() == []


# ---------------------------------------------------------------------------
# 2) STOP_NEW_ORDERS: blocks new, allows reducing
# ---------------------------------------------------------------------------


def test_stop_new_orders_blocks_new_but_allows_reducing():
    """Brake level 1: no new risk, but you may still cut risk."""
    ks = KillSwitch()
    ks.stop_new_orders("volatility spike")
    assert ks.state is KillSwitchState.STOP_NEW_ORDERS
    assert ks.allows_new_order("alpha") is False
    assert ks.allows_reducing_order("alpha") is True
    # Not yet at the cancel/flatten rungs.
    assert ks.requires_cancel_open() is False
    assert ks.requires_flatten() is False


# ---------------------------------------------------------------------------
# 3) CANCEL_OPEN: blocks new, allows reducing, requires cancel
# ---------------------------------------------------------------------------


def test_cancel_open_blocks_new_allows_reducing_requires_cancel():
    """Brake level 2: also cancel resting orders; reducing still allowed."""
    ks = KillSwitch()
    ks.cancel_open("operator pulled cancel-open")
    assert ks.state is KillSwitchState.CANCEL_OPEN
    assert ks.allows_new_order("alpha") is False
    assert ks.allows_reducing_order("alpha") is True
    assert ks.requires_cancel_open() is True
    # Cancelling resting orders does not yet force a full flatten.
    assert ks.requires_flatten() is False


# ---------------------------------------------------------------------------
# 4) FLATTEN: blocks new, allows reducing, requires flatten AND cancel
# ---------------------------------------------------------------------------


def test_flatten_blocks_new_allows_reducing_requires_flatten_and_cancel():
    """Brake level 3: close all positions; cancelling resting orders is subsumed."""
    ks = KillSwitch()
    ks.flatten("drawdown breach -- get to cash")
    assert ks.state is KillSwitchState.FLATTEN
    assert ks.allows_new_order("alpha") is False
    # You may still send the risk-reducing orders that actually flatten.
    assert ks.allows_reducing_order("alpha") is True
    assert ks.requires_flatten() is True
    # FLATTEN is more severe than CANCEL_OPEN, so it also requires cancelling.
    assert ks.requires_cancel_open() is True


# ---------------------------------------------------------------------------
# 5) DISABLE_STRATEGY: blocks ONLY the named strategy; others operate
# ---------------------------------------------------------------------------


def test_disable_strategy_blocks_only_that_strategy():
    """One strategy is fully off (new AND reducing); other strategies stay live."""
    ks = KillSwitch()
    ks.disable_strategy("alpha", "alpha misbehaving")
    assert ks.state is KillSwitchState.DISABLE_STRATEGY
    assert ks.is_strategy_disabled("alpha") is True

    # The disabled strategy is off for BOTH new and risk-reducing orders.
    assert ks.allows_new_order("alpha") is False
    assert ks.allows_reducing_order("alpha") is False

    # A different strategy is unaffected: the platform itself is not ACTIVE, so
    # new orders for "beta" are blocked, but cutting risk for "beta" is allowed.
    assert ks.is_strategy_disabled("beta") is False
    assert ks.allows_reducing_order("beta") is True


def test_disable_strategy_can_disable_several_independently():
    """Disabling multiple strategies switches off each one, leaving the rest live."""
    ks = KillSwitch()
    ks.disable_strategy("alpha", "alpha misbehaving")
    ks.disable_strategy("gamma", "gamma misbehaving")
    assert ks.is_strategy_disabled("alpha") is True
    assert ks.is_strategy_disabled("gamma") is True
    assert ks.is_strategy_disabled("beta") is False
    # beta can still cut risk; alpha and gamma cannot.
    assert ks.allows_reducing_order("beta") is True
    assert ks.allows_reducing_order("alpha") is False
    assert ks.allows_reducing_order("gamma") is False


# ---------------------------------------------------------------------------
# 6) DISABLE_PLATFORM: blocks EVERYTHING; most severe
# ---------------------------------------------------------------------------


def test_disable_platform_blocks_everything_for_all_strategies():
    """The most severe state: every order, new or reducing, is blocked everywhere."""
    ks = KillSwitch()
    ks.disable_platform("hard kill")
    assert ks.state is KillSwitchState.DISABLE_PLATFORM
    assert ks.is_platform_disabled() is True
    for strat in ("alpha", "beta", "gamma"):
        assert ks.allows_new_order(strat) is False
        # Even risk-reducing orders are blocked when the platform is fully off.
        assert ks.allows_reducing_order(strat) is False


def test_disable_platform_is_most_severe_in_the_ladder():
    """DISABLE_PLATFORM sits at the top of the escalation ladder."""
    assert INTERVENTION_LADDER[-1] is KillSwitchState.DISABLE_PLATFORM
    # ACTIVE is normal operation, not part of the intervention ladder.
    assert KillSwitchState.ACTIVE not in INTERVENTION_LADDER
    # The five charter-fixed intervention states, none of them ACTIVE.
    assert len(INTERVENTION_LADDER) == 5


# ---------------------------------------------------------------------------
# 7) RESET: back to ACTIVE, clears disabled strategies
# ---------------------------------------------------------------------------


def test_reset_returns_to_active_and_clears_disabled_strategies():
    """Reset lifts the brake: ACTIVE again, all per-strategy disables cleared."""
    ks = KillSwitch()
    ks.disable_strategy("alpha", "alpha misbehaving")
    ks.disable_platform("escalated to hard kill")
    ks.reset("incident resolved")
    assert ks.state is KillSwitchState.ACTIVE
    assert ks.is_strategy_disabled("alpha") is False
    # Fully back to normal: new and reducing orders flow for every strategy.
    assert ks.allows_new_order("alpha") is True
    assert ks.allows_reducing_order("alpha") is True
    assert ks.is_platform_disabled() is False


def test_platform_brake_will_not_silently_de_escalate():
    """A platform brake can only be RAISED; lowering it requires an explicit reset.

    This stops a milder follow-up action from quietly lifting an emergency stop.
    Escalation (equal-or-more-severe) is allowed; any move to a less-severe platform
    state raises ValueError and leaves the state unchanged; reset() is the one
    sanctioned way back to ACTIVE.
    """
    ks = KillSwitch()
    ks.flatten("escalate to flatten")
    # De-escalating to a milder brake is refused, and the state does not change.
    for lower in (lambda: ks.stop_new_orders("oops"), lambda: ks.cancel_open("oops")):
        with pytest.raises(ValueError):
            lower()
    assert ks.platform_state is KillSwitchState.FLATTEN
    # Re-applying the same level and escalating further are both allowed.
    ks.flatten("re-affirm")
    ks.disable_platform("hard kill")
    assert ks.platform_state is KillSwitchState.DISABLE_PLATFORM
    # DISABLE_PLATFORM cannot be lowered by a milder call either; only reset() lifts it.
    with pytest.raises(ValueError):
        ks.flatten("try to downgrade the hard kill")
    assert ks.is_platform_disabled() is True
    ks.reset("incident resolved")
    assert ks.state is KillSwitchState.ACTIVE


def test_disable_strategy_does_not_lift_an_engaged_platform_brake():
    """Disabling a strategy is orthogonal: it never lowers the platform brake.

    A per-strategy switch must not become a side door that lifts an emergency stop
    (the old bug where disable_strategy overwrote the platform state). After a hard
    platform kill, disabling some strategy leaves the platform OFF for everyone.
    """
    ks = KillSwitch()
    ks.disable_platform("hard kill")
    ks.disable_strategy("zzz", "also flag this one")
    assert ks.is_platform_disabled() is True
    # A different, non-disabled strategy is still fully blocked (platform is off).
    assert ks.allows_new_order("other") is False
    assert ks.allows_reducing_order("other") is False


# ---------------------------------------------------------------------------
# 8) AUDIT TRAIL: every transition recorded with from/to/reason
# ---------------------------------------------------------------------------


def test_every_transition_is_recorded_with_from_to_reason():
    """Each brake pull is logged: from-state, to-state, and the operator's reason."""
    ks = KillSwitch()
    ks.stop_new_orders("vol spike")
    ks.cancel_open("escalate")
    ks.flatten("get to cash")
    ks.reset("all clear")

    log = ks.transitions()
    assert len(log) == 4
    assert log[0] == {
        "from_state": "active",
        "to_state": "stop_new_orders",
        "reason": "vol spike",
    }
    assert log[1] == {
        "from_state": "stop_new_orders",
        "to_state": "cancel_open",
        "reason": "escalate",
    }
    assert log[2] == {
        "from_state": "cancel_open",
        "to_state": "flatten",
        "reason": "get to cash",
    }
    assert log[3] == {
        "from_state": "flatten",
        "to_state": "active",
        "reason": "all clear",
    }


def test_transitions_returns_a_defensive_copy():
    """Mutating the returned log cannot corrupt the controller's own history."""
    ks = KillSwitch()
    ks.stop_new_orders("vol spike")
    log = ks.transitions()
    log.append({"from_state": "x", "to_state": "y", "reason": "injected"})
    log[0]["reason"] = "tampered"
    # The controller's real history is unchanged.
    fresh = ks.transitions()
    assert len(fresh) == 1
    assert fresh[0]["reason"] == "vol spike"


def test_reason_is_stripped_in_the_audit_trail():
    """Surrounding whitespace on the reason is trimmed before logging."""
    ks = KillSwitch()
    ks.stop_new_orders("  padded reason  ")
    assert ks.transitions()[0]["reason"] == "padded reason"


# ---------------------------------------------------------------------------
# 9) GUARDS RAISE on empty reason / unknown input
# ---------------------------------------------------------------------------


def test_empty_reason_raises_on_every_transition():
    """A blank reason is rejected so the audit trail can never be reasonless."""
    ks = KillSwitch()
    for call in (
        lambda: ks.stop_new_orders(""),
        lambda: ks.cancel_open("   "),
        lambda: ks.flatten(""),
        lambda: ks.disable_platform("\t"),
        lambda: ks.reset(""),
    ):
        with pytest.raises(ValueError):
            call()


def test_disable_strategy_rejects_empty_name_or_reason():
    """An empty strategy name or reason is rejected (ValueError)."""
    ks = KillSwitch()
    with pytest.raises(ValueError):
        ks.disable_strategy("", "some reason")
    with pytest.raises(ValueError):
        ks.disable_strategy("   ", "some reason")
    with pytest.raises(ValueError):
        ks.disable_strategy("alpha", "")
    # And a rejected call leaves the controller untouched.
    assert ks.state is KillSwitchState.ACTIVE
    assert ks.transitions() == []


def test_unknown_state_value_round_trips_via_enum():
    """A bogus state value is not a valid KillSwitchState (unknown states raise)."""
    with pytest.raises(ValueError):
        KillSwitchState("not_a_real_state")


# ---------------------------------------------------------------------------
# 10) to_dict is JSON-safe and deterministic
# ---------------------------------------------------------------------------


def test_to_dict_is_json_safe_and_sorts_disabled_strategies():
    """The snapshot serializes cleanly and lists disabled strategies sorted."""
    ks = KillSwitch()
    # Insert out of alphabetical order to prove the snapshot sorts them.
    ks.disable_strategy("zeta", "zeta off")
    ks.disable_strategy("alpha", "alpha off")
    payload = ks.to_dict()

    # JSON round-trips without error (everything is a str/list/dict of strs).
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["state"] == "disable_strategy"
    assert decoded["disabled_strategies"] == ["alpha", "zeta"]
    assert len(decoded["transitions"]) == 2
    assert decoded["transitions"][0]["to_state"] == "disable_strategy"


def test_to_dict_is_deterministic_for_identical_history():
    """Identical sequences of brake actions produce byte-identical snapshots."""
    def build() -> KillSwitch:
        ks = KillSwitch()
        ks.disable_strategy("beta", "beta off")
        ks.disable_strategy("alpha", "alpha off")
        ks.cancel_open("escalate")
        return ks

    one = json.dumps(build().to_dict(), sort_keys=True)
    two = json.dumps(build().to_dict(), sort_keys=True)
    assert one == two


# ---------------------------------------------------------------------------
# 11) GUARDS SURVIVE python -O (no bare asserts strip out)
# ---------------------------------------------------------------------------


def test_guards_survive_python_dash_O():
    """Under ``python -O`` the empty-reason guard still RAISES (it is not an assert).

    Asserts are stripped by ``-O``; the kill switch uses real ``raise`` so the
    discipline guard must still fire when optimizations are on.
    """
    code = (
        "from risk.kill_switch import KillSwitch\n"
        "ks = KillSwitch()\n"
        "try:\n"
        "    ks.stop_new_orders('')\n"
        "except ValueError:\n"
        "    print('RAISED')\n"
        "else:\n"
        "    print('NO_RAISE')\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        env={"PYTHONPATH": str(repo_root / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "RAISED", proc.stdout + proc.stderr
