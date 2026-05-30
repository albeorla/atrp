"""Kill switch: the platform's emergency brake.

Plain-English purpose: this is the single big red button the operator pulls when
something goes wrong. In normal operation the platform is ACTIVE and orders flow.
When the operator escalates, the kill switch chokes off trading -- from "stop
sending NEW orders" all the way up to "shut the whole platform down." The
pre-trade risk gate asks this controller, on every single order, whether that
order is allowed right now, so the brake is enforced before any order can reach a
broker.

Two INDEPENDENT controls live here:

  1. A platform-level brake with four escalating levels (least to most severe):
       STOP_NEW_ORDERS -- stop opening/increasing positions; you may still cut risk.
       CANCEL_OPEN     -- the above, and resting (working) orders must be cancelled.
       FLATTEN         -- the above, and all positions must be closed out to zero.
       DISABLE_PLATFORM-- the whole platform is off; every order from every strategy
                          is blocked, even risk-reducing ones.
     ACTIVE is normal operation (the baseline), below all of these.

  2. A per-strategy switch (DISABLE_STRATEGY): one named strategy is turned fully
     off (new AND risk-reducing) while EVERY OTHER strategy keeps operating exactly
     as the platform-level state allows. Disabling one strategy is surgical -- it
     does NOT pause the rest of the platform. This is what makes DISABLE_STRATEGY
     different from STOP_NEW_ORDERS (which pauses everyone): kill one misbehaving
     strategy and let the others run.

The load-bearing distinction is OPENING/increasing risk versus REDUCING risk:
under the platform brake levels you may always cut risk (close or shrink a
position) but you may not put on new risk. DISABLE_PLATFORM blocks even
risk-reducing orders; a DISABLE_STRATEGY-disabled strategy is blocked for both.

No silent de-escalation: a platform brake can only be RAISED (escalated to an
equal-or-more-severe level); lowering it requires an explicit ``reset()`` back to
ACTIVE. This stops a milder follow-up action from quietly lifting an emergency
stop -- once the big button is pressed, only a deliberate reset releases it.

Every state change is recorded with (from_state, to_state, reason) so the operator
can audit exactly when and why the brake was pulled. Guards RAISE (ValueError) on
an empty reason, an unknown state, or an attempt to silently de-escalate -- never a
bare ``assert``, because the suite runs under ``python -O`` which strips asserts.

Stdlib-only. Deterministic and offline. See docs/module_interfaces.md.
"""

from __future__ import annotations

import enum
from typing import Any


class KillSwitchState(str, enum.Enum):
    """The kill-switch state vocabulary (the five charter-fixed states plus ACTIVE).

    Inherits from ``str`` so the value serializes directly as its text in JSON
    without extra conversion.

    ``ACTIVE`` is normal operation (the baseline). Four states form the
    PLATFORM-level escalation ladder (least to most severe):

      STOP_NEW_ORDERS  -> stop opening/increasing positions (may still cut risk)
      CANCEL_OPEN      -> the above, and cancel resting orders
      FLATTEN          -> the above, and close all positions to zero
      DISABLE_PLATFORM -> shut the whole platform down (only ``reset()`` leaves it)

    ``DISABLE_STRATEGY`` is the odd one out: it is a PER-STRATEGY switch, not a
    platform severity level. It names a single strategy to turn off while the
    platform itself keeps running for everyone else, so it is reported by the
    ``state`` property but never stored as the platform-level state.
    """

    ACTIVE = "active"
    STOP_NEW_ORDERS = "stop_new_orders"
    CANCEL_OPEN = "cancel_open"
    FLATTEN = "flatten"
    DISABLE_STRATEGY = "disable_strategy"
    DISABLE_PLATFORM = "disable_platform"


# The five charter-fixed intervention states (ACTIVE excluded -- it is normal
# operation). Kept for callers/tests that enumerate the charter states.
INTERVENTION_LADDER: tuple[KillSwitchState, ...] = (
    KillSwitchState.STOP_NEW_ORDERS,
    KillSwitchState.CANCEL_OPEN,
    KillSwitchState.FLATTEN,
    KillSwitchState.DISABLE_STRATEGY,
    KillSwitchState.DISABLE_PLATFORM,
)


# Severity of the PLATFORM-level states only (DISABLE_STRATEGY is per-strategy and
# is deliberately absent). A platform transition may only move to an equal-or-higher
# severity; de-escalation requires an explicit reset() to ACTIVE.
_PLATFORM_SEVERITY: dict[KillSwitchState, int] = {
    KillSwitchState.ACTIVE: 0,
    KillSwitchState.STOP_NEW_ORDERS: 1,
    KillSwitchState.CANCEL_OPEN: 2,
    KillSwitchState.FLATTEN: 3,
    KillSwitchState.DISABLE_PLATFORM: 4,
}


def _require_reason(reason: str) -> str:
    """Return a stripped reason or RAISE if it is empty/blank.

    Every transition must carry a human-readable reason for the audit trail; an
    empty or whitespace-only reason is rejected. Raises ``ValueError`` (never a
    bare ``assert``) so the guard survives ``python -O``.
    """
    if not isinstance(reason, str):
        raise ValueError(
            "kill-switch reason must be a string, got " + type(reason).__name__
        )
    stripped = reason.strip()
    if not stripped:
        raise ValueError("kill-switch transition requires a non-empty reason")
    return stripped


def _coerce_state(state: Any) -> KillSwitchState:
    """Coerce a value to a ``KillSwitchState`` or RAISE on an unknown state.

    Accepts a ``KillSwitchState`` directly or its string value. Raises
    ``ValueError`` (never a bare ``assert``) for anything else.
    """
    if isinstance(state, KillSwitchState):
        return state
    try:
        return KillSwitchState(state)
    except ValueError as exc:
        raise ValueError(f"unknown kill-switch state: {state!r}") from exc


class KillSwitch:
    """The emergency-brake controller the pre-trade gate consults on every order.

    Holds one PLATFORM-level brake state (default ``ACTIVE``) and, independently, a
    set of individually-disabled strategy names. The transition methods raise the
    platform brake or disable specific strategies and append an audit entry each
    time; the query methods answer the gate's yes/no questions about whether a
    given order is allowed right now.

    Default posture mirrors the platform's fail-closed stance: the controller
    starts ACTIVE (orders flow), but the gate built on top of it rejects by default
    and only approves what these methods positively allow.
    """

    def __init__(self) -> None:
        self._platform_state: KillSwitchState = KillSwitchState.ACTIVE
        self._disabled_strategies: set[str] = set()
        # Audit trail of every change as (from_state, to_state, reason).
        self._transitions: list[dict[str, str]] = []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _record(self, to_state: KillSwitchState, reason: str) -> str:
        """Append an audit entry (from the reported state to ``to_state``)."""
        clean_reason = _require_reason(reason)
        self._transitions.append(
            {
                "from_state": self.state.value,
                "to_state": _coerce_state(to_state).value,
                "reason": clean_reason,
            }
        )
        return clean_reason

    def _escalate_platform(self, to_state: KillSwitchState, reason: str) -> None:
        """Raise the platform brake to ``to_state``; refuse a silent de-escalation.

        A platform brake may only move to an equal-or-more-severe level. Lowering
        it (a milder follow-up action quietly lifting an emergency stop) is refused
        with a ``ValueError`` -- use ``reset()`` to deliberately return to ACTIVE.
        """
        target = _coerce_state(to_state)
        if target not in _PLATFORM_SEVERITY:
            raise ValueError(
                f"{target.value!r} is not a platform-level brake state; "
                "use disable_strategy() for a per-strategy switch"
            )
        if _PLATFORM_SEVERITY[target] < _PLATFORM_SEVERITY[self._platform_state]:
            raise ValueError(
                f"kill switch will not silently de-escalate from "
                f"{self._platform_state.value!r} to {target.value!r}; "
                "call reset() to return to ACTIVE first"
            )
        self._record(target, reason)
        self._platform_state = target

    # ------------------------------------------------------------------
    # Transition methods
    # ------------------------------------------------------------------

    def stop_new_orders(self, reason: str) -> None:
        """Brake level 1: stop opening/increasing positions; reducing still allowed."""
        self._escalate_platform(KillSwitchState.STOP_NEW_ORDERS, reason)

    def cancel_open(self, reason: str) -> None:
        """Brake level 2: also require resting (working) orders to be cancelled."""
        self._escalate_platform(KillSwitchState.CANCEL_OPEN, reason)

    def flatten(self, reason: str) -> None:
        """Brake level 3: also require all positions to be closed out to zero."""
        self._escalate_platform(KillSwitchState.FLATTEN, reason)

    def disable_platform(self, reason: str) -> None:
        """Brake level 4 (most severe): shut the whole platform down.

        Blocks every order from every strategy, including risk-reducing ones. Once
        engaged, only an explicit ``reset()`` returns the platform to operation --
        no milder action can silently lift it.
        """
        self._escalate_platform(KillSwitchState.DISABLE_PLATFORM, reason)

    def disable_strategy(self, name: str, reason: str) -> None:
        """Switch ONE named strategy fully off (new AND risk-reducing orders).

        Surgical and independent of the platform brake: the named strategy is added
        to the disabled set, but the platform-level state is left untouched, so
        EVERY OTHER strategy keeps operating exactly as the current platform state
        allows. Calling this for several strategies disables each of them while
        leaving the rest live.

        Raises ``ValueError`` on an empty/blank strategy name or reason.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("disable_strategy requires a non-empty strategy name")
        clean_name = name.strip()
        # Record the change (validates reason) but do NOT touch the platform state.
        self._record(KillSwitchState.DISABLE_STRATEGY, reason)
        self._disabled_strategies.add(clean_name)

    def reset(self, reason: str) -> None:
        """Return to ACTIVE (normal operation) and clear all disabled strategies.

        This is the ONLY way to lower the platform brake (the kill switch refuses
        silent de-escalation). Raises ``ValueError`` on an empty/blank reason.
        """
        self._record(KillSwitchState.ACTIVE, reason)
        self._platform_state = KillSwitchState.ACTIVE
        self._disabled_strategies.clear()

    # ------------------------------------------------------------------
    # Query methods (what the gate calls on every order)
    # ------------------------------------------------------------------

    @property
    def state(self) -> KillSwitchState:
        """The current state for display/audit.

        Reports the platform brake when one is engaged; otherwise reports
        DISABLE_STRATEGY when the platform is ACTIVE but at least one strategy is
        individually off; otherwise ACTIVE. The allow/deny logic keys off the
        platform state and the disabled set directly, not this derived label.
        """
        if self._platform_state is not KillSwitchState.ACTIVE:
            return self._platform_state
        if self._disabled_strategies:
            return KillSwitchState.DISABLE_STRATEGY
        return KillSwitchState.ACTIVE

    @property
    def platform_state(self) -> KillSwitchState:
        """The platform-level brake state (one of ACTIVE / STOP_NEW_ORDERS /
        CANCEL_OPEN / FLATTEN / DISABLE_PLATFORM), independent of any per-strategy
        disables."""
        return self._platform_state

    def is_platform_disabled(self) -> bool:
        """True if the whole platform is shut down (DISABLE_PLATFORM)."""
        return self._platform_state is KillSwitchState.DISABLE_PLATFORM

    def is_strategy_disabled(self, name: str) -> bool:
        """True if the named strategy has been individually switched off."""
        if not isinstance(name, str):
            raise ValueError(
                "strategy name must be a string, got " + type(name).__name__
            )
        return name.strip() in self._disabled_strategies

    def allows_new_order(self, strategy_name: str) -> bool:
        """True only when a NEW (opening/increasing) order may be sent right now.

        Allowed only when the PLATFORM is ACTIVE and the strategy is not
        individually disabled. Any platform brake (STOP_NEW_ORDERS, CANCEL_OPEN,
        FLATTEN, DISABLE_PLATFORM) blocks new orders for everyone; a disabled
        strategy is blocked even while the platform is ACTIVE and other strategies
        continue trading.
        """
        if self.is_strategy_disabled(strategy_name):
            return False
        return self._platform_state is KillSwitchState.ACTIVE

    def allows_reducing_order(self, strategy_name: str) -> bool:
        """True when a risk-REDUCING (closing/shrinking) order may be sent now.

        You may always cut risk unless the whole platform is disabled or the
        specific strategy has been individually disabled. So a reducing order is
        allowed under ACTIVE and the milder platform brakes (STOP_NEW_ORDERS,
        CANCEL_OPEN, FLATTEN) for a non-disabled strategy, and refused only under
        DISABLE_PLATFORM or for a DISABLE_STRATEGY-disabled strategy.
        """
        if self.is_platform_disabled():
            return False
        if self.is_strategy_disabled(strategy_name):
            return False
        return True

    def requires_cancel_open(self) -> bool:
        """True when resting (working) orders must be cancelled.

        Required under CANCEL_OPEN and at the more-severe FLATTEN (which subsumes
        cancelling resting orders on the way to closing positions).
        """
        return self._platform_state in (
            KillSwitchState.CANCEL_OPEN,
            KillSwitchState.FLATTEN,
        )

    def requires_flatten(self) -> bool:
        """True when all positions must be closed out to zero (FLATTEN)."""
        return self._platform_state is KillSwitchState.FLATTEN

    # ------------------------------------------------------------------
    # Audit / serialization
    # ------------------------------------------------------------------

    def transitions(self) -> list[dict[str, str]]:
        """Return a copy of the audit trail: each (from_state, to_state, reason).

        A copy is returned so callers cannot mutate the controller's history.
        """
        return [dict(entry) for entry in self._transitions]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe snapshot of the controller.

        Carries the reported state value, the platform-level brake state, the
        disabled strategies (sorted for a deterministic, reproducible payload), and
        the full transition log.
        """
        return {
            "state": self.state.value,
            "platform_state": self._platform_state.value,
            "disabled_strategies": sorted(self._disabled_strategies),
            "transitions": self.transitions(),
        }
