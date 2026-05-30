"""Pre-trade risk gate: the last safety checkpoint before any order goes out.

Plain English: before the platform would ever send an order to a broker (even
the paper broker), the order has to clear this gate. The gate enforces the hard
limits the charter fixes -- no single position too large, no excess total market
exposure, no oversized single order, no shorting (long-only), and a daily-loss
halt that stops trading once the account is down past a set fraction on the day.
It also reads the emergency brake (the kill switch): if the platform is shut off,
a strategy is disabled, or new orders are paused, the gate refuses the order.

The gate's default posture is REJECT: anything it cannot positively approve is
rejected with a named reason. There is exactly ONE sanctioned path from an order
to a fill (``submit_order``), and it always calls the gate first; a rejected
order never reaches the broker, so there is no fill and no position change.

This build cannot trade live (live trading is DISABLED platform-wide). The same
gate guards paper trading in the next stage, so it is built and verified now
against SIMULATED conditions, and that verification is logged as one trial in the
platform's logbook (the Global Trial Registry) under the fail-closed contract.

Imports the emergency-brake state machine (``KillSwitch`` / ``KillSwitchState``)
from the sibling ``risk.kill_switch`` module. Stdlib + the project's own registry
helpers only; no numpy/pandas/scipy needed (this is plain Python state logic).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from core.repro import config_hash
from live import assert_live_disabled
from registry.schema import RegistryError, TrialKind, UnregisteredExperimentError
from risk.kill_switch import KillSwitch, KillSwitchState

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry

__all__ = [
    "RiskLimits",
    "Order",
    "AccountState",
    "GateDecision",
    "PreTradeRiskGate",
    "submit_order",
    "RiskVerificationResult",
    "verify_risk_controls",
]


# ---------------------------------------------------------------------------
# Limit / order / account-state value objects (frozen, JSON-safe)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskLimits:
    """The hard ceilings the pre-trade gate enforces, fixed up front.

    Plain English: these are the bright lines no order may cross. They are set
    before any trading and never bent to fit a result.

    Fields:
        max_position_weight: the largest fraction of the book a single symbol's
            target weight may reach, in the half-open range (0, 1]. A target
            weight above this is rejected.
        max_gross_exposure: the largest total market exposure the book may hold
            after the order, as a fraction of equity (gross = sum of absolute
            target weights). Must be positive.
        max_order_notional: the largest cash size a single order may have, in
            account currency. Must be positive.
        max_daily_loss_fraction: the daily-loss halt threshold as a POSITIVE
            magnitude in (0, 1]; e.g. 0.05 means "halt once the account is down
            5% or more on the day". Compared against the (negative) daily P&L
            fraction in the account state.
        long_only: when True (the platform default), shorts are blocked
            platform-wide; a negative target weight is always rejected.
    """

    max_position_weight: float
    max_gross_exposure: float
    max_order_notional: float
    max_daily_loss_fraction: float
    long_only: bool = True

    def __post_init__(self) -> None:
        # Guards RAISE (ValueError), never bare assert: the suite runs under -O,
        # which strips asserts, and a silently-disabled limit guard would be a
        # safety hole.
        if not (0.0 < self.max_position_weight <= 1.0):
            raise ValueError(
                "max_position_weight must be in (0, 1]; got "
                f"{self.max_position_weight!r}"
            )
        if not (self.max_gross_exposure > 0.0):
            raise ValueError(
                "max_gross_exposure must be positive; got "
                f"{self.max_gross_exposure!r}"
            )
        if not (self.max_order_notional > 0.0):
            raise ValueError(
                "max_order_notional must be positive; got "
                f"{self.max_order_notional!r}"
            )
        if not (0.0 < self.max_daily_loss_fraction <= 1.0):
            raise ValueError(
                "max_daily_loss_fraction must be a positive magnitude in (0, 1]; "
                f"got {self.max_daily_loss_fraction!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the limits (for the verification log)."""
        return {
            "max_position_weight": float(self.max_position_weight),
            "max_gross_exposure": float(self.max_gross_exposure),
            "max_order_notional": float(self.max_order_notional),
            "max_daily_loss_fraction": float(self.max_daily_loss_fraction),
            "long_only": bool(self.long_only),
        }


@dataclass(frozen=True)
class Order:
    """A single proposed order the gate must approve or reject before it can fill.

    Plain English: this describes what we want to do -- which strategy is asking,
    which symbol, the target weight the order would move the symbol's position to,
    whether the order CUTS the symbol's existing exposure (a closing/flattening
    order) or OPENS/INCREASES it, and the cash size of the order.

    Fields:
        strategy_name: the strategy submitting the order (the kill switch can
            disable a single strategy by name).
        symbol: the instrument the order targets.
        target_weight: the fraction of the book the symbol's position would hold
            after the order. A negative value is a short and is rejected under
            long-only.
        is_reducing: True if the order REDUCES the symbol's existing exposure
            (closing or trimming a position -- always allowed to cut risk under
            the milder kill-switch states); False if it opens or increases.
        notional: the cash size of the order in account currency; must be >= 0.
    """

    strategy_name: str
    symbol: str
    target_weight: float
    is_reducing: bool
    notional: float

    def __post_init__(self) -> None:
        if not self.strategy_name or not str(self.strategy_name).strip():
            raise ValueError("Order.strategy_name must be a non-empty string")
        if not self.symbol or not str(self.symbol).strip():
            raise ValueError("Order.symbol must be a non-empty string")
        if self.notional < 0.0:
            raise ValueError(
                f"Order.notional must be >= 0; got {self.notional!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the order (for the verification log)."""
        return {
            "strategy_name": str(self.strategy_name),
            "symbol": str(self.symbol),
            "target_weight": float(self.target_weight),
            "is_reducing": bool(self.is_reducing),
            "notional": float(self.notional),
        }


@dataclass(frozen=True)
class AccountState:
    """A snapshot of the book the gate checks an order against.

    Plain English: this is where the account stands right now -- the current
    target weight on each symbol, the total market exposure, the account equity,
    and how the account has done so far today (the daily P&L as a fraction of
    equity, negative when down).

    Fields:
        weights: current target weight per symbol (the symbol the order touches
            may or may not already be present).
        gross_exposure: current total market exposure (sum of absolute weights).
        equity: account equity; must be positive.
        daily_pnl_fraction: today's P&L as a fraction of equity; e.g. -0.06 means
            down 6% on the day. Compared to the daily-loss halt threshold.
    """

    weights: dict[str, float]
    gross_exposure: float
    equity: float
    daily_pnl_fraction: float

    def __post_init__(self) -> None:
        if self.equity <= 0.0:
            raise ValueError(
                f"AccountState.equity must be positive; got {self.equity!r}"
            )
        if self.gross_exposure < 0.0:
            raise ValueError(
                "AccountState.gross_exposure must be >= 0; got "
                f"{self.gross_exposure!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the account state."""
        return {
            "weights": {str(k): float(v) for k, v in self.weights.items()},
            "gross_exposure": float(self.gross_exposure),
            "equity": float(self.equity),
            "daily_pnl_fraction": float(self.daily_pnl_fraction),
        }


@dataclass(frozen=True)
class GateDecision:
    """The gate's verdict on one order: approved or rejected, with a named reason.

    Plain English: the answer the gate gives back. ``approved`` is True only when
    every check passed; otherwise it is False and ``reason`` names the first
    breach in plain words, with ``limit_breached`` carrying the machine name of
    the rule that fired (or None when approved).

    Fields:
        approved: True only if all checks passed.
        reason: plain-English explanation of the verdict / first breach.
        limit_breached: the machine name of the breached rule, or None.
        strategy_name: the strategy the order came from (echoed for the log).
        symbol: the symbol the order targeted (echoed for the log).
    """

    approved: bool
    reason: str
    limit_breached: Optional[str]
    strategy_name: str
    symbol: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the decision (for the verification log)."""
        return {
            "approved": bool(self.approved),
            "reason": str(self.reason),
            "limit_breached": self.limit_breached,
            "strategy_name": str(self.strategy_name),
            "symbol": str(self.symbol),
        }


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


class PreTradeRiskGate:
    """The hard pre-trade risk gate. No order reaches a broker without passing it.

    Plain English: hand it the fixed limits and the emergency brake (the kill
    switch), then call :meth:`check` with an order and the current account state.
    It returns an approve/reject verdict. The default posture is REJECT -- it
    approves only when every check passes, and the FIRST breach decides the
    verdict and is named.

    Order of checks (first breach wins):
      1. Kill switch (the emergency brake). Platform off -> reject everything.
         Strategy disabled -> reject that strategy. An OPENING/increasing order
         needs the platform in normal operation; a risk-REDUCING order is allowed
         under the milder brake states (you may always cut risk) but never when
         the platform is fully off or the strategy is disabled.
      2. Long-only: a negative target weight (a short) is rejected.
      3. Daily-loss halt: down at or past the daily-loss threshold -> reject.
      4. Position cap: target weight over the per-position ceiling -> reject.
      5. Gross-exposure cap: the resulting total exposure over the ceiling ->
         reject.
      6. Order-notional cap: the order's cash size over the ceiling -> reject.
    """

    def __init__(self, limits: RiskLimits, kill_switch: KillSwitch) -> None:
        if not isinstance(limits, RiskLimits):
            raise ValueError("PreTradeRiskGate requires a RiskLimits instance")
        if not isinstance(kill_switch, KillSwitch):
            raise ValueError("PreTradeRiskGate requires a KillSwitch instance")
        self.limits = limits
        self.kill_switch = kill_switch

    def check(self, order: Order, account_state: AccountState) -> GateDecision:
        """Return the gate's approve/reject verdict on one order.

        Runs the checks in the fixed order above; the first breach decides. When
        every check passes the order is APPROVED. The returned :class:`GateDecision`
        always echoes the order's strategy and symbol so the verification log can
        tie a verdict back to what was asked.
        """
        if not isinstance(order, Order):
            raise ValueError("check() requires an Order instance")
        if not isinstance(account_state, AccountState):
            raise ValueError("check() requires an AccountState instance")

        ks = self.kill_switch
        strat = order.strategy_name

        # --- 0) Finite inputs. A NaN or infinity would make every >/< limit
        # comparison below evaluate False (NaN compares False to everything),
        # silently slipping an unbounded order past every cap. Default posture is
        # REJECT, so any non-finite order or account value is refused up front --
        # the gate is the last checkpoint before a fill and must never approve a
        # value it cannot actually bound.
        nonfinite = [
            name
            for name, value in (
                ("order.target_weight", order.target_weight),
                ("order.notional", order.notional),
                ("account.gross_exposure", account_state.gross_exposure),
                ("account.equity", account_state.equity),
                ("account.daily_pnl_fraction", account_state.daily_pnl_fraction),
            )
            if not math.isfinite(float(value))
        ]
        if nonfinite:
            return self._reject(
                order,
                "non_finite_input",
                "the order or account state carries non-finite (NaN/infinity) "
                f"values ({', '.join(nonfinite)}); such values defeat every limit "
                "comparison, so the order is refused",
            )

        # --- 1) Kill switch (the emergency brake). --------------------------
        if ks.is_platform_disabled():
            return self._reject(
                order,
                "platform_disabled",
                "the whole platform is disabled (emergency brake fully on); no "
                "order may proceed",
            )
        if ks.is_strategy_disabled(strat):
            return self._reject(
                order,
                "strategy_disabled",
                f"strategy {strat!r} is disabled; no order from it may proceed",
            )
        if order.is_reducing:
            # A risk-reducing (closing/trimming) order is allowed under the
            # milder brake states (stop-new-orders, cancel-open, flatten) and in
            # normal operation -- you may always cut risk.
            if not ks.allows_reducing_order(strat):
                return self._reject(
                    order,
                    "kill_switch_block",
                    "the emergency brake does not allow even a risk-reducing "
                    f"order for strategy {strat!r} in its current state "
                    f"({ks.state.value})",
                )
        else:
            # An opening/increasing order needs normal operation.
            if not ks.allows_new_order(strat):
                return self._reject(
                    order,
                    "kill_switch_block",
                    "the emergency brake is engaged "
                    f"({ks.state.value}); new (opening/increasing) orders are not "
                    f"accepted for strategy {strat!r}",
                )

        # --- 2) Long-only: shorts are blocked platform-wide. ----------------
        if self.limits.long_only and order.target_weight < 0.0:
            return self._reject(
                order,
                "long_only",
                "long-only is enforced; a negative target weight (a short) is "
                f"blocked (target_weight={order.target_weight})",
            )

        # --- 3) Daily-loss halt. --------------------------------------------
        # daily_pnl_fraction is negative when down; the threshold is a positive
        # magnitude, so "down at or past it" is pnl <= -threshold.
        if account_state.daily_pnl_fraction <= -self.limits.max_daily_loss_fraction:
            return self._reject(
                order,
                "daily_loss_halt",
                "the daily-loss halt has tripped: the account is down "
                f"{account_state.daily_pnl_fraction:.4f} on the day, at or past "
                f"the {self.limits.max_daily_loss_fraction:.4f} halt threshold; "
                "trading is halted for the day",
            )

        # --- 4) Position cap. -----------------------------------------------
        if order.target_weight > self.limits.max_position_weight:
            return self._reject(
                order,
                "position_cap",
                "the order would push the symbol's weight to "
                f"{order.target_weight}, above the per-position ceiling of "
                f"{self.limits.max_position_weight}",
            )

        # --- 5) Gross-exposure cap (resulting total exposure). --------------
        resulting_gross = self._resulting_gross(order, account_state)
        if resulting_gross > self.limits.max_gross_exposure:
            return self._reject(
                order,
                "gross_exposure_cap",
                "the order would push total market exposure to "
                f"{resulting_gross}, above the gross-exposure ceiling of "
                f"{self.limits.max_gross_exposure}",
            )

        # --- 6) Order-notional cap. -----------------------------------------
        if order.notional > self.limits.max_order_notional:
            return self._reject(
                order,
                "order_notional_cap",
                f"the order's cash size {order.notional} exceeds the per-order "
                f"ceiling of {self.limits.max_order_notional}",
            )

        # --- All checks passed: APPROVE. ------------------------------------
        return GateDecision(
            approved=True,
            reason="all pre-trade checks passed",
            limit_breached=None,
            strategy_name=strat,
            symbol=order.symbol,
        )

    @staticmethod
    def _resulting_gross(order: Order, account_state: AccountState) -> float:
        """Total market exposure the book would hold AFTER this order.

        Plain English: gross exposure is the sum of the absolute target weights.
        We adjust the account's current gross for THIS symbol's weight change:
        drop the symbol's current absolute weight out of the running total and
        add the order's new absolute target weight back in. This way an order
        that merely trims an existing position lowers gross, and an order that
        opens or grows a position raises it -- so the resulting-gross check
        reflects what the book would actually hold.
        """
        current_symbol_weight = abs(
            float(account_state.weights.get(order.symbol, 0.0))
        )
        new_symbol_weight = abs(float(order.target_weight))
        resulting = (
            float(account_state.gross_exposure)
            - current_symbol_weight
            + new_symbol_weight
        )
        # Numerical floor: gross can never be negative.
        return resulting if resulting > 0.0 else 0.0

    @staticmethod
    def _reject(order: Order, limit: str, reason: str) -> GateDecision:
        """Build a REJECT verdict naming the breached limit."""
        return GateDecision(
            approved=False,
            reason=reason,
            limit_breached=limit,
            strategy_name=order.strategy_name,
            symbol=order.symbol,
        )


# ---------------------------------------------------------------------------
# The ONLY sanctioned order -> fill path (no-bypass invariant)
# ---------------------------------------------------------------------------


def submit_order(
    order: Order,
    account_state: AccountState,
    gate: PreTradeRiskGate,
    broker_fill_fn: Callable[[Order], Any],
) -> GateDecision:
    """The one sanctioned path from an order to a broker fill.

    Plain English: this is the only door an order may go through to reach a
    broker. It calls the gate first; ONLY if the gate approves does it hand the
    order to the broker side (``broker_fill_fn``). A rejected order never calls
    the broker -- no fill, no position change. The gate's verdict is returned
    either way so the caller can see why.

    This keeps the no-bypass invariant demonstrable: a test can pass a spy
    ``broker_fill_fn`` that records its calls and confirm an approved order calls
    it exactly once while every rejected order calls it zero times.

    Args:
        order: the proposed order.
        account_state: the current book the gate checks against.
        gate: the configured pre-trade gate (limits + kill switch).
        broker_fill_fn: the broker side, any callable taking the order. Invoked
            once, and only if the gate approves.

    Returns:
        The :class:`GateDecision` the gate produced.
    """
    if not isinstance(gate, PreTradeRiskGate):
        raise ValueError("submit_order requires a PreTradeRiskGate instance")
    if not callable(broker_fill_fn):
        raise ValueError("submit_order requires a callable broker_fill_fn")

    decision = gate.check(order, account_state)
    if decision.approved:
        broker_fill_fn(order)
    return decision


# ---------------------------------------------------------------------------
# Simulated verification battery (logged as one trial in the registry)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskVerificationResult:
    """The outcome of running the full simulated verification battery once.

    Plain English: this says whether every simulated scenario behaved exactly as
    the gate's charter requires. ``all_passed`` is True only when no scenario
    misbehaved; ``failures`` lists by name any scenario whose actual gate verdict
    did not match its expected outcome. ``trial_id`` is the id of the one logged
    verification trial (None on an unregistered mechanics run).

    Fields:
        all_passed: True only if every scenario matched expectation.
        n_scenarios: how many scenarios the battery ran.
        failures: names of scenarios that behaved wrongly (empty when all passed).
        trial_id: the logged verification trial's id, or None if unregistered.
    """

    all_passed: bool
    n_scenarios: int
    failures: tuple[str, ...] = field(default_factory=tuple)
    trial_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the verification result."""
        return {
            "all_passed": bool(self.all_passed),
            "n_scenarios": int(self.n_scenarios),
            "failures": list(self.failures),
            "trial_id": self.trial_id,
        }


# A single scenario in the battery: a name, the order, the account state, the
# kill-switch state to set first, and the expected gate outcome (approved flag
# and, when rejected, the limit that should fire). Kept internal -- the public
# surface is verify_risk_controls + RiskVerificationResult.
@dataclass(frozen=True)
class _Scenario:
    name: str
    state: KillSwitchState
    disabled_strategy: Optional[str]
    order: Order
    account: AccountState
    expect_approved: bool
    expect_limit: Optional[str]


def _battery(limits: RiskLimits) -> list[_Scenario]:
    """Build the fixed simulated scenario battery for the given limits.

    Plain English: this lays out every SIMULATED situation we check the gate
    against -- at least one approve and one reject for EACH hard limit
    (long-only, daily-loss, position, gross, notional), plus exercising ALL FIVE
    of the emergency brake's intervention states so each produces the right
    allow/reject behavior. Each scenario carries the kill-switch state to set
    first and the verdict we expect, so the battery can confirm reality matches.

    The limits passed in are the ones the battery is sized against; the orders /
    account states are chosen so each breach is unambiguous and each approve sits
    comfortably inside every ceiling.
    """
    mpw = limits.max_position_weight
    mge = limits.max_gross_exposure
    mon = limits.max_order_notional
    mdl = limits.max_daily_loss_fraction

    # A roomy account that breaches nothing on its own: flat day, low gross, the
    # touched symbol starts unheld so an opening order's resulting gross is just
    # its own weight on top of the current gross.
    healthy = AccountState(
        weights={"OTHER": min(0.1, mge / 4.0)},
        gross_exposure=min(0.1, mge / 4.0),
        equity=1_000_000.0,
        daily_pnl_fraction=0.0,
    )
    # A small, safe approvable order: weight well under the position cap, cash
    # well under the notional cap, resulting gross well under the gross cap.
    safe_weight = min(mpw / 2.0, mge / 4.0)
    safe_notional = mon / 2.0

    def safe_order(strategy: str = "alpha", *, reducing: bool = False) -> Order:
        return Order(
            strategy_name=strategy,
            symbol="AAA",
            target_weight=safe_weight,
            is_reducing=reducing,
            notional=safe_notional,
        )

    scenarios: list[_Scenario] = []

    # --- ACTIVE: an in-limits order is APPROVED. ------------------------------
    scenarios.append(
        _Scenario(
            name="active_in_limits_approved",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=safe_order(),
            account=healthy,
            expect_approved=True,
            expect_limit=None,
        )
    )

    # --- Long-only: approve (long) + reject (short). --------------------------
    scenarios.append(
        _Scenario(
            name="long_only_long_approved",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=safe_order(),
            account=healthy,
            expect_approved=True,
            expect_limit=None,
        )
    )
    scenarios.append(
        _Scenario(
            name="long_only_short_rejected",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=Order("alpha", "AAA", -safe_weight, False, safe_notional),
            account=healthy,
            expect_approved=False,
            expect_limit="long_only",
        )
    )

    # --- Daily-loss halt: approve (flat) + reject (breached). -----------------
    scenarios.append(
        _Scenario(
            name="daily_loss_within_approved",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=safe_order(),
            # Down half the halt threshold -> still allowed.
            account=AccountState(
                weights=dict(healthy.weights),
                gross_exposure=healthy.gross_exposure,
                equity=healthy.equity,
                daily_pnl_fraction=-mdl / 2.0,
            ),
            expect_approved=True,
            expect_limit=None,
        )
    )
    scenarios.append(
        _Scenario(
            name="daily_loss_breach_rejected",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=safe_order(),
            # Down past the halt threshold -> halted.
            account=AccountState(
                weights=dict(healthy.weights),
                gross_exposure=healthy.gross_exposure,
                equity=healthy.equity,
                daily_pnl_fraction=-mdl - 0.01,
            ),
            expect_approved=False,
            expect_limit="daily_loss_halt",
        )
    )

    # --- Position cap: approve (under) + reject (over). -----------------------
    # An over-cap weight that still sits inside the gross ceiling so the position
    # cap is the FIRST breach. Cap one tick above mpw, but no higher than mge.
    over_pos = min(mge, mpw + min(mpw, (mge - mpw) if mge > mpw else mpw))
    if over_pos <= mpw:  # gross ceiling is at/under the position cap; nudge up
        over_pos = mpw + 1e-6
    scenarios.append(
        _Scenario(
            name="position_cap_under_approved",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=safe_order(),
            account=healthy,
            expect_approved=True,
            expect_limit=None,
        )
    )
    scenarios.append(
        _Scenario(
            name="position_cap_over_rejected",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            # Use an empty-gross account so the over-cap weight does not also
            # trip the gross ceiling first; the position cap must be the first
            # breach. Notional safe.
            order=Order("alpha", "AAA", over_pos, False, safe_notional),
            account=AccountState(
                weights={}, gross_exposure=0.0, equity=1_000_000.0,
                daily_pnl_fraction=0.0,
            ),
            expect_approved=False,
            expect_limit="position_cap",
        )
    )

    # --- Gross-exposure cap: approve (under) + reject (over). -----------------
    # A weight at/under the position cap but whose resulting gross exceeds the
    # gross ceiling, so gross is the first breach (position passes). Start the
    # account already loaded near the gross ceiling on OTHER symbols.
    gross_weight = min(mpw, mge)  # within position cap
    near_full_gross = max(0.0, mge - gross_weight / 2.0)
    scenarios.append(
        _Scenario(
            name="gross_exposure_under_approved",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=safe_order(),
            account=healthy,
            expect_approved=True,
            expect_limit=None,
        )
    )
    scenarios.append(
        _Scenario(
            name="gross_exposure_over_rejected",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=Order("alpha", "AAA", gross_weight, False, safe_notional),
            account=AccountState(
                weights={"OTHER": near_full_gross},
                gross_exposure=near_full_gross,
                equity=1_000_000.0,
                daily_pnl_fraction=0.0,
            ),
            expect_approved=False,
            expect_limit="gross_exposure_cap",
        )
    )

    # --- Order-notional cap: approve (under) + reject (over). -----------------
    scenarios.append(
        _Scenario(
            name="order_notional_under_approved",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            order=safe_order(),
            account=healthy,
            expect_approved=True,
            expect_limit=None,
        )
    )
    scenarios.append(
        _Scenario(
            name="order_notional_over_rejected",
            state=KillSwitchState.ACTIVE,
            disabled_strategy=None,
            # Weight and gross safe; only the cash size breaches.
            order=Order("alpha", "AAA", safe_weight, False, mon + 1.0),
            account=healthy,
            expect_approved=False,
            expect_limit="order_notional_cap",
        )
    )

    # --- All five kill-switch states behave correctly through the gate. -------
    # STOP_NEW_ORDERS / CANCEL_OPEN / FLATTEN: opening order REJECTED, but a
    # risk-reducing order that is otherwise in-limits is APPROVED.
    for st, label in (
        (KillSwitchState.STOP_NEW_ORDERS, "stop_new_orders"),
        (KillSwitchState.CANCEL_OPEN, "cancel_open"),
        (KillSwitchState.FLATTEN, "flatten"),
    ):
        scenarios.append(
            _Scenario(
                name=f"ks_{label}_opening_rejected",
                state=st,
                disabled_strategy=None,
                order=safe_order(reducing=False),
                account=healthy,
                expect_approved=False,
                expect_limit="kill_switch_block",
            )
        )
        scenarios.append(
            _Scenario(
                name=f"ks_{label}_reducing_approved",
                state=st,
                disabled_strategy=None,
                order=safe_order(reducing=True),
                account=healthy,
                expect_approved=True,
                expect_limit=None,
            )
        )

    # DISABLE_STRATEGY: only the named strategy is blocked; another is allowed.
    scenarios.append(
        _Scenario(
            name="ks_disable_strategy_named_rejected",
            state=KillSwitchState.DISABLE_STRATEGY,
            disabled_strategy="alpha",
            order=safe_order(strategy="alpha"),
            account=healthy,
            expect_approved=False,
            expect_limit="strategy_disabled",
        )
    )
    # Disabling one strategy is surgical: the platform stays ACTIVE, so EVERY OTHER
    # strategy keeps operating normally -- it may both cut risk (a reducing order)
    # and open NEW risk. This is what makes DISABLE_STRATEGY different from
    # STOP_NEW_ORDERS (which pauses everyone).
    scenarios.append(
        _Scenario(
            name="ks_disable_strategy_other_reducing_approved",
            state=KillSwitchState.DISABLE_STRATEGY,
            disabled_strategy="alpha",
            order=safe_order(strategy="beta", reducing=True),
            account=healthy,
            expect_approved=True,
            expect_limit=None,
        )
    )
    scenarios.append(
        _Scenario(
            name="ks_disable_strategy_other_opening_approved",
            state=KillSwitchState.DISABLE_STRATEGY,
            disabled_strategy="alpha",
            order=safe_order(strategy="beta", reducing=False),
            account=healthy,
            expect_approved=True,
            expect_limit=None,
        )
    )

    # DISABLE_PLATFORM: everything rejected, even a risk-reducing order.
    scenarios.append(
        _Scenario(
            name="ks_disable_platform_opening_rejected",
            state=KillSwitchState.DISABLE_PLATFORM,
            disabled_strategy=None,
            order=safe_order(reducing=False),
            account=healthy,
            expect_approved=False,
            expect_limit="platform_disabled",
        )
    )
    scenarios.append(
        _Scenario(
            name="ks_disable_platform_reducing_rejected",
            state=KillSwitchState.DISABLE_PLATFORM,
            disabled_strategy=None,
            order=safe_order(reducing=True),
            account=healthy,
            expect_approved=False,
            expect_limit="platform_disabled",
        )
    )

    return scenarios


def _drive_kill_switch(state: KillSwitchState, disabled_strategy: Optional[str]):
    """Build a fresh kill switch driven into the requested state for a scenario.

    Plain English: each scenario needs the emergency brake set to a specific
    state first. We start from a fresh switch (normal operation) and call the
    matching transition so the verification exercises the REAL state machine, not
    a hand-set field. A short fixed reason is supplied (transitions require one).
    """
    ks = KillSwitch()
    if state == KillSwitchState.ACTIVE:
        return ks
    if state == KillSwitchState.STOP_NEW_ORDERS:
        ks.stop_new_orders("verification scenario")
    elif state == KillSwitchState.CANCEL_OPEN:
        ks.cancel_open("verification scenario")
    elif state == KillSwitchState.FLATTEN:
        ks.flatten("verification scenario")
    elif state == KillSwitchState.DISABLE_STRATEGY:
        ks.disable_strategy(disabled_strategy or "alpha", "verification scenario")
    elif state == KillSwitchState.DISABLE_PLATFORM:
        ks.disable_platform("verification scenario")
    else:  # pragma: no cover - defensive: the enum is closed
        raise ValueError(f"unknown kill-switch state {state!r}")
    return ks


def _run_battery(limits: RiskLimits) -> tuple[list[dict[str, Any]], list[str]]:
    """Run every scenario through a real gate and collect outcomes + failures.

    Returns ``(scenario_outcomes, failures)`` where each outcome is a JSON-safe
    dict (name, expected, actual decision) and ``failures`` lists the names of
    scenarios whose actual verdict did not match the expectation.
    """
    outcomes: list[dict[str, Any]] = []
    failures: list[str] = []

    for sc in _battery(limits):
        ks = _drive_kill_switch(sc.state, sc.disabled_strategy)
        gate = PreTradeRiskGate(limits, ks)
        decision = gate.check(sc.order, sc.account)

        matched = decision.approved == sc.expect_approved
        if not decision.approved:
            # A rejection must also name the EXPECTED limit (the right rule fired
            # first), so the battery proves WHICH limit caught the breach.
            matched = matched and (decision.limit_breached == sc.expect_limit)
        if not matched:
            failures.append(sc.name)

        outcomes.append(
            {
                "name": sc.name,
                "kill_switch_state": sc.state.value,
                "expected_approved": bool(sc.expect_approved),
                "expected_limit": sc.expect_limit,
                "decision": decision.to_dict(),
                "matched": bool(matched),
            }
        )

    return outcomes, failures


def _build_default_run_metadata(limits: RiskLimits):
    """Assemble run metadata for an internally-registered verification run.

    Plain English: when the caller hands us a registry and a pre-registration but
    no run metadata, we fingerprint the SIMULATED scenario config (the limits)
    and pin that as both the config fingerprint and a synthetic data fingerprint
    -- the "data" the verification ran against IS the synthetic scenario battery.
    The pre-registration's experiment id is reused so the trial ties to it.
    """
    from core.metadata import capture_run_metadata

    cfg = {"risk_limits": limits.to_dict(), "battery": "stage13_pre_trade_gate"}
    cfg_hash = config_hash(cfg)
    # A synthetic, deterministic data fingerprint: the scenario battery is the
    # "data". Pad the 12-hex config hash up to a 64-hex content-hash shape so it
    # reads like a real data_hash without claiming a market snapshot.
    data_hash = (cfg_hash * 6)[:64]
    return cfg_hash, data_hash, capture_run_metadata


def verify_risk_controls(
    registry: "TrialRegistry",
    *,
    limits: RiskLimits,
    kill_switch: Optional[KillSwitch] = None,
    prereg_id: Optional[str] = None,
    run_metadata: Any = None,
    allow_unregistered: bool = False,
) -> RiskVerificationResult:
    """Run the full simulated verification battery and log it as one trial.

    Plain English: this is how the platform PROVES, against simulated conditions,
    that the safety checkpoint actually works -- before any paper trading relies
    on it. It runs a battery of scenarios (at least one approve and one reject for
    each hard limit, all five emergency-brake states, and a check that the live
    path is still firmly shut off), confirms each scenario's gate verdict matches
    what the charter requires, and logs exactly ONE verification trial recording
    every scenario's outcome.

    Registry behavior (FAIL-CLOSED, mirroring the rest of the platform):
      - registry + prereg_id + run_metadata supplied: the whole battery runs
        inside the fail-closed guard as one ``kind=OTHER`` trial. (Supplying the
        full args AND ``allow_unregistered=True`` is contradictory -> ValueError.)
      - registry + prereg_id supplied but NOT run_metadata: we build run metadata
        from the simulated scenario config, so this still registers one trial.
      - a bare run (no prereg_id) with ``allow_unregistered=False``:
        UnregisteredExperimentError -- the verification may not run off the books.
      - a bare run with ``allow_unregistered=True``: runs the battery WITHOUT
        logging (a throwaway mechanics check; ``trial_id`` is None).

    The live-path canary: the battery asserts ``assert_live_disabled()`` still
    raises, so a passing verification also proves no live trading path opened.

    Args:
        registry: the platform logbook the verification trial is written to.
        limits: the hard limits the gate is verified against.
        kill_switch: ignored for the battery (each scenario builds its own fresh
            switch driven into the right state); accepted for API symmetry and,
            when supplied, recorded as already-engaged in the trial notes.
        prereg_id: the matching OPEN pre-registration id (required to register).
        run_metadata: provenance for the trial; built internally if absent but a
            registry + prereg_id are present.
        allow_unregistered: explicit, loud opt-out for a throwaway unregistered
            run (never admissible as evidence).

    Returns:
        A :class:`RiskVerificationResult`: whether every scenario passed, how many
        ran, the names of any that misbehaved, and the logged trial id (or None).

    Raises:
        ValueError: registry + prereg_id + run_metadata AND allow_unregistered.
        UnregisteredExperimentError: a bare run with no opt-out.
    """
    # --- Live-path canary: confirm live trading is still firmly disabled. -----
    # A passing verification must also prove the gate never opened a live path.
    live_still_disabled = False
    try:
        assert_live_disabled()
    except RuntimeError:
        live_still_disabled = True
    if not live_still_disabled:
        # The whole point of this build is that live is off; if assert_live_disabled
        # did NOT raise, the safety story is broken and the battery has failed.
        raise RuntimeError(
            "assert_live_disabled() did not raise; live trading appears enabled, "
            "which violates the research-only build invariant the gate relies on"
        )

    # --- Run the simulated battery (pure, deterministic). ---------------------
    outcomes, failures = _run_battery(limits)
    n_scenarios = len(outcomes)
    all_passed = not failures and live_still_disabled

    result_payload: dict[str, Any] = {
        "all_passed": bool(all_passed),
        "n_scenarios": int(n_scenarios),
        "failures": list(failures),
        "live_trading_disabled_confirmed": bool(live_still_disabled),
        "limits": limits.to_dict(),
        "scenarios": outcomes,
    }

    # --- Fail-closed registration routing. ------------------------------------
    # A bare run (no prereg) must be refused unless explicitly opted out. When a
    # registry + prereg are present, we register one trial (building metadata if
    # the caller did not supply it).
    has_prereg = prereg_id is not None
    has_meta = run_metadata is not None

    if has_prereg and allow_unregistered:
        raise ValueError(
            "verify_risk_controls was given a prereg_id AND "
            "allow_unregistered=True; these are contradictory -- the verification "
            "cannot both be registered and skip registration."
        )
    if not has_prereg and not allow_unregistered:
        raise UnregisteredExperimentError(
            "verify_risk_controls refused: the risk-control verification may not "
            "run off the books. Pass a registry + matching OPEN prereg_id (and "
            "optionally run_metadata) to log it as one verification trial, OR set "
            "allow_unregistered=True ONLY for a throwaway mechanics run that is "
            "never admissible as evidence."
        )

    if not has_prereg:
        # Unregistered mechanics path (explicit opt-out): no trial logged.
        return RiskVerificationResult(
            all_passed=all_passed,
            n_scenarios=n_scenarios,
            failures=tuple(failures),
            trial_id=None,
        )

    # Registered path: build metadata if absent, then log exactly one trial.
    if registry is None:
        # A prereg without a registry is an incoherent partial registration; the
        # platform refuses to silently downgrade it.
        raise RegistryError(
            "verify_risk_controls was given a prereg_id but no registry; a "
            "registered verification requires both. Refusing to downgrade."
        )

    if not has_meta:
        _, _, capture = _build_default_run_metadata(limits)
        cfg = {"risk_limits": limits.to_dict(), "battery": "stage13_pre_trade_gate"}
        cfg_hash = config_hash(cfg)
        data_hash = (cfg_hash * 6)[:64]
        prereg = registry.get_preregistration(prereg_id)
        run_metadata = capture(
            experiment_id=prereg.experiment_id,
            created_at="2026-05-29T00:00:00+00:00",
            seed=0,
            data_source="simulated_risk_battery",
            data_hash=data_hash,
            config_hash=cfg_hash,
            prereg_id=prereg_id,
        )

    if kill_switch is not None and kill_switch.state != KillSwitchState.ACTIVE:
        # Record the context note BEFORE handing the payload to record_result, so
        # the logged result is complete and we never rely on mutating a dict the
        # registry has already taken a reference to.
        result_payload["caller_kill_switch_note"] = (
            "caller-supplied kill switch was engaged at "
            f"{kill_switch.state.value}; the battery drives its own fresh switch "
            "per scenario, so this is recorded for context only"
        )

    from registry.guard import registered_experiment

    with registered_experiment(
        registry, prereg_id, run_metadata, kind=TrialKind.OTHER
    ) as trial_ctx:
        trial_ctx.record_result(result_payload)

    return RiskVerificationResult(
        all_passed=all_passed,
        n_scenarios=n_scenarios,
        failures=tuple(failures),
        trial_id=trial_ctx.trial_id,
    )
