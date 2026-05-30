"""Tests for the pre-trade risk gate + simulated verification battery (Builder B).

What these tests defend, in plain English:

  * NO ORDER MAY BYPASS THE GATE. There is exactly one sanctioned path from an
    order to a broker fill, and it always asks the gate first. A spy broker
    records its calls: an approved order calls the broker exactly once; every
    rejected order (each hard limit, each emergency-brake block) calls it ZERO
    times -- no fill, no position change.

  * EVERY HARD LIMIT REJECTS WHEN BREACHED, and an in-limits order in normal
    operation is APPROVED. A short, a daily-loss breach, an over-cap position, an
    over-cap resulting gross exposure, and an oversized order each get rejected
    with the right named limit.

  * THE EMERGENCY BRAKE IS WIRED IN. With the kill switch in each of its five
    intervention states the gate behaves correctly: the platform-off state
    rejects everything; the milder states reject opening orders but APPROVE a
    risk-reducing order that is otherwise in-limits; disabling one strategy
    blocks only that strategy.

  * DEFAULT POSTURE IS REJECT. The gate approves only when every check passes and
    names the first breach.

  * THE SIMULATED VERIFICATION IS LOGGED, FAIL-CLOSED. Running the full battery
    confirms every scenario behaves as charter requires, confirms live trading is
    still firmly disabled, and logs exactly one verification trial whose recorded
    result carries the per-scenario outcomes -- readable back from the registry.
    The fail-closed branches fire (bare run refused; register-and-skip refused).

Everything is offline and deterministic; an in-memory registry is used. Builder
A's ``risk.kill_switch`` may land in parallel; this file SKIPS (never ERRORS) if
it is briefly absent, because the gate imports it at module top level.
"""

from __future__ import annotations

import json

import pytest

# The gate imports risk.kill_switch at top level, so a missing sibling must SKIP
# this whole module rather than ERROR at collection. importorskip the sibling
# first, then the gate.
pytest.importorskip("risk.kill_switch")
ptg = pytest.importorskip("risk.pre_trade_gate")

from registry.schema import (  # noqa: E402
    PreRegistration,
    RegistryError,
    TrialKind,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry  # noqa: E402
from risk.kill_switch import KillSwitch  # noqa: E402

RiskLimits = ptg.RiskLimits
Order = ptg.Order
AccountState = ptg.AccountState
GateDecision = ptg.GateDecision
PreTradeRiskGate = ptg.PreTradeRiskGate
submit_order = ptg.submit_order
verify_risk_controls = ptg.verify_risk_controls
RiskVerificationResult = ptg.RiskVerificationResult


CREATED_AT = "2026-05-29T00:00:00+00:00"


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


def _limits() -> RiskLimits:
    """A roomy, unambiguous set of limits used across the gate tests."""
    return RiskLimits(
        max_position_weight=0.20,
        max_gross_exposure=1.00,
        max_order_notional=50_000.0,
        max_daily_loss_fraction=0.05,
        long_only=True,
    )


def _healthy_account() -> AccountState:
    """A book that breaches nothing on its own: flat day, low gross, AAA unheld."""
    return AccountState(
        weights={"OTHER": 0.10},
        gross_exposure=0.10,
        equity=1_000_000.0,
        daily_pnl_fraction=0.0,
    )


def _safe_order(strategy: str = "alpha", *, reducing: bool = False) -> Order:
    """A small order comfortably inside every limit."""
    return Order(
        strategy_name=strategy,
        symbol="AAA",
        target_weight=0.05,
        is_reducing=reducing,
        notional=10_000.0,
    )


def _gate(kill_switch: KillSwitch | None = None) -> PreTradeRiskGate:
    return PreTradeRiskGate(_limits(), kill_switch or KillSwitch())


class _SpyBroker:
    """A broker stand-in that records every order handed to it.

    Used to prove the no-bypass invariant: an approved order must call this
    exactly once; a rejected order must never call it.
    """

    def __init__(self) -> None:
        self.calls: list[Order] = []

    def __call__(self, order: Order) -> None:
        self.calls.append(order)


# ---------------------------------------------------------------------------
# 1) NO-BYPASS INVARIANT (load-bearing)
# ---------------------------------------------------------------------------


def test_approved_order_calls_broker_exactly_once():
    """An in-limits order in normal operation fills exactly once via submit_order."""
    spy = _SpyBroker()
    decision = submit_order(_safe_order(), _healthy_account(), _gate(), spy)
    assert decision.approved is True
    assert len(spy.calls) == 1
    assert spy.calls[0].symbol == "AAA"


def test_every_rejection_never_calls_broker():
    """Every kind of rejection (each limit + each kill-switch block) fills ZERO times.

    This is the no-bypass proof: a rejected order must never reach the broker.
    """
    limits = _limits()

    # One rejecting (order, account, kill_switch) case per rejection reason.
    short = Order("alpha", "AAA", -0.05, False, 10_000.0)
    loss_acct = AccountState({"OTHER": 0.1}, 0.1, 1_000_000.0, -0.06)
    over_pos = Order("alpha", "AAA", 0.30, False, 10_000.0)
    flat_acct = AccountState({}, 0.0, 1_000_000.0, 0.0)
    over_gross = Order("alpha", "AAA", 0.20, False, 10_000.0)
    near_full = AccountState({"OTHER": 0.95}, 0.95, 1_000_000.0, 0.0)
    over_notional = Order("alpha", "AAA", 0.05, False, 60_000.0)

    cases = [
        ("long_only", short, _healthy_account(), KillSwitch()),
        ("daily_loss_halt", _safe_order(), loss_acct, KillSwitch()),
        ("position_cap", over_pos, flat_acct, KillSwitch()),
        ("gross_exposure_cap", over_gross, near_full, KillSwitch()),
        ("order_notional_cap", over_notional, _healthy_account(), KillSwitch()),
    ]

    # Kill-switch blocks: platform off, strategy disabled, stop-new-orders.
    ks_off = KillSwitch()
    ks_off.disable_platform("test")
    cases.append(("platform_disabled", _safe_order(), _healthy_account(), ks_off))

    ks_strat = KillSwitch()
    ks_strat.disable_strategy("alpha", "test")
    cases.append(
        ("strategy_disabled", _safe_order("alpha"), _healthy_account(), ks_strat)
    )

    ks_stop = KillSwitch()
    ks_stop.stop_new_orders("test")
    cases.append(
        ("kill_switch_block", _safe_order(reducing=False), _healthy_account(), ks_stop)
    )

    for expected_limit, order, account, ks in cases:
        spy = _SpyBroker()
        gate = PreTradeRiskGate(limits, ks)
        decision = submit_order(order, account, gate, spy)
        assert decision.approved is False, expected_limit
        assert decision.limit_breached == expected_limit, expected_limit
        assert len(spy.calls) == 0, f"{expected_limit} reached the broker!"


def test_nan_or_inf_order_is_rejected_and_never_reaches_broker():
    """Non-finite values must not slip past the limit comparisons and fill.

    A NaN compares False to everything, so a NaN target weight / notional / account
    field would make every >/< limit check read 'no breach' and the order would be
    APPROVED and FILL. The gate must refuse any non-finite input up front. We drive
    every non-finite field and confirm each rejects with limit_breached
    'non_finite_input' and reaches the spy broker ZERO times.
    """
    nan = float("nan")
    inf = float("inf")
    cases = [
        ("nan target_weight", Order("alpha", "AAA", nan, False, 10_000.0), _healthy_account()),
        ("inf target_weight", Order("alpha", "AAA", inf, False, 10_000.0), _healthy_account()),
        ("nan notional", Order("alpha", "AAA", 0.05, False, nan), _healthy_account()),
        ("nan daily_pnl", _safe_order(), AccountState({"OTHER": 0.1}, 0.1, 1_000_000.0, nan)),
        ("nan gross", _safe_order(), AccountState({"OTHER": 0.1}, nan, 1_000_000.0, 0.0)),
    ]
    for label, order, account in cases:
        spy = _SpyBroker()
        decision = submit_order(order, account, _gate(), spy)
        assert decision.approved is False, label
        assert decision.limit_breached == "non_finite_input", label
        assert len(spy.calls) == 0, f"{label} reached the broker!"


# ---------------------------------------------------------------------------
# 2) EVERY HARD LIMIT: approve + reject with correct limit_breached
# ---------------------------------------------------------------------------


def test_active_in_limits_order_is_approved():
    """An order inside every limit, switch in normal operation, is APPROVED."""
    decision = _gate().check(_safe_order(), _healthy_account())
    assert decision.approved is True
    assert decision.limit_breached is None
    assert decision.reason == "all pre-trade checks passed"


def test_long_only_rejects_short():
    """A negative target weight (a short) is rejected -- shorts are blocked."""
    decision = _gate().check(
        Order("alpha", "AAA", -0.05, False, 10_000.0), _healthy_account()
    )
    assert decision.approved is False
    assert decision.limit_breached == "long_only"


def test_long_only_allows_long():
    """A long order within limits is approved (the approve half of long-only)."""
    decision = _gate().check(_safe_order(), _healthy_account())
    assert decision.approved is True


def test_daily_loss_within_threshold_approved():
    """Down less than the halt threshold -> still allowed."""
    acct = AccountState({"OTHER": 0.1}, 0.1, 1_000_000.0, -0.02)
    decision = _gate().check(_safe_order(), acct)
    assert decision.approved is True


def test_daily_loss_breach_rejected():
    """Down at or past the halt threshold -> trading halted for the day."""
    acct = AccountState({"OTHER": 0.1}, 0.1, 1_000_000.0, -0.06)
    decision = _gate().check(_safe_order(), acct)
    assert decision.approved is False
    assert decision.limit_breached == "daily_loss_halt"


def test_daily_loss_exactly_at_threshold_rejected():
    """Exactly at the threshold counts as halted (<= boundary is inclusive)."""
    acct = AccountState({"OTHER": 0.1}, 0.1, 1_000_000.0, -0.05)
    decision = _gate().check(_safe_order(), acct)
    assert decision.approved is False
    assert decision.limit_breached == "daily_loss_halt"


def test_position_cap_under_approved_over_rejected():
    """A weight under the position cap approves; over it rejects (named)."""
    under = _gate().check(_safe_order(), _healthy_account())
    assert under.approved is True

    flat = AccountState({}, 0.0, 1_000_000.0, 0.0)
    over = _gate().check(Order("alpha", "AAA", 0.30, False, 10_000.0), flat)
    assert over.approved is False
    assert over.limit_breached == "position_cap"


def test_gross_exposure_cap_rejected_when_resulting_gross_over():
    """A weight within the position cap but pushing total exposure over rejects."""
    # AAA at 0.20 (== position cap, so position passes) on top of 0.95 gross of
    # OTHER -> resulting gross 1.15 > 1.00 ceiling.
    near_full = AccountState({"OTHER": 0.95}, 0.95, 1_000_000.0, 0.0)
    decision = _gate().check(Order("alpha", "AAA", 0.20, False, 10_000.0), near_full)
    assert decision.approved is False
    assert decision.limit_breached == "gross_exposure_cap"


def test_reducing_order_lowers_resulting_gross():
    """Trimming an existing position lowers resulting gross, so it can pass.

    AAA already at 0.30 inside a gross of 1.00; trimming AAA to 0.10 drops the
    resulting gross to 0.80 (< the 1.00 ceiling), so an otherwise-fine reducing
    order is approved -- proof the resulting-gross math accounts for the symbol's
    existing weight.
    """
    acct = AccountState({"AAA": 0.30, "OTHER": 0.70}, 1.00, 1_000_000.0, 0.0)
    # Note position cap is 0.20; trim AAA to 0.10 (under cap) so position passes
    # and the resulting gross is 1.00 - 0.30 + 0.10 = 0.80.
    decision = _gate().check(
        Order("alpha", "AAA", 0.10, True, 10_000.0), acct
    )
    assert decision.approved is True


def test_order_notional_cap_rejected():
    """An order whose cash size exceeds the per-order ceiling rejects (named)."""
    decision = _gate().check(
        Order("alpha", "AAA", 0.05, False, 60_000.0), _healthy_account()
    )
    assert decision.approved is False
    assert decision.limit_breached == "order_notional_cap"


def test_first_breach_wins_kill_switch_before_limits():
    """When several rules would fire, the FIRST in order wins (kill switch first).

    An order that is BOTH a short AND submitted while the platform is fully off
    is rejected for the platform being off (check 1), not for being a short
    (check 2) -- proving the documented check order.
    """
    ks = KillSwitch()
    ks.disable_platform("test")
    gate = PreTradeRiskGate(_limits(), ks)
    decision = gate.check(Order("alpha", "AAA", -0.05, False, 10_000.0), _healthy_account())
    assert decision.approved is False
    assert decision.limit_breached == "platform_disabled"


# ---------------------------------------------------------------------------
# 3) KILL SWITCH WIRED IN: all five states
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transition", ["stop_new_orders", "cancel_open", "flatten"])
def test_milder_states_reject_opening_allow_reducing(transition):
    """STOP_NEW_ORDERS / CANCEL_OPEN / FLATTEN block opening but allow reducing.

    You may always cut risk: an in-limits risk-reducing order is approved under
    each of these states, while an opening order is rejected.
    """
    ks = KillSwitch()
    getattr(ks, transition)("test")
    gate = PreTradeRiskGate(_limits(), ks)

    opening = gate.check(_safe_order(reducing=False), _healthy_account())
    assert opening.approved is False
    assert opening.limit_breached == "kill_switch_block"

    reducing = gate.check(_safe_order(reducing=True), _healthy_account())
    assert reducing.approved is True
    assert reducing.limit_breached is None


def test_disable_strategy_is_surgical_others_keep_trading():
    """Disabling one strategy blocks it entirely; every OTHER strategy is unaffected.

    Disabling a strategy is surgical: the named strategy is fully off (both opening
    and reducing), but the PLATFORM stays ACTIVE, so any other strategy keeps
    operating normally -- it may both cut risk AND open new risk. This is exactly
    what distinguishes DISABLE_STRATEGY (kill one) from STOP_NEW_ORDERS (pause all),
    and it is what a multi-strategy paper book needs: kill the misbehaving strategy,
    let the rest run.
    """
    ks = KillSwitch()
    ks.disable_strategy("alpha", "test")
    gate = PreTradeRiskGate(_limits(), ks)

    # The disabled strategy is blocked outright (even a reducing order).
    blocked = gate.check(_safe_order("alpha"), _healthy_account())
    assert blocked.approved is False
    assert blocked.limit_breached == "strategy_disabled"
    blocked_reduce = gate.check(_safe_order("alpha", reducing=True), _healthy_account())
    assert blocked_reduce.approved is False
    assert blocked_reduce.limit_breached == "strategy_disabled"

    # Another strategy is fully operational: it may cut risk AND open new risk.
    other_reduce = gate.check(_safe_order("beta", reducing=True), _healthy_account())
    assert other_reduce.approved is True
    other_open = gate.check(_safe_order("beta", reducing=False), _healthy_account())
    assert other_open.approved is True


def test_disable_platform_rejects_everything_including_reducing():
    """The platform-off state rejects every order, even a risk-reducing one."""
    ks = KillSwitch()
    ks.disable_platform("test")
    gate = PreTradeRiskGate(_limits(), ks)

    for reducing in (False, True):
        decision = gate.check(_safe_order(reducing=reducing), _healthy_account())
        assert decision.approved is False
        assert decision.limit_breached == "platform_disabled"


# ---------------------------------------------------------------------------
# 4) GUARDS RAISE (survive -O, never bare assert)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_position_weight": 0.0},
        {"max_position_weight": 1.5},
        {"max_gross_exposure": 0.0},
        {"max_order_notional": 0.0},
        {"max_daily_loss_fraction": 0.0},
        {"max_daily_loss_fraction": 1.5},
    ],
)
def test_risk_limits_guards_raise(kwargs):
    """Out-of-range limits raise ValueError (a disabled limit is a safety hole)."""
    base = {
        "max_position_weight": 0.2,
        "max_gross_exposure": 1.0,
        "max_order_notional": 50_000.0,
        "max_daily_loss_fraction": 0.05,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        RiskLimits(**base)


def test_order_and_account_guards_raise():
    """Bad order / account fields raise ValueError, not a silent bad state."""
    with pytest.raises(ValueError):
        Order("", "AAA", 0.05, False, 10_000.0)  # empty strategy
    with pytest.raises(ValueError):
        Order("alpha", "", 0.05, False, 10_000.0)  # empty symbol
    with pytest.raises(ValueError):
        Order("alpha", "AAA", 0.05, False, -1.0)  # negative notional
    with pytest.raises(ValueError):
        AccountState({}, 0.0, 0.0, 0.0)  # non-positive equity
    with pytest.raises(ValueError):
        AccountState({}, -0.1, 1_000.0, 0.0)  # negative gross


def test_submit_order_rejects_bad_callable():
    """submit_order guards its broker argument (must be callable)."""
    with pytest.raises(ValueError):
        submit_order(_safe_order(), _healthy_account(), _gate(), "not-callable")


# ---------------------------------------------------------------------------
# 5) to_dict() JSON-safe + determinism
# ---------------------------------------------------------------------------


def test_gate_decision_to_dict_is_json_safe():
    """A decision serializes to plain JSON and round-trips its fields."""
    decision = _gate().check(_safe_order(), _healthy_account())
    payload = decision.to_dict()
    text = json.dumps(payload)  # must not raise
    back = json.loads(text)
    assert back["approved"] is True
    assert back["limit_breached"] is None
    assert back["symbol"] == "AAA"


def test_value_objects_to_dict_json_safe():
    """RiskLimits / Order / AccountState all serialize to plain JSON."""
    json.dumps(_limits().to_dict())
    json.dumps(_safe_order().to_dict())
    json.dumps(_healthy_account().to_dict())


def test_gate_is_deterministic():
    """Identical inputs -> identical decisions (frozen value objects)."""
    a = _gate().check(_safe_order(), _healthy_account())
    b = _gate().check(_safe_order(), _healthy_account())
    assert a == b


# ---------------------------------------------------------------------------
# 6) VERIFICATION BATTERY (fail-closed, logged, readable back)
# ---------------------------------------------------------------------------


def _make_registered_context() -> tuple[TrialRegistry, str]:
    """Build an in-memory registry with an OPEN pre-registration for the battery."""
    registry = TrialRegistry(db_path=None)
    prereg_id = registry.create_preregistration(
        PreRegistration(
            experiment_id="exp_20260529_risk_gate_verify_00000000",
            candidate_desc="stage 13 pre-trade risk gate simulated verification",
            metric="all_passed",
            threshold_json={"all_passed": True},
            gate="research",
            created_at=CREATED_AT,
        )
    )
    return registry, prereg_id


def test_verify_risk_controls_all_passed_and_logs_one_trial():
    """The full battery passes and logs exactly one kind=OTHER verification trial.

    The recorded result is readable back from the registry and carries each
    scenario's outcome plus the confirmation that live trading stays disabled.
    """
    registry, prereg_id = _make_registered_context()

    result = verify_risk_controls(
        registry, limits=_limits(), prereg_id=prereg_id
    )

    assert isinstance(result, RiskVerificationResult)
    assert result.all_passed is True
    assert result.failures == ()
    # The battery covers every hard limit (approve+reject) and all five switch
    # states, so it is comfortably more than a handful of scenarios.
    assert result.n_scenarios >= 18
    assert result.trial_id is not None

    # Exactly one OTHER trial logged.
    assert registry.count_trials(kind=TrialKind.OTHER) == 1
    trials = registry.list_trials(kind=TrialKind.OTHER)
    assert len(trials) == 1
    trial = trials[0]
    assert trial.trial_id == result.trial_id

    # The recorded result carries the per-scenario outcomes + the live canary.
    rj = trial.result_json
    assert rj is not None
    assert rj["all_passed"] is True
    assert rj["live_trading_disabled_confirmed"] is True
    assert rj["n_scenarios"] == result.n_scenarios
    assert len(rj["scenarios"]) == result.n_scenarios
    # Every scenario matched its expectation.
    assert all(s["matched"] for s in rj["scenarios"])
    # Spot-check that the named hard limits and switch states are all exercised.
    names = {s["name"] for s in rj["scenarios"]}
    for expected in (
        "long_only_short_rejected",
        "daily_loss_breach_rejected",
        "position_cap_over_rejected",
        "gross_exposure_over_rejected",
        "order_notional_over_rejected",
        "ks_disable_platform_opening_rejected",
        "ks_stop_new_orders_reducing_approved",
    ):
        assert expected in names, expected

    # The pre-registration was consumed (open -> consumed), linked to the trial.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id


def test_verify_risk_controls_result_to_dict_json_safe():
    """The verification result serializes to plain JSON."""
    registry, prereg_id = _make_registered_context()
    result = verify_risk_controls(registry, limits=_limits(), prereg_id=prereg_id)
    json.dumps(result.to_dict())  # must not raise


def test_verify_bare_run_without_opt_out_is_refused():
    """A bare verification (no prereg, no opt-out) cannot run off the books."""
    registry, _ = _make_registered_context()
    with pytest.raises(UnregisteredExperimentError):
        verify_risk_controls(registry, limits=_limits())


def test_verify_register_and_skip_is_contradictory():
    """Supplying a prereg AND allow_unregistered=True is refused (incoherent)."""
    registry, prereg_id = _make_registered_context()
    with pytest.raises(ValueError):
        verify_risk_controls(
            registry,
            limits=_limits(),
            prereg_id=prereg_id,
            allow_unregistered=True,
        )


def test_verify_prereg_without_registry_is_refused():
    """A prereg id with no registry is a partial registration and is refused."""
    with pytest.raises(RegistryError):
        verify_risk_controls(None, limits=_limits(), prereg_id="prereg_x")


def test_verify_unregistered_opt_out_runs_without_logging():
    """The explicit opt-out runs the battery but logs no trial (trial_id None)."""
    registry, _ = _make_registered_context()
    result = verify_risk_controls(
        registry, limits=_limits(), allow_unregistered=True
    )
    assert result.all_passed is True
    assert result.trial_id is None
    assert registry.count_trials(kind=TrialKind.OTHER) == 0


def test_verify_is_deterministic_across_runs():
    """Two registered runs produce identical scenario outcomes (deterministic)."""
    reg1, p1 = _make_registered_context()
    reg2, p2 = _make_registered_context()
    r1 = verify_risk_controls(reg1, limits=_limits(), prereg_id=p1)
    r2 = verify_risk_controls(reg2, limits=_limits(), prereg_id=p2)
    s1 = reg1.list_trials(kind=TrialKind.OTHER)[0].result_json["scenarios"]
    s2 = reg2.list_trials(kind=TrialKind.OTHER)[0].result_json["scenarios"]
    assert s1 == s2
    assert r1.all_passed == r2.all_passed is True


def test_live_trading_stays_disabled_during_verification():
    """The live-path canary: assert_live_disabled() still raises (no live path)."""
    from live import assert_live_disabled

    with pytest.raises(RuntimeError):
        assert_live_disabled()
