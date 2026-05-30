"""Signal parity + the paper-trading promotion gate (Stage 14).

Plain English: paper trading is the ceiling of this build -- an approved strategy
runs on SIMULATED money, one bar at a time, and never on real money. The whole
point of this module is to PROVE that the strategy behaves the SAME when it runs
"live-like" (deciding only from the bars it has seen so far) as it did in the
whole-frame backtest. That match is called SIGNAL PARITY. If the bar-by-bar paper
path decides differently than the whole-frame backtest, either the paper code
drifted or the strategy was secretly peeking at future bars -- both are NO-GO.

This file does two things:

  1. ``check_signal_parity`` compares the per-bar target weights the streaming
     paper engine decided against the target weights the whole-frame backtest
     decided, cell by cell (one cell is one timestamp/symbol pair). They must
     agree everywhere they overlap, and there must be at least one cell to
     compare -- you cannot certify parity you never checked, so an empty
     comparison FAILS by default.

  2. ``run_paper_gate`` runs the streaming paper session through the Stage 13
     pre-trade risk gate, checks signal parity against the whole-frame backtest,
     confirms live trading is still firmly disabled, logs exactly one paper-run
     trial in the platform logbook under the fail-closed contract, and records a
     GO / NO_GO decision at the paper gate (GO only when parity holds AND the
     live path is still shut off). On a GO, it spends a sliver of the family-wise
     error budget, linked to the decision.

No real-money path exists: the paper engine fills only through the simulated
broker, and this gate asserts the live-disabled guard still raises after the run.

DEPENDENCIES: stdlib + numpy + pandas. Guards RAISE (ValueError), never bare
``assert`` (the suite runs under ``python -O``, which strips asserts).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from live import assert_live_disabled
from registry.schema import (
    Decision,
    RegistryError,
    TrialKind,
    UnregisteredExperimentError,
)

if TYPE_CHECKING:
    from registry.error_budget import ErrorBudget
    from registry.trial_registry import TrialRegistry
    from risk.pre_trade_gate import RiskLimits
    from strategies.base import Strategy

__all__ = [
    "SignalParityResult",
    "PaperGateResult",
    "check_signal_parity",
    "backtest_targets_from_signals",
    "run_paper_gate",
]


# ---------------------------------------------------------------------------
# Signal-parity result + check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalParityResult:
    """The verdict on whether the paper path decided exactly like the backtest.

    Plain English: this says whether the strategy's bar-by-bar (live-like)
    decisions matched its whole-frame backtest decisions everywhere the two
    overlap. ``parity_passed`` is True only when every compared cell agreed within
    tolerance AND there was at least one cell to compare. ``mismatched`` lists the
    offending timestamp/symbol cells (with both the paper and backtest weight) so a
    reviewer can see exactly where the live-like path drifted or peeked.

    Fields:
        parity_passed: True only if every compared cell agrees within tolerance and
            at least one cell was compared.
        n_compared: how many (timestamp, symbol) cells were compared (the overlap).
        n_mismatches: how many of those cells disagreed beyond tolerance.
        max_abs_diff: the largest absolute weight difference over the compared
            cells (0.0 when nothing was compared).
        tolerance: the absolute weight tolerance a cell had to agree within.
        mismatched: list of dicts ``{timestamp, symbol, paper, backtest}`` for each
            disagreeing cell (JSON-safe; timestamps rendered as ISO strings).
        reason: a plain-English one-line summary of the verdict.
    """

    parity_passed: bool
    n_compared: int
    n_mismatches: int
    max_abs_diff: float
    tolerance: float
    mismatched: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the parity result."""
        return {
            "parity_passed": bool(self.parity_passed),
            "n_compared": int(self.n_compared),
            "n_mismatches": int(self.n_mismatches),
            "max_abs_diff": float(self.max_abs_diff),
            "tolerance": float(self.tolerance),
            "mismatched": [dict(m) for m in self.mismatched],
            "reason": str(self.reason),
        }


def _iso(value: Any) -> str:
    """Render a timestamp (or any value) as a stable JSON-safe string.

    pandas Timestamps serialize via ``isoformat``; everything else falls back to
    ``str`` so the mismatch list is always JSON-safe regardless of index dtype.
    """
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return str(isoformat())
    return str(value)


def check_signal_parity(
    paper_targets: "pd.DataFrame",
    backtest_targets: "pd.DataFrame",
    *,
    tolerance: float = 1e-9,
) -> SignalParityResult:
    """Compare per-bar paper target weights against the whole-frame backtest ones.

    Plain English: both arguments are tables of "what fraction of the book the
    strategy wanted to hold in each symbol, at each bar" -- ``paper_targets`` is
    what the live-like bar-by-bar engine decided, ``backtest_targets`` is what the
    whole-frame backtest decided. This walks every cell the two tables share (one
    cell = one timestamp/symbol pair) and confirms the paper weight equals the
    backtest weight within ``tolerance``. A divergence beyond tolerance is a
    mismatch -- it means the live-like path drifted from the backtest, or the
    strategy was peeking at the future, both of which are disqualifying.

    Parity passes only when EVERY compared cell agrees AND there is at least one
    cell to compare. An empty comparison (no shared cells) FAILS by default: you
    cannot certify parity you never checked.

    Args:
        paper_targets: timestamps x symbols DataFrame from the streaming paper
            engine (``PaperRunResult.target_weights``).
        backtest_targets: timestamps x symbols DataFrame from the whole-frame
            backtest (use :func:`backtest_targets_from_signals` to build it).
        tolerance: absolute weight tolerance each compared cell must agree within.

    Returns:
        A :class:`SignalParityResult` describing the comparison.

    Raises:
        ValueError: if either argument is not a DataFrame or tolerance < 0.
    """
    if not isinstance(paper_targets, pd.DataFrame):
        raise ValueError(
            "check_signal_parity requires paper_targets to be a pandas DataFrame; "
            f"got {type(paper_targets).__name__}."
        )
    if not isinstance(backtest_targets, pd.DataFrame):
        raise ValueError(
            "check_signal_parity requires backtest_targets to be a pandas "
            f"DataFrame; got {type(backtest_targets).__name__}."
        )
    if tolerance < 0.0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance!r}.")

    # Common cells = shared timestamps x shared symbols. We only certify parity
    # over the overlap; a cell present in one frame but not the other is outside
    # the comparison (and an entirely empty overlap is a default-fail below).
    common_index = paper_targets.index.intersection(backtest_targets.index)
    common_cols = paper_targets.columns.intersection(backtest_targets.columns)

    mismatched: list[dict[str, Any]] = []
    n_compared = 0
    max_abs_diff = 0.0

    for ts in common_index:
        for sym in common_cols:
            paper_val = paper_targets.at[ts, sym]
            bt_val = backtest_targets.at[ts, sym]
            # Treat a missing (NaN) decision as "no position" (0.0): a strategy
            # that emits no target for a cell means flat, exactly like the
            # SignalFrame default. This keeps warmup bars (NaN in one rendering,
            # 0.0 in the other) from being spurious mismatches when they agree.
            paper_f = 0.0 if _is_nan(paper_val) else float(paper_val)
            bt_f = 0.0 if _is_nan(bt_val) else float(bt_val)
            n_compared += 1
            diff = abs(paper_f - bt_f)
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > tolerance:
                mismatched.append(
                    {
                        "timestamp": _iso(ts),
                        "symbol": str(sym),
                        "paper": paper_f,
                        "backtest": bt_f,
                    }
                )

    n_mismatches = len(mismatched)

    if n_compared == 0:
        return SignalParityResult(
            parity_passed=False,
            n_compared=0,
            n_mismatches=0,
            max_abs_diff=0.0,
            tolerance=float(tolerance),
            mismatched=tuple(),
            reason=(
                "no common (timestamp, symbol) cells to compare; parity cannot be "
                "certified on an empty comparison (default-fail)."
            ),
        )

    parity_passed = n_mismatches == 0
    if parity_passed:
        reason = (
            f"all {n_compared} compared cells agreed within tolerance "
            f"{tolerance}; paper decisions match the whole-frame backtest."
        )
    else:
        reason = (
            f"{n_mismatches} of {n_compared} compared cells diverged beyond "
            f"tolerance {tolerance} (max abs diff {max_abs_diff}); the paper path "
            "did not match the whole-frame backtest -- drift or look-ahead."
        )

    return SignalParityResult(
        parity_passed=parity_passed,
        n_compared=n_compared,
        n_mismatches=n_mismatches,
        max_abs_diff=float(max_abs_diff),
        tolerance=float(tolerance),
        mismatched=tuple(mismatched),
        reason=reason,
    )


def _is_nan(value: Any) -> bool:
    """True if ``value`` is a float NaN (tolerant of non-float cells)."""
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def backtest_targets_from_signals(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
) -> "pd.DataFrame":
    """Render a whole-frame ``SignalFrame`` to a timestamps x symbols target table.

    Plain English: run the strategy ONCE over the full price history (the way the
    backtest sees it -- the whole frame at once) and reshape the "what to hold,
    and when" decisions into the same table shape the streaming paper engine
    produces, so the two can be compared cell for cell. Rows are the distinct bar
    timestamps (sorted oldest first), columns are the symbols (sorted), and each
    cell is the target weight the strategy decided for that bar and symbol.

    This is deliberately the WHOLE-FRAME view: the paper engine builds its own
    table bar by bar from the data prefix, and parity proves the two match.

    Args:
        strategy: the strategy to run over the full frame.
        params: the single parameter set to run.
        data: a canonical long-format OHLCV frame (timestamp index, ``symbol``
            column).

    Returns:
        A pandas DataFrame indexed by timestamp (sorted) with one float column per
        symbol (sorted). Cells with no decided target default to 0.0 (flat).

    Raises:
        ValueError: if ``data`` is missing the ``symbol`` column.
    """
    if "symbol" not in data.columns:
        raise ValueError(
            "backtest_targets_from_signals requires a canonical frame with a "
            f"'symbol' column; got columns {list(data.columns)}."
        )

    signals = strategy.generate_signals(data, params)
    # Long-only guard: a negative target is an illegal short and must not slip
    # through into the comparison (charter section 0 / 6.1).
    signals.assert_long_only()

    timestamps = pd.DatetimeIndex(data.index).unique().sort_values()
    symbols = sorted(str(s) for s in data["symbol"].unique())

    frame = pd.DataFrame(
        0.0,
        index=timestamps,
        columns=symbols,
        dtype="float64",
    )
    for (ts, sym), weight in signals.targets.items():
        ts_key = pd.Timestamp(ts)
        sym_key = str(sym)
        if ts_key in frame.index and sym_key in frame.columns:
            frame.at[ts_key, sym_key] = float(weight)
    frame.index.name = "timestamp"
    return frame


# ---------------------------------------------------------------------------
# Paper-gate result + the gate itself
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PaperGateResult:
    """The outcome of running the full paper-promotion gate once.

    Plain English: this is the gate's answer on whether a strategy may run on
    SIMULATED money. ``verdict`` is GO only when the live-like paper path matched
    the whole-frame backtest (parity held) AND the live-trading path is still
    firmly shut off; otherwise NO_GO. It carries the parity detail, the paper
    metrics, the ids of the one logged paper-run trial and the paper-gate decision,
    and how much error budget the GO spent (0.0 on a NO_GO).

    Fields:
        verdict: "GO" or "NO_GO".
        parity: the signal-parity result, as a JSON-safe dict.
        paper_metrics: the metric bundle from the paper run.
        live_disabled_confirmed: True if ``assert_live_disabled()`` still raised
            after the paper run (no real-money path was opened).
        trial_id: the logged paper-run trial id (or None on a throwaway run).
        decision_id: the logged paper-gate decision id.
        alpha_spent: error budget spent (only on a GO with a budget supplied).
    """

    verdict: str
    parity: dict[str, Any]
    paper_metrics: dict[str, Any]
    live_disabled_confirmed: bool
    trial_id: Optional[str]
    decision_id: Optional[str]
    alpha_spent: float

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the paper-gate result."""
        return {
            "verdict": str(self.verdict),
            "parity": dict(self.parity),
            "paper_metrics": dict(self.paper_metrics),
            "live_disabled_confirmed": bool(self.live_disabled_confirmed),
            "trial_id": self.trial_id,
            "decision_id": self.decision_id,
            "alpha_spent": float(self.alpha_spent),
        }


def _confirm_live_disabled() -> bool:
    """Return True iff ``assert_live_disabled()`` still raises (no live path open).

    The whole build's safety story rests on live trading being off. If the guard
    did NOT raise, a real-money path appears reachable and we RAISE rather than
    quietly record a broken invariant.
    """
    try:
        assert_live_disabled()
    except RuntimeError:
        return True
    raise RuntimeError(
        "assert_live_disabled() did not raise; live trading appears enabled, which "
        "violates the research-only build invariant the paper gate relies on."
    )


def run_paper_gate(
    registry: "TrialRegistry",
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    *,
    limits: "RiskLimits",
    prereg_id: Optional[str] = None,
    run_metadata: Any = None,
    budget: Optional["ErrorBudget"] = None,
    alpha_cost: float = 0.0,
    allow_unregistered: bool = False,
    tolerance: float = 1e-9,
    initial_capital: float = 100_000.0,
    seed: int = 0,
) -> PaperGateResult:
    """Run the paper-promotion gate: stream, prove parity, confirm live is off, log.

    Plain English: this is the ONLY sanctioned way a strategy is cleared to run on
    SIMULATED money. It (1) runs the strategy bar by bar through the simulated
    paper engine, every order going through the Stage 13 pre-trade risk gate;
    (2) re-runs the strategy over the whole frame the way the backtest does and
    proves the bar-by-bar decisions match (signal parity); (3) confirms the
    live-trading path is still firmly shut off; (4) logs exactly ONE paper-run
    trial in the platform logbook under the fail-closed contract, carrying the
    paper metrics, the parity result, and the live-disabled confirmation; and
    (5) records a GO / NO_GO decision at the paper gate. The verdict is GO only
    when parity held AND live is still disabled; otherwise NO_GO. On a GO with a
    budget supplied, it spends ``alpha_cost`` of the family-wise error budget,
    linked to the decision (the decision is logged first to obtain its id, then
    the ledger row references that exact decision).

    Family-wise error budget rules:
      - A budget-tracked gate must declare a positive ``alpha_cost``; a budget
        with ``alpha_cost <= 0`` is refused (ValueError) so a GO can never
        promote for free and silently undercut the multiple-testing budget.
      - If a GO's ``alpha_cost`` would overdraw the budget, the GO is DOWNGRADED
        to NO_GO (room is checked first), nothing is spent, no ledger row is
        written, and the budget is left untouched. The downgrade happens before
        the trial is recorded, so a registered run's trial verdict and the
        decision verdict are both NO_GO. No ``BudgetExhaustedError`` escapes.
      - When ``budget`` is None, no budget tracking happens and ``alpha_spent``
        stays 0.0.

    Registry behavior (FAIL-CLOSED, mirroring the rest of the platform):
      - registry + prereg_id + run_metadata supplied: the paper-run trial is
        logged inside the fail-closed guard as one ``kind=OTHER`` trial. (Passing
        the full registry args AND ``allow_unregistered=True`` is contradictory ->
        ValueError.)
      - SOME but not all of (prereg_id, run_metadata) supplied: a partial,
        misconfigured registration -> RegistryError (never silently downgraded).
      - a bare run (no prereg_id / run_metadata) with ``allow_unregistered=False``:
        UnregisteredExperimentError -- the paper run may not run off the books.
      - a bare run with ``allow_unregistered=True``: runs the streaming paper
        session and parity check WITHOUT logging a trial (a throwaway mechanics
        run; ``trial_id`` is None). The paper-gate decision is still logged so the
        verdict is auditable.

    Args:
        registry: the platform logbook the paper-run trial and decision are
            written to.
        strategy: the strategy under test.
        params: the single parameter set to run.
        data: a canonical long-format OHLCV frame.
        limits: the hard risk limits the pre-trade gate enforces on every order.
        prereg_id: the matching OPEN pre-registration id (required to register the
            trial).
        run_metadata: provenance for the trial (the five mandatory fields).
        budget: optional family-wise error budget; spent only on a GO.
        alpha_cost: how much budget a GO spends (must be > 0 to actually spend).
        allow_unregistered: explicit, loud opt-out for a throwaway unregistered run
            (never admissible as evidence).
        tolerance: the parity weight tolerance.
        initial_capital: starting cash for the paper run.
        seed: recorded for reproducibility; the paper run is deterministic.

    Returns:
        A :class:`PaperGateResult`.

    Raises:
        ValueError: full registry args AND ``allow_unregistered=True``; or a
            budget supplied with ``alpha_cost <= 0`` (no free GO).
        RegistryError: a partial registration (only some registry args supplied).
        UnregisteredExperimentError: a bare run with no opt-out.
    """
    # Import the streaming paper engine here (not at module top) so this module is
    # importable before the sibling lands, and so a missing sibling surfaces as a
    # clear import error only when the gate is actually run.
    from live.paper_trading import run_paper_session
    from risk.kill_switch import KillSwitch
    from risk.pre_trade_gate import PreTradeRiskGate

    # --- No free GO: a budget-tracked paper gate must declare a positive cost. ---
    # If a budget is supplied but alpha_cost <= 0, a GO would promote for FREE and
    # silently undercut the family-wise multiple-testing budget. Refuse up front so
    # "a GO against a budget always spends" holds by construction.
    if budget is not None and alpha_cost <= 0.0:
        raise ValueError(
            "run_paper_gate was given a budget but alpha_cost="
            f"{alpha_cost!r}; a budget-tracked paper gate must declare a POSITIVE "
            "promotion cost (a GO against a budget must always spend, never promote "
            "for free)."
        )

    # --- Fail-closed registration routing (decided up front). -----------------
    # An experiment may NEVER run off the books. Exactly two shapes are allowed:
    # fully registered (prereg_id + run_metadata + registry), or an explicit, loud
    # opt-out (allow_unregistered=True with no prereg/metadata). Every other shape
    # raises rather than silently downgrade.
    reg_args = {"prereg_id": prereg_id, "run_metadata": run_metadata}
    present = [name for name, value in reg_args.items() if value is not None]
    all_reg = len(present) == 2 and registry is not None

    if len(present) == 2:
        if registry is None:
            raise RegistryError(
                "run_paper_gate was given prereg_id and run_metadata but no "
                "registry; a registered paper run requires all three. Refusing to "
                "silently downgrade."
            )
        if allow_unregistered:
            raise ValueError(
                "run_paper_gate was given full registry arguments AND "
                "allow_unregistered=True; these are contradictory -- a run cannot "
                "both be registered and skip registration."
            )
    elif len(present) == 1:
        missing = [name for name in reg_args if name not in present]
        raise RegistryError(
            "run_paper_gate was given a PARTIAL registration: "
            f"{', '.join(present)} supplied but {', '.join(missing)} missing. A "
            "registered paper run requires BOTH prereg_id and run_metadata (plus a "
            "registry); the gate refuses to silently downgrade a partial "
            "registration to an unregistered run."
        )
    else:  # no prereg_id, no run_metadata
        if not allow_unregistered:
            raise UnregisteredExperimentError(
                "run_paper_gate refused: the paper run may not run off the books. "
                "Pass a registry, a matching OPEN prereg_id and run_metadata to log "
                "it as one paper-run trial, OR set allow_unregistered=True ONLY for "
                "a throwaway mechanics run that is never admissible as evidence."
            )

    # --- 1) Stream the paper session through the pre-trade risk gate. ---------
    gate = PreTradeRiskGate(limits, KillSwitch())
    paper = run_paper_session(
        strategy,
        params,
        data,
        risk_gate=gate,
        initial_capital=initial_capital,
        seed=seed,
        warmup=20,
    )
    paper_metrics = dict(paper.metrics)

    # --- 2) Build the whole-frame backtest targets and check parity. ----------
    backtest_targets = backtest_targets_from_signals(strategy, params, data)
    parity = check_signal_parity(
        paper.target_weights, backtest_targets, tolerance=tolerance
    )

    # --- 3) Confirm the live path is still firmly shut off. -------------------
    live_disabled_confirmed = _confirm_live_disabled()

    # --- The provisional verdict: GO only when parity held AND live is off. ----
    # This is PROVISIONAL: it may still be downgraded below if the family-wise
    # error budget cannot cover the promotion cost (exhaustion downgrade).
    go = parity.parity_passed and live_disabled_confirmed

    parity_dict = parity.to_dict()
    paper_summary = {
        "n_decision_bars": int(paper.n_decision_bars),
        "n_gate_rejections": int(paper.n_gate_rejections),
        "initial_capital": float(paper.initial_capital),
        "seed": int(paper.seed),
        "metrics": paper_metrics,
    }

    rationale_parts = [
        f"paper gate: parity_passed={parity.parity_passed}, "
        f"live_disabled_confirmed={live_disabled_confirmed}.",
        parity.reason,
    ]

    # --- Budget-exhaustion downgrade (decided BEFORE the trial is built). ------
    # When the provisional verdict is GO and a budget is supplied with a positive
    # cost, the promotion must fit inside the family-wise error budget. We CHECK
    # room first (never letting budget.spend raise out of the gate). If there is
    # not enough left, we DOWNGRADE the GO to NO_GO, spend nothing, and write no
    # ledger row. This happens before the trial result is built so a registered
    # run's logged trial verdict and the decision verdict are BOTH NO_GO -- no
    # "GO on paper / NO_GO in the log" split.
    budget_exhausted = False
    if go and budget is not None and alpha_cost > 0.0:
        if budget.remaining() < float(alpha_cost):
            go = False
            budget_exhausted = True
            rationale_parts.append(
                f"GO REFUSED: family-wise error budget exhausted "
                f"(remaining {budget.remaining()} < required {alpha_cost}); "
                "downgraded to NO_GO and nothing spent."
            )

    # --- The FINAL verdict drives both the logged trial and the decision. ------
    verdict = "GO" if go else "NO_GO"

    # --- 4) Log exactly ONE kind=OTHER paper-run trial (fail-closed). ---------
    result_payload: dict[str, Any] = {
        "paper_metrics": paper_metrics,
        "paper_summary": paper_summary,
        "signal_parity": parity_dict,
        "live_disabled_confirmed": bool(live_disabled_confirmed),
        "verdict": verdict,
        "budget_exhausted": bool(budget_exhausted),
    }

    trial_id: Optional[str] = None
    experiment_id: Optional[str] = None
    if all_reg:
        from registry.guard import registered_experiment

        with registered_experiment(
            registry, prereg_id, run_metadata, kind=TrialKind.OTHER
        ) as trial_ctx:
            trial_ctx.record_result(result_payload)
        trial_id = trial_ctx.trial_id
        experiment_id = getattr(run_metadata, "experiment_id", None)
    # (else: the bare opt-out path logs no trial; trial_id stays None.)

    # --- 5) Log the paper-gate decision FIRST, then spend against it. ----------
    # The decision is logged BEFORE the budget spend so we obtain the decision_id
    # and can link the ledger row to the exact decision that caused the spend
    # (the budget_ledger.decision_id was previously NULL). The decision must be
    # auditable even on the throwaway opt-out path, so it is logged regardless of
    # whether a trial was written. The experiment id is taken from the run
    # metadata when registered, else from the prereg, else a stable synthetic id
    # so the decision row is never anonymous.
    if experiment_id is None:
        experiment_id = _resolve_experiment_id(registry, prereg_id, strategy)

    # A final GO against a positive-cost budget always spends alpha_cost; every
    # other path spends nothing. (The provisional GO was already downgraded above
    # if the budget could not cover it, so this is exact.)
    will_spend = go and budget is not None and alpha_cost > 0.0
    alpha_spent = float(alpha_cost) if will_spend else 0.0
    if will_spend:
        rationale_parts.append(
            f"spent alpha {alpha_cost} of the family-wise error budget on GO."
        )

    evidence = {
        "signal_parity": parity_dict,
        "paper_summary": paper_summary,
        "live_disabled_confirmed": bool(live_disabled_confirmed),
        "trial_id": trial_id,
        "alpha_spent": alpha_spent,
        "budget_exhausted": bool(budget_exhausted),
    }

    decision = Decision(
        experiment_id=experiment_id,
        verdict=verdict,
        gate="paper",
        rationale=" ".join(rationale_parts),
        prereg_id=prereg_id,
        evidence_json=evidence,
        alpha_spent=alpha_spent,
        created_at=getattr(run_metadata, "created_at", None),
    )
    decision_id = registry.log_decision(decision)

    # --- 6) Spend the budget LAST, linked to the decision that caused it. ------
    # Room was pre-checked above, so this spend cannot raise BudgetExhaustedError.
    # The ledger row references decision_id, closing the dangling-spend audit hole.
    if will_spend:
        budget.spend(
            float(alpha_cost),
            reason=f"paper-gate GO for experiment {experiment_id}",
            decision_id=decision_id,
        )

    return PaperGateResult(
        verdict=verdict,
        parity=parity_dict,
        paper_metrics=paper_metrics,
        live_disabled_confirmed=live_disabled_confirmed,
        trial_id=trial_id,
        decision_id=decision_id,
        alpha_spent=alpha_spent,
    )


def _resolve_experiment_id(
    registry: "TrialRegistry",
    prereg_id: Optional[str],
    strategy: "Strategy",
) -> str:
    """Pick a non-empty experiment id for the decision row.

    Prefers the experiment id on the pre-registration (so the decision ties to the
    same experiment as the trial); falls back to a stable synthetic id derived from
    the strategy name so the decision is never anonymous on a throwaway run.
    """
    if prereg_id is not None:
        try:
            prereg = registry.get_preregistration(prereg_id)
            return prereg.experiment_id
        except RegistryError:
            pass
    name = getattr(strategy, "name", type(strategy).__name__)
    return f"paper_unregistered_{name}"
