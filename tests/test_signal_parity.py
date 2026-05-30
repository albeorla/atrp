"""Tests for signal parity + the paper gate (Builder B, Stage 14).

What these tests defend, in plain English:

  * A clean, point-in-time strategy decides the SAME thing bar-by-bar (live-like)
    as it does over the whole frame: signal parity PASSES, with the offending-cell
    list empty.

  * A strategy that peeks at the future -- its decision for a bar changes once it
    can see later bars -- FAILS parity, and the failing timestamp/symbol cells are
    listed. This is the non-vacuity proof: parity actually bites.

  * An empty / non-overlapping comparison cannot certify parity (default-fail): you
    cannot vouch for cells you never compared.

  * ``run_paper_gate`` on a clean strategy logs exactly one paper-run trial
    (kind=OTHER) and one decision at gate="paper" with verdict GO, the parity
    result recorded, and the live-disabled confirmation True.

  * A parity-failing strategy through the gate yields NO_GO, and the live-disabled
    guard still raises throughout.

  * On a GO with a budget, the error budget's remaining drops by exactly the alpha
    cost; on a NO_GO, nothing is spent. The recorded decision carries the parity
    evidence.

  * The fail-closed contract fires: full args -> one trial; partial -> RegistryError;
    bare -> UnregisteredExperimentError; full + opt-out -> ValueError.

  * Guards RAISE (ValueError) and survive ``python -O``; result objects are frozen
    with JSON-safe ``to_dict``; everything is deterministic and offline.

All data is offline and deterministic (the synthetic adapter) and the registry is
in-memory. The sibling streaming paper engine (``live.paper_trading``) may land in
parallel; the paper-gate tests SKIP (never ERROR) if it is briefly absent.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from core.metadata import capture_run_metadata
from core.repro import config_hash as _config_hash
from core.repro import make_experiment_id
from data.downloader import SyntheticAdapter
from data.snapshot import make_snapshot
from data.storage import snapshot_ref
from live import assert_live_disabled
from live.signal_parity import (
    PaperGateResult,
    SignalParityResult,
    backtest_targets_from_signals,
    check_signal_parity,
    run_paper_gate,
)
from registry.error_budget import ErrorBudget
from registry.schema import (
    PreRegistration,
    RegistryError,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry
from risk.pre_trade_gate import RiskLimits
from strategies.base import SignalFrame, Strategy
from strategies.library import MovingAverageCrossover, RSIMeanReversion

SYMBOLS = ["AAA", "BBB"]
START = "2022-01-01"
END = "2023-12-31"
SEED = 7
CREATED_AT = "2025-01-02T00:00:00+00:00"


def _data(seed: int = SEED) -> pd.DataFrame:
    """A two-year deterministic synthetic series (comfortably past warmup)."""
    return SyntheticAdapter(seed=seed, annual_drift=0.10, annual_vol=0.25).fetch(
        SYMBOLS, START, END
    )


def _limits() -> RiskLimits:
    """Roomy limits so the gate approves the reference strategy's moves."""
    return RiskLimits(
        max_position_weight=1.0,
        max_gross_exposure=4.0,
        max_order_notional=10_000_000.0,
        max_daily_loss_fraction=0.99,
    )


# ---------------------------------------------------------------------------
# A deliberately FUTURE-PEEKING probe strategy (test fixture only).
# ---------------------------------------------------------------------------


class LookAheadProbe(Strategy):
    """A strategy that peeks at the future: NOT a real strategy, a test canary.

    Plain English: this recipe decides each bar's position by comparing today's
    close to the LAST close in whatever data it is handed. Over the whole frame
    that "last close" is the final bar of history (the future); but when the
    streaming paper engine hands it only the prefix up to bar i, that "last close"
    is bar i's own close. So its whole-frame decision and its bar-by-bar decision
    DIFFER on almost every bar -- exactly the look-ahead that parity must catch.

    It is long-only in shape (0.0 / 1.0 targets) so it is the LOOK-AHEAD, not a
    short, that parity flags.
    """

    name = "look_ahead_probe"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        frame = SignalFrame()
        for symbol, group in data.groupby("symbol", sort=True):
            close = group["close"].astype("float64").sort_index()
            if len(close) == 0:
                continue
            # PEEK: the comparison reference is the LAST close in the frame given.
            # Whole-frame -> final bar of history; prefix -> the prefix's last bar.
            last_close = float(close.iloc[-1])
            for ts, price in close.items():
                frame.set_target(ts, str(symbol), 1.0 if float(price) < last_close else 0.0)
        return frame


# ---------------------------------------------------------------------------
# Helpers to build per-bar target tables WITHOUT the sibling paper engine, so
# the parity-check tests run even before live.paper_trading lands.
# ---------------------------------------------------------------------------


def _streaming_targets(strategy: Strategy, params: dict, data: pd.DataFrame,
                       *, warmup: int = 20) -> pd.DataFrame:
    """Build the per-bar target table the way the streaming paper engine would.

    For each decision bar i (index >= warmup, with a next bar to fill on) compute
    the strategy's targets from ONLY the data prefix up to and including bar i, and
    record that bar's decided weights. This is a genuinely distinct, prefix-only
    path -- it never calls the backtest -- so comparing it to the whole-frame
    backtest is a real parity check.
    """
    timestamps = pd.DatetimeIndex(data.index).unique().sort_values()
    symbols = sorted(str(s) for s in data["symbol"].unique())
    rows: dict[pd.Timestamp, dict[str, float]] = {}
    n = len(timestamps)
    for i in range(n):
        if i < warmup or i >= n - 1:
            continue  # need warmup history and a next bar to fill on
        decision_bar = timestamps[i]
        prefix = data[data.index <= decision_bar]
        sf = strategy.generate_signals(prefix, params)
        rows[decision_bar] = {
            sym: float(sf.get_target(decision_bar, sym)) for sym in symbols
        }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=symbols)
    frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
    return frame.astype("float64")


# ===========================================================================
# 1) backtest_targets_from_signals: shape + content
# ===========================================================================


def test_backtest_targets_shape_matches_timestamps_x_symbols():
    """The whole-frame render is a timestamps-by-symbols float table, flat default."""
    data = _data()
    bt = backtest_targets_from_signals(MovingAverageCrossover(), {"fast": 10, "slow": 50}, data)

    expected_ts = pd.DatetimeIndex(data.index).unique().sort_values()
    assert list(bt.columns) == sorted(SYMBOLS)
    assert bt.index.equals(expected_ts)
    # All weights are 0.0 or 1.0 (long-only reference strategy), never negative.
    values = bt.to_numpy()
    assert ((values == 0.0) | (values == 1.0)).all()


def test_backtest_targets_missing_symbol_column_raises():
    """A frame with no 'symbol' column is refused (guard RAISES)."""
    data = _data().drop(columns=["symbol"])
    with pytest.raises(ValueError):
        backtest_targets_from_signals(MovingAverageCrossover(), {"fast": 10, "slow": 50}, data)


# ===========================================================================
# 2) PARITY PASSES for a clean point-in-time strategy
# ===========================================================================


def test_clean_strategy_streaming_matches_backtest_parity_passes():
    """A clean strategy's prefix-only decisions equal its whole-frame decisions."""
    data = _data()
    params = {"fast": 10, "slow": 50}
    strategy = MovingAverageCrossover()

    paper = _streaming_targets(strategy, params, data)
    bt = backtest_targets_from_signals(strategy, params, data)

    result = check_signal_parity(paper, bt, tolerance=1e-9)
    assert isinstance(result, SignalParityResult)
    assert result.parity_passed is True
    assert result.n_mismatches == 0
    assert result.mismatched == ()
    assert result.n_compared > 0
    assert result.max_abs_diff <= 1e-9


def test_clean_strategy_parity_passes_for_rsi_too():
    """The RSI mean-reversion reference also achieves parity (point-in-time)."""
    data = _data()
    params = {"window": 14, "oversold": 30}
    strategy = RSIMeanReversion()

    paper = _streaming_targets(strategy, params, data)
    bt = backtest_targets_from_signals(strategy, params, data)

    result = check_signal_parity(paper, bt)
    assert result.parity_passed is True
    assert result.n_mismatches == 0


# ===========================================================================
# 3) PARITY FAILS (and BITES) for a look-ahead probe
# ===========================================================================


def test_look_ahead_probe_fails_parity_with_listed_cells():
    """The future-peeking probe's prefix decisions diverge from the whole-frame ones."""
    data = _data()
    params: dict = {}
    probe = LookAheadProbe()

    paper = _streaming_targets(probe, params, data)
    bt = backtest_targets_from_signals(probe, params, data)

    result = check_signal_parity(paper, bt)
    assert result.parity_passed is False
    assert result.n_mismatches > 0
    assert len(result.mismatched) == result.n_mismatches
    # Each listed mismatch carries the cell coords plus both decided weights.
    sample = result.mismatched[0]
    assert set(sample.keys()) == {"timestamp", "symbol", "paper", "backtest"}
    assert sample["symbol"] in SYMBOLS
    assert sample["paper"] != sample["backtest"]
    # The divergence is real and large for a 0/1 strategy.
    assert result.max_abs_diff >= 1.0 - 1e-9


def test_small_perturbation_within_tolerance_passes_but_beyond_fails():
    """Tolerance is the dividing line: a tiny diff passes, a bigger one is a mismatch."""
    idx = pd.DatetimeIndex(["2022-03-01", "2022-03-02"], name="timestamp")
    paper = pd.DataFrame({"AAA": [1.0, 0.0]}, index=idx)
    bt_close = pd.DataFrame({"AAA": [1.0 + 1e-12, 0.0]}, index=idx)
    bt_far = pd.DataFrame({"AAA": [1.0, 0.5]}, index=idx)

    near = check_signal_parity(paper, bt_close, tolerance=1e-9)
    assert near.parity_passed is True
    assert near.n_compared == 2

    far = check_signal_parity(paper, bt_far, tolerance=1e-9)
    assert far.parity_passed is False
    assert far.n_mismatches == 1
    assert far.mismatched[0]["symbol"] == "AAA"


# ===========================================================================
# 4) EMPTY / NON-OVERLAPPING comparison -> default FAIL
# ===========================================================================


def test_empty_comparison_fails_parity():
    """No common cells at all cannot certify parity (default-fail)."""
    empty = pd.DataFrame()
    result = check_signal_parity(empty, empty)
    assert result.parity_passed is False
    assert result.n_compared == 0
    assert "empty comparison" in result.reason


def test_non_overlapping_timestamps_fail_parity():
    """Two tables that share no timestamps overlap on zero cells -> default-fail."""
    paper = pd.DataFrame(
        {"AAA": [1.0]}, index=pd.DatetimeIndex(["2022-01-03"], name="timestamp")
    )
    bt = pd.DataFrame(
        {"AAA": [1.0]}, index=pd.DatetimeIndex(["2022-06-01"], name="timestamp")
    )
    result = check_signal_parity(paper, bt)
    assert result.parity_passed is False
    assert result.n_compared == 0


def test_non_overlapping_symbols_fail_parity():
    """Tables that share timestamps but no symbol overlap on zero cells -> fail."""
    idx = pd.DatetimeIndex(["2022-01-03"], name="timestamp")
    paper = pd.DataFrame({"AAA": [1.0]}, index=idx)
    bt = pd.DataFrame({"BBB": [1.0]}, index=idx)
    result = check_signal_parity(paper, bt)
    assert result.parity_passed is False
    assert result.n_compared == 0


# ===========================================================================
# 5) Guards RAISE (ValueError), result objects are frozen + JSON-safe
# ===========================================================================


def test_check_signal_parity_rejects_non_dataframe():
    """A non-DataFrame argument is refused with ValueError (guard RAISES)."""
    df = pd.DataFrame({"AAA": [1.0]}, index=pd.DatetimeIndex(["2022-01-03"]))
    with pytest.raises(ValueError):
        check_signal_parity([1, 2, 3], df)
    with pytest.raises(ValueError):
        check_signal_parity(df, "not a frame")


def test_check_signal_parity_rejects_negative_tolerance():
    """A negative tolerance is refused with ValueError."""
    df = pd.DataFrame({"AAA": [1.0]}, index=pd.DatetimeIndex(["2022-01-03"]))
    with pytest.raises(ValueError):
        check_signal_parity(df, df, tolerance=-1e-6)


def test_signal_parity_result_is_frozen_and_json_safe():
    """SignalParityResult is immutable and to_dict() round-trips through JSON."""
    idx = pd.DatetimeIndex(["2022-03-01"], name="timestamp")
    paper = pd.DataFrame({"AAA": [1.0]}, index=idx)
    bt = pd.DataFrame({"AAA": [0.0]}, index=idx)
    result = check_signal_parity(paper, bt)

    with pytest.raises(Exception):
        result.parity_passed = True  # frozen dataclass

    payload = result.to_dict()
    # JSON-safe: serializes and reloads without error.
    reloaded = json.loads(json.dumps(payload))
    assert reloaded["parity_passed"] is False
    assert reloaded["mismatched"][0]["timestamp"].startswith("2022-03-01")


# ===========================================================================
# 6) Determinism of the parity check
# ===========================================================================


def test_parity_check_is_deterministic():
    """Identical inputs -> byte-identical parity dicts (offline + deterministic)."""
    data = _data()
    params = {"fast": 20, "slow": 100}
    strategy = MovingAverageCrossover()
    paper = _streaming_targets(strategy, params, data)
    bt = backtest_targets_from_signals(strategy, params, data)

    first = check_signal_parity(paper, bt).to_dict()
    second = check_signal_parity(paper, bt).to_dict()
    assert first == second


# ===========================================================================
# 7) run_paper_gate -- these SKIP if the sibling paper engine is briefly absent.
# ===========================================================================

pp = pytest.importorskip("live.paper_trading")


def _run_context(data: pd.DataFrame, *, strategy_slug: str = "ma_crossover"):
    """Build a real snapshot + run-metadata + an OPEN paper-gate pre-registration.

    Mirrors the construction pattern used across the suite so the five provenance
    fields are genuine. Returns ``(registry, prereg_id, run_metadata)``.
    """
    adapter = SyntheticAdapter(seed=SEED, annual_drift=0.10, annual_vol=0.25)
    snap = make_snapshot(
        data,
        source=adapter.source,
        symbols=SYMBOLS,
        start=START,
        end=END,
        created_at=CREATED_AT,
    )
    data_source, data_hash = snapshot_ref(snap)

    config = {"strategy": strategy_slug, "symbols": sorted(SYMBOLS), "seed": SEED}
    cfg_hash = _config_hash(config)
    experiment_id = make_experiment_id(f"{strategy_slug}_paper", cfg_hash, "20250102")

    run_metadata = capture_run_metadata(
        experiment_id=experiment_id,
        created_at=CREATED_AT,
        seed=SEED,
        data_source=data_source,
        data_hash=data_hash,
        config_hash=cfg_hash,
    )

    registry = TrialRegistry(db_path=None)  # in-memory
    prereg_id = registry.create_preregistration(
        PreRegistration(
            experiment_id=experiment_id,
            candidate_desc=f"{strategy_slug} paper run on AAA/BBB synthetic",
            metric="signal_parity",
            threshold_json={"parity_passed": True},
            symbol_set_json=sorted(SYMBOLS),
            window_json={"start": START, "end": END},
            gate="paper",
            created_at=CREATED_AT,
        )
    )
    return registry, prereg_id, run_metadata


def test_paper_gate_clean_strategy_logs_trial_and_go_decision():
    """A clean strategy: one kind=OTHER trial + one gate='paper' GO decision."""
    data = _data()
    params = {"fast": 10, "slow": 50}
    registry, prereg_id, run_metadata = _run_context(data)

    result = run_paper_gate(
        registry,
        MovingAverageCrossover(),
        params,
        data,
        limits=_limits(),
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        seed=SEED,
    )

    assert isinstance(result, PaperGateResult)
    assert result.verdict == "GO"
    assert result.parity["parity_passed"] is True
    assert result.live_disabled_confirmed is True

    # Exactly one paper-run trial (kind=OTHER), carrying parity + metrics + the
    # live-disabled confirmation.
    assert registry.count_trials(kind="other") == 1
    trial = registry.list_trials(kind="other")[0]
    assert result.trial_id == trial.trial_id
    assert trial.result_json["signal_parity"]["parity_passed"] is True
    assert trial.result_json["live_disabled_confirmed"] is True
    assert "paper_metrics" in trial.result_json

    # Exactly one decision at gate="paper" with verdict GO and the parity evidence.
    decisions = registry.list_decisions(gate="paper")
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.verdict == "GO"
    assert decision.decision_id == result.decision_id
    assert decision.evidence_json["signal_parity"]["parity_passed"] is True

    # The prereg was consumed (open -> consumed), linked to the trial.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id

    # Live trading is STILL disabled after the whole paper run.
    with pytest.raises(RuntimeError):
        assert_live_disabled()


def test_paper_gate_look_ahead_probe_is_no_go():
    """A future-peeking strategy fails parity -> NO_GO, with the trial still logged."""
    data = _data()
    registry, prereg_id, run_metadata = _run_context(data, strategy_slug="look_ahead")

    result = run_paper_gate(
        registry,
        LookAheadProbe(),
        {},
        data,
        limits=_limits(),
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        seed=SEED,
    )

    assert result.verdict == "NO_GO"
    assert result.parity["parity_passed"] is False
    assert result.parity["n_mismatches"] > 0
    assert result.live_disabled_confirmed is True

    # The paper-run trial is still logged (the attempt cannot run off the books).
    assert registry.count_trials(kind="other") == 1
    decisions = registry.list_decisions(gate="paper")
    assert len(decisions) == 1
    assert decisions[0].verdict == "NO_GO"

    with pytest.raises(RuntimeError):
        assert_live_disabled()


def test_paper_gate_spends_budget_on_go_only():
    """A GO spends exactly alpha_cost; a NO_GO spends nothing."""
    data = _data()
    alpha_cost = 0.01

    # GO path: remaining drops by alpha_cost.
    reg_go, prereg_go, meta_go = _run_context(data)
    budget_go = ErrorBudget(reg_go, name="paper_go", alpha_total=0.05)
    before = budget_go.remaining()
    res_go = run_paper_gate(
        reg_go,
        MovingAverageCrossover(),
        {"fast": 10, "slow": 50},
        data,
        limits=_limits(),
        prereg_id=prereg_go,
        run_metadata=meta_go,
        budget=budget_go,
        alpha_cost=alpha_cost,
        seed=SEED,
    )
    assert res_go.verdict == "GO"
    assert res_go.alpha_spent == pytest.approx(alpha_cost)
    assert budget_go.remaining() == pytest.approx(before - alpha_cost)
    # The decision row records the spend.
    dec = reg_go.get_decision(res_go.decision_id)
    assert dec.alpha_spent == pytest.approx(alpha_cost)

    # NO_GO path: nothing spent.
    reg_ng, prereg_ng, meta_ng = _run_context(data, strategy_slug="look_ahead")
    budget_ng = ErrorBudget(reg_ng, name="paper_ng", alpha_total=0.05)
    before_ng = budget_ng.remaining()
    res_ng = run_paper_gate(
        reg_ng,
        LookAheadProbe(),
        {},
        data,
        limits=_limits(),
        prereg_id=prereg_ng,
        run_metadata=meta_ng,
        budget=budget_ng,
        alpha_cost=alpha_cost,
        seed=SEED,
    )
    assert res_ng.verdict == "NO_GO"
    assert res_ng.alpha_spent == 0.0
    assert budget_ng.remaining() == pytest.approx(before_ng)


def _ledger_rows(budget: ErrorBudget) -> list:
    """Return the budget_ledger rows for this budget, oldest first."""
    return budget.conn.execute(
        "SELECT entry_id, decision_id, alpha_delta FROM budget_ledger "
        "WHERE budget_id = ? ORDER BY created_at",
        (budget.budget_id,),
    ).fetchall()


def test_paper_gate_go_ledger_row_links_to_decision():
    """A GO writes exactly one ledger row linked to the returned decision_id."""
    data = _data()
    alpha_cost = 0.01
    registry, prereg_id, run_metadata = _run_context(data)
    budget = ErrorBudget(registry, name="paper_link", alpha_total=0.05)
    before = budget.remaining()

    result = run_paper_gate(
        registry,
        MovingAverageCrossover(),
        {"fast": 10, "slow": 50},
        data,
        limits=_limits(),
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        budget=budget,
        alpha_cost=alpha_cost,
        seed=SEED,
    )

    assert result.verdict == "GO"
    rows = _ledger_rows(budget)
    # Exactly ONE ledger row was written for the spend.
    assert len(rows) == 1
    row = rows[0]
    # Its decision_id is NOT NULL and EQUALS the returned decision_id.
    assert row["decision_id"] is not None
    assert row["decision_id"] == result.decision_id
    # The spent amount matches alpha_cost, and remaining dropped by exactly it.
    assert row["alpha_delta"] == pytest.approx(alpha_cost)
    assert budget.remaining() == pytest.approx(before - alpha_cost)
    # The logged decision's recorded spend equals alpha_cost.
    dec = registry.get_decision(result.decision_id)
    assert dec.alpha_spent == pytest.approx(alpha_cost)
    # The ledger row joins back to a real decisions row (same id).
    assert dec.decision_id == row["decision_id"]


def test_paper_gate_downgrades_to_no_go_when_budget_exhausted():
    """A GO whose alpha_cost would overdraw is downgraded to NO_GO, not crashed."""
    data = _data()
    registry, prereg_id, run_metadata = _run_context(data)
    # alpha_total < alpha_cost: a GO cannot fit, so it must be refused.
    budget = ErrorBudget(registry, name="paper_exhausted", alpha_total=0.005)
    before = budget.remaining()

    # Must NOT raise (no BudgetExhaustedError escapes).
    result = run_paper_gate(
        registry,
        MovingAverageCrossover(),
        {"fast": 10, "slow": 50},
        data,
        limits=_limits(),
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        budget=budget,
        alpha_cost=0.01,
        seed=SEED,
    )

    assert result.verdict == "NO_GO"
    assert result.alpha_spent == 0.0
    # Nothing spent: budget untouched, no ledger row.
    assert budget.remaining() == pytest.approx(before)
    assert _ledger_rows(budget) == []
    # The decision records WHY the GO was refused.
    dec = registry.get_decision(result.decision_id)
    assert dec.verdict == "NO_GO"
    assert dec.alpha_spent == 0.0
    assert "exhausted" in dec.rationale
    assert dec.evidence_json["budget_exhausted"] is True
    # The logged trial verdict is ALSO NO_GO -- no GO-on-paper / NO_GO-in-log split.
    assert registry.count_trials(kind="other") == 1
    trial = registry.list_trials(kind="other")[0]
    assert trial.result_json["verdict"] == "NO_GO"


def test_paper_gate_budget_with_nonpositive_cost_raises_value_error():
    """A budget supplied with alpha_cost <= 0 is refused: no free GO."""
    data = _data()
    registry, prereg_id, run_metadata = _run_context(data)
    budget = ErrorBudget(registry, name="paper_free", alpha_total=0.05)
    with pytest.raises(ValueError, match="(?i)positive"):
        run_paper_gate(
            registry,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            data,
            limits=_limits(),
            prereg_id=prereg_id,
            run_metadata=run_metadata,
            budget=budget,
            alpha_cost=0.0,
            seed=SEED,
        )
    # Nothing was spent or logged on the refused path.
    assert _ledger_rows(budget) == []


def test_paper_gate_no_go_with_budget_writes_no_ledger_row():
    """A parity-fail NO_GO with a budget spends nothing and writes no ledger row."""
    data = _data()
    registry, prereg_id, run_metadata = _run_context(data, strategy_slug="look_ahead")
    budget = ErrorBudget(registry, name="paper_no_go", alpha_total=0.05)
    before = budget.remaining()

    result = run_paper_gate(
        registry,
        LookAheadProbe(),
        {},
        data,
        limits=_limits(),
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        budget=budget,
        alpha_cost=0.01,
        seed=SEED,
    )

    assert result.verdict == "NO_GO"
    assert result.alpha_spent == 0.0
    assert budget.remaining() == pytest.approx(before)
    assert _ledger_rows(budget) == []


def test_paper_gate_go_with_no_budget_spends_nothing():
    """A GO with budget=None promotes with alpha_spent 0.0 (no budget tracking)."""
    data = _data()
    registry, prereg_id, run_metadata = _run_context(data)
    result = run_paper_gate(
        registry,
        MovingAverageCrossover(),
        {"fast": 10, "slow": 50},
        data,
        limits=_limits(),
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        budget=None,
        seed=SEED,
    )
    assert result.verdict == "GO"
    assert result.alpha_spent == 0.0
    dec = registry.get_decision(result.decision_id)
    assert dec.alpha_spent == 0.0


def test_paper_gate_result_is_json_safe():
    """PaperGateResult.to_dict() round-trips through JSON and is complete."""
    data = _data()
    registry, prereg_id, run_metadata = _run_context(data)
    result = run_paper_gate(
        registry,
        MovingAverageCrossover(),
        {"fast": 10, "slow": 50},
        data,
        limits=_limits(),
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        seed=SEED,
    )
    payload = result.to_dict()
    reloaded = json.loads(json.dumps(payload))
    assert reloaded["verdict"] == "GO"
    assert reloaded["parity"]["parity_passed"] is True
    assert reloaded["live_disabled_confirmed"] is True


# ---- fail-closed registration contract ----


def test_paper_gate_full_args_plus_opt_out_is_value_error():
    """Full registry args AND allow_unregistered=True is incoherent -> ValueError."""
    data = _data()
    registry, prereg_id, run_metadata = _run_context(data)
    with pytest.raises(ValueError):
        run_paper_gate(
            registry,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            data,
            limits=_limits(),
            prereg_id=prereg_id,
            run_metadata=run_metadata,
            allow_unregistered=True,
        )


def test_paper_gate_partial_registration_raises_registry_error():
    """Only prereg_id (no run_metadata) is a partial registration -> RegistryError."""
    data = _data()
    registry, prereg_id, _ = _run_context(data)
    with pytest.raises(RegistryError):
        run_paper_gate(
            registry,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            data,
            limits=_limits(),
            prereg_id=prereg_id,
        )


def test_paper_gate_bare_run_without_opt_out_is_refused():
    """No prereg / no metadata / no opt-out cannot run off the books."""
    data = _data()
    registry = TrialRegistry(db_path=None)
    with pytest.raises(UnregisteredExperimentError):
        run_paper_gate(
            registry,
            MovingAverageCrossover(),
            {"fast": 10, "slow": 50},
            data,
            limits=_limits(),
        )


def test_paper_gate_opt_out_runs_without_trial_but_logs_decision():
    """The explicit opt-out runs the gate, logs NO trial, but still logs a decision."""
    data = _data()
    registry = TrialRegistry(db_path=None)
    result = run_paper_gate(
        registry,
        MovingAverageCrossover(),
        {"fast": 10, "slow": 50},
        data,
        limits=_limits(),
        allow_unregistered=True,
        seed=SEED,
    )
    assert result.verdict == "GO"
    assert result.trial_id is None
    # No trial logged on the throwaway path...
    assert registry.count_trials() == 0
    # ...but the verdict is still auditable as a decision.
    decisions = registry.list_decisions(gate="paper")
    assert len(decisions) == 1
    assert decisions[0].verdict == "GO"


def test_paper_gate_is_deterministic():
    """Same inputs -> same verdict, parity, and metrics across two runs."""
    data = _data()
    reg1, prereg1, meta1 = _run_context(data)
    reg2, prereg2, meta2 = _run_context(data)
    r1 = run_paper_gate(
        reg1, MovingAverageCrossover(), {"fast": 10, "slow": 50}, data,
        limits=_limits(), prereg_id=prereg1, run_metadata=meta1, seed=SEED,
    )
    r2 = run_paper_gate(
        reg2, MovingAverageCrossover(), {"fast": 10, "slow": 50}, data,
        limits=_limits(), prereg_id=prereg2, run_metadata=meta2, seed=SEED,
    )
    assert r1.verdict == r2.verdict
    assert r1.parity == r2.parity
    assert r1.paper_metrics == r2.paper_metrics
