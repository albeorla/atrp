"""Mechanics tests for the streaming paper-trading engine (Builder A).

What these tests defend, in plain English:

  * The ceiling is SIMULATED money. A paper run trades pretend money through the
    simulated broker only; after a run, the live-trading brake still refuses to
    open (``assert_live_disabled()`` still raises). There is no real-order path.

  * A genuinely DISTINCT streaming path. The engine decides bar by bar from the
    data prefix seen so far -- it never calls the whole-frame ``BacktestEngine``.
    We prove this by booby-trapping ``BacktestEngine`` so any use of it explodes,
    then confirming a paper run still completes. (If the engine secretly delegated
    to the backtest, the parity check it feeds would be vacuously true.)

  * No same-bar fantasy fill. A target decided on bar T is filled at bar T+1's
    OPEN price, never bar T's own price. A target that first turns on at the last
    bar never fills (there is no next bar).

  * The risk gate is enforced. With a tight position cap, some orders are
    rejected, those rejections are counted, and the rejected orders NEVER reach
    the broker (positions and equity reflect only approved fills).

  * Per-bar target weights are recorded as a timestamps x symbols table -- the
    artifact the signal-parity check consumes. For a point-in-time strategy the
    streaming decisions equal the whole-frame decisions (the parity property).

  * Determinism. Same seed + data -> byte-identical equity curve and targets.

  * Guards RAISE (ValueError), so they survive ``python -O``; ``to_dict`` is
    JSON-safe.

All data is built offline and deterministically from the seeded synthetic
adapter; nothing here touches the network, the wall clock, or the filesystem.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from data.downloader import SyntheticAdapter
from strategies.base import SignalFrame, Strategy

# The paper engine and its risk-gate dependency. A sibling parity module may land
# mid-session; this file never imports it, so no importorskip guard is needed here.
paper_trading = pytest.importorskip("live.paper_trading")
run_paper_session = paper_trading.run_paper_session
PaperRunResult = paper_trading.PaperRunResult

from live import assert_live_disabled  # noqa: E402  (after importorskip by design)
from risk.kill_switch import KillSwitch  # noqa: E402
from risk.pre_trade_gate import PreTradeRiskGate, RiskLimits  # noqa: E402
from strategies.library import MovingAverageCrossover  # noqa: E402


SYMBOL = "AAA"
START = "2022-01-01"
END = "2022-12-31"
SEED = 7
PARAMS = {"fast": 10, "slow": 50}


def _data(symbols=(SYMBOL,)) -> pd.DataFrame:
    """Deterministic synthetic daily bars for the given symbols (offline)."""
    return SyntheticAdapter(seed=SEED).fetch(list(symbols), START, END)


def _bars(data: pd.DataFrame) -> pd.DatetimeIndex:
    """The ordered, distinct bar timestamps (the trading days)."""
    return pd.DatetimeIndex(data.index).unique().sort_values()


def _open_at(data: pd.DataFrame, symbol: str, ts) -> float:
    """The open price for one (symbol, timestamp) cell."""
    sub = data[data["symbol"] == symbol]
    return float(sub.loc[ts, "open"])


def _close_at(data: pd.DataFrame, symbol: str, ts) -> float:
    """The close price for one (symbol, timestamp) cell."""
    sub = data[data["symbol"] == symbol]
    return float(sub.loc[ts, "close"])


class _TurnOnAtBar(Strategy):
    """Hold a full position from a chosen DECISION bar onward; flat before it.

    Point-in-time by construction: the decision for bar i depends only on i's
    position in the streamed prefix, never on any later bar, so the streaming
    prefix decision equals the whole-frame decision. This gives the next-bar-fill
    test a precisely controlled signal whose first fill is predictable.
    """

    name = "turn_on_at_bar"
    long_only = True
    short_enabled = False

    def __init__(self, turn_on_index: int) -> None:
        self._turn_on_index = turn_on_index

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        bars = pd.DatetimeIndex(data.index).unique().sort_values()
        frame = SignalFrame()
        symbols = sorted(str(s) for s in data["symbol"].unique())
        for sym in symbols:
            for i, ts in enumerate(bars):
                frame.set_target(ts, sym, 1.0 if i >= self._turn_on_index else 0.0)
        return frame


# ---------------------------------------------------------------------------
# A clean strategy paper-runs and produces the right shapes
# ---------------------------------------------------------------------------


def test_clean_strategy_produces_equity_curve_and_target_weights():
    """A clean strategy paper-runs: equity Series + targets (timestamps x symbols)."""
    data = _data()
    result = run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=3)

    assert isinstance(result, PaperRunResult)
    assert isinstance(result.equity_curve, pd.Series)
    assert len(result.equity_curve) > 0
    assert isinstance(result.target_weights, pd.DataFrame)
    # One column per symbol; index is the decision-bar timestamps.
    assert list(result.target_weights.columns) == [SYMBOL]
    assert result.n_decision_bars == len(result.target_weights)
    assert result.n_decision_bars > 0
    assert isinstance(result.target_weights.index, pd.DatetimeIndex)
    # The metric bundle came from compute_metrics (carries the shared keys).
    assert "sharpe_net_costs" in result.metrics
    assert result.initial_capital == 100_000.0


def test_target_weights_are_per_bar_and_long_only():
    """Every recorded target weight is in [0, 1] (long-only) for this strategy."""
    data = _data()
    result = run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=3)
    values = result.target_weights.to_numpy().ravel()
    assert ((values >= 0.0) & (values <= 1.0)).all()


def test_multi_symbol_targets_have_a_column_per_symbol():
    """With two symbols, the targets table carries a column for each."""
    data = _data(symbols=("AAA", "BBB"))
    result = run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=3)
    assert sorted(result.target_weights.columns) == ["AAA", "BBB"]


# ---------------------------------------------------------------------------
# Distinct streaming path: it decides from prefixes, not via BacktestEngine
# ---------------------------------------------------------------------------


def test_engine_decides_from_prefixes_not_via_backtest_engine(monkeypatch):
    """Booby-trap BacktestEngine: a paper run must still complete without it.

    If the paper engine secretly delegated to the whole-frame backtest, replacing
    BacktestEngine with an exploding stand-in would break the run. It does not,
    which proves the streaming path is genuinely distinct.
    """
    import backtest.engine as engine_mod

    class _Exploding:
        def __init__(self, *a, **k):
            raise AssertionError(
                "paper engine must NOT instantiate BacktestEngine; it streams "
                "decisions from data prefixes."
            )

        def run(self, *a, **k):  # pragma: no cover - never reached
            raise AssertionError("paper engine must NOT call BacktestEngine.run")

    monkeypatch.setattr(engine_mod, "BacktestEngine", _Exploding)

    data = _data()
    result = run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=3)
    assert result.n_decision_bars > 0


def test_streaming_decision_sees_only_the_prefix(monkeypatch):
    """The strategy is handed a frame whose last bar is exactly the decision bar.

    A spy strategy records the maximum timestamp of each frame it is asked to
    decide on. If the engine ever passed it a frame containing a future bar, the
    recorded max would exceed the decision bar -- proving look-ahead. It never
    does, so the engine decides strictly from the prefix.
    """
    data = _data()
    bars = _bars(data)

    seen_max: list = []

    class _SpyStrategy(Strategy):
        name = "spy"
        long_only = True
        short_enabled = False

        def parameter_grid(self):
            return [{}]

        def generate_signals(self, frame, params):
            seen_max.append(pd.DatetimeIndex(frame.index).max())
            sf = SignalFrame()
            for sym in sorted(str(s) for s in frame["symbol"].unique()):
                for ts in pd.DatetimeIndex(frame.index).unique():
                    sf.set_target(ts, sym, 0.0)
            return sf

    result = run_paper_session(_SpyStrategy(), {}, data, warmup=20, seed=0)
    # One decision per streamed decision bar, and each frame's last bar IS the
    # decision bar -- never anything later.
    decision_bars = list(result.target_weights.index)
    assert len(seen_max) == len(decision_bars)
    for frame_max, decision_bar in zip(seen_max, decision_bars, strict=True):
        assert frame_max == decision_bar
    # And the decision bars are exactly bars[warmup .. n-2] (next-bar to fill on).
    assert decision_bars[0] == bars[20]
    assert decision_bars[-1] == bars[len(bars) - 2]


def test_streaming_decisions_match_whole_frame_decisions():
    """The non-vacuous parity property: prefix decisions equal whole-frame ones.

    For a point-in-time strategy, the target the engine decides bar by bar from a
    prefix is identical to the target the whole-frame ``generate_signals`` assigns
    that same (timestamp, symbol). This is exactly what the signal-parity check
    later certifies; we confirm it holds for the artifact this engine produces.
    """
    data = _data()
    strat = MovingAverageCrossover()
    result = run_paper_session(strat, PARAMS, data, seed=3)

    whole_frame = strat.generate_signals(data, PARAMS)
    mismatches = 0
    for ts, row in result.target_weights.iterrows():
        for sym in result.target_weights.columns:
            paper = float(row[sym])
            backtest = float(whole_frame.get_target(ts, sym))
            if abs(paper - backtest) > 1e-9:
                mismatches += 1
    assert result.target_weights.size > 0
    assert mismatches == 0


# ---------------------------------------------------------------------------
# No same-bar fantasy fill: a decision at T fills at T+1's open
# ---------------------------------------------------------------------------


def test_decision_fills_at_next_bar_open_not_decision_bar_price():
    """A target first ON at decision bar T fills at T+1's OPEN, not T's prices."""
    data = _data()
    bars = _bars(data)
    turn_on = 40  # well past the 20-bar warmup
    decision_bar = bars[turn_on]
    fill_bar = bars[turn_on + 1]

    result = run_paper_session(
        _TurnOnAtBar(turn_on_index=turn_on), {}, data, seed=0
    )

    buys = [t for t in result.trades if t.side == "buy"]
    assert len(buys) == 1, f"expected one buy, got {len(buys)}: {result.trades}"
    trade = buys[0]

    # The fill lands on bar T+1, at bar T+1's OPEN.
    assert trade.timestamp == fill_bar
    assert trade.fill_price == pytest.approx(_open_at(data, SYMBOL, fill_bar))
    # It is NOT the decision bar's own open (a same-bar fantasy fill would be).
    assert trade.fill_price != pytest.approx(_open_at(data, SYMBOL, decision_bar))
    # Nor the fill bar's own close (the generator does not chain close[T+1]).
    assert trade.fill_price != pytest.approx(_close_at(data, SYMBOL, fill_bar))


def test_target_on_last_bar_produces_no_trade():
    """A signal that first turns on at the LAST bar never fills (no next bar)."""
    data = _data()
    bars = _bars(data)
    last_index = len(bars) - 1

    result = run_paper_session(
        _TurnOnAtBar(turn_on_index=last_index), {}, data, seed=0
    )
    assert list(result.trades) == [], (
        "a target that first appears on the final bar must produce NO fill: there "
        "is no next bar to execute it on."
    )


def test_decision_at_T_affects_position_at_T_plus_one():
    """Before the fill bar the book is flat; on/after it the position is held."""
    data = _data()
    bars = _bars(data)
    turn_on = 40
    fill_bar = bars[turn_on + 1]

    result = run_paper_session(
        _TurnOnAtBar(turn_on_index=turn_on), {}, data, seed=0
    )
    # The single buy is timestamped at the fill bar (T+1), not the decision bar.
    buys = [t for t in result.trades if t.side == "buy"]
    assert len(buys) == 1
    assert buys[0].timestamp == fill_bar
    assert buys[0].timestamp != bars[turn_on]


# ---------------------------------------------------------------------------
# The risk gate is enforced: rejected orders never fill
# ---------------------------------------------------------------------------


def _tight_position_gate() -> PreTradeRiskGate:
    """A gate whose position cap is below a full (1.0) target, so 1.0 is rejected."""
    limits = RiskLimits(
        max_position_weight=0.5,   # a target of 1.0 breaches this
        max_gross_exposure=5.0,
        max_order_notional=1e12,
        max_daily_loss_fraction=0.5,
    )
    return PreTradeRiskGate(limits, KillSwitch())


def test_tight_gate_rejects_orders_and_they_never_fill():
    """A tight position cap rejects full-weight orders; none of them fill."""
    data = _data()
    gate = _tight_position_gate()
    result = run_paper_session(
        MovingAverageCrossover(), PARAMS, data, risk_gate=gate, seed=3
    )
    # The strategy wants a full (1.0) position on some bars; the cap of 0.5
    # rejects each such order, so we see rejections and zero fills.
    assert result.n_gate_rejections > 0
    assert len(result.trades) == 0
    # With nothing ever filled, the account stays flat at its starting cash.
    assert float(result.equity_curve.iloc[-1]) == pytest.approx(100_000.0)


def test_no_gate_run_does_fill_so_the_gate_test_is_not_vacuous():
    """Counter-check: the SAME strategy/data DOES trade when no gate blocks it."""
    data = _data()
    result = run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=3)
    assert len(result.trades) > 0
    assert result.n_gate_rejections == 0


def test_gate_approved_orders_still_fill():
    """A roomy gate approves full-weight orders, so the run trades normally."""
    data = _data()
    limits = RiskLimits(
        max_position_weight=1.0,   # a full target is allowed
        max_gross_exposure=5.0,
        max_order_notional=1e12,
        max_daily_loss_fraction=0.9,
    )
    gate = PreTradeRiskGate(limits, KillSwitch())
    gated = run_paper_session(
        MovingAverageCrossover(), PARAMS, data, risk_gate=gate, seed=3
    )
    assert len(gated.trades) > 0


# ---------------------------------------------------------------------------
# Warmup respected; live still disabled; determinism
# ---------------------------------------------------------------------------


def test_warmup_is_respected_first_decision_bar_is_at_warmup():
    """The first decision bar is exactly the warmup bar; none earlier."""
    data = _data()
    bars = _bars(data)
    warmup = 30
    result = run_paper_session(
        MovingAverageCrossover(), PARAMS, data, warmup=warmup, seed=3
    )
    assert result.target_weights.index[0] == bars[warmup]
    # No decision is recorded before the warmup bar.
    assert (result.target_weights.index >= bars[warmup]).all()


def test_assert_live_disabled_still_raises_after_a_paper_run():
    """A paper run opens no live path: the live brake still refuses to lift."""
    data = _data()
    run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=3)
    with pytest.raises(RuntimeError):
        assert_live_disabled()


def test_paper_run_is_deterministic():
    """Same seed + data -> identical equity curve and identical target weights."""
    data = _data()
    r1 = run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=5)
    r2 = run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=5)

    pd.testing.assert_series_equal(r1.equity_curve, r2.equity_curve)
    pd.testing.assert_frame_equal(r1.target_weights, r2.target_weights)
    assert len(r1.trades) == len(r2.trades)
    for a, b in zip(r1.trades, r2.trades, strict=True):
        assert a.timestamp == b.timestamp
        assert a.symbol == b.symbol
        assert a.quantity == b.quantity
        assert a.fill_price == b.fill_price
        assert a.cost == b.cost
        assert a.side == b.side


# ---------------------------------------------------------------------------
# Guards RAISE (survive -O); to_dict is JSON-safe
# ---------------------------------------------------------------------------


def test_negative_warmup_raises():
    """A negative warmup is refused (a guard that survives python -O)."""
    data = _data()
    with pytest.raises(ValueError):
        run_paper_session(MovingAverageCrossover(), PARAMS, data, warmup=-1)


def test_too_short_data_raises():
    """Data with too few bars to give a decision bar a next bar is refused."""
    data = _data()
    bars = _bars(data)
    # Keep only the first 21 bars; with warmup=20 the only decision bar (20) has
    # a next bar (21 bars -> indices 0..20, so n=21 == warmup+1 < warmup+2).
    short = data[pd.DatetimeIndex(data.index) <= bars[20]]
    with pytest.raises(ValueError):
        run_paper_session(MovingAverageCrossover(), PARAMS, short, warmup=20)


def test_missing_required_column_raises():
    """A frame missing a required OHLCV column is refused up front."""
    data = _data().drop(columns=["open"])
    with pytest.raises(ValueError):
        run_paper_session(MovingAverageCrossover(), PARAMS, data)


def test_to_dict_is_json_safe():
    """to_dict produces JSON-serializable primitives with the documented keys."""
    data = _data()
    result = run_paper_session(MovingAverageCrossover(), PARAMS, data, seed=3)
    payload = result.to_dict()

    # Round-trips through json without error (proves JSON-safe).
    text = json.dumps(payload)
    assert isinstance(text, str)

    for key in (
        "equity_curve",
        "target_weights",
        "trades",
        "metrics",
        "n_decision_bars",
        "n_gate_rejections",
        "initial_capital",
        "seed",
    ):
        assert key in payload
    assert payload["seed"] == 3
    assert payload["initial_capital"] == 100_000.0
    # The honest gap is preserved: the deflated Sharpe is still None, not faked.
    assert payload["metrics"]["dsr_adjusted_sharpe"] is None
