"""Walk-forward optimizer: the honest, non-ML rolling baseline ML must beat.

Plain English: this is the rolling optimizer that splits history into a chain of
"learn here, then judge over there" windows. On each window it tries every
parameter combination on the TRAIN stretch ONLY, picks the best one, and then
applies that single choice to the TEST stretch that comes STRICTLY AFTER the
train stretch. The number it reports for a window is the out-of-sample number --
how the chosen settings did on data the search never looked at -- not the
flattering in-sample number. Stitch every window's out-of-sample stretch together
and you get one continuous out-of-sample equity curve, and that is the headline
walk-forward result the platform judges the strategy by.

Why this exists (Stage 7 -> Stage 8 gate): the platform must have a no-machine-
learning rolling baseline that is built honestly, so that any later machine-
learning model has a real bar to clear. "Honest" here means three integrity
invariants that this module enforces in code, not just in comments:

  1. The window schedule is frozen and fingerprinted UP FRONT, computed purely
     from the calendar of bar dates and the window spec -- never from any backtest
     result, equity value, or metric. The freeze happens BEFORE a single backtest
     runs, so the schedule cannot be quietly reshaped to flatter a result.

  2. Parameters are chosen using ONLY the training window. The test window is
     strictly later in time. Applying the chosen settings to the test window is
     the out-of-sample estimate; there is NO re-optimization on test data.

  3. The test leg is allowed to replay the train stretch ONLY so the strategy's
     trailing indicators (a moving average, an RSI) and the engine's own warmup
     can spin up before the test bars begin. No future data ever reaches a past
     bar; out-of-sample metrics are measured over the TEST bars only.

A walk-forward analog of the no-look-ahead canary follows from invariant 2:
mutating the prices INSIDE a later test window cannot change an earlier window's
chosen settings or out-of-sample number, because the earlier window's search and
test both end before the later window's data begins.

Cost honesty: every interior backtest defaults to the pessimistic realistic cost
model (commission + half-spread + market impact), so every out-of-sample number
is already net of what trading really ate.

Ranking honesty: windows are ranked by the raw Sharpe ratio NET OF REALISTIC
COSTS (``sharpe_net_costs``) as the INTERIM ranking metric. The platform's primary
ranking number is the DEFLATED Sharpe (knocked down for how many things were
tried), which needs the registry's effective-trial count and lands in a LATER
stage -- so ``dsr_adjusted_sharpe`` stays ``None`` here. We refuse to fabricate
it; a made-up "survived multiple testing" figure is exactly the overclaim the
platform exists to reject.

Registration (mirrors the engine's fail-closed policy): a real walk-forward run
must be on the books. Supply a registry, a matching open pre-registration, and run
metadata and the WHOLE walk-forward is logged as one ``kind="walk_forward"`` trial
carrying the frozen window schedule and its fingerprint. The interior per-combo
train legs and per-window test legs are MECHANICS runs -- they always run with the
explicit unregistered opt-out and are never standalone evidence.

Stage 7 component: pandas is a hard dependency (this runs on real market data) and
is imported at module top level, like the rest of the backtest/optimization layer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from backtest.engine import BacktestEngine
from backtest.metrics import compute_metrics
from optimization.walk_forward_windows import (
    WalkForwardSpec,
    WalkForwardWindow,
    freeze_window_plan,
)
from registry.schema import RegistryError, TrialKind, UnregisteredExperimentError

if TYPE_CHECKING:
    from backtest.costs import CostModel
    from backtest.result import BacktestResult
    from registry.trial_registry import TrialRegistry
    from strategies.base import Strategy

__all__ = [
    "WalkForwardWindowResult",
    "WalkForwardResult",
    "WalkForwardOptimizer",
]

# A score floor used so a degenerate parameter combo (one the metrics layer
# cannot score, reporting None) can NEVER win a train search. None means "no
# risk-adjusted edge demonstrable"; treating it as -inf makes that explicit.
_NEG_INF = float("-inf")


@dataclass(frozen=True)
class WalkForwardWindowResult:
    """One window's outcome: what was chosen on train, how it did out-of-sample.

    Plain English: for a single learn-then-judge window this records which
    parameter set the train search picked, the in-sample score that won it (the
    optimistic number), the out-of-sample score the same settings actually earned
    on the later test stretch (the honest number), and how many parameter combos
    the search evaluated to make the choice. All fields are plain JSON-safe values.

    Fields:
        window_index: position of this window in the frozen schedule (0-based).
        selected_params: the parameter set chosen on the TRAIN stretch only.
        in_sample_score: the winning train ``sharpe_net_costs`` (optimistic).
        out_of_sample_score: the chosen settings' ``sharpe_net_costs`` measured
            over the TEST bars only (the honest out-of-sample estimate). A test
            slice the metrics layer cannot score (None) is recorded here as 0.0
            -- "no out-of-sample edge demonstrated" -- never fabricated upward.
        n_combos_evaluated: how many parameter combinations the train search tried.
    """

    window_index: int
    selected_params: dict
    in_sample_score: float
    out_of_sample_score: float
    n_combos_evaluated: int


@dataclass(frozen=True)
class WalkForwardResult:
    """The whole walk-forward outcome: per-window picks + one stitched OOS curve.

    Plain English: this carries every window's choice and out-of-sample number,
    plus the headline result -- the metric bundle computed over the single
    continuous out-of-sample equity curve made by stitching each window's test
    stretch together in time order. It also carries the frozen window schedule and
    its fingerprint (the Stage 7 evidence that the schedule was fixed before any
    result was seen) and the counts that describe how big the search was.

    Honesty preserved: ``out_of_sample_metrics`` keeps ``dsr_adjusted_sharpe`` as
    ``None`` (the deflated Sharpe lands in a later stage); it is never fabricated.

    Fields:
        window_results: one ``WalkForwardWindowResult`` per window, in order.
        out_of_sample_metrics: the metric bundle over the stitched out-of-sample
            equity curve (the headline walk-forward result), net of realistic
            costs, with ``dsr_adjusted_sharpe`` left None.
        window_json: the canonical-JSON serialization of the frozen window
            schedule (the Stage 7 evidence the windows were frozen up front).
        config_hash: the 12-hex fingerprint of that frozen schedule.
        n_windows: number of windows in the schedule.
        n_param_combos: size of the strategy's parameter grid (combos per window).
        n_in_sample_evaluations: total train backtests run (windows * combos).
        ranking_metric: the interim ranking metric name ("sharpe_net_costs"). The
            deflated Sharpe is the eventual primary metric and lands later.
    """

    window_results: tuple[WalkForwardWindowResult, ...]
    out_of_sample_metrics: dict
    window_json: str
    config_hash: str
    n_windows: int
    n_param_combos: int
    n_in_sample_evaluations: int
    ranking_metric: str = "sharpe_net_costs"

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the whole result (for the registry).

        Plain English: flatten the result into nested dicts/lists of plain numbers
        and strings so the trial registry can serialize it. The out-of-sample
        metric bundle is copied through unchanged, so ``dsr_adjusted_sharpe``
        survives as ``None`` -- the honest gap, never a fabricated figure.
        """
        return {
            "ranking_metric": self.ranking_metric,
            "n_windows": int(self.n_windows),
            "n_param_combos": int(self.n_param_combos),
            "n_in_sample_evaluations": int(self.n_in_sample_evaluations),
            "config_hash": self.config_hash,
            "window_json": self.window_json,
            "out_of_sample_metrics": dict(self.out_of_sample_metrics),
            "window_results": [
                {
                    "window_index": int(wr.window_index),
                    "selected_params": dict(wr.selected_params),
                    "in_sample_score": float(wr.in_sample_score),
                    "out_of_sample_score": float(wr.out_of_sample_score),
                    "n_combos_evaluated": int(wr.n_combos_evaluated),
                }
                for wr in self.window_results
            ],
        }


def _score_of(metrics: dict, *, treat_none_as: float) -> float:
    """Read ``sharpe_net_costs`` from a metric bundle, mapping None as instructed.

    The metrics layer reports ``None`` only for not-yet-computable metrics; the
    Sharpe we rank on is computed, but a degenerate slice could in principle leave
    it None. For SELECTION we map None to ``-inf`` (a combo we cannot score never
    wins); for the recorded OUT-OF-SAMPLE aggregate we map None to ``0.0`` ("no
    edge demonstrated"). Either way we never invent an upward number.
    """
    value = metrics.get("sharpe_net_costs")
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return treat_none_as
    return float(value)


class WalkForwardOptimizer:
    """Rolling train-then-test optimizer enforcing the walk-forward invariants.

    Plain English: hand it a strategy, a price-history frame, and a window spec,
    and it freezes the learn-then-judge schedule up front, then for each window
    searches the parameter grid on the train stretch only, applies the winner to
    the strictly-later test stretch, measures the honest out-of-sample number over
    the test bars, and finally stitches all the test stretches into one continuous
    out-of-sample curve for the headline result. Optionally logs the whole run as
    one walk-forward trial under the platform's fail-closed registry.
    """

    def run(
        self,
        strategy: "Strategy",
        data: "pd.DataFrame",
        spec: WalkForwardSpec,
        *,
        cost_model: Optional["CostModel"] = None,
        initial_capital: float = 100_000.0,
        seed: int = 0,
        registry: Optional["TrialRegistry"] = None,
        prereg_id: Optional[str] = None,
        run_metadata: Any = None,
        allow_unregistered: bool = False,
    ) -> WalkForwardResult:
        """Run the walk-forward optimization and return a :class:`WalkForwardResult`.

        The honest flow (enforced in order):

          1. Derive the ordered unique bar timestamps and FREEZE the window plan
             FIRST (``freeze_window_plan``), capturing the schedule's canonical
             JSON and fingerprint BEFORE any backtest runs. The freeze depends only
             on (timestamps, spec) -- never on a result.
          2. Per window: search the parameter grid on the TRAIN bars only and pick
             the best ``sharpe_net_costs`` (ties broken by earliest grid position);
             then apply the winner to the train-through-test span (train is warmup
             only) and measure ``sharpe_net_costs`` over the TEST bars alone.
          3. Stitch the per-window out-of-sample test slices into one continuous
             curve and compute the headline metric bundle over it.
          4. Register (fail-closed, mirroring the engine): full registry args log
             one ``kind="walk_forward"`` trial carrying the frozen schedule, its
             fingerprint, and the out-of-sample metrics; no registry args with
             ``allow_unregistered=True`` runs unregistered mechanics; no registry
             args without the opt-out raises; partial registry args raise.

        Registry behavior (FAIL-CLOSED, identical policy to the backtest engine):
          - All three of ``registry``, ``prereg_id``, ``run_metadata`` supplied:
            the WHOLE walk-forward runs inside the fail-closed guard as one
            ``kind="walk_forward"`` trial; the recorded result payload includes the
            frozen ``window_json`` + ``config_hash``, the ``out_of_sample_metrics``,
            and ``n_in_sample_evaluations``. (Supplying the full args AND
            ``allow_unregistered=True`` is incoherent -> ``ValueError``.)
          - Some but not all three supplied: a partial, misconfigured registration
            -> ``RegistryError`` (never silently downgraded).
          - None supplied and ``allow_unregistered`` True: runs unregistered
            mechanics (never admissible as research evidence).
          - None supplied and ``allow_unregistered`` False (default):
            ``UnregisteredExperimentError`` -- a walk-forward may not run off the
            books.

        The interior per-combo train legs and per-window test legs ALWAYS run with
        ``allow_unregistered=True`` regardless of the above -- they are mechanics,
        not standalone evidence.

        Args:
            strategy: a ``Strategy`` whose ``parameter_grid()`` defines the search.
            data: a canonical long-format OHLCV frame (UTC timestamp index).
            spec: the frozen ``WalkForwardSpec`` (train/test/step sizes + mode).
            cost_model: charged on every interior fill. ``None`` -> the engine's
                pessimistic ``RealisticCostModel`` (so every OOS number is net of
                realistic costs). Pass ``ZeroCostModel()`` only as a counterfactual.
            initial_capital: starting cash for each interior backtest leg.
            seed: recorded for reproducibility; the replay is deterministic.
            registry, prereg_id, run_metadata: registry wiring (see above).
            allow_unregistered: explicit, loud opt-out for a throwaway mechanics run.

        Raises:
            ValueError: if full registry args AND ``allow_unregistered=True`` are
                passed (an incoherent register-and-skip request), or if the window
                spec admits no full window (raised by ``freeze_window_plan``).
            UnregisteredExperimentError: no registry args and no opt-out.
            RegistryError: partial registry args.
        """
        # --- Fail-closed registration routing (mirror the engine's door). -------
        # Decide HOW we run before doing any work, so an off-the-books or
        # misconfigured run is refused before a single backtest executes.
        reg_args = {
            "registry": registry,
            "prereg_id": prereg_id,
            "run_metadata": run_metadata,
        }
        present = [name for name, value in reg_args.items() if value is not None]
        all_reg = len(present) == 3
        any_reg = len(present) > 0

        if all_reg and allow_unregistered:
            raise ValueError(
                "run() was given full registry arguments AND "
                "allow_unregistered=True; these are contradictory -- a walk-forward "
                "run cannot both be registered and skip registration. Pass the "
                "registry args to register, OR allow_unregistered=True for a "
                "throwaway unregistered run, never both."
            )
        if any_reg and not all_reg:
            missing = [name for name in reg_args if name not in present]
            raise RegistryError(
                "run() was given a PARTIAL registration: "
                f"{', '.join(present)} supplied but {', '.join(missing)} missing. "
                "A registered walk-forward requires ALL of registry, prereg_id and "
                "run_metadata; the optimizer refuses to silently downgrade a "
                "partial registration to an unregistered run."
            )
        if not any_reg and not allow_unregistered:
            raise UnregisteredExperimentError(
                "run() refused: a walk-forward may not run off the books. Pass a "
                "registry, a matching OPEN prereg_id, and run_metadata to register "
                "this run as a logged walk_forward trial, OR set "
                "allow_unregistered=True ONLY for a throwaway mechanics/unit-test "
                "run that is never admissible as research or promotion evidence."
            )

        if all_reg:
            from registry.guard import registered_experiment

            with registered_experiment(
                registry, prereg_id, run_metadata, kind=TrialKind.WALK_FORWARD
            ) as trial_ctx:
                result = self._run_core(
                    strategy,
                    data,
                    spec,
                    cost_model=cost_model,
                    initial_capital=initial_capital,
                    seed=seed,
                )
                trial_ctx.record_result(self._result_payload(result, seed))
            return result

        # Unregistered mechanics path (explicit opt-out).
        return self._run_core(
            strategy,
            data,
            spec,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
        )

    # ------------------------------------------------------------------ core

    def _run_core(
        self,
        strategy: "Strategy",
        data: "pd.DataFrame",
        spec: WalkForwardSpec,
        *,
        cost_model: Optional["CostModel"],
        initial_capital: float,
        seed: int,
    ) -> WalkForwardResult:
        """The walk-forward itself: freeze schedule, then per-window train/test.

        Separated from :meth:`run` so the registry guard wraps exactly this core
        (the freeze still happens here, before any backtest, so the schedule never
        depends on a result).
        """
        if "symbol" not in data.columns:
            raise ValueError(
                "walk-forward data is missing the required 'symbol' column; got "
                f"{list(data.columns)}. A canonical OHLCV frame is required."
            )

        # --- 1) Freeze the schedule FIRST (pure function of timestamps+spec). ---
        timestamps = pd.DatetimeIndex(data.index).unique().sort_values()
        plan = freeze_window_plan(timestamps, spec)

        engine = BacktestEngine()
        grid = strategy.parameter_grid()
        n_combos = len(grid)

        window_results: list[WalkForwardWindowResult] = []
        oos_slices: list[pd.Series] = []

        # --- 2) Per window: train-search, then strictly-later out-of-sample. ----
        for window in plan.windows:
            selected_params, in_sample_score = self._train_search(
                strategy,
                engine,
                grid,
                self._slice_bars(data, window.train_start_ts, window.train_end_ts),
                cost_model=cost_model,
                initial_capital=initial_capital,
                seed=seed,
            )

            oos_slice, oos_score = self._test_eval(
                strategy,
                engine,
                selected_params,
                # The train span is warmup ONLY; the engine and the strategy's
                # trailing indicators spin up over it. No future data reaches a
                # past bar -- the engine is point-in-time by construction.
                self._slice_bars(data, window.train_start_ts, window.test_end_ts),
                window=window,
                cost_model=cost_model,
                initial_capital=initial_capital,
                seed=seed,
            )

            window_results.append(
                WalkForwardWindowResult(
                    window_index=window.index,
                    selected_params=dict(selected_params),
                    in_sample_score=float(in_sample_score),
                    out_of_sample_score=float(oos_score),
                    n_combos_evaluated=n_combos,
                )
            )
            oos_slices.append(oos_slice)

        # --- 3) Stitch the out-of-sample test slices into one continuous curve. -
        stitched = self._stitch_oos(oos_slices)
        out_of_sample_metrics = compute_metrics(stitched, self._oos_trades)
        # Honesty: the deflated Sharpe is not computable here; keep it None.
        out_of_sample_metrics["dsr_adjusted_sharpe"] = None

        return WalkForwardResult(
            window_results=tuple(window_results),
            out_of_sample_metrics=out_of_sample_metrics,
            window_json=plan.window_json,
            config_hash=plan.config_hash,
            n_windows=len(plan.windows),
            n_param_combos=n_combos,
            n_in_sample_evaluations=len(plan.windows) * n_combos,
        )

    # --------------------------------------------------------------- per-window

    def _train_search(
        self,
        strategy: "Strategy",
        engine: BacktestEngine,
        grid: list[dict],
        train_data: "pd.DataFrame",
        *,
        cost_model: Optional["CostModel"],
        initial_capital: float,
        seed: int,
    ) -> tuple[dict, float]:
        """Evaluate every combo on TRAIN bars only; return (best_params, score).

        Deterministic selection: highest ``sharpe_net_costs`` wins, ties broken by
        earliest position in the grid. A combo the metrics layer cannot score
        (None) is treated as ``-inf`` so it never wins. The interior backtests are
        MECHANICS runs (``allow_unregistered=True``); they are never standalone
        evidence.
        """
        best_params: dict = {}
        best_score = _NEG_INF
        for params in grid:
            result = engine.run(
                strategy,
                params,
                train_data,
                cost_model=cost_model,
                initial_capital=initial_capital,
                seed=seed,
                allow_unregistered=True,
            )
            score = _score_of(result.metrics, treat_none_as=_NEG_INF)
            # Strictly-greater keeps the FIRST grid entry on a tie (earliest wins).
            if score > best_score:
                best_score = score
                best_params = dict(params)
        # If the grid was empty (no combos), there is nothing to select; the
        # strategies in the library always supply a non-empty grid, so this is a
        # contract violation rather than a normal path.
        if not grid:
            raise ValueError(
                "strategy.parameter_grid() returned no combinations; a walk-forward "
                "train search needs at least one parameter set to select from."
            )
        # An all-degenerate window (every combo scored -inf) still selects the
        # first grid entry deterministically; record the floor score honestly.
        if best_score == _NEG_INF:
            best_params = dict(grid[0])
            best_score = 0.0
        return best_params, best_score

    def _test_eval(
        self,
        strategy: "Strategy",
        engine: BacktestEngine,
        selected_params: dict,
        warmup_through_test_data: "pd.DataFrame",
        *,
        window: WalkForwardWindow,
        cost_model: Optional["CostModel"],
        initial_capital: float,
        seed: int,
    ) -> tuple[pd.Series, float]:
        """Apply the selected params over train+test; measure OOS over TEST bars.

        The backtest replays the whole train-through-test span (train is indicator
        + engine warmup ONLY, never re-optimized). We then slice the resulting
        equity curve to the TEST timestamps and filter the trades to test bars, and
        compute the out-of-sample metric bundle over that slice. Returns the
        test-only equity slice (for later stitching) and its ``sharpe_net_costs``.
        """
        result: "BacktestResult" = engine.run(
            strategy,
            selected_params,
            warmup_through_test_data,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
            allow_unregistered=True,
        )

        test_start = pd.Timestamp(window.test_start_ts)
        test_end = pd.Timestamp(window.test_end_ts)

        equity = result.equity_curve
        mask = (equity.index >= test_start) & (equity.index <= test_end)
        test_equity = equity.loc[mask]

        test_trades = [
            t
            for t in result.trades
            if test_start <= pd.Timestamp(t.timestamp) <= test_end
        ]

        oos_metrics = compute_metrics(test_equity, test_trades)
        oos_score = _score_of(oos_metrics, treat_none_as=0.0)
        return test_equity, oos_score

    # ------------------------------------------------------------------ stitch

    @property
    def _oos_trades(self) -> list:
        """Trades for the stitched out-of-sample curve.

        The stitched curve is a pure equity series (account value over the test
        bars). The headline out-of-sample Sharpe / drawdown / exposure are equity-
        derived and need no trade list; turnover/concentration/profit_factor over a
        re-based stitched curve would be ambiguous, so we pass an empty trade list
        (those count-based metrics report 0 for the stitched headline, while each
        window's own metrics retain its real trades). Kept as a property so it is a
        single shared empty list rather than re-allocated per call.
        """
        return []

    def _stitch_oos(self, oos_slices: list[pd.Series]) -> pd.Series:
        """Stitch per-window OOS equity slices into one continuous curve, in order.

        Plain English: each window's out-of-sample stretch is an account-value run
        starting from that window's own capital. To make ONE continuous curve we
        chain the windows' percentage returns: re-base each window so it picks up
        where the previous window left off, then concatenate. The result is the
        single out-of-sample equity curve the headline metrics are computed over.

        Returns an empty Series if there are no slices (no full window produced any
        test bars), which ``compute_metrics`` reports as a flat / zero result.
        """
        index_parts: list[pd.Timestamp] = []
        value_parts: list[float] = []
        running_level = 1.0
        for sl in oos_slices:
            if len(sl) == 0:
                continue
            sl = sl.astype("float64")
            base = float(sl.iloc[0])
            if not math.isfinite(base) or base <= 0.0:
                # Cannot honestly re-base off a non-positive starting value; carry
                # the running level flat across these bars rather than fabricate a
                # return. (The engine never produces a non-positive curve start.)
                normalized = pd.Series(running_level, index=sl.index, dtype="float64")
            else:
                normalized = (sl / base) * running_level
            index_parts.extend(list(normalized.index))
            value_parts.extend([float(v) for v in normalized.to_numpy()])
            running_level = value_parts[-1]
        if not index_parts:
            return pd.Series([], dtype="float64", name="equity")
        return pd.Series(
            value_parts,
            index=pd.DatetimeIndex(index_parts, name="timestamp"),
            dtype="float64",
            name="equity",
        )

    # -------------------------------------------------------------- data slice

    @staticmethod
    def _slice_bars(
        data: "pd.DataFrame", start_ts: str, end_ts: str
    ) -> "pd.DataFrame":
        """Restrict the canonical frame to bars in the inclusive [start, end] span.

        Both boundaries are ISO-8601 strings of real bar timestamps from the frozen
        schedule, so the slice contains exactly the intended trading days for every
        symbol. The frame keeps its canonical columns and timestamp index.
        """
        start = pd.Timestamp(start_ts)
        end = pd.Timestamp(end_ts)
        idx = data.index
        return data.loc[(idx >= start) & (idx <= end)]

    # ----------------------------------------------------------- result payload

    @staticmethod
    def _result_payload(result: WalkForwardResult, seed: int) -> dict[str, Any]:
        """Build the JSON-safe result dict recorded on the walk_forward trial.

        Carries the frozen window schedule and its fingerprint (the Stage 7
        evidence), the headline out-of-sample metric bundle (with
        ``dsr_adjusted_sharpe`` preserved as None), the per-window picks, and the
        search-size counts. JSON-safe so the registry can serialize it.
        """
        payload = result.to_dict()
        payload["seed"] = int(seed)
        return payload
