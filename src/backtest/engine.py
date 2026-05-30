"""BacktestEngine: replay a strategy over history honestly and pessimistically.

Plain English: this is the machine that pretends to trade a strategy through past
market data, one day at a time, and reports how the account would have done. Its
job is NOT to make a strategy look good -- it is to be honest and pessimistic, so
that strategies that only "work" by cheating get caught here. It enforces the two
unforgivable sins the platform exists to prevent:

  1. No same-bar fantasy fills. A decision the strategy makes from a given day's
     data is NOT filled at that same day's idealized price (that would be peeking
     at the future). It is filled at the NEXT trading day's opening price. So a
     signal that first turns on at the very last bar produces no trade at all --
     there is no next bar to fill it on.

     One honest subtlety: the FIRST fill can land later than the second bar. The
     cost model needs a point-in-time estimate of volatility and liquidity, and
     those trailing windows take ``_VOL_WINDOW`` / ``_ADV_WINDOW`` bars (20 by
     default) to warm up. Until a symbol's liquidity is estimable, the engine
     SKIPS trading it rather than fabricate free liquidity -- so the earliest a
     symbol can trade is bar 20's open, even if the strategy signalled earlier.
     This delays fills; it never accelerates them, so it cannot create look-ahead.
     A naive next-bar canary that assumes "signal at bar T => fill at bar T+1's
     open" will see the first fill arrive late for exactly this reason.

  2. No free trading. Every fill is charged a realistic cost (commission, half the
     bid/ask spread, and the market impact of the order's own size), computed from
     point-in-time volatility and liquidity, and that cash is deducted from the
     account. The equity curve is therefore already net of what trading really ate.

     Crucially, this charge applies BY DEFAULT: ``run()`` is given no cost model
     unless the caller passes one, and when none is passed the engine instantiates
     the pessimistic ``RealisticCostModel`` itself. A backtest therefore cannot
     accidentally run cost-free -- a caller must EXPLICITLY hand in a cheaper or
     zero-cost model to opt out, and any such cheaper/zero/flat-bps model is a
     counterfactual or floor only. It is NEVER admissible promotion evidence; the
     only cost model a strategy may survive on is the realistic one (charter
     section 7, module_interfaces "backtest" invariant).

Before any of that happens, the engine routes the strategy through the Stage 3
promotion gate (``strategies.registry.validate_for_promotion``): a strategy that
claims it can short but has not modeled the cost of shorting -- or that declares a
contradictory long-only-and-short-enabled combination -- is refused outright and
never backtested.

Every real research run is logged as one ``kind="backtest"`` trial in the Global
Trial Registry via the fail-closed guard. ``run()`` is fail-closed: it REFUSES to
run unless either (a) it is fully registered -- a registry, a matching OPEN
pre-registration, and run metadata are all supplied, so the run lands as a logged
trial -- or (b) the caller has set the explicit, loud opt-out
``allow_unregistered=True``. There is no silent off-the-books path: calling
``run()`` with no registry arguments and without the opt-out raises
``UnregisteredExperimentError``, and supplying only SOME of the three registry
arguments (a partial, misconfigured registration) raises ``RegistryError`` rather
than quietly downgrading to an unregistered run.

The ``allow_unregistered=True`` opt-out exists ONLY for throwaway mechanics and
unit-test runs that exercise the fill/cost arithmetic in isolation. A run produced
under that opt-out is NEVER admissible as research or promotion evidence; any real
research run MUST be fully registered. Asking to both register AND skip
registration in the same call (full registry args AND ``allow_unregistered=True``)
is incoherent and raises ``ValueError``.

Pandas is a hard dependency of this Stage 4 layer (it runs on real market data),
so it is imported at module top level, unlike the stdlib-only foundation modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from backtest.broker import SimpleBroker
from backtest.metrics import compute_metrics
from backtest.result import BacktestResult
from data.validation import adv as _adv
from features.indicators import realized_volatility
from registry.schema import RegistryError, UnregisteredExperimentError
from strategies.registry import validate_for_promotion

if TYPE_CHECKING:
    from backtest.costs import CostModel
    from registry.trial_registry import TrialRegistry
    from strategies.base import Strategy

# Number of trailing bars used to estimate point-in-time volatility and liquidity
# for the cost model. These are deliberately modest, fixed defaults: the cost
# model is meant to be pessimistic, not finely tuned, and a fixed window keeps the
# engine deterministic and free of any per-run choice that could be over-fit.
_VOL_WINDOW = 20
_ADV_WINDOW = 20


class BacktestEngine:
    """Replays a strategy bar by bar with honest fills, realistic costs, and logging.

    Plain English: feed it a strategy, its parameters, a price-history frame, and a
    cost model, and it walks forward through time filling the strategy's decisions
    at the next bar's open, charging realistic costs, and tracking the account value
    each day. It returns everything a reviewer needs to judge the run (the equity
    curve, the trade list, and the metric bundle). If given a registry plus a
    matching open pre-registration and run metadata, it logs the whole thing as one
    backtest trial so the run cannot happen off the books.
    """

    def run(
        self,
        strategy: "Strategy",
        params: dict,
        data: "pd.DataFrame",
        cost_model: Optional["CostModel"] = None,
        *,
        initial_capital: float = 100_000.0,
        seed: int = 0,
        registry: Optional["TrialRegistry"] = None,
        prereg_id: Optional[str] = None,
        run_metadata: Any = None,
        allow_unregistered: bool = False,
    ) -> BacktestResult:
        """Run one backtest and return its :class:`BacktestResult`.

        The promotion gate runs FIRST: an unmodeled-short or contradictory strategy
        raises before any data is touched (Stage 3 routing). Then signals are
        generated point-in-time, replayed with next-bar-open fills and realistic
        costs, and summarized into the metric bundle.

        Registry behavior (FAIL-CLOSED -- no experiment may run off the books):
          - If ``registry``, ``prereg_id`` and ``run_metadata`` are ALL supplied,
            the core runs inside the fail-closed
            ``registry.guard.registered_experiment(...)`` context as a
            ``kind="backtest"`` trial, and the metric bundle (plus run summary) is
            recorded via the context's ``record_result(...)``. The trial therefore
            carries data_source, data_hash, code_version, seed and config_hash from
            the run metadata -- the five mandatory provenance fields. (Passing
            ``allow_unregistered=True`` together with the full registry args is
            incoherent -- asking to both register and skip registration -- and
            raises ``ValueError``.)
          - If SOME but not all of the three registry args are supplied, that is a
            partial, misconfigured registration: ``RegistryError`` is raised naming
            the missing argument(s). The engine NEVER silently downgrades a partial
            registration to an unregistered run.
          - If NO registry args are supplied and ``allow_unregistered`` is True, the
            engine runs the UNREGISTERED mechanics path. This is the ONLY way to run
            without registering and it must be explicit. A run produced this way is
            for throwaway mechanics/unit tests of the fill/cost arithmetic only and
            is NEVER admissible as research or promotion evidence.
          - If NO registry args are supplied and ``allow_unregistered`` is False
            (the default), ``UnregisteredExperimentError`` is raised: an experiment
            may not run off the books. Register it (registry + matching open prereg
            + run metadata) or set ``allow_unregistered=True`` for a throwaway run.

        Args:
            strategy: a ``Strategy`` instance (validated for promotion first).
            params: the single parameter set to run.
            data: a canonical long-format OHLCV frame (UTC ``timestamp`` index,
                columns including ``symbol, open, close, volume``).
            cost_model: a ``backtest.costs.CostModel`` charged on every fill.
                Optional and positional-with-default: when ``None`` (the default),
                the engine charges the pessimistic ``RealisticCostModel()`` so a
                backtest can never accidentally run cost-free. To opt out a caller
                must EXPLICITLY pass a cheaper or zero-cost model -- but any such
                cheaper/zero/flat-bps model is a counterfactual or floor only and is
                NEVER admissible promotion evidence (the only cost model a strategy
                may survive on is the realistic one).
            initial_capital: starting cash (default 100,000).
            seed: recorded for reproducibility; the replay itself is deterministic.
            registry, prereg_id, run_metadata: registry wiring (see above).
            allow_unregistered: the explicit, loud opt-out from registration. Set
                True ONLY for throwaway mechanics/unit-test runs that are never
                admissible as research or promotion evidence. Default False, so a
                bare ``run()`` cannot accidentally run off the books.

        Raises:
            ShortingNotModeledError / ValueError: from the promotion gate, before
                any work, if the strategy must not be backtested.
            ValueError: if the data frame is missing required columns, or if both
                full registry args AND ``allow_unregistered=True`` are passed (an
                incoherent request to register and skip registration at once).
            UnregisteredExperimentError: if no registry args are supplied and
                ``allow_unregistered`` is False (off-the-books runs are refused).
            RegistryError: if only SOME of the three registry args are supplied (a
                partial, misconfigured registration is never silently downgraded).
        """
        # --- Stage 3 gate: refuse to backtest a strategy that must not run. -----
        # This is the gate-critic's required routing: an unmodeled short or a
        # contradictory long_only+short_enabled strategy raises HERE, before any
        # signals are generated or any data is replayed.
        validate_for_promotion(strategy)

        # --- No free trading BY DEFAULT. ----------------------------------------
        # If the caller passed no cost model, charge the pessimistic realistic one
        # so a backtest can never accidentally run cost-free. Opting out requires an
        # EXPLICIT cheaper/zero model, which is a counterfactual/floor only -- never
        # admissible promotion evidence (charter section 7). Imported lazily so the
        # default does not change this module's import-time dependency surface.
        if cost_model is None:
            from backtest.costs import RealisticCostModel

            cost_model = RealisticCostModel()

        # --- Fail-closed registration routing. ----------------------------------
        # An experiment may NEVER run off the books. There are exactly two ways to
        # run: fully registered (all three registry args), or an explicit, loud,
        # never-admissible opt-out (allow_unregistered=True with no registry args).
        # Every other shape raises rather than silently downgrade.
        reg_args = {
            "registry": registry,
            "prereg_id": prereg_id,
            "run_metadata": run_metadata,
        }
        present = [name for name, value in reg_args.items() if value is not None]
        all_reg = len(present) == 3
        any_reg = len(present) > 0

        if all_reg:
            if allow_unregistered:
                # Incoherent: asking to both register AND skip registration.
                raise ValueError(
                    "run() was given full registry arguments AND "
                    "allow_unregistered=True; these are contradictory -- a run "
                    "cannot both be registered and skip registration. Pass the "
                    "registry args to register, OR allow_unregistered=True for a "
                    "throwaway unregistered run, never both."
                )
            from registry.guard import registered_experiment
            from registry.schema import TrialKind

            with registered_experiment(
                registry, prereg_id, run_metadata, kind=TrialKind.BACKTEST
            ) as trial_ctx:
                result = self._run_core(
                    strategy, params, data, cost_model, initial_capital, seed
                )
                trial_ctx.record_result(self._result_payload(result, params, seed))
            return result

        if any_reg:
            # Partial registration is a misconfiguration; never silently downgrade.
            missing = [name for name in reg_args if name not in present]
            raise RegistryError(
                "run() was given a PARTIAL registration: "
                f"{', '.join(present)} supplied but {', '.join(missing)} missing. "
                "A registered run requires ALL of registry, prereg_id and "
                "run_metadata; the engine refuses to silently downgrade a partial "
                "registration to an unregistered run."
            )

        if allow_unregistered:
            # The ONLY way to run without registering, and it is explicit. This is a
            # throwaway mechanics/unit-test run, NEVER admissible research evidence.
            return self._run_core(
                strategy, params, data, cost_model, initial_capital, seed
            )

        # No registry args and no explicit opt-out: refuse to run off the books.
        raise UnregisteredExperimentError(
            "run() refused: experiments may not run off the books. Pass a registry, "
            "a matching OPEN prereg_id, and run_metadata to register this run as a "
            "logged trial, OR set allow_unregistered=True ONLY for a throwaway "
            "mechanics/unit-test run that is never admissible as research or "
            "promotion evidence."
        )

    # ------------------------------------------------------------------ core

    def _run_core(
        self,
        strategy: "Strategy",
        params: dict,
        data: "pd.DataFrame",
        cost_model: "CostModel",
        initial_capital: float,
        seed: int,
    ) -> BacktestResult:
        """The replay itself: next-bar-open fills, realistic costs, equity curve.

        Separated from :meth:`run` so the registry guard wraps exactly this core
        and nothing else (the promotion gate runs before the guard is even entered).
        """
        for col in ("symbol", "open", "close", "volume"):
            if col not in data.columns:
                raise ValueError(
                    f"backtest data is missing required column {col!r}; got "
                    f"{list(data.columns)}. A canonical OHLCV frame is required."
                )

        # Generate the strategy's point-in-time targets. The SignalFrame carries a
        # target weight per (timestamp, symbol); the reference strategies emit 0/1.
        signals = strategy.generate_signals(data, params)
        # Signal-level long-only guard: a negative target is an illegal short and
        # must never reach the broker (charter section 0 / 6.1).
        signals.assert_long_only()

        # Ordered list of distinct bar timestamps (the trading days), oldest first.
        bars = pd.DatetimeIndex(data.index).unique().sort_values()

        # Per-symbol point-in-time series, computed once. These functions are
        # trailing/right-aligned by construction, so the value at bar k uses ONLY
        # bars at/<= k -- which is exactly the no-look-ahead property the canary
        # test checks: nothing strictly after bar k can change bar k's inputs.
        symbols = sorted(str(s) for s in data["symbol"].unique())
        per_symbol = self._build_per_symbol_views(data, symbols)

        broker = SimpleBroker(initial_capital=initial_capital, cost_model=cost_model)
        trades: list = []
        equity_index: list = []
        equity_values: list[float] = []

        n = len(bars)
        for k in range(n):
            bar = bars[k]

            # --- Execute decisions from the PREVIOUS bar at THIS bar's open. -----
            # The target decided at bar k-1 fills at bar k's open price (no
            # same-bar fantasy fill). On the first bar (k == 0) there is no prior
            # decision, so nothing fills. A target that first appears on the last
            # bar (k == n-1 as the decision bar) likewise never fills, because
            # there is no bar after it to execute on.
            if k >= 1:
                decision_bar = bars[k - 1]
                # Account value used to size the target: marked at THIS bar's open
                # (the price the order will actually fill at), point-in-time.
                open_prices = {
                    sym: v["open"].get(bar)
                    for sym, v in per_symbol.items()
                    if bar in v["open"].index
                }
                open_prices = {s: p for s, p in open_prices.items() if p is not None}
                account_value = broker.market_value(open_prices)

                for sym in symbols:
                    view = per_symbol[sym]
                    if bar not in view["open"].index:
                        # This symbol has no bar at this timestamp; skip it.
                        continue
                    target = signals.get_target(decision_bar, sym)
                    fill_price = float(view["open"].loc[bar])
                    sigma = view["sigma"].get(bar)
                    adv_val = view["adv"].get(bar)
                    if sigma is None or pd.isna(sigma):
                        # Volatility not yet estimable (warmup). Use 0.0 so the
                        # impact term is simply not applied; commission + spread
                        # still bite. This is conservative (never negative cost).
                        sigma = 0.0
                    if adv_val is None or pd.isna(adv_val):
                        # Liquidity not yet estimable (warmup): we cannot honestly
                        # model market impact without it, so we do not trade this
                        # symbol on this bar rather than fabricate free liquidity.
                        continue
                    trade = broker.fill_to_target(
                        symbol=sym,
                        target_weight=float(target),
                        fill_price=fill_price,
                        account_value=account_value,
                        sigma=float(sigma),
                        adv=float(adv_val),
                        timestamp=bar,
                    )
                    if trade is not None:
                        trades.append(trade)

            # --- Mark the account to market at THIS bar's close. ----------------
            close_prices = {
                sym: float(v["close"].loc[bar])
                for sym, v in per_symbol.items()
                if bar in v["close"].index
            }
            equity_index.append(bar)
            equity_values.append(broker.market_value(close_prices))

        equity_curve = pd.Series(
            equity_values,
            index=pd.DatetimeIndex(equity_index, name="timestamp"),
            dtype="float64",
            name="equity",
        )
        metrics = compute_metrics(equity_curve, trades)
        final_equity = (
            float(equity_curve.iloc[-1]) if len(equity_curve) else float(initial_capital)
        )
        return BacktestResult(
            equity_curve=equity_curve,
            trades=trades,
            metrics=metrics,
            initial_capital=float(initial_capital),
            final_equity=final_equity,
        )

    # ------------------------------------------------------------- per-symbol

    @staticmethod
    def _build_per_symbol_views(
        data: "pd.DataFrame", symbols: list[str]
    ) -> dict[str, dict[str, "pd.Series"]]:
        """Build per-symbol open/close plus trailing sigma and adv (point-in-time).

        For each symbol this returns four timestamp-indexed series: the open price,
        the close price, the trailing realized volatility of close-to-close returns,
        and the trailing average volume. Volatility and volume are right-aligned
        (past-only), so the value at bar k uses only bars at/<= k -- the engine
        relies on this for the next-bar canary (bars after k cannot change bar k).
        """
        views: dict[str, dict[str, pd.Series]] = {}
        for sym in symbols:
            sub = data[data["symbol"] == sym]
            # Order this symbol's rows by timestamp so the trailing windows are
            # genuinely past-only even if the frame arrived unsorted.
            sub = sub.sort_index()
            close = sub["close"].astype("float64")
            close.index = pd.DatetimeIndex(close.index)
            open_ = sub["open"].astype("float64")
            open_.index = pd.DatetimeIndex(open_.index)

            returns = close.pct_change()
            sigma = realized_volatility(returns, _VOL_WINDOW)
            sigma.index = close.index

            # adv() consumes a canonical long frame; feed it this symbol's slice and
            # align the result to this symbol's timestamp index. The slice keeps the
            # canonical columns, so adv()'s own past-only rolling applies per symbol.
            adv_series = _adv(sub, _ADV_WINDOW)
            adv_series.index = pd.DatetimeIndex(sub.index)

            views[sym] = {
                "open": open_,
                "close": close,
                "sigma": sigma,
                "adv": adv_series,
            }
        return views

    # ----------------------------------------------------------- result payload

    @staticmethod
    def _result_payload(
        result: BacktestResult, params: dict, seed: int
    ) -> dict[str, Any]:
        """Build the JSON-shaped result dict recorded on the registry trial.

        Carries the metric bundle plus a small run summary. Kept JSON-safe (plain
        floats / ints / strings) so the registry can serialize it. The metric
        bundle deliberately preserves ``None`` for metrics not yet computable (e.g.
        the deflated Sharpe ratio, which lands in a later stage) -- the platform
        records honest gaps rather than fabricating a number.
        """
        return {
            "metrics": dict(result.metrics),
            "initial_capital": float(result.initial_capital),
            "final_equity": float(result.final_equity),
            "trade_count": int(len(result.trades)),
            "params": dict(params),
            "seed": int(seed),
        }
