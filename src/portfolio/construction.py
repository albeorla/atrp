"""Portfolio construction: combine validated strategies into one portfolio, honestly.

Plain English: this is the step that takes one or more strategies that have
already survived validation and turns them into an actual portfolio. It decides
how much weight each strategy gets, models how the strategies move together (so
the combined risk is understood), and enforces hard limits -- no single strategy
too concentrated, total exposure capped, and the move away from the prior weights
(turnover) capped. The recipe that produces those weights (the weighting scheme,
the constraint limits, the rebalance cadence, the covariance estimator) is part of
the platform's global search space, so it MUST be frozen and fingerprinted BEFORE
any returns are looked at -- exactly like the walk-forward window schedule. You
cannot quietly try several portfolio recipes and report only the best one.

What this module owns (the Builder C surface):

  * ``strategy_return_streams(...)``: run each (strategy, params) pair through the
    backtest engine as MECHANICS (``allow_unregistered=True`` so these interior
    runs are NOT logged as standalone trials), take each net-of-cost equity
    curve's periodic returns, align them on a common calendar, and hand back one
    DataFrame whose columns are the per-strategy return streams. These streams are
    already net of realistic costs because the engine subtracted them.

  * ``construct_portfolio(...)``: freeze the construction spec FIRST, estimate the
    risk model, allocate weights under the hard constraints, combine the
    per-strategy returns into ONE portfolio return series, compound it into a
    portfolio equity curve, summarize it with ``backtest.metrics.compute_metrics``,
    and log exactly ONE ``kind="portfolio"`` trial under the same fail-closed
    registration contract the engine and the walk-forward optimizer use. The
    trial's result carries the frozen spec, its fingerprint, the final weights, the
    constraint report, the portfolio metrics, and a correlation summary.

  * ``PortfolioResult``: the frozen carrier of everything a reviewer judges the
    construction by, with a JSON-safe ``to_dict()``.

Freeze-before-results (the load-bearing integrity invariant): the spec's
fingerprint is a pure function of the spec ALONE. ``PortfolioResult.config_hash``
equals ``PortfolioSpec.freeze()[1]`` recomputed from the spec with zero returns in
scope, and it does NOT change when the return data changes. This is the same
discipline as the Stage 7 window freeze: the construction recipe cannot bend to a
result it has not yet seen.

Long-only platform charter: every target weight is >= 0; the allocator projects
any would-be short to the long-only feasible set rather than emitting a short.

Dependencies: stdlib + numpy + pandas only. The risk model and allocator siblings
live in ``portfolio.risk_model`` and ``portfolio.allocator``; this module codes
against their pinned API and imports them at module top level (they are part of
the same Stage 10 layer that already depends on numpy/pandas).

Guards RAISE ``ValueError`` (never bare ``assert``, which ``python -O`` strips).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import pandas as pd

from backtest.engine import BacktestEngine
from backtest.metrics import compute_metrics
from portfolio.allocator import PortfolioSpec, allocate
from portfolio.risk_model import estimate_risk_model
from registry.schema import RegistryError, UnregisteredExperimentError

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry

__all__ = [
    "strategy_return_streams",
    "construct_portfolio",
    "PortfolioResult",
]


# ---------------------------------------------------------------------------
# Covariance-estimator id -> shrinkage parameter
# ---------------------------------------------------------------------------


def _shrinkage_from_estimator(estimator: str) -> float:
    """Parse the spec's covariance-estimator id into a shrinkage in [0, 1].

    Plain English: the spec names which covariance recipe to use as a short
    string. ``"sample"`` means the plain sample covariance (no shrinkage toward
    its diagonal); ``"shrinkage_0.2"`` means shrink 20% of the way toward the
    diagonal. We translate that name into the single number the risk-model
    estimator needs, and we refuse a name we do not understand rather than
    silently falling back to a different recipe (which would break the
    freeze-before-results promise that the recorded recipe is the one that ran).

    Raises:
        ValueError: if the estimator id is not ``"sample"`` or
            ``"shrinkage_<x>"`` with ``x`` parseable into ``[0, 1]``.
    """
    if not isinstance(estimator, str):
        raise ValueError(
            f"covariance_estimator must be a string id, got {estimator!r}."
        )
    if estimator == "sample":
        return 0.0
    prefix = "shrinkage_"
    if estimator.startswith(prefix):
        raw = estimator[len(prefix):]
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"covariance_estimator {estimator!r} has an unparseable shrinkage "
                f"value {raw!r}; expected e.g. 'shrinkage_0.2'."
            ) from exc
        if not (0.0 <= value <= 1.0):
            raise ValueError(
                f"covariance_estimator {estimator!r} shrinkage {value} is outside "
                "[0, 1]; the shrinkage fraction must be a valid blend weight."
            )
        return value
    raise ValueError(
        f"unknown covariance_estimator {estimator!r}; expected 'sample' or "
        "'shrinkage_<x>' (e.g. 'shrinkage_0.2')."
    )


# ---------------------------------------------------------------------------
# Per-strategy return streams (mechanics)
# ---------------------------------------------------------------------------


def strategy_return_streams(
    strategies_params: "list[tuple[Any, dict]]",
    data: "pd.DataFrame",
    *,
    initial_capital: float = 100_000.0,
    seed: int = 0,
) -> "pd.DataFrame":
    """Build aligned net-of-cost return streams, one column per strategy.

    Plain English: run each strategy (with its parameter set) through the backtest
    engine on the same price history, read off how the account value moved day to
    day for each one, and line those daily-return series up on the SAME calendar so
    they can be combined into a portfolio. Each interior backtest is MECHANICS, not
    research: it runs with the explicit ``allow_unregistered=True`` opt-out so it is
    NOT logged as a standalone trial -- only the portfolio construction itself is a
    logged trial.

    The returns are already net of realistic trading costs because the engine
    subtracts each fill's cost as it builds the equity curve, so the streams this
    returns are net-of-cost return streams.

    Args:
        strategies_params: a list of ``(strategy, params)`` pairs. Each strategy is
            a ``Strategy`` instance; each ``params`` is one parameter set to run.
        data: a canonical OHLCV frame (the same one fed to every strategy).
        initial_capital: starting cash for each interior backtest (default 100k).
        seed: recorded seed for the interior backtests (the replay is deterministic).

    Returns:
        A ``pandas.DataFrame`` whose columns are stable per-strategy labels and
        whose rows are the periodic returns on the common (inner-joined) calendar.
        The first bar of each equity curve has no prior bar, so the first return is
        dropped; the columns are aligned on the intersection of their dates.

    Raises:
        ValueError: if ``strategies_params`` is empty, or two pairs collide on the
            same per-strategy label (an ambiguous portfolio column), or the aligned
            streams share fewer than two observations (too little to combine).
    """
    pairs = list(strategies_params)
    if not pairs:
        raise ValueError(
            "strategy_return_streams requires at least one (strategy, params) pair."
        )

    engine = BacktestEngine()
    streams: dict[str, pd.Series] = {}
    for index, (strategy, params) in enumerate(pairs):
        result = engine.run(
            strategy,
            params,
            data,
            initial_capital=initial_capital,
            seed=seed,
            allow_unregistered=True,
        )
        label = _stream_label(strategy, params, index)
        if label in streams:
            raise ValueError(
                f"two (strategy, params) pairs map to the same return-stream label "
                f"{label!r}; portfolio columns must be unambiguous. Vary the params "
                "or the strategy name so each stream is distinct."
            )
        # Periodic returns of the net-of-cost equity curve. The first bar has no
        # prior bar so its return is NaN; drop it. The index is the bar timestamps.
        returns = result.equity_curve.astype("float64").pct_change()
        returns.name = label
        streams[label] = returns

    # Align all streams on the intersection of their dates (an inner join), then
    # drop any row where any stream is still NaN (e.g. the leading no-prior-bar
    # row). This yields a clean, fully-populated return matrix to combine.
    frame = pd.DataFrame(streams)
    frame = frame.dropna(how="any")
    if len(frame) < 2:
        raise ValueError(
            "aligned return streams have fewer than 2 common observations; cannot "
            f"build a portfolio from {len(frame)} aligned return row(s)."
        )
    return frame


def _stream_label(strategy: Any, params: dict, index: int) -> str:
    """Build a stable, human-readable column label for one strategy's stream.

    Uses the strategy's ``name`` when present, then a compact, sorted-key
    rendering of its params, so the same (strategy, params) pair always yields the
    same label. The trailing index keeps two otherwise-identical labels distinct
    only if a caller deliberately repeats a pair (which the caller is then warned
    about by the collision guard).
    """
    base = str(getattr(strategy, "name", type(strategy).__name__))
    if params:
        param_bits = ",".join(f"{k}={params[k]}" for k in sorted(params))
        return f"{base}[{param_bits}]"
    return base


# ---------------------------------------------------------------------------
# Portfolio result carrier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PortfolioResult:
    """The full result of one portfolio construction (the Stage 10 carrier).

    Plain English: everything a reviewer needs to judge one construction -- the
    frozen recipe and its fingerprint, the final per-strategy weights, the risk
    model (how the strategies move together), the constraint report (did the hard
    limits actually hold), the portfolio-level performance numbers, and a single
    honest ``satisfied`` flag that mirrors the constraint report.

    ``config_hash`` is a pure function of the spec alone -- it equals
    ``PortfolioSpec.freeze()[1]`` recomputed from the spec with zero returns in
    scope, and it does not move when the return data changes. That is the
    freeze-before-results integrity invariant.

    Fields:
        spec_json: the canonical JSON of the frozen construction spec.
        config_hash: the 12-hex fingerprint of that spec (spec-only, recomputable).
        weights: the final per-strategy target weights (long-only, post-projection).
        risk_model: the risk model as a JSON-safe dict (``RiskModel.to_dict()``).
        constraint_report: the constraint report as a JSON-safe dict.
        portfolio_metrics: the portfolio-level metric bundle (keeps an honest
            ``None`` for the deflated Sharpe, which lands in a later stage).
        satisfied: True iff every hard constraint actually held on the final
            weights (mirrors ``constraint_report["satisfied"]``); never hard-coded.
    """

    spec_json: str
    config_hash: str
    weights: dict[str, float]
    risk_model: dict[str, Any]
    constraint_report: dict[str, Any]
    portfolio_metrics: dict[str, Any]
    satisfied: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict of the result (numpy scalars cast to plain).

        The nested ``risk_model``, ``constraint_report`` and ``portfolio_metrics``
        are already JSON-safe dicts (built from each component's own ``to_dict``
        or from the metric bundle), so we copy them and cast the top-level weights
        to plain floats. ``None`` is preserved (e.g. the deflated Sharpe slot).
        """
        return {
            "spec_json": self.spec_json,
            "config_hash": self.config_hash,
            "weights": {str(k): float(v) for k, v in self.weights.items()},
            "risk_model": dict(self.risk_model),
            "constraint_report": dict(self.constraint_report),
            "portfolio_metrics": dict(self.portfolio_metrics),
            "satisfied": bool(self.satisfied),
        }


# ---------------------------------------------------------------------------
# Portfolio construction (the one logged trial)
# ---------------------------------------------------------------------------


def construct_portfolio(
    returns: "pd.DataFrame",
    spec: "PortfolioSpec",
    *,
    prior_weights: Optional[dict[str, float]] = None,
    periods_per_year: int = 252,
    registry: Optional["TrialRegistry"] = None,
    prereg_id: Optional[str] = None,
    run_metadata: Any = None,
    allow_unregistered: bool = False,
) -> PortfolioResult:
    """Construct one portfolio from per-strategy return streams under the spec.

    Plain English: take the net-of-cost return streams of the validated strategies,
    decide how much weight each gets per the frozen recipe, model how they move
    together, enforce the hard limits, then combine the streams into ONE portfolio
    return series, compound it into a portfolio equity curve, and report the
    portfolio-level performance numbers. The whole thing is logged as exactly ONE
    ``kind="portfolio"`` trial under the same fail-closed registration contract the
    engine uses, so a real construction can never run off the books.

    FREEZE-BEFORE-RESULTS: the spec is frozen FIRST -- before the risk model is
    estimated or any weight is computed -- so the recorded fingerprint is a pure
    function of the recipe and cannot bend to a result. ``PortfolioResult.config_hash``
    equals ``spec.freeze()[1]`` recomputed from the spec alone.

    Registry behavior (FAIL-CLOSED, identical to the engine's contract):
      - all three registry args supplied -> runs inside
        ``registered_experiment(..., kind=PORTFOLIO)`` as exactly ONE portfolio
        trial whose result carries the evidence;
      - all three AND ``allow_unregistered=True`` -> ``ValueError`` (incoherent:
        asking to both register and skip registration);
      - SOME but not all three -> ``RegistryError`` (a partial registration is
        never silently downgraded);
      - none supplied + ``allow_unregistered=True`` -> the unregistered mechanics
        path (never admissible as research evidence);
      - none supplied + no opt-out (the default) -> ``UnregisteredExperimentError``
        (experiments may not run off the books).

    Args:
        returns: a ``pandas.DataFrame`` of per-strategy net-of-cost periodic returns
            (columns = strategy labels, rows = aligned timestamps), e.g. from
            ``strategy_return_streams``.
        spec: the ``PortfolioSpec`` construction recipe (frozen first).
        prior_weights: the weights held before this rebalance, used for the turnover
            check and (if breached) the turnover-meeting blend. ``None`` means no
            prior position, so turnover is measured against an all-zero book.
        periods_per_year: annualization factor for the portfolio Sharpe (252 = daily)
            and for the risk model.
        registry, prereg_id, run_metadata: registry wiring (see above).
        allow_unregistered: the explicit, loud opt-out from registration.

    Returns:
        A :class:`PortfolioResult`.

    Raises:
        ValueError: if both full registry args AND ``allow_unregistered=True`` are
            passed, or for any guard raised by the risk model / allocator / spec.
        UnregisteredExperimentError: if no registry args and no opt-out.
        RegistryError: if a partial set of registry args is supplied.
    """
    # --- Fail-closed registration routing (mirror the engine verbatim). ------
    # Decide the routing BEFORE doing any work so an off-the-books or incoherent
    # request is refused without touching returns -- exactly the engine's order.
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
            raise ValueError(
                "construct_portfolio() was given full registry arguments AND "
                "allow_unregistered=True; these are contradictory -- a run cannot "
                "both be registered and skip registration. Pass the registry args "
                "to register, OR allow_unregistered=True for a throwaway "
                "unregistered run, never both."
            )
        from registry.guard import registered_experiment
        from registry.schema import TrialKind

        with registered_experiment(
            registry, prereg_id, run_metadata, kind=TrialKind.PORTFOLIO
        ) as trial_ctx:
            result = _construct_core(
                returns, spec, prior_weights=prior_weights,
                periods_per_year=periods_per_year,
            )
            trial_ctx.record_result(_result_payload(result))
        return result

    if any_reg:
        missing = [name for name in reg_args if name not in present]
        raise RegistryError(
            "construct_portfolio() was given a PARTIAL registration: "
            f"{', '.join(present)} supplied but {', '.join(missing)} missing. "
            "A registered run requires ALL of registry, prereg_id and "
            "run_metadata; the construction refuses to silently downgrade a "
            "partial registration to an unregistered run."
        )

    if allow_unregistered:
        return _construct_core(
            returns, spec, prior_weights=prior_weights,
            periods_per_year=periods_per_year,
        )

    raise UnregisteredExperimentError(
        "construct_portfolio() refused: experiments may not run off the books. "
        "Pass a registry, a matching OPEN prereg_id, and run_metadata to register "
        "this construction as a logged trial, OR set allow_unregistered=True ONLY "
        "for a throwaway mechanics/unit-test run that is never admissible as "
        "research or promotion evidence."
    )


def _construct_core(
    returns: "pd.DataFrame",
    spec: "PortfolioSpec",
    *,
    prior_weights: Optional[dict[str, float]],
    periods_per_year: int,
) -> PortfolioResult:
    """The construction itself, separated so the registry guard wraps exactly it.

    Order is load-bearing: FREEZE the spec FIRST (zero returns in scope when the
    fingerprint is computed), THEN estimate the risk model, allocate weights, and
    combine the returns. This is the freeze-before-results discipline.
    """
    # --- FREEZE FIRST. The fingerprint is a pure function of the recipe. -----
    spec_json, config_hash = spec.freeze()

    if not isinstance(returns, pd.DataFrame):
        raise ValueError(
            "construct_portfolio expects a pandas DataFrame of per-strategy "
            f"returns (columns = strategies), got {type(returns).__name__}."
        )
    if returns.shape[1] < 1:
        raise ValueError("returns must carry at least one strategy column.")
    if len(returns) < 2:
        raise ValueError(
            "returns must carry at least 2 aligned observations to estimate risk "
            f"and combine; got {len(returns)} row(s)."
        )

    # --- Risk model: the covariance estimator id in the spec selects the recipe.
    shrinkage = _shrinkage_from_estimator(spec.covariance_estimator)
    risk_model = estimate_risk_model(
        returns, shrinkage=shrinkage, periods_per_year=periods_per_year
    )

    # --- Allocate weights, then PROJECT onto the hard constraints (in allocate).
    allocation = allocate(risk_model, spec, prior_weights=prior_weights)
    weights = {str(k): float(v) for k, v in allocation.weights.items()}
    constraint_report = allocation.constraint_report.to_dict()

    # --- Combine the per-strategy returns into ONE portfolio return series. --
    # The portfolio's periodic return is the weighted sum of the per-strategy
    # returns; compounding it gives the portfolio equity curve. Columns are
    # aligned to the strategy order the risk model saw so weights line up.
    columns = list(risk_model.strategies)
    weight_vector = np.array([weights[c] for c in columns], dtype="float64")
    aligned = returns[columns].astype("float64")
    portfolio_returns = pd.Series(
        aligned.to_numpy() @ weight_vector,
        index=aligned.index,
        dtype="float64",
        name="portfolio_return",
    )

    # Compound into an equity curve so compute_metrics can read it the same way it
    # reads an engine equity curve. We prepend a unit-capital starting point one
    # step before the first return bar, so that the curve's pct_change() exactly
    # reproduces the portfolio returns (no fabricated leading return): the curve is
    # [1.0, 1+r1, (1+r1)(1+r2), ...] whose percent changes are [r1, r2, ...].
    compounded = (1.0 + portfolio_returns).cumprod()
    start_index = _one_step_before(compounded.index)
    equity_curve = pd.concat(
        [pd.Series([1.0], index=[start_index], dtype="float64"), compounded]
    )
    equity_curve.index.name = "timestamp"
    equity_curve.name = "equity"

    # Portfolio-level metrics. No trades here (the portfolio is a weighted blend of
    # already-traded streams, not a fresh broker replay), so trade-derived metrics
    # are reported on an empty trade list -- honest 0.0 / None per their contracts.
    portfolio_metrics = compute_metrics(
        equity_curve, [], periods_per_year=periods_per_year
    )

    return PortfolioResult(
        spec_json=spec_json,
        config_hash=config_hash,
        weights=weights,
        risk_model=risk_model.to_dict(),
        constraint_report=constraint_report,
        portfolio_metrics=portfolio_metrics,
        satisfied=bool(allocation.satisfied),
    )


def _one_step_before(index: "pd.Index") -> Any:
    """Return a synthetic label one step before the first index entry.

    Plain English: we prepend a starting account-value point so the portfolio's
    first real return is not thrown away when metrics take the percent change of
    the equity curve. For a datetime index we step back by the gap between the
    first two bars (or one day if there is only one bar); for any other index we
    step back by one integer position. This is bookkeeping only -- it never
    invents a return, because the prepended value is exactly the unit starting
    capital and the first real curve point already reflects the first return.
    """
    if isinstance(index, pd.DatetimeIndex) and len(index) >= 1:
        if len(index) >= 2:
            step = index[1] - index[0]
        else:
            step = pd.Timedelta(days=1)
        return index[0] - step
    first = index[0]
    if isinstance(first, (int, np.integer)):
        return int(first) - 1
    # Fallback: reuse the first label shifted by a string marker is not meaningful,
    # so for an opaque index we cannot step back; raise rather than fabricate.
    raise ValueError(
        "cannot synthesize a starting point for a non-datetime, non-integer "
        f"return index of type {type(index).__name__}."
    )


def _result_payload(result: PortfolioResult) -> dict[str, Any]:
    """Build the JSON-shaped result dict recorded on the portfolio trial.

    Carries the frozen spec + its fingerprint, the final weights, the constraint
    report, the portfolio metric bundle, and a compact correlation summary. Kept
    JSON-safe so the registry can serialize it; the honest ``None`` in the metric
    bundle (the deflated Sharpe, computed in a later stage) is preserved.
    """
    rm = result.risk_model
    correlation = rm.get("correlation")
    strategies = rm.get("strategies")
    # A compact correlation summary: the off-diagonal min/max/mean. For a single
    # strategy there are no pairs, so the summary is None (honest absence).
    correlation_summary = _correlation_summary(correlation)
    return {
        "spec_json": result.spec_json,
        "config_hash": result.config_hash,
        "weights": {str(k): float(v) for k, v in result.weights.items()},
        "constraint_report": dict(result.constraint_report),
        "portfolio_metrics": dict(result.portfolio_metrics),
        "correlation_summary": correlation_summary,
        "strategies": list(strategies) if strategies is not None else None,
        "satisfied": bool(result.satisfied),
    }


def _correlation_summary(correlation: Any) -> Optional[dict[str, float]]:
    """Summarize a correlation matrix by its off-diagonal min / max / mean.

    Plain English: one number per portfolio is too coarse and the full matrix is
    too verbose for a trial row, so we record how correlated the strategies are on
    average and at the extremes (ignoring the trivial 1.0 self-correlations on the
    diagonal). With only one strategy there are no pairs, so we record ``None``.
    """
    if correlation is None:
        return None
    matrix = np.asarray(correlation, dtype="float64")
    n = matrix.shape[0]
    if n < 2:
        return None
    off_diagonal = matrix[~np.eye(n, dtype=bool)]
    return {
        "min": float(off_diagonal.min()),
        "max": float(off_diagonal.max()),
        "mean": float(off_diagonal.mean()),
    }
