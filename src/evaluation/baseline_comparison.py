"""Candidate-vs-baseline comparison: the five mandatory comparators in one place.

Plain English: charter section 10 says every candidate strategy must be measured
against five fixed comparators, on the same data and net of realistic costs,
BEFORE anyone may claim it is worth promoting. This module runs all five and the
candidate over the identical price history, charges the same pessimistic realistic
cost model to every leg, and reports whether the candidate STRICTLY beat all five.
A tie does not count as beating - the platform's default verdict is NO-GO, so the
disciplined rule is "strictly greater or you have not cleared the bar."

The five comparators (the bars a candidate must clear), each scored by the primary
interim ranking metric ``sharpe_net_costs`` (net of realistic costs):

  1. cash             - hold cash, never trade. The do-nothing floor.
  2. buy_and_hold     - passive full exposure. The passive benchmark.
  3. fixed_parameter  - the CANDIDATE strategy at a single naive fixed config.
                        Isolates whether tuning the candidate added value over one
                        un-tuned setting of the same recipe.
  4. sma_crossover    - a naive moving-average crossover. The standard naive
                        technical benchmark.
  5. walk_forward     - the honest non-ML rolling walk-forward optimizer applied to
                        the moving-average crossover; its score is the stitched
                        out-of-sample ``sharpe_net_costs``. This is the bar a
                        machine-learning candidate must beat.

SCOPE (important honesty boundary): this harness produces a SCORING ARTIFACT only.
Every leg - the candidate run, baselines 1-4, and the walk-forward interior - runs
as MECHANICS via ``allow_unregistered=True``. It does NOT register the candidate as
research or promotion evidence; that is the gate layer's job (a later stage). A
score produced here is never, by itself, admissible promotion evidence.

Cost honesty: every leg passes ``cost_model`` straight through to the engine /
optimizer, and the DEFAULT is ``None`` -> the engine's pessimistic
``RealisticCostModel``. No leg silently substitutes a zero/flat-bps model; passing
a cheaper model is the caller's explicit, never-admissible counterfactual.

Altitude: this module lives in the ``evaluation`` package, which sits ABOVE
backtest/optimization/strategies, so importing all three here is not a layering
inversion. pandas is used via those layers; the dataclass itself is plain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from backtest.engine import BacktestEngine
from optimization.walk_forward import WalkForwardOptimizer
from strategies.baselines import BuyAndHoldBaseline, CashBaseline
from strategies.library import MovingAverageCrossover

if TYPE_CHECKING:
    import pandas as pd

    from backtest.costs import CostModel
    from optimization.walk_forward_windows import WalkForwardSpec
    from strategies.base import Strategy

__all__ = [
    "BASELINE_KEYS",
    "BaselineComparison",
    "compare_against_baselines",
]

# The primary interim ranking metric, net of realistic costs. The DEFLATED Sharpe
# is the eventual primary metric and lands in a later stage; this layer ranks on
# the raw net-of-costs Sharpe, exactly like the walk-forward optimizer.
_RANKING_METRIC = "sharpe_net_costs"

# The five comparator keys charter section 10 mandates, in a fixed order. The
# returned baselines dict ALWAYS carries exactly these five - no silent omission.
BASELINE_KEYS: tuple[str, ...] = (
    "cash",
    "buy_and_hold",
    "fixed_parameter",
    "sma_crossover",
    "walk_forward",
)


@dataclass
class BaselineComparison:
    """The candidate's score next to all five mandatory baselines (one artifact).

    Plain English: this carries the candidate's risk-adjusted return net of costs,
    the same number for each of the five comparators, and the verdict of whether
    the candidate strictly beat every one of them. ``beats_all_baselines`` is the
    disciplined gate-input: True only if the candidate is STRICTLY better than all
    five. ``beaten_by`` names every comparator the candidate failed to strictly
    beat (a tie counts as a failure), so a reader can see exactly which bar was not
    cleared.

    Fields:
        candidate_score: the candidate's ``sharpe_net_costs`` (net of realistic
            costs) from a single backtest at its chosen parameters.
        candidate_metrics: the candidate's full metric bundle.
        baselines: maps each of the five ``BASELINE_KEYS`` to
            ``{'score': float, 'metrics': dict}``. Always all five keys present.
        beats_all_baselines: True iff ``candidate_score`` is STRICTLY greater than
            every baseline score. A tie does NOT count (disciplined rejection).
        beaten_by: every baseline name whose score >= ``candidate_score`` (i.e.
            the candidate did not strictly beat it). Empty iff
            ``beats_all_baselines``.
        ranking_metric: the metric all scores are measured on
            (``"sharpe_net_costs"``).
    """

    candidate_score: float
    candidate_metrics: dict
    baselines: dict[str, dict]
    beats_all_baselines: bool
    beaten_by: list[str] = field(default_factory=list)
    ranking_metric: str = _RANKING_METRIC

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the whole comparison (for later layers).

        Plain English: flatten the comparison into nested dicts/lists of plain
        numbers, strings, and booleans so the registry / gate layers can serialize
        it. Metric bundles are copied through unchanged, so any honest ``None`` in
        them (e.g. the deflated Sharpe slot) survives rather than being fabricated.
        """
        return {
            "ranking_metric": self.ranking_metric,
            "candidate_score": float(self.candidate_score),
            "candidate_metrics": dict(self.candidate_metrics),
            "beats_all_baselines": bool(self.beats_all_baselines),
            "beaten_by": list(self.beaten_by),
            "baselines": {
                name: {
                    "score": float(leg["score"]),
                    "metrics": dict(leg["metrics"]),
                }
                for name, leg in self.baselines.items()
            },
        }


def _score_of(metrics: dict) -> float:
    """Read ``sharpe_net_costs`` from a metric bundle as a finite float.

    The metrics layer reports ``None`` only for not-yet-computable metrics; the
    Sharpe we rank on IS computed, but a degenerate slice could in principle leave
    it None or non-finite. We map either to ``0.0`` ("no risk-adjusted edge
    demonstrated") - the same honest, conservative floor the metrics layer uses for
    a flat curve - so a comparator we cannot score never flatters the candidate by
    becoming an artificially low bar to clear.
    """
    value = metrics.get(_RANKING_METRIC)
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return float(value)


def compare_against_baselines(
    candidate: "Strategy",
    candidate_params: dict,
    data: "pd.DataFrame",
    *,
    walk_forward_spec: "WalkForwardSpec",
    fixed_params: Optional[dict] = None,
    sma_params: Optional[dict] = None,
    cost_model: Optional["CostModel"] = None,
    initial_capital: float = 100_000.0,
    seed: int = 0,
) -> BaselineComparison:
    """Score a candidate against the five mandatory baselines over the SAME data.

    Plain English: run the candidate and all five comparators on the identical
    price history, charging the SAME realistic costs to every leg, and report
    whether the candidate strictly beat all five. This is a scoring artifact only -
    nothing here registers research (every leg is a mechanics run); registering the
    candidate as evidence is the gate layer's job (a later stage).

    The five baselines (all scored on ``sharpe_net_costs``, net of realistic costs):
      1. ``cash``            - ``CashBaseline`` at params ``{}`` (single backtest).
      2. ``buy_and_hold``    - ``BuyAndHoldBaseline`` at params ``{}``.
      3. ``fixed_parameter`` - the CANDIDATE at one fixed param set
         (``fixed_params``; default ``candidate.parameter_grid()[0]``). Isolates
         whether tuning the candidate added value over one naive config.
      4. ``sma_crossover``   - ``MovingAverageCrossover`` at ``sma_params``
         (default its ``parameter_grid()[0]``). The naive technical benchmark.
      5. ``walk_forward``    - ``WalkForwardOptimizer().run(MovingAverageCrossover(),
         data, walk_forward_spec)``; score = stitched
         ``out_of_sample_metrics['sharpe_net_costs']``. The honest non-ML rolling
         bar the ML candidate must beat.

    ``beats_all_baselines`` is True iff ``candidate_score`` is STRICTLY greater than
    every one of the five baseline scores - a tie does NOT count as beating
    (disciplined-rejection default). ``beaten_by`` lists every baseline whose score
    is >= the candidate's. The returned ``baselines`` dict ALWAYS carries all five
    keys (no silent omission).

    Cost honesty: ``cost_model`` is passed straight through to every leg, and its
    default (``None``) makes the engine / optimizer charge the pessimistic
    ``RealisticCostModel``. No leg silently substitutes a zero/flat-bps model.

    Args:
        candidate: the ``Strategy`` instance under evaluation.
        candidate_params: the single parameter set to score the candidate at.
        data: a canonical long-format OHLCV frame (the SAME frame all legs use).
        walk_forward_spec: REQUIRED. The frozen ``WalkForwardSpec`` for the non-ML
            walk-forward baseline. If ``None`` this raises - the walk-forward bar is
            mandatory and may not be silently skipped.
        fixed_params: the candidate's single fixed config for the
            ``fixed_parameter`` baseline. Default ``candidate.parameter_grid()[0]``.
        sma_params: the moving-average crossover's config for the ``sma_crossover``
            baseline. Default ``MovingAverageCrossover().parameter_grid()[0]``.
        cost_model: charged on every leg. ``None`` (default) -> the engine's
            pessimistic ``RealisticCostModel``. Passing a cheaper model is an
            explicit, never-admissible counterfactual.
        initial_capital: starting cash for each backtest leg (default 100,000).
        seed: recorded for reproducibility; every leg is deterministic.

    Returns:
        BaselineComparison: the candidate's score, all five baseline scores, and
        the strict-beat verdict.

    Raises:
        ValueError: if ``walk_forward_spec`` is None (the mandatory non-ML
            walk-forward baseline cannot be silently skipped).
    """
    if walk_forward_spec is None:
        raise ValueError(
            "compare_against_baselines requires a walk_forward_spec: the non-ML "
            "rolling walk-forward baseline is one of the five MANDATORY comparators "
            "(charter section 10) and cannot be silently skipped. Pass a "
            "WalkForwardSpec(train_size, test_size, step_size, mode='rolling')."
        )

    engine = BacktestEngine()

    def _backtest_score(strategy: "Strategy", params: dict) -> dict:
        """Run one mechanics backtest leg and return its full metric bundle.

        Every leg passes ``cost_model`` through unchanged, so the default of None
        charges the engine's pessimistic realistic cost model - no leg runs
        cost-free. ``allow_unregistered=True`` marks this as a mechanics run: the
        harness scores, it does not register research.
        """
        result = engine.run(
            strategy,
            params,
            data,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
            allow_unregistered=True,
        )
        return dict(result.metrics)

    # --- Candidate: a single backtest at its chosen parameters. -----------------
    candidate_metrics = _backtest_score(candidate, candidate_params)
    candidate_score = _score_of(candidate_metrics)

    # --- Defaults for the two parameterized baselines (resolved, not silent). ---
    if fixed_params is None:
        candidate_grid = candidate.parameter_grid()
        if not candidate_grid:
            raise ValueError(
                "candidate.parameter_grid() returned no combinations; the "
                "fixed_parameter baseline needs at least one naive config of the "
                "candidate to compare against (or pass fixed_params explicitly)."
            )
        fixed_params = dict(candidate_grid[0])

    if sma_params is None:
        sma_params = dict(MovingAverageCrossover().parameter_grid()[0])

    # --- The five mandatory baselines, all over the SAME data, net of costs. ----
    baselines: dict[str, dict] = {}

    cash_metrics = _backtest_score(CashBaseline(), {})
    baselines["cash"] = {"score": _score_of(cash_metrics), "metrics": cash_metrics}

    bh_metrics = _backtest_score(BuyAndHoldBaseline(), {})
    baselines["buy_and_hold"] = {
        "score": _score_of(bh_metrics),
        "metrics": bh_metrics,
    }

    # fixed_parameter: the CANDIDATE recipe at one naive un-tuned config.
    fixed_metrics = _backtest_score(candidate, fixed_params)
    baselines["fixed_parameter"] = {
        "score": _score_of(fixed_metrics),
        "metrics": fixed_metrics,
    }

    sma_metrics = _backtest_score(MovingAverageCrossover(), sma_params)
    baselines["sma_crossover"] = {
        "score": _score_of(sma_metrics),
        "metrics": sma_metrics,
    }

    # walk_forward: the honest non-ML rolling bar. Mechanics run (allow_unregistered),
    # cost_model passed through so its out-of-sample numbers are net of realistic
    # costs by default. Its score is the stitched out-of-sample Sharpe.
    wf_result = WalkForwardOptimizer().run(
        MovingAverageCrossover(),
        data,
        walk_forward_spec,
        cost_model=cost_model,
        initial_capital=initial_capital,
        seed=seed,
        allow_unregistered=True,
    )
    wf_metrics = dict(wf_result.out_of_sample_metrics)
    baselines["walk_forward"] = {
        "score": _score_of(wf_metrics),
        "metrics": wf_metrics,
    }

    # --- Strict-beat verdict (disciplined rejection: a tie is NOT a win). -------
    # beaten_by lists every baseline the candidate did NOT strictly beat (score >=
    # candidate). beats_all_baselines is True only when that list is empty.
    beaten_by = [
        name
        for name in BASELINE_KEYS
        if baselines[name]["score"] >= candidate_score
    ]
    beats_all_baselines = not beaten_by

    return BaselineComparison(
        candidate_score=candidate_score,
        candidate_metrics=candidate_metrics,
        baselines=baselines,
        beats_all_baselines=beats_all_baselines,
        beaten_by=beaten_by,
        ranking_metric=_RANKING_METRIC,
    )
