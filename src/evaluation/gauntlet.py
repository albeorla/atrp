"""End-to-end gauntlet: run one candidate through the whole disciplined pipeline.

Plain English: this is the single "run a candidate through everything" entry point.
It does NOT invent any new check -- it CHAINS the pieces the platform already built
and verified, in the disciplined order the charter demands, and hands back one
structured verdict bundle. The order matters and is the whole point of a
disciplined-rejection machine:

  1. Walk-forward: the honest rolling out-of-sample test (does it have any edge net
     of realistic costs when judged on data it never tuned on?).
  2. Three rejection canaries (run as separate objects, not just a combined log):
     the planted-leak detector, the time-scramble test on this candidate, and the
     pure-noise search test (does the search manufacture winners from nothing?).
  3. Robustness sweep (does the edge survive dropping a symbol, a time chunk, a
     parameter nudge -- or does it live on one lucky island?).
  4. Lineage + effective trials: record each extra parameter variant as a child of
     one family, then count INDEPENDENT bets (honestly fewer than the raw variant
     count when the variants are correlated).
  5. Research gate: the FIRST promotion gate -- eight charter conditions as a strict
     conjunction. Default NO_GO. If the candidate fails here it STOPS; a candidate
     that cannot clear the first gate is never taken to the paper gate.
  6. On a research GO only: build the REAL statistical evidence from this candidate
     (probability-of-overfitting, deflated-Sharpe significance on the honest
     effective count, cost survival, per-symbol pass map), then run the SECOND gate
     -- the statistical paper gate (seven charter conditions, strict conjunction).
  7. Baselines: score the candidate against the five mandatory comparators.

This module is a THIN orchestrator: it reuses ``WalkForwardOptimizer``, the three
canaries, ``run_robustness_check``, the lineage/effective-trials estimators, the
research gate, the PBO / deflated-Sharpe / cost-survival estimators, the statistical
paper gate, and the baseline comparison verbatim. It reimplements none of them and
modifies none of them.

RESEARCH-ONLY: nothing here ever enables a live/real-money path. The locked-holdout
final exam is demonstrated SEPARATELY by the caller, AFTER the gates, so a casual
holdout peek cannot trip the paper gate's "holdout untouched" condition.

Stage SC7 component: pandas + the backtest/optimization/validation layers are hard
dependencies here (this runs real backtests), imported at module top level like the
rest of the evaluation package. Guards RAISE ``ValueError`` (never a bare
``assert``, which ``python -O`` strips and would silently bypass).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from backtest.cost_sensitivity import assess_cost_survival
from backtest.engine import BacktestEngine
from evaluation.baseline_comparison import BaselineComparison, compare_against_baselines
from evaluation.research_gate import ResearchGateResult, evaluate_research_gate
from evaluation.statistical_paper_gate import (
    StatisticalPaperGateResult,
    evaluate_statistical_paper_gate,
)
from registry.effective_trials import effective_trials_with_lineage
from registry.lineage_graph import append_lineage_edge
from registry.schema import LineageEdge, PreRegistration
from validation.canaries import (
    leakage_canary,
    pure_noise_pipeline,
    run_reality_check_canaries,
    shuffled_data_canary,
)
from validation.pbo import probability_of_backtest_overfitting
from validation.robustness import run_robustness_check
from validation.significance import assess_from_registry

if TYPE_CHECKING:  # pragma: no cover - typing only
    from evaluation.research_gate import ResearchConstraints
    from optimization.walk_forward_windows import WalkForwardSpec
    from registry.error_budget import ErrorBudget
    from registry.trial_registry import TrialRegistry
    from strategies.base import Strategy

__all__ = [
    "GauntletResult",
    "run_gauntlet",
]


@dataclass(frozen=True)
class GauntletResult:
    """The full verdict bundle from one candidate's pass through the gauntlet.

    Plain English: the platform's complete answer for one candidate. ``research``
    is the first-gate call (GO only when all eight research conditions held); on a
    research GO ``paper`` is the second-gate call (the statistical paper gate),
    otherwise it is ``None`` because a candidate that failed the first gate is not
    taken to the second. ``raw_trials`` is how many parameter variants were tried;
    ``effective_trials`` is the honest INDEPENDENT-bet count after the lineage
    discount (<= raw). ``trial_ids`` / ``decision_ids`` are the logged registry
    artifacts so the whole run is auditable, and ``evidence`` is a JSON-safe bundle
    of the load-bearing numbers.

    Fields:
        research_verdict: ``GO`` / ``NO_GO`` from the research gate.
        paper_verdict: ``GO`` / ``NO_GO`` from the paper gate, or ``None`` if the
            research gate said NO_GO and the paper gate was never reached.
        research_result: the full ``ResearchGateResult``.
        paper_result: the full ``StatisticalPaperGateResult``, or ``None``.
        baseline_comparison: the ``BaselineComparison`` (computed only on a research
            GO, so ``None`` when the research gate refused the candidate).
        effective_trials: the correlation-aware independent-bet count (<= raw).
        raw_trials: the number of parameter combos tried (the raw count).
        trial_ids: maps each logged interior trial name to its registry id.
        decision_ids: maps ``research`` / ``paper`` to their logged decision ids.
        evidence: a JSON-safe dict of the load-bearing numbers from every stage.
    """

    research_verdict: str
    paper_verdict: Optional[str]
    research_result: ResearchGateResult
    paper_result: Optional[StatisticalPaperGateResult]
    baseline_comparison: Optional[BaselineComparison]
    effective_trials: float
    raw_trials: int
    trial_ids: dict
    decision_ids: dict
    evidence: dict

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dict of the whole gauntlet result."""
        return {
            "research_verdict": str(self.research_verdict),
            "paper_verdict": (
                None if self.paper_verdict is None else str(self.paper_verdict)
            ),
            "research_result": self.research_result.to_dict(),
            "paper_result": (
                None if self.paper_result is None else self.paper_result.to_dict()
            ),
            "baseline_comparison": (
                None
                if self.baseline_comparison is None
                else self.baseline_comparison.to_dict()
            ),
            "effective_trials": float(self.effective_trials),
            "raw_trials": int(self.raw_trials),
            "trial_ids": dict(self.trial_ids),
            "decision_ids": dict(self.decision_ids),
            "evidence": dict(self.evidence),
        }


def _open_prereg(
    registry: "TrialRegistry",
    *,
    experiment_id: str,
    candidate_desc: str,
    symbols: list[str],
    created_at: Optional[str],
) -> str:
    """Open a fresh research pre-registration for ONE interior registered trial.

    Plain English: each of the three interior registered runs (walk-forward,
    robustness, reality-check) is logged inside the platform's fail-closed
    registered-experiment context, and that context CONSUMES a pre-registration on
    a clean exit (open -> consumed). A pre-registration may be consumed only once,
    so the gauntlet opens a separate one per interior trial rather than reusing the
    caller's pre-registration (which is reserved for the gate decisions and the
    later holdout touch, neither of which consumes it).
    """
    return registry.create_preregistration(
        PreRegistration(
            experiment_id=experiment_id,
            candidate_desc=candidate_desc,
            metric="sharpe_net_costs",
            threshold_json={"sharpe_net_costs": 0.0},
            symbol_set_json=sorted(symbols),
            window_json=None,
            gate="research",
            created_at=created_at,
        )
    )


def _interior_metadata(run_metadata: Any, suffix: str) -> Any:
    """Clone run-metadata with a per-interior-run experiment id (distinct trial ids).

    Plain English: the trial id the registry mints is derived from the run's
    provenance (experiment id, config hash, data hash, seed, timestamp). The three
    interior registered runs share one run-metadata, so without a distinguishing
    field they would mint the SAME trial id and collide on the registry's unique
    key. We give each interior run a distinct experiment-id suffix so its logged
    trial has its own id, while leaving the GATE decisions on the caller's real
    experiment id. The clone never mutates the caller's object.
    """
    base_experiment_id = getattr(run_metadata, "experiment_id", "exp")
    try:
        return replace(run_metadata, experiment_id=f"{base_experiment_id}_{suffix}")
    except TypeError:
        # Not a dataclass (e.g. a duck-typed stub): fall back to the original. The
        # interior runs then rely on distinct pre-registrations + content for id
        # uniqueness, which holds for the real RunMetadata path used in practice.
        return run_metadata


def _consumed_trial_id(registry: "TrialRegistry", prereg_id: str) -> str:
    """Return the trial id a registered run consumed its pre-registration with.

    The fail-closed context links the trial it wrote to the pre-registration it
    consumed (open -> consumed, ``consumed_by_trial_id`` set). Reading it back is
    the unambiguous way to capture exactly the trial id this run produced, even
    when several interior trials share one experiment id.
    """
    prereg = registry.get_preregistration(prereg_id)
    trial_id = prereg.consumed_by_trial_id
    if not (isinstance(trial_id, str) and trial_id.strip()):
        raise ValueError(
            f"interior registered run did not consume its pre-registration "
            f"{prereg_id!r} (consumed_by_trial_id={trial_id!r}); the trial was not "
            "logged as expected."
        )
    return trial_id


def _equity_returns(equity_curve: "pd.Series") -> "pd.Series":
    """Per-period simple returns of an equity curve (NaNs/non-finite dropped).

    Plain English: turn a run's account-value curve into the per-bar return stream
    the probability-of-overfitting table is built from. The first bar has no prior
    bar to compare against, so it drops out; any non-finite step is dropped too.
    """
    curve = equity_curve.astype("float64")
    returns = curve.pct_change()
    return returns[returns.apply(lambda v: isinstance(v, float) and math.isfinite(v))]


def _per_observation_sharpe(returns: "pd.Series") -> float:
    """Per-observation (NON-annualized) Sharpe of a return stream (0.0 if degenerate).

    Plain English: this is the per-bar mean-over-stdev, with NO annualization factor.
    The deflated-Sharpe luck bar is derived in per-observation units, and the
    significance estimator de-annualizes the OBSERVED Sharpe but does NOT
    de-annualize the variance term -- so the spread we feed it must already be in
    per-observation units, or the luck bar would be inflated by a factor of the
    annualization (252) and bury a real edge. A too-short or zero-variance stream
    contributes 0.0 rather than a fabricated number (the conservative reading).
    """
    if len(returns) < 2:
        return 0.0
    std = float(returns.std(ddof=1))
    if not math.isfinite(std) or std == 0.0:
        return 0.0
    mean = float(returns.mean())
    return mean / std


def _build_pbo_inputs(
    strategy: "Strategy", data: "pd.DataFrame", *, seed: int
) -> tuple[Any, float, int]:
    """Run every grid config and assemble the PBO table + per-config Sharpe spread.

    Plain English: this is the REAL statistical evidence the paper gate needs,
    computed from this candidate -- not stubbed. For each parameter combination in
    the strategy's grid we run one mechanics backtest, turn its equity curve into a
    per-period return stream, and stack those streams as the columns of the
    performance table the probability-of-overfitting estimator consumes. Alongside
    it we collect each config's annualized Sharpe so the deflated-Sharpe luck bar
    can use the real spread across configs.

    Returns ``(pbo_result, sharpe_variance, n_observations)`` where
    ``sharpe_variance`` is the variance of the PER-OBSERVATION per-config Sharpes
    (the units the deflated-Sharpe luck bar consumes). The columns are truncated to
    the shortest config's length so the table is rectangular.

    Raises:
        ValueError: if the grid has fewer than two configs (nothing to choose
            between, so overfitting cannot be measured), or if no config produced
            at least two return observations.
    """
    engine = BacktestEngine()
    grid = strategy.parameter_grid()
    if len(grid) < 2:
        raise ValueError(
            "the probability-of-overfitting estimate needs at least 2 parameter "
            f"configs to measure selection overfitting; the grid has {len(grid)}."
        )

    return_columns: list[list[float]] = []
    per_config_sharpe: list[float] = []
    for combo in grid:
        result = engine.run(
            strategy, combo, data, seed=seed, allow_unregistered=True
        )
        returns = _equity_returns(result.equity_curve)
        values = [float(v) for v in returns.to_numpy()]
        return_columns.append(values)
        per_config_sharpe.append(_per_observation_sharpe(returns))

    min_len = min((len(col) for col in return_columns), default=0)
    if min_len < 2:
        raise ValueError(
            "no parameter config produced at least 2 return observations; the "
            "probability-of-overfitting table cannot be built from this data."
        )
    matrix = [
        [return_columns[c][t] for c in range(len(return_columns))]
        for t in range(min_len)
    ]
    pbo_result = probability_of_backtest_overfitting(matrix)

    # Variance of the per-config annualized Sharpes (the luck-bar spread term).
    mean_sharpe = sum(per_config_sharpe) / len(per_config_sharpe)
    sharpe_variance = sum(
        (s - mean_sharpe) ** 2 for s in per_config_sharpe
    ) / len(per_config_sharpe)

    return pbo_result, float(sharpe_variance), int(min_len)


def _symbol_results(robustness_result: Any, symbols: list[str]) -> dict:
    """Map each pre-registered symbol to whether it carried a standalone edge.

    Plain English: the robustness sweep already measured, for each symbol DROPPED,
    the edge of the REST of the universe (leave-one-symbol-out). A symbol whose
    removal does NOT kill the edge is one the edge does not lean on, which is the
    healthy per-symbol signal the paper gate wants: the remaining-universe edge is
    still positive without it. We read that per-dropped-symbol edge directly from
    the robustness result (no extra backtests) and call a symbol passing when the
    universe keeps a positive edge after dropping it.
    """
    per_symbol = getattr(robustness_result, "per_symbol", None)
    out: dict[str, bool] = {}
    if not isinstance(per_symbol, dict):
        return {str(s): False for s in symbols}
    for sym in symbols:
        edge = per_symbol.get(sym)
        out[str(sym)] = (
            edge is not None
            and isinstance(edge, (int, float))
            and not isinstance(edge, bool)
            and math.isfinite(float(edge))
            and float(edge) > 0.0
        )
    return out


def run_gauntlet(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    *,
    registry: "TrialRegistry",
    budget: "ErrorBudget",
    experiment_id: str,
    prereg_id: str,
    constraints: "ResearchConstraints",
    walk_forward_spec: "WalkForwardSpec",
    symbols: list[str],
    noise_start: str,
    noise_end: str,
    research_alpha_cost: float = 0.0,
    paper_alpha_cost: float = 0.0,
    within_family_correlation: float = 0.5,
    seed: int = 0,
    run_metadata: Any = None,
) -> GauntletResult:
    """Run one candidate through the full gauntlet and return a ``GauntletResult``.

    Plain English: chain the already-built pieces in the disciplined order (see the
    module docstring), logging every interior trial and gate decision in the
    registry so the whole run is auditable. The research gate is the first gate; a
    research NO_GO STOPS the pipeline (the candidate is never taken to the paper
    gate). On a research GO the orchestrator builds the REAL statistical evidence
    from this candidate (probability-of-overfitting, deflated-Sharpe significance on
    the honest effective-trial count, cost survival, per-symbol pass map) and runs
    the statistical paper gate, then scores the candidate against the five mandatory
    baselines.

    Every numeric input to a gate is REAL (computed from this candidate); no gate,
    canary, or metric is stubbed or reimplemented here.

    Args:
        strategy: the candidate ``Strategy`` instance.
        params: the single chosen parameter set the canaries / robustness / cost
            survival are run at.
        data: the canonical OHLCV frame (the planted-edge or pure-noise series).
        registry: the platform logbook every artifact is written to.
        budget: the family-wise error budget the gate GOs spend against.
        experiment_id: the experiment the gate decisions are stamped with.
        prereg_id: the pre-registration the gate decisions reference (NOT consumed
            by the gauntlet; reserved for the decisions and the later holdout touch).
        constraints: the three research-gate hard limits (from the pre-registration).
        walk_forward_spec: the frozen walk-forward window schedule.
        symbols: the pre-registered symbol universe (also the noise universe).
        noise_start, noise_end: ISO date bounds for the pure-noise canary's series.
        research_alpha_cost: budget a research GO spends (> 0 to track the budget).
        paper_alpha_cost: budget a paper GO spends (> 0 to track the budget).
        within_family_correlation: assumed average pairwise correlation among the
            parameter variants of the one family, used for BOTH the effective-trial
            discount and the deflated-Sharpe effective count. Must be in [0, 1).
        seed: recorded for reproducibility; every interior run is deterministic.
        run_metadata: provenance for the registered interior trials (carries the
            five mandatory fields). Required so the interior runs are on the books.

    Returns:
        A frozen :class:`GauntletResult`.

    Raises:
        ValueError: if ``run_metadata`` is None (the interior registered runs may
            not run off the books).
    """
    if run_metadata is None:
        raise ValueError(
            "run_gauntlet requires run_metadata: the interior walk-forward, "
            "robustness, and reality-check runs are logged as registered trials and "
            "may not run off the books."
        )
    created_at = getattr(run_metadata, "created_at", None)
    raw_trials = len(strategy.parameter_grid())

    # --- 1) WALK-FORWARD (registered) -----------------------------------------
    from optimization.walk_forward import WalkForwardOptimizer

    wf_metadata = _interior_metadata(run_metadata, "wf")
    wf_prereg = _open_prereg(
        registry,
        experiment_id=getattr(wf_metadata, "experiment_id", experiment_id),
        candidate_desc=f"{strategy.name} walk-forward (gauntlet)",
        symbols=symbols,
        created_at=created_at,
    )
    wf_result = WalkForwardOptimizer().run(
        strategy,
        data,
        walk_forward_spec,
        seed=seed,
        registry=registry,
        prereg_id=wf_prereg,
        run_metadata=wf_metadata,
    )
    walk_forward_trial_id = _consumed_trial_id(registry, wf_prereg)
    oos_metrics = dict(wf_result.out_of_sample_metrics)

    # --- 2) CANARIES (three separate objects) ---------------------------------
    leakage = leakage_canary(data, seed=seed)
    shuffle = shuffled_data_canary(strategy, params, data, seed=seed)
    noise = pure_noise_pipeline(
        strategy, symbols=symbols, start=noise_start, end=noise_end, seed=seed
    )
    rc_metadata = _interior_metadata(run_metadata, "rc")
    rc_prereg = _open_prereg(
        registry,
        experiment_id=getattr(rc_metadata, "experiment_id", experiment_id),
        candidate_desc=f"{strategy.name} reality check (gauntlet)",
        symbols=symbols,
        created_at=created_at,
    )
    run_reality_check_canaries(
        strategy,
        params,
        data,
        registry=registry,
        prereg_id=rc_prereg,
        run_metadata=rc_metadata,
        noise_symbols=symbols,
        noise_start=noise_start,
        noise_end=noise_end,
    )
    reality_check_trial_id = _consumed_trial_id(registry, rc_prereg)

    # --- 3) ROBUSTNESS (registered) -------------------------------------------
    rob_metadata = _interior_metadata(run_metadata, "rob")
    rob_prereg = _open_prereg(
        registry,
        experiment_id=getattr(rob_metadata, "experiment_id", experiment_id),
        candidate_desc=f"{strategy.name} robustness (gauntlet)",
        symbols=symbols,
        created_at=created_at,
    )
    robustness_result = run_robustness_check(
        strategy,
        params,
        data,
        registry=registry,
        prereg_id=rob_prereg,
        run_metadata=rob_metadata,
        seed=seed,
    )
    robustness_trial_id = _consumed_trial_id(registry, rob_prereg)

    trial_ids = {
        "walk_forward": walk_forward_trial_id,
        "robustness": robustness_trial_id,
        "reality_check": reality_check_trial_id,
    }

    # --- 4) LINEAGE + EFFECTIVE TRIALS ----------------------------------------
    # Record each EXTRA parameter variant as a child of the one parent strategy:
    # all variants share one family, so the honest independent-bet count is below
    # the raw variant count when they are correlated.
    family_names = [strategy.name]
    grid = strategy.parameter_grid()
    for i, combo in enumerate(grid[1:], start=1):
        child_name = f"{strategy.name}#variant{i}"
        family_names.append(child_name)
        append_lineage_edge(
            registry,
            LineageEdge(
                parent_strategy=strategy.name,
                child_strategy=child_name,
                reason="parameter variant of the same recipe (gauntlet)",
                motivation="theory",
                param_changes_json={"params": dict(combo)},
            ),
        )
    effective = effective_trials_with_lineage(
        registry, family_names, within_family_correlation=within_family_correlation
    )

    # --- 5) RESEARCH GATE ------------------------------------------------------
    research_result = evaluate_research_gate(
        registry,
        experiment_id,
        walk_forward_metrics=oos_metrics,
        leakage_canary=leakage,
        shuffle_canary=shuffle,
        noise_canary=noise,
        constraints=constraints,
        trial_ids=trial_ids,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        budget=budget,
        alpha_cost=research_alpha_cost,
    )
    research_verdict = research_result.verdict
    decision_ids = {"research": research_result.decision_id, "paper": None}

    evidence: dict[str, Any] = {
        "walk_forward_oos_metrics": {
            k: (None if v is None else v) for k, v in oos_metrics.items()
        },
        "leakage_canary": leakage.to_dict(),
        "shuffle_canary": shuffle.to_dict(),
        "noise_canary": noise.to_dict(),
        "robustness": robustness_result.to_dict(),
        "raw_trials": int(raw_trials),
        "effective_trials": float(effective),
        "within_family_correlation": float(within_family_correlation),
        "family_names": list(family_names),
        "trial_ids": dict(trial_ids),
    }

    # --- 6) STOP on a research NO_GO ------------------------------------------
    # Disciplined flow: a candidate that fails the first gate is not taken to the
    # paper gate. We still return a full GauntletResult.
    if research_verdict != "GO":
        return GauntletResult(
            research_verdict=research_verdict,
            paper_verdict=None,
            research_result=research_result,
            paper_result=None,
            baseline_comparison=None,
            effective_trials=float(effective),
            raw_trials=int(raw_trials),
            trial_ids=trial_ids,
            decision_ids=decision_ids,
            evidence=evidence,
        )

    # --- 7) REAL statistical evidence (research GO only) ----------------------
    pbo_result, sharpe_variance, n_observations = _build_pbo_inputs(
        strategy, data, seed=seed
    )
    oos_sharpe = oos_metrics.get("sharpe_net_costs")
    observed_annual_sharpe = (
        float(oos_sharpe)
        if isinstance(oos_sharpe, (int, float))
        and not isinstance(oos_sharpe, bool)
        and math.isfinite(float(oos_sharpe))
        else 0.0
    )
    dsr_result = assess_from_registry(
        registry,
        family_names,
        observed_annual_sharpe=observed_annual_sharpe,
        n_observations=n_observations,
        sharpe_variance=sharpe_variance,
        within_family_correlation=within_family_correlation,
    )
    cost_result = assess_cost_survival(strategy, params, data, seed=seed)
    symbol_results = _symbol_results(robustness_result, symbols)

    # The locked holdout must be UNtouched at this point -- the holdout final exam
    # is demonstrated by the caller AFTER the gates (see the module docstring).
    from registry.holdout_touch_log import list_holdout_touches

    holdout_touch_count = len(list_holdout_touches(registry, prereg_id=prereg_id))

    evidence.update(
        {
            "pbo": pbo_result.to_dict(),
            "dsr": dsr_result.to_dict(),
            "cost_survival": cost_result.to_dict(),
            "symbol_results": dict(symbol_results),
            "sharpe_variance": float(sharpe_variance),
            "n_observations": int(n_observations),
            "holdout_touch_count": int(holdout_touch_count),
        }
    )

    # --- 8) PAPER GATE ---------------------------------------------------------
    paper_result = evaluate_statistical_paper_gate(
        registry,
        experiment_id,
        pbo_result=pbo_result,
        dsr_result=dsr_result,
        robustness_result=robustness_result,
        cost_result=cost_result,
        symbol_results=symbol_results,
        prereg_symbols=list(symbols),
        holdout_touch_count=holdout_touch_count,
        trial_ids=trial_ids,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
        budget=budget,
        alpha_cost=paper_alpha_cost,
    )
    decision_ids["paper"] = paper_result.decision_id

    # --- 9) BASELINES ----------------------------------------------------------
    baseline_comparison = compare_against_baselines(
        strategy,
        params,
        data,
        walk_forward_spec=walk_forward_spec,
        seed=seed,
    )
    evidence["baseline_comparison"] = baseline_comparison.to_dict()

    return GauntletResult(
        research_verdict=research_verdict,
        paper_verdict=paper_result.verdict,
        research_result=research_result,
        paper_result=paper_result,
        baseline_comparison=baseline_comparison,
        effective_trials=float(effective),
        raw_trials=int(raw_trials),
        trial_ids=trial_ids,
        decision_ids=decision_ids,
        evidence=evidence,
    )
