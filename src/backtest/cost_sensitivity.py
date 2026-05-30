"""Expose zero-cost fantasies: how badly do realistic costs degrade a strategy?

Plain English: this module answers the single question the Stage 5 gate exists to
force - "does this strategy still earn its keep once we charge it real money to
trade, or did it only ever look good because we pretended trading was free?" It
runs the SAME strategy twice over the SAME data: once in a make-believe world
where trading costs nothing, and once charging the realistic commission, spread,
and market-impact cost a strategy must actually survive on. Then it compares the
two risk-adjusted returns (Sharpe ratios). If the fantasy run looked profitable
but the realistic run does not clear the bar, the strategy is flagged as a
ZERO-COST FANTASY and FAILS - which is exactly the kind of free-money illusion
this platform is built to catch.

Why the zero-cost run is a fantasy, never proof: the only cost evidence a
strategy may be PROMOTED on is the realistic cost model (charter section 7,
module_interfaces "backtest" invariant). The zero-cost baseline here is a
counterfactual measuring rod only - it tells us how much realistic costs ate, and
nothing else. A strategy can NEVER survive on the zero-cost number.

One honesty subtlety this module is careful about: "free trading" is NOT the same
as "infinite liquidity." Even the zero-cost baseline still refuses a non-positive
average daily volume (``adv <= 0``) or a non-finite price/volatility, because
pretending a stock has bottomless free liquidity is a separate fantasy the
platform also rejects. The zero in ZeroCostModel means only that the cash charged
to trade is 0 - the liquidity guard still fires.

This is an ANALYSIS tool. It is a mechanics probe, not a real research run, so it
runs the backtest engine on its UNREGISTERED path by EXPLICIT opt-out
(``allow_unregistered=True`` on both legs) -- the engine is fail-closed and would
otherwise refuse to run without a registry. Neither leg's result is admissible as
research or promotion evidence; the CALLER is responsible for separately logging
the realistic-cost run as a registered trial elsewhere. It returns a structured
``CostSensitivityResult`` for the caller to record alongside that registered run.

Stage 5 contract this module helps satisfy:
  (b) a strategy that survives only at zero cost is FLAGGED AS FAILING (this
      module's verdict does exactly that), and
  (d) cost-model parameters are captured in config_hash (``cost_model_config``
      produces the JSON-safe dict that folds the cost parameters into the hash).

Pandas/the backtest engine are hard dependencies of this Stage 5 layer, imported
at module top level like the rest of the backtest package.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from backtest.costs import CostModel, FlatBpsCostModel, RealisticCostModel, _validate_inputs
from backtest.engine import BacktestEngine

if TYPE_CHECKING:  # type-only; avoids a hard import where merely type-checking
    import pandas as pd

    from strategies.base import Strategy

__all__ = [
    "ZeroCostModel",
    "cost_model_config",
    "CostSensitivityResult",
    "assess_cost_survival",
    "SURVIVES",
    "ZERO_COST_FANTASY",
    "DEAD_EVEN",
]

# Verdict strings (the shared vocabulary a caller logs / asserts on).
SURVIVES = "SURVIVES_REALISTIC_COSTS"
ZERO_COST_FANTASY = "ZERO_COST_FANTASY"
DEAD_EVEN = "DEAD_EVEN_AT_ZERO_COST"


class ZeroCostModel(CostModel):
    """FANTASY BASELINE: trading is free. NEVER an admissible run to promote on.

    Plain English: this cost model pretends every trade is completely free - no
    commission, no spread, no market impact, zero cash charged. That is a FANTASY.
    It exists for exactly one purpose: to measure how much a REALISTIC cost model
    degrades a strategy, by running the strategy once cost-free and once for real
    and comparing. A strategy may NEVER be promoted, accepted, or called "survives
    costs" on the basis of a zero-cost run - the only admissible cost evidence is
    the realistic cost model (charter section 7). Treat any result produced under
    this model as a counterfactual measuring rod, never as proof of an edge.

    Crucially, "free" applies ONLY to the cash charged to trade. It does NOT mean
    liquidity is infinite. This model still routes its inputs through the shared
    cost-input guard, so a non-positive average daily volume (``adv <= 0``) or a
    non-finite/negative price or volatility STILL raises ``ValueError`` - because
    fabricating bottomless free liquidity is a separate fantasy the platform also
    rejects. The guard RAISES (never a bare ``assert``, which ``python -O`` strips)
    so it cannot silently vanish.

    For all valid inputs ``cost(...)`` returns exactly ``0.0``.
    """

    def cost(self, *, price: float, quantity: float, sigma: float, adv: float) -> float:
        """Return 0.0 cash for valid inputs; still raise on bad liquidity/inputs.

        The shared guard is invoked so ``adv <= 0`` / non-finite inputs raise
        ``ValueError`` exactly as they do for the realistic model. The "zero" here
        is only that trading is free, never that liquidity is infinite.
        """
        _validate_inputs(price=price, sigma=sigma, adv=adv)
        return 0.0


def cost_model_config(model: CostModel) -> dict:
    """Capture a cost model's type and ALL parameters as a JSON-safe dict.

    Plain English: this turns a cost model into a small, stable description of
    exactly how it charges - its type name plus every knob it was built with - so
    those settings can be folded into the run's ``config_hash``. That is what makes
    two runs that used DIFFERENT cost parameters (say a gentle vs. a punishing
    market-impact coefficient) hash to DIFFERENT fingerprints, satisfying the
    Stage 5 requirement that cost-model parameters are captured in the config hash.

    The returned dict is deterministic and sorted-friendly (plain strings/floats):
      - ``RealisticCostModel`` ->
        {"cost_model": "RealisticCostModel", "commission_per_share": ...,
         "half_spread_bps": ..., "impact_coef": ...}
      - ``FlatBpsCostModel``  -> {"cost_model": "FlatBpsCostModel", "bps": ...}
      - ``ZeroCostModel``     -> {"cost_model": "ZeroCostModel"}

    Raises:
        TypeError: if ``model`` is an unrecognized cost-model type, so a new model
            cannot silently slip into a config hash with its parameters dropped.
    """
    if isinstance(model, RealisticCostModel):
        return {
            "cost_model": "RealisticCostModel",
            "commission_per_share": float(model.commission_per_share),
            "half_spread_bps": float(model.half_spread_bps),
            "impact_coef": float(model.impact_coef),
        }
    if isinstance(model, FlatBpsCostModel):
        return {"cost_model": "FlatBpsCostModel", "bps": float(model.bps)}
    if isinstance(model, ZeroCostModel):
        return {"cost_model": "ZeroCostModel"}
    raise TypeError(
        f"cost_model_config does not know how to capture {type(model).__name__!r}; "
        "add an explicit branch so its parameters are not silently dropped from the "
        "config hash (Stage 5 requires cost-model parameters in config_hash)."
    )


@dataclass(frozen=True)
class CostSensitivityResult:
    """The verdict of one zero-cost-vs-realistic comparison (frozen, JSON-safe).

    Plain English: the headline numbers from running a strategy once cost-free and
    once for real, and the call on whether it survived. ``sharpe_degradation`` is
    how much risk-adjusted return realistic costs ate; ``cost_drag_cash`` is how
    many dollars of ending account value were lost to those costs. ``verdict`` is
    one of three plain-English calls (survives / zero-cost fantasy / dead even),
    and ``survives_realistic_costs`` is the single boolean a gate keys off.

    Fields:
        sharpe_zero_cost: the fantasy (free-trading) Sharpe ratio.
        sharpe_net_realistic: the Sharpe ratio net of realistic costs - the only
            number a strategy may actually survive on.
        sharpe_degradation: sharpe_zero_cost - sharpe_net_realistic (how much
            risk-adjusted return realistic costs ate; >= 0 when costs hurt).
        cost_drag_cash: zero-cost final equity - realistic final equity (the cash
            ending value lost to realistic costs; >= 0 by construction).
        survives_realistic_costs: True only if the realistic-net Sharpe clears the
            pre-set threshold.
        verdict: SURVIVES_REALISTIC_COSTS / ZERO_COST_FANTASY / DEAD_EVEN_AT_ZERO_COST.
        min_net_sharpe: the pre-set discipline threshold the realistic-net Sharpe
            had to clear (recorded so the call is auditable, not a hidden knob).
    """

    sharpe_zero_cost: float
    sharpe_net_realistic: float
    sharpe_degradation: float
    cost_drag_cash: float
    survives_realistic_costs: bool
    verdict: str
    min_net_sharpe: float

    def to_dict(self) -> dict:
        """Return a plain-floats/bools/strings dict (json.dumps round-trips it)."""
        return {
            "sharpe_zero_cost": float(self.sharpe_zero_cost),
            "sharpe_net_realistic": float(self.sharpe_net_realistic),
            "sharpe_degradation": float(self.sharpe_degradation),
            "cost_drag_cash": float(self.cost_drag_cash),
            "survives_realistic_costs": bool(self.survives_realistic_costs),
            "verdict": str(self.verdict),
            "min_net_sharpe": float(self.min_net_sharpe),
        }


def _sharpe_or_zero(metrics: dict) -> float:
    """Read ``sharpe_net_costs``, treating a missing/None/non-finite value as 0.0.

    Plain English: an undefined Sharpe (flat curve, too few returns) carries no
    risk-adjusted edge, so for the survival comparison we read it as 0.0 - the
    honest, conservative reading that matches the platform's default NO-GO stance.
    The raw value is still recorded faithfully on the result when it IS a number.
    """
    value = metrics.get("sharpe_net_costs")
    if value is None:
        return 0.0
    value = float(value)
    return value if math.isfinite(value) else 0.0


def assess_cost_survival(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    *,
    realistic_cost_model: Optional[CostModel] = None,
    initial_capital: float = 100_000.0,
    seed: int = 0,
    min_net_sharpe: float = 0.0,
) -> CostSensitivityResult:
    """Run a strategy cost-free and for-real, and flag zero-cost fantasies.

    Plain English: this is the heart of the Stage 5 gate. It replays the SAME
    strategy, parameters, data, and seed twice - once charging nothing to trade
    (the fantasy baseline) and once charging the realistic commission, spread, and
    market-impact cost a strategy must actually survive on - then compares the two
    risk-adjusted returns. If the strategy only looked good because trading was
    free, it is flagged as a ZERO-COST FANTASY and fails.

    DECISION RULE (a PRE-SET discipline threshold, NOT a post-hoc tunable knob):
    the strategy SURVIVES only if its realistic-net Sharpe is strictly greater than
    ``min_net_sharpe`` (default 0.0). ``min_net_sharpe`` is recorded on the result
    so the call is auditable; it is a fixed bar set BEFORE looking at results, not a
    dial to be loosened until a strategy passes. Concretely:
      - realistic-net Sharpe > ``min_net_sharpe`` -> verdict SURVIVES_REALISTIC_COSTS,
        survives_realistic_costs = True.
      - zero-cost Sharpe > ``min_net_sharpe`` BUT realistic-net Sharpe <=
        ``min_net_sharpe`` -> verdict ZERO_COST_FANTASY, survives = False (it only
        looked good because trading was free - exactly what we exist to catch).
      - neither clears ``min_net_sharpe`` -> verdict DEAD_EVEN_AT_ZERO_COST,
        survives = False (no edge even before costs).

    An undefined (None / non-finite) Sharpe is read as 0.0 for the comparison (a
    flat curve carries no edge), while the faithful value is reported.

    Engine path: this calls ``BacktestEngine().run`` with the explicit
    ``allow_unregistered=True`` opt-out on BOTH legs (and no registry / prereg /
    run-metadata arguments), i.e. the UNREGISTERED engine path. The engine is
    fail-closed and would refuse to run without that explicit opt-out. That opt-out
    is correct for an analysis tool comparing two counterfactual scenarios - it is
    not itself a real research run, and neither leg is admissible as research or
    promotion evidence. The caller is responsible for separately logging the
    realistic-cost run as a registered trial, and may record this structured result
    alongside it.

    Args:
        strategy: a ``Strategy`` instance.
        params: the single parameter set to run.
        data: a canonical long-format OHLCV frame.
        realistic_cost_model: the cost model the strategy must survive; defaults to
            ``RealisticCostModel()``. Must NOT be a ``ZeroCostModel`` (the fantasy
            baseline) or a ``FlatBpsCostModel`` (the floor-only sanity check) - the
            realistic leg is the only admissible survival evidence, so it cannot be
            a model the platform never certifies survival on.
        initial_capital: starting cash for both runs (default 100,000).
        seed: passed to both runs so they are the same scenario (default 0).
        min_net_sharpe: the pre-set survival threshold (default 0.0).

    Returns:
        CostSensitivityResult with both Sharpe ratios, the degradation, the cash
        drag, the survival boolean, the verdict, and the threshold used.

    Raises:
        ValueError: if ``realistic_cost_model`` is a ``ZeroCostModel`` or a
            ``FlatBpsCostModel`` (the realistic leg must be an admissible cost
            model, not the fantasy baseline or the floor-only sanity check), or
            if ``min_net_sharpe`` is not a finite number.
    """
    if not math.isfinite(min_net_sharpe):
        raise ValueError(f"min_net_sharpe must be a finite number, got {min_net_sharpe!r}.")

    if realistic_cost_model is None:
        realistic_cost_model = RealisticCostModel()
    # The realistic leg is the ONLY evidence a "SURVIVES" verdict may rest on, so it
    # must be an admissible cost model. Both the free-trading fantasy baseline
    # (ZeroCostModel) and the size/liquidity-blind floor sanity check
    # (FlatBpsCostModel) are documented as NEVER the evidence a strategy survives
    # costs (charter section 7); allowing either here would let a survivor verdict
    # be certified on non-admissible costs, which is exactly the overclaim this
    # exposer exists to prevent. Reject both, fail-closed.
    if isinstance(realistic_cost_model, (ZeroCostModel, FlatBpsCostModel)):
        raise ValueError(
            "realistic_cost_model must be an admissible realistic cost model "
            "(e.g. RealisticCostModel), not a "
            f"{type(realistic_cost_model).__name__}: the realistic leg of the "
            "comparison cannot be the free-trading fantasy baseline (ZeroCostModel) "
            "or the floor-only flat-bps sanity check (FlatBpsCostModel) - neither is "
            "ever the evidence a strategy may survive costs on."
        )

    engine = BacktestEngine()
    # Same strategy/params/data/seed/capital for both legs: the ONLY difference is
    # the cost model, so any Sharpe gap is attributable purely to trading costs.
    zero_result = engine.run(
        strategy, params, data, ZeroCostModel(),
        initial_capital=initial_capital, seed=seed,
        allow_unregistered=True,
    )
    realistic_result = engine.run(
        strategy, params, data, realistic_cost_model,
        initial_capital=initial_capital, seed=seed,
        allow_unregistered=True,
    )

    sharpe_zero = _sharpe_or_zero(zero_result.metrics)
    sharpe_real = _sharpe_or_zero(realistic_result.metrics)
    degradation = sharpe_zero - sharpe_real
    # Zero-cost equity is always >= realistic equity (costs are >= 0 every fill),
    # so this drag is >= 0 by construction; max(0.0, .) clamps float noise.
    cost_drag = max(0.0, float(zero_result.final_equity) - float(realistic_result.final_equity))

    if sharpe_real > min_net_sharpe:
        verdict = SURVIVES
        survives = True
    elif sharpe_zero > min_net_sharpe:
        # Looked good only because trading was free - the headline fantasy to catch.
        verdict = ZERO_COST_FANTASY
        survives = False
    else:
        # No edge even before costs.
        verdict = DEAD_EVEN
        survives = False

    return CostSensitivityResult(
        sharpe_zero_cost=sharpe_zero,
        sharpe_net_realistic=sharpe_real,
        sharpe_degradation=degradation,
        cost_drag_cash=cost_drag,
        survives_realistic_costs=survives,
        verdict=verdict,
        min_net_sharpe=float(min_net_sharpe),
    )
