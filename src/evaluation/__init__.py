"""Evaluation layer: scoring a candidate against the mandatory baselines.

Plain English: this package sits ABOVE the backtest, optimization, and strategy
layers so it may import all three without inverting the dependency order. Its job
is to take a candidate strategy and score it side by side, on the SAME data and
net of the SAME realistic costs, against the five comparators charter section 10
requires (do-nothing cash, passive buy-and-hold, the candidate at one fixed naive
config, a naive moving-average benchmark, and the honest non-ML rolling
walk-forward bar). It produces a SCORING ARTIFACT only: it does not register any
research and is not, by itself, promotion evidence. Registering the candidate as
evidence is the gate layer's job (a later stage).
"""

from __future__ import annotations

from evaluation.baseline_comparison import (
    BaselineComparison,
    compare_against_baselines,
)
from evaluation.gauntlet import (
    GauntletResult,
    run_gauntlet,
)
from evaluation.research_gate import (
    ConditionResult,
    ResearchConstraints,
    ResearchGateResult,
    evaluate_research_gate,
)
from evaluation.statistical_paper_gate import (
    StatisticalPaperGateResult,
    evaluate_statistical_paper_gate,
)

__all__ = [
    "BaselineComparison",
    "compare_against_baselines",
    "GauntletResult",
    "run_gauntlet",
    "ConditionResult",
    "ResearchConstraints",
    "ResearchGateResult",
    "evaluate_research_gate",
    "StatisticalPaperGateResult",
    "evaluate_statistical_paper_gate",
]
