"""Realistic costs are the DEFAULT, and cost params reach the config hash.

What these tests defend, in plain English:

  * A backtest cannot accidentally run cost-free. If a caller hands the engine no
    cost model at all, the engine charges the pessimistic realistic cost model on
    its own. We prove this two ways: the no-cost-model run ends with strictly less
    money than the same run forced to be free (an explicit zero-cost model), and
    the default model that gets applied is in fact the realistic one.

  * Cost-model parameters are captured in the reproducibility hash. Two otherwise
    identical run configurations that differ ONLY in a cost-model knob (here the
    market-impact coefficient, 0.1 vs 0.3) must produce DIFFERENT config hashes.
    If they collided, a reviewer could silently swap a strategy from realistic
    costs to cheap costs without the provenance record noticing -- exactly the
    kind of hidden fantasy this platform exists to reject.

The zero-cost model and the cost-config helper live in Builder A's sibling module
``backtest.cost_sensitivity``. If that module is briefly absent while the suite is
assembled in parallel, these tests SKIP rather than ERROR; by full-suite time the
sibling is present. All data is built offline and deterministically from the
seeded synthetic adapter -- nothing here touches the network, wall clock, or disk.
"""

from __future__ import annotations

import pytest

from backtest.costs import RealisticCostModel
from backtest.engine import BacktestEngine
from core.repro import config_hash
from data.downloader import SyntheticAdapter
from strategies.library import MovingAverageCrossover

# Builder A's sibling. Missing -> SKIP (not ERROR) so parallel assembly is safe.
cost_sensitivity = pytest.importorskip("backtest.cost_sensitivity")
ZeroCostModel = cost_sensitivity.ZeroCostModel
cost_model_config = cost_sensitivity.cost_model_config


SYMBOLS = ["AAA", "BBB"]
START = "2022-01-01"
# Long enough that the trailing 20-bar volatility/liquidity windows warm up and
# the crossover actually flips on, so the strategy genuinely trades.
END = "2022-12-31"
SEED = 11


def _trading_data():
    """Deterministic two-symbol price history that the crossover will trade on."""
    return SyntheticAdapter(seed=SEED).fetch(SYMBOLS, START, END)


def _ma_params():
    """A fast/slow crossover parameter set drawn from the strategy's own grid."""
    strategy = MovingAverageCrossover()
    return strategy, strategy.parameter_grid()[0]


def test_default_run_is_net_of_realistic_costs_vs_zero_cost():
    """run() with NO cost model ends with strictly less money than a zero-cost run.

    Same strategy, params, data, capital, and seed for both runs. The only
    difference is that one run is left to the engine's default (realistic costs)
    and the other is forced free via an explicit zero-cost model. Trading is not
    free, so the default run must end strictly poorer.
    """
    data = _trading_data()
    strategy, params = _ma_params()

    # No cost_model argument: the engine must supply the realistic default.
    default_result = BacktestEngine().run(
        strategy, params, data, allow_unregistered=True
    )

    # Explicit zero-cost counterfactual (Builder A's model).
    free_result = BacktestEngine().run(
        strategy, params, data, ZeroCostModel(), allow_unregistered=True
    )

    # Sanity: the strategy actually traded, otherwise the comparison is vacuous.
    assert default_result.metrics["trade_count"] > 0
    assert free_result.metrics["trade_count"] > 0

    # No free trading by default: realistic costs leave strictly less on the table.
    assert default_result.final_equity < free_result.final_equity


def test_default_cost_model_is_realistic_and_charged():
    """The model applied when none is passed is the realistic one, and it bites.

    We confirm both halves of requirement (a)/(b): the default that the engine
    instantiates is a RealisticCostModel (proven by charging exactly the same
    explicit model and getting a byte-identical equity curve), and that model
    actually charged cash (the default run ends below the zero-cost run, and total
    trading cost across the recorded trades is positive).
    """
    data = _trading_data()
    strategy, params = _ma_params()

    default_result = BacktestEngine().run(
        strategy, params, data, allow_unregistered=True
    )
    explicit_realistic = BacktestEngine().run(
        strategy, params, data, RealisticCostModel(), allow_unregistered=True
    )

    # Default == explicit RealisticCostModel(): identical final equity and curve.
    assert default_result.final_equity == explicit_realistic.final_equity
    assert default_result.equity_curve.equals(explicit_realistic.equity_curve)

    # And the realistic model actually charged cash on the fills.
    total_cost = sum(getattr(t, "cost", 0.0) for t in default_result.trades)
    assert total_cost > 0.0


def test_cost_params_reach_config_hash():
    """Two run configs differing ONLY in a cost-model knob hash differently.

    This is requirement (d): cost-model parameters are captured in config_hash.
    We freeze a run config that embeds the cost-model parameters via Builder A's
    ``cost_model_config`` helper, change a single knob (the market-impact
    coefficient 0.1 -> 0.3) and nothing else, and assert the two hashes differ.
    A matching counter-check confirms the helper is what moves the hash: identical
    cost parameters reproduce the identical hash.
    """
    strategy, params = _ma_params()

    base_config = {
        "strategy": strategy.name,
        "params": dict(params),
        "initial_capital": 100_000.0,
        "seed": SEED,
        "cost_model": cost_model_config(RealisticCostModel(impact_coef=0.1)),
    }
    changed_config = {
        "strategy": strategy.name,
        "params": dict(params),
        "initial_capital": 100_000.0,
        "seed": SEED,
        "cost_model": cost_model_config(RealisticCostModel(impact_coef=0.3)),
    }

    base_hash = config_hash(base_config)
    changed_hash = config_hash(changed_config)

    # Differ ONLY in a cost-model parameter -> the hashes must diverge.
    assert base_hash != changed_hash

    # Counter-check: same cost params -> identical hash (the knob is what moved it).
    repeat_config = {
        "strategy": strategy.name,
        "params": dict(params),
        "initial_capital": 100_000.0,
        "seed": SEED,
        "cost_model": cost_model_config(RealisticCostModel(impact_coef=0.1)),
    }
    assert config_hash(repeat_config) == base_hash
