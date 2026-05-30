"""Tests for the zero-cost-fantasy exposer (backtest.cost_sensitivity).

Plain English: these tests prove the heart of the Stage 5 gate actually works -
that a strategy which only looked profitable because we pretended trading was free
gets CAUGHT and FLAGGED AS FAILING, while a genuinely robust strategy whose edge
dwarfs realistic trading costs is allowed to survive. The load-bearing test is the
non-vacuity one: we deliberately manufacture a free-money illusion (a high-churn
dip-buyer whose edge is eaten by a punishing realistic cost model) and assert the
exposer returns the ZERO_COST_FANTASY verdict. If that test could pass without the
exposer doing its job, the gate would be theater.

We also pin: the cash drag and Sharpe degradation are reported honestly; the
zero-cost model charges 0.0 yet still REFUSES to fabricate free liquidity
(``adv <= 0`` raises); and changing a single cost-model knob moves the
reproducibility hash (so cost parameters can never silently change behind a
config's back).

Offline + deterministic: all data comes from the seeded synthetic adapter; no
network, no credentials, no wall-clock reads. The ``adv <= 0`` guard RAISES (not a
bare ``assert``), so it survives the dedicated ``python -O`` run too.

Run via:
    cd <repo> && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_cost_sensitivity.py
"""

from __future__ import annotations

import json
import math

import pytest

from backtest.cost_sensitivity import (
    DEAD_EVEN,
    SURVIVES,
    ZERO_COST_FANTASY,
    CostSensitivityResult,
    ZeroCostModel,
    assess_cost_survival,
    cost_model_config,
)
from backtest.costs import FlatBpsCostModel, RealisticCostModel
from core.repro import config_hash
from data.downloader import SyntheticAdapter
from strategies.library import MovingAverageCrossover, RSIMeanReversion


# ---------------------------------------------------------------------------
# Deterministic scenarios, verified offline against the actual engine. Each was
# scanned over seeds/params to find a case that is honestly what the test claims
# it is (a real fantasy / a real survivor), not a threshold tuned to force a pass.
# ---------------------------------------------------------------------------

# A high-turnover dip-buyer that is profitable with FREE trading (zero-cost Sharpe
# ~ +0.66) but whose edge is entirely eaten by a punishing realistic cost model
# (realistic-net Sharpe ~ -0.05). This is a genuine zero-cost fantasy.
_FANTASY_SEED = 4
_FANTASY_PARAMS = {"window": 7, "oversold": 30}
_FANTASY_COSTS = RealisticCostModel(
    commission_per_share=0.02, half_spread_bps=10.0, impact_coef=2.0
)

# A low-turnover trend follower on a strongly trending series, charged a gentle
# realistic cost model. Its edge dwarfs costs (realistic-net Sharpe ~ +3.4), so it
# survives honestly without weakening the threshold.
_SURVIVOR_SEED = 0
_SURVIVOR_PARAMS = {"fast": 20, "slow": 100}
_SURVIVOR_COSTS = RealisticCostModel(
    commission_per_share=0.001, half_spread_bps=0.5, impact_coef=0.05
)


def _fantasy_data():
    """Two-symbol history on which the RSI dip-buyer is a zero-cost fantasy."""
    return SyntheticAdapter(seed=_FANTASY_SEED).fetch(
        ["AAA", "BBB"], "2023-01-01", "2024-12-31"
    )


def _survivor_data():
    """Strongly trending two-symbol history the MA trend follower survives on."""
    return SyntheticAdapter(
        seed=_SURVIVOR_SEED, annual_drift=0.40, annual_vol=0.15
    ).fetch(["AAA", "BBB"], "2022-01-01", "2024-12-31")


# ---------------------------------------------------------------------------
# NON-VACUITY (load-bearing): the exposer must actually CATCH a free-money-only
# strategy. Profitable at zero cost, dead once realistic costs bite.
# ---------------------------------------------------------------------------

def test_zero_cost_fantasy_is_flagged_failing():
    """A strategy that survives only at zero cost is FLAGGED AS FAILING.

    This is the whole point of Stage 5: the exposer must reject free-money-only
    strategies. We feed it a high-churn dip-buyer that is profitable when trading
    is free but loses its entire edge to a punishing realistic cost model. The
    verdict must be ZERO_COST_FANTASY and survives_realistic_costs must be False.
    """
    result = assess_cost_survival(
        RSIMeanReversion(),
        _FANTASY_PARAMS,
        _fantasy_data(),
        realistic_cost_model=_FANTASY_COSTS,
        seed=_FANTASY_SEED,
    )

    # The premise must hold or the test is vacuous: it really did look good for free.
    assert result.sharpe_zero_cost > 0.0, (
        "fixture drifted: the manufactured fantasy is no longer profitable at zero "
        f"cost (got zero-cost Sharpe {result.sharpe_zero_cost!r})."
    )
    # ... and realistic costs really did kill the edge.
    assert result.sharpe_net_realistic <= 0.0

    # The exposer caught it.
    assert result.verdict == ZERO_COST_FANTASY
    assert result.survives_realistic_costs is False


# ---------------------------------------------------------------------------
# A genuinely robust strategy survives realistic costs (no threshold weakening).
# ---------------------------------------------------------------------------

def test_robust_strategy_survives_realistic_costs():
    """When the realistic-net Sharpe clears the bar, the strategy SURVIVES.

    A low-turnover trend follower on a strongly trending series, charged a gentle
    realistic cost model, keeps a comfortably positive Sharpe AFTER costs. The
    default threshold (0.0) is used unchanged -- the edge genuinely dwarfs costs.
    """
    result = assess_cost_survival(
        MovingAverageCrossover(),
        _SURVIVOR_PARAMS,
        _survivor_data(),
        realistic_cost_model=_SURVIVOR_COSTS,
        seed=_SURVIVOR_SEED,
    )

    assert result.sharpe_net_realistic > 0.0
    assert result.verdict == SURVIVES
    assert result.survives_realistic_costs is True


# ---------------------------------------------------------------------------
# Honest reporting: cash drag is non-negative, degradation is reported.
# ---------------------------------------------------------------------------

def test_cost_drag_and_degradation_reported():
    """cost_drag_cash >= 0 and sharpe_degradation is reported on a trading run.

    Zero-cost equity can never end below realistic equity (every fill's cost is
    >= 0), so the cash drag is non-negative. The Sharpe degradation is the gap the
    realistic model opened up, and it is recorded as a finite number.
    """
    result = assess_cost_survival(
        RSIMeanReversion(),
        _FANTASY_PARAMS,
        _fantasy_data(),
        realistic_cost_model=_FANTASY_COSTS,
        seed=_FANTASY_SEED,
    )

    # Costs only ever subtract: the free run ends with at least as much cash.
    assert result.cost_drag_cash >= 0.0
    # On a genuinely costly run the drag is strictly positive (it actually traded).
    assert result.cost_drag_cash > 0.0
    # Degradation is reported and is exactly the Sharpe gap.
    assert math.isfinite(result.sharpe_degradation)
    assert result.sharpe_degradation == pytest.approx(
        result.sharpe_zero_cost - result.sharpe_net_realistic
    )


def test_dead_even_when_no_edge_even_at_zero_cost():
    """No edge before OR after costs -> DEAD_EVEN_AT_ZERO_COST, survives False.

    A strategy whose own zero-cost Sharpe is already <= the threshold never looked
    good in the first place, so it is dead even at zero cost (a different failure
    from a zero-cost fantasy, and reported as such). We force it by setting the
    pre-set bar high enough that even the free run cannot clear it.
    """
    result = assess_cost_survival(
        RSIMeanReversion(),
        _FANTASY_PARAMS,
        _fantasy_data(),
        realistic_cost_model=_FANTASY_COSTS,
        seed=_FANTASY_SEED,
        # A bar above even the fantasy Sharpe: neither leg clears it.
        min_net_sharpe=5.0,
    )
    assert result.sharpe_zero_cost <= 5.0
    assert result.verdict == DEAD_EVEN
    assert result.survives_realistic_costs is False


# ---------------------------------------------------------------------------
# ZeroCostModel: free to trade, but liquidity is NOT infinite.
# ---------------------------------------------------------------------------

def test_zero_cost_model_charges_zero_for_valid_inputs():
    """The fantasy baseline charges exactly 0.0 cash for any valid order."""
    m = ZeroCostModel()
    assert m.cost(price=100.0, quantity=1_000, sigma=0.3, adv=1_000_000) == 0.0
    assert m.cost(price=50.0, quantity=-500, sigma=0.0, adv=10_000) == 0.0
    # Zero quantity is also free.
    assert m.cost(price=100.0, quantity=0, sigma=0.2, adv=10_000) == 0.0


def test_zero_cost_model_still_refuses_free_liquidity():
    """Free trading is NOT infinite liquidity: adv <= 0 still raises ValueError.

    This is the honesty guard. The "zero" in ZeroCostModel means cash-to-trade is
    free, never that the stock has bottomless liquidity. A non-positive average
    daily volume still raises -- and because the guard RAISES (not a bare assert),
    it survives the dedicated ``python -O`` run that strips asserts.
    """
    m = ZeroCostModel()
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=0.2, adv=0.0)
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=0.2, adv=-5.0)
    # Non-finite / negative price and sigma are rejected too (shared guard).
    with pytest.raises(ValueError):
        m.cost(price=float("nan"), quantity=100, sigma=0.2, adv=10_000)
    with pytest.raises(ValueError):
        m.cost(price=100.0, quantity=100, sigma=-0.1, adv=10_000)


def test_assess_rejects_zero_cost_as_the_realistic_leg():
    """The realistic leg may not itself be the fantasy baseline.

    Passing a ZeroCostModel as the 'realistic' model would compare free against
    free and call any positive strategy a survivor -- a back door around the gate.
    It must raise.
    """
    with pytest.raises(ValueError):
        assess_cost_survival(
            MovingAverageCrossover(),
            _SURVIVOR_PARAMS,
            _survivor_data(),
            realistic_cost_model=ZeroCostModel(),
            seed=_SURVIVOR_SEED,
        )


def test_assess_rejects_flat_bps_as_the_realistic_leg():
    """The realistic leg may not be the floor-only flat-bps sanity check either.

    FlatBpsCostModel ignores order size and liquidity and is documented as never
    the evidence a strategy survives costs. Certifying a 'SURVIVES' verdict against
    it would rest survival on non-admissible costs -- the exact overclaim this
    exposer exists to prevent. It must raise, symmetric with the ZeroCostModel guard.
    """
    with pytest.raises(ValueError):
        assess_cost_survival(
            MovingAverageCrossover(),
            _SURVIVOR_PARAMS,
            _survivor_data(),
            realistic_cost_model=FlatBpsCostModel(bps=5.0),
            seed=_SURVIVOR_SEED,
        )


# ---------------------------------------------------------------------------
# cost_model_config: captures ALL parameters, and folds into config_hash.
# ---------------------------------------------------------------------------

def test_cost_model_config_captures_all_parameters():
    """Each cost model maps to its type name plus every parameter, JSON-safe."""
    assert cost_model_config(
        RealisticCostModel(commission_per_share=0.005, half_spread_bps=1.0, impact_coef=0.1)
    ) == {
        "cost_model": "RealisticCostModel",
        "commission_per_share": 0.005,
        "half_spread_bps": 1.0,
        "impact_coef": 0.1,
    }
    assert cost_model_config(FlatBpsCostModel(bps=5.0)) == {
        "cost_model": "FlatBpsCostModel",
        "bps": 5.0,
    }
    assert cost_model_config(ZeroCostModel()) == {"cost_model": "ZeroCostModel"}


def test_cost_params_change_config_hash():
    """Different cost params -> different config dict AND different config_hash.

    This proves requirement (d): cost-model parameters are captured in the
    reproducibility hash. Changing only the market-impact coefficient (0.1 -> 0.5)
    must change both the captured config and the resulting hash, so a reviewer
    can never silently swap a strategy to cheaper costs without the hash noticing.
    """
    gentle = cost_model_config(RealisticCostModel(impact_coef=0.1))
    punishing = cost_model_config(RealisticCostModel(impact_coef=0.5))
    assert gentle != punishing

    # Fold each into an otherwise-identical run config and hash both.
    base = {"strategy": "ma_crossover", "params": {"fast": 20, "slow": 100}}
    gentle_hash = config_hash({**base, "cost_model": gentle})
    punishing_hash = config_hash({**base, "cost_model": punishing})
    assert gentle_hash != punishing_hash

    # Counter-check: identical cost params reproduce the identical hash.
    repeat_hash = config_hash({**base, "cost_model": cost_model_config(
        RealisticCostModel(impact_coef=0.1)
    )})
    assert repeat_hash == gentle_hash


def test_cost_model_config_rejects_unknown_model():
    """An unrecognized cost model raises rather than dropping its parameters.

    Silently returning a bare type name would let a new cost model slip into a
    config hash with all its knobs invisible -- a provenance hole. We refuse it.
    """
    class MysteryCost(RealisticCostModel.__bases__[0]):  # subclass of CostModel ABC
        def cost(self, *, price, quantity, sigma, adv):
            return 0.0

    with pytest.raises(TypeError):
        cost_model_config(MysteryCost())


# ---------------------------------------------------------------------------
# Result is JSON-serializable.
# ---------------------------------------------------------------------------

def test_result_to_dict_is_json_serializable():
    """to_dict() round-trips through json.dumps with plain floats/bools/strings."""
    result = assess_cost_survival(
        MovingAverageCrossover(),
        _SURVIVOR_PARAMS,
        _survivor_data(),
        realistic_cost_model=_SURVIVOR_COSTS,
        seed=_SURVIVOR_SEED,
    )
    payload = result.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)

    assert decoded["verdict"] == result.verdict
    assert decoded["survives_realistic_costs"] == result.survives_realistic_costs
    assert decoded["sharpe_net_realistic"] == pytest.approx(result.sharpe_net_realistic)
    assert decoded["min_net_sharpe"] == pytest.approx(result.min_net_sharpe)
    # Every value is a JSON scalar (no numpy/None surprises).
    for value in payload.values():
        assert isinstance(value, (float, bool, str))


def test_result_is_frozen():
    """CostSensitivityResult is frozen (an audit record, not a mutable scratch)."""
    result = CostSensitivityResult(
        sharpe_zero_cost=1.0,
        sharpe_net_realistic=0.5,
        sharpe_degradation=0.5,
        cost_drag_cash=10.0,
        survives_realistic_costs=True,
        verdict=SURVIVES,
        min_net_sharpe=0.0,
    )
    with pytest.raises((AttributeError, TypeError)):
        result.verdict = ZERO_COST_FANTASY  # type: ignore[misc]
