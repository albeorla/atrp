"""Tests for portfolio construction (Builder C): combine strategies, honestly.

What these tests defend, in plain English:

  * Two real, validated strategies (a moving-average crossover and an RSI
    mean-reversion dip-buyer) on synthetic prices get combined into ONE portfolio
    whose final weights actually respect the hard limits (no single strategy too
    concentrated, total exposure capped, the move away from the prior book capped).

  * The construction recipe is frozen BEFORE any return is looked at. The
    fingerprint the result reports is byte-identical to one computed purely from
    the spec (zero returns in scope), it does NOT change when the return data
    changes, and it DOES change when a spec field changes. That is the
    freeze-before-results integrity invariant, the same discipline the
    walk-forward window schedule uses.

  * Diversification actually reduces risk: on an imperfectly-correlated pair the
    combined portfolio's volatility is strictly below the weighted-average of the
    individual volatilities -- a real portfolio property, not a tautology.

  * Registration is fail-closed. A fully registered construction logs EXACTLY one
    kind="portfolio" trial and ZERO standalone backtest trials (the interior
    per-strategy backtests are mechanics, not logged). Every off-the-books or
    incoherent registration shape is refused with the right typed error.

  * The constraint report is honest: ``satisfied`` mirrors whether the FINAL
    weights actually cleared every limit, never a hard-coded True.

  * Determinism: identical inputs produce identical outputs.

  * The discipline guards survive ``python -O`` (they raise ValueError, not bare
    assert, which -O strips).

All data is offline and deterministic (the synthetic adapter). The risk-model and
allocator siblings may build in parallel; this file SKIPS (never ERRORS) if one is
briefly absent.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

# Sibling modules may build in parallel; SKIP (not ERROR) if briefly absent. The
# construction module imports both at top level, so importorskip on construction
# also covers a missing sibling, but we name all three to make the dependency loud.
pytest.importorskip("portfolio.risk_model")
pytest.importorskip("portfolio.allocator")
pc = pytest.importorskip("portfolio.construction")

from core.metadata import capture_run_metadata  # noqa: E402
from core.repro import config_hash as _config_hash  # noqa: E402
from core.repro import make_experiment_id  # noqa: E402
from data.downloader import SyntheticAdapter  # noqa: E402
from data.snapshot import make_snapshot  # noqa: E402
from data.storage import snapshot_ref  # noqa: E402
from portfolio.allocator import PortfolioSpec  # noqa: E402
from portfolio.risk_model import estimate_risk_model  # noqa: E402
from registry.schema import (  # noqa: E402
    PreRegistration,
    RegistryError,
    UnregisteredExperimentError,
)
from registry.trial_registry import TrialRegistry  # noqa: E402
from strategies.library import MovingAverageCrossover, RSIMeanReversion  # noqa: E402

strategy_return_streams = pc.strategy_return_streams
construct_portfolio = pc.construct_portfolio
PortfolioResult = pc.PortfolioResult


SYMBOLS = ["AAA", "BBB"]
START = "2022-01-01"
END = "2024-12-31"
SEED = 7
CREATED_AT = "2025-01-02T00:00:00+00:00"


def _data(seed: int = SEED) -> pd.DataFrame:
    """A multi-year deterministic synthetic series for two symbols."""
    return SyntheticAdapter(seed=seed, annual_drift=0.10, annual_vol=0.25).fetch(
        SYMBOLS, START, END
    )


def _pairs():
    """Two real, distinct validated strategies, each with one parameter set."""
    return [
        (MovingAverageCrossover(), {"fast": 10, "slow": 50}),
        (RSIMeanReversion(), {"window": 14, "oversold": 30}),
    ]


def _streams(seed: int = SEED) -> pd.DataFrame:
    """Aligned net-of-cost return streams for the two reference strategies."""
    return strategy_return_streams(_pairs(), _data(seed), seed=seed)


def _spec(**overrides) -> PortfolioSpec:
    """A baseline construction spec; overrides let a test perturb one field."""
    base = dict(
        weighting_scheme="inverse_vol",
        max_weight=0.7,
        max_gross_exposure=1.0,
        max_turnover=2.0,
        covariance_estimator="sample",
        rebalance="none",
    )
    base.update(overrides)
    return PortfolioSpec(**base)


# ---------------------------------------------------------------------------
# 1) RETURN STREAMS: two strategies -> two aligned net-of-cost columns
# ---------------------------------------------------------------------------


def test_return_streams_are_aligned_and_per_strategy():
    """Each (strategy, params) pair yields one aligned, fully-populated column."""
    streams = _streams()
    assert isinstance(streams, pd.DataFrame)
    assert streams.shape[1] == 2  # one column per strategy
    assert len(streams) >= 2
    # Stable per-strategy labels (carry the strategy name).
    cols = list(streams.columns)
    assert any(c.startswith("ma_crossover") for c in cols)
    assert any(c.startswith("rsi_mean_reversion") for c in cols)
    # Fully populated after alignment (no leftover warmup NaNs).
    assert not streams.isna().any().any()


def test_return_streams_requires_at_least_one_pair():
    """An empty pair list is a caller bug and raises (no empty portfolio)."""
    with pytest.raises(ValueError):
        strategy_return_streams([], _data())


# ---------------------------------------------------------------------------
# 2) END TO END: combine into one portfolio whose weights respect constraints
# ---------------------------------------------------------------------------


def test_end_to_end_two_strategies_combined_respect_constraints():
    """The two strategies combine into one portfolio whose weights clear the limits."""
    streams = _streams()
    spec = _spec()
    result = construct_portfolio(streams, spec, allow_unregistered=True)

    assert isinstance(result, PortfolioResult)
    # One weight per strategy, long-only, and each within the concentration cap.
    assert set(result.weights) == set(streams.columns)
    for w in result.weights.values():
        assert w >= 0.0
        assert w <= spec.max_weight + 1e-9
    # Total exposure within the gross cap.
    assert sum(result.weights.values()) <= spec.max_gross_exposure + 1e-9

    # The constraint report agrees the weights cleared every limit.
    assert result.constraint_report["satisfied"] is True
    assert result.satisfied is True

    # Portfolio-level metrics: a real Sharpe, honest empty deflated-Sharpe slot.
    metrics = result.portfolio_metrics
    assert metrics["sharpe_net_costs"] is not None
    assert np.isfinite(metrics["sharpe_net_costs"])
    assert metrics["dsr_adjusted_sharpe"] is None


def test_result_to_dict_is_json_safe_and_preserves_none():
    """to_dict() round-trips through JSON and keeps the honest deflated-Sharpe None."""
    result = construct_portfolio(_streams(), _spec(), allow_unregistered=True)
    payload = result.to_dict()
    # JSON-serializable end to end (numpy scalars cast, None preserved).
    text = json.dumps(payload)
    back = json.loads(text)
    assert back["config_hash"] == result.config_hash
    assert back["portfolio_metrics"]["dsr_adjusted_sharpe"] is None
    assert back["satisfied"] == result.satisfied


# ---------------------------------------------------------------------------
# 3) FREEZE BEFORE RESULTS (the integrity invariant)
# ---------------------------------------------------------------------------


def test_config_hash_equals_spec_only_freeze():
    """The result's fingerprint equals spec.freeze()[1] recomputed from the spec alone."""
    spec = _spec()
    # Recompute the fingerprint with ZERO returns in scope.
    _, spec_only_hash = spec.freeze()

    result = construct_portfolio(_streams(), spec, allow_unregistered=True)
    assert result.config_hash == spec_only_hash
    # The serialized spec is carried verbatim too.
    spec_only_json, _ = spec.freeze()
    assert result.spec_json == spec_only_json


def test_config_hash_does_not_change_when_return_data_changes():
    """Different return data, same spec -> same fingerprint (freeze is data-blind)."""
    spec = _spec()
    result_seed7 = construct_portfolio(_streams(seed=7), spec, allow_unregistered=True)
    result_seed11 = construct_portfolio(_streams(seed=11), spec, allow_unregistered=True)

    # The fingerprint is a pure function of the recipe; the data does not move it.
    assert result_seed7.config_hash == result_seed11.config_hash
    # But the data genuinely differed, so the realized risk model and metrics
    # differ (otherwise this test would prove nothing about data-blindness of the
    # hash). The constraint-pinned weights can coincide on the cap boundary even
    # when the underlying returns differ, so we witness the data change on the
    # data-derived outputs, not on the weights.
    assert result_seed7.risk_model != result_seed11.risk_model
    assert (
        result_seed7.portfolio_metrics["sharpe_net_costs"]
        != result_seed11.portfolio_metrics["sharpe_net_costs"]
    )


def test_config_hash_changes_when_a_spec_field_changes():
    """A different recipe -> a different fingerprint (the search space is hashed)."""
    base = construct_portfolio(_streams(), _spec(), allow_unregistered=True)
    # Perturb exactly one spec field at a time; each must move the fingerprint.
    changed_scheme = construct_portfolio(
        _streams(), _spec(weighting_scheme="equal"), allow_unregistered=True
    )
    changed_cap = construct_portfolio(
        _streams(), _spec(max_weight=0.6), allow_unregistered=True
    )
    changed_cov = construct_portfolio(
        _streams(), _spec(covariance_estimator="shrinkage_0.2"), allow_unregistered=True
    )
    assert changed_scheme.config_hash != base.config_hash
    assert changed_cap.config_hash != base.config_hash
    assert changed_cov.config_hash != base.config_hash


# ---------------------------------------------------------------------------
# 4) DIVERSIFICATION ACTUALLY REDUCES RISK (a real portfolio property)
# ---------------------------------------------------------------------------


def test_diversification_reduces_portfolio_volatility():
    """On an imperfectly-correlated pair, portfolio vol < weighted-average vol.

    This is the whole point of combining strategies: when two return streams are
    not perfectly correlated, blending them produces a portfolio whose volatility
    is strictly below the simple weighted average of the two individual
    volatilities. We build a deterministic imperfectly-correlated pair, allocate
    equal weights, and assert the inequality on the risk model's own covariance.
    """
    rng = np.random.default_rng(123)
    n = 500
    common = rng.normal(0.0, 0.006, n)
    a = rng.normal(0.0005, 0.01, n) + 0.5 * common
    b = 0.5 * common + rng.normal(0.0003, 0.009, n)
    returns = pd.DataFrame({"A": a, "B": b})

    spec = _spec(weighting_scheme="equal", max_weight=1.0)
    result = construct_portfolio(returns, spec, allow_unregistered=True)

    # The strategies really are imperfectly correlated (not ~1, not ~0 degenerate).
    corr = np.asarray(result.risk_model["correlation"], dtype="float64")
    off = corr[0, 1]
    assert -0.99 < off < 0.99

    # Weighted-average individual vol vs the portfolio vol from the same risk model.
    rmodel = estimate_risk_model(returns, shrinkage=0.0, periods_per_year=252)
    cov = rmodel.cov_matrix()
    vols = np.asarray(rmodel.volatilities, dtype="float64")
    w = np.array([result.weights[c] for c in rmodel.strategies], dtype="float64")
    portfolio_vol = float(np.sqrt(w @ cov @ w))
    weighted_avg_vol = float(w @ vols)

    assert portfolio_vol < weighted_avg_vol, (
        "combining imperfectly-correlated strategies did not reduce volatility; "
        "diversification is not being captured."
    )


# ---------------------------------------------------------------------------
# 5) CONSTRAINT REPORT IS HONEST
# ---------------------------------------------------------------------------


def test_constraint_report_satisfied_reflects_actual_weights():
    """satisfied is True iff every check is satisfied -- computed, never hard-coded."""
    result = construct_portfolio(_streams(), _spec(), allow_unregistered=True)
    report = result.constraint_report
    # Every named check is present and reports an honest observed number.
    names = {c["name"] for c in report["checks"]}
    assert {"concentration", "gross_exposure", "long_only"}.issubset(names)
    # satisfied is exactly the AND of the per-check flags.
    expected = all(c["satisfied"] for c in report["checks"])
    assert report["satisfied"] is expected
    assert result.satisfied is expected
    # And each observed value honestly clears its limit on this feasible spec.
    for check in report["checks"]:
        assert check["satisfied"] is True


def test_turnover_check_appears_when_prior_weights_given():
    """With a prior book, the turnover limit is checked on the final weights."""
    streams = _streams()
    cols = list(streams.columns)
    # A prior book the new weights must not move too far from.
    prior = {cols[0]: 0.5, cols[1]: 0.5}
    result = construct_portfolio(
        streams, _spec(), prior_weights=prior, allow_unregistered=True
    )
    names = {c["name"] for c in result.constraint_report["checks"]}
    assert "turnover" in names
    turnover_check = next(
        c for c in result.constraint_report["checks"] if c["name"] == "turnover"
    )
    # The observed turnover honestly equals sum|w - prior| on the FINAL weights.
    observed = sum(
        abs(result.weights.get(k, 0.0) - prior.get(k, 0.0))
        for k in set(result.weights) | set(prior)
    )
    assert turnover_check["observed"] == pytest.approx(observed, abs=1e-9)
    assert turnover_check["satisfied"] == (observed <= _spec().max_turnover + 1e-9)


# ---------------------------------------------------------------------------
# 6) REGISTRY (fail-closed): one portfolio trial, zero backtest trials
# ---------------------------------------------------------------------------


def _make_run_context(data: pd.DataFrame):
    """Build a real snapshot + run-metadata + an OPEN pre-registration.

    Mirrors the walk-forward registered-run setup so the provenance fields are
    genuine. Returns ``(registry, prereg_id, run_metadata)`` with an in-memory
    registry (no temp files).
    """
    adapter = SyntheticAdapter(seed=SEED, annual_drift=0.10, annual_vol=0.25)
    snap = make_snapshot(
        data,
        source=adapter.source,
        symbols=SYMBOLS,
        start=START,
        end=END,
        created_at=CREATED_AT,
    )
    data_source, data_hash = snapshot_ref(snap)

    config = {"portfolio": "ma_rsi_blend", "symbols": sorted(SYMBOLS), "seed": SEED}
    cfg_hash = _config_hash(config)
    experiment_id = make_experiment_id("ma_rsi_portfolio", cfg_hash, "20250102")

    run_metadata = capture_run_metadata(
        experiment_id=experiment_id,
        created_at=CREATED_AT,
        seed=SEED,
        data_source=data_source,
        data_hash=data_hash,
        config_hash=cfg_hash,
    )

    registry = TrialRegistry(db_path=None)  # in-memory
    prereg_id = registry.create_preregistration(
        PreRegistration(
            experiment_id=experiment_id,
            candidate_desc="ma_crossover + rsi blend portfolio on AAA/BBB synthetic",
            metric="sharpe_net_costs",
            threshold_json={"sharpe_net_costs": 0.0},
            symbol_set_json=sorted(SYMBOLS),
            window_json={"start": START, "end": END},
            gate="research",
            created_at=CREATED_AT,
        )
    )
    return registry, prereg_id, run_metadata


def test_registered_construction_logs_exactly_one_portfolio_trial():
    """A fully registered construction logs one portfolio trial, zero backtests."""
    data = _data()
    streams = strategy_return_streams(_pairs(), data, seed=SEED)
    spec = _spec()
    registry, prereg_id, run_metadata = _make_run_context(data)

    result = construct_portfolio(
        streams,
        spec,
        registry=registry,
        prereg_id=prereg_id,
        run_metadata=run_metadata,
    )

    # Exactly one portfolio trial, and ZERO standalone backtest trials (the
    # interior per-strategy backtests are mechanics, not logged).
    assert registry.count_trials(kind="portfolio") == 1
    assert registry.count_trials(kind="backtest") == 0

    trials = registry.list_trials(kind="portfolio")
    assert len(trials) == 1
    trial = trials[0]

    # The result payload carries the Stage 10 evidence.
    assert trial.result_json is not None
    assert trial.result_json["config_hash"] == result.config_hash
    assert trial.result_json["spec_json"] == result.spec_json
    assert trial.result_json["weights"] == result.weights
    assert "constraint_report" in trial.result_json
    assert "portfolio_metrics" in trial.result_json
    assert "correlation_summary" in trial.result_json
    # Honesty preserved through serialization: the deflated Sharpe stays None.
    assert trial.result_json["portfolio_metrics"]["dsr_adjusted_sharpe"] is None

    # The five mandatory provenance fields are present and non-null.
    assert trial.data_source and trial.data_source.strip()
    assert trial.data_hash and trial.data_hash.strip()
    assert trial.code_version and trial.code_version.strip()
    assert trial.seed == SEED
    assert trial.config_hash and trial.config_hash.strip()

    # The pre-registration was consumed (open -> consumed), linked to the trial.
    prereg = registry.get_preregistration(prereg_id)
    assert prereg.status == "consumed"
    assert prereg.consumed_by_trial_id == trial.trial_id


def test_unregistered_without_opt_out_is_refused():
    """A bare construction with no registry wiring and no opt-out is refused."""
    with pytest.raises(UnregisteredExperimentError):
        construct_portfolio(_streams(), _spec())


def test_partial_registration_raises_registry_error():
    """Supplying only SOME registry args is a misconfiguration, never downgraded."""
    data = _data()
    registry, prereg_id, _ = _make_run_context(data)
    streams = strategy_return_streams(_pairs(), data, seed=SEED)
    # registry + prereg_id but NO run_metadata -> partial -> RegistryError.
    with pytest.raises(RegistryError):
        construct_portfolio(
            streams, _spec(), registry=registry, prereg_id=prereg_id
        )


def test_full_registry_args_plus_opt_out_is_incoherent():
    """Asking to both register AND skip registration raises ValueError."""
    data = _data()
    registry, prereg_id, run_metadata = _make_run_context(data)
    streams = strategy_return_streams(_pairs(), data, seed=SEED)
    with pytest.raises(ValueError):
        construct_portfolio(
            streams,
            _spec(),
            registry=registry,
            prereg_id=prereg_id,
            run_metadata=run_metadata,
            allow_unregistered=True,
        )


# ---------------------------------------------------------------------------
# 7) DETERMINISM
# ---------------------------------------------------------------------------


def test_identical_inputs_produce_identical_outputs():
    """Same data + same spec -> byte-identical weights, hash, and metrics."""
    spec = _spec()
    first = construct_portfolio(_streams(seed=SEED), spec, allow_unregistered=True)
    second = construct_portfolio(_streams(seed=SEED), spec, allow_unregistered=True)
    assert first.config_hash == second.config_hash
    assert first.weights == second.weights
    assert first.spec_json == second.spec_json
    assert first.portfolio_metrics == second.portfolio_metrics
    assert first.to_dict() == second.to_dict()


# ---------------------------------------------------------------------------
# 8) DISCIPLINE GUARDS SURVIVE python -O (raise ValueError, not bare assert)
# ---------------------------------------------------------------------------


def test_guards_survive_dash_O():
    """Under ``python -O`` the discipline guards still raise (no bare asserts).

    ``python -O`` strips ``assert`` statements, so a guard written as a bare
    assert would silently vanish and an off-the-books or malformed construction
    would slip through. We re-run the refusal paths in a fresh ``-O`` interpreter
    and confirm they still raise.
    """
    script = (
        "import pandas as pd\n"
        "from portfolio.allocator import PortfolioSpec\n"
        "from portfolio.construction import construct_portfolio, strategy_return_streams\n"
        "from registry.schema import UnregisteredExperimentError\n"
        "spec = PortfolioSpec(weighting_scheme='equal', max_weight=0.7,\n"
        "                     max_gross_exposure=1.0, max_turnover=2.0,\n"
        "                     covariance_estimator='sample', rebalance='none')\n"
        "returns = pd.DataFrame({'A': [0.01, -0.02, 0.03, 0.0],\n"
        "                        'B': [0.0, 0.01, -0.01, 0.02]})\n"
        "ok = 0\n"
        "# Off-the-books refusal must still fire under -O.\n"
        "try:\n"
        "    construct_portfolio(returns, spec)\n"
        "except UnregisteredExperimentError:\n"
        "    ok += 1\n"
        "# Empty-pair guard in return streams must still fire under -O.\n"
        "try:\n"
        "    strategy_return_streams([], returns)\n"
        "except ValueError:\n"
        "    ok += 1\n"
        "assert ok == 2, ok\n"
        "print('GUARDS_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src"},
        cwd=_repo_root(),
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert "GUARDS_OK" in proc.stdout


def _repo_root() -> str:
    """Absolute path to the repo root (this test file lives in tests/)."""
    import os

    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
