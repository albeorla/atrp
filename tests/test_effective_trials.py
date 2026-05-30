"""Lock the correlation-aware effective-trials estimator (charter 4.5, Stage 9).

Plain English: this is the real "how many independent tries did we really take"
estimator. With no correlation evidence it must return the raw count (the harsh,
conservative default that never flatters a strategy). When given a stated average
correlation, a measured correlation matrix, or a lineage family tree, it must
shrink the count toward the true number of independent bets -- but never below 1
and never above the raw count. These tests fail if anyone breaks that honesty
contract, drops a RAISE guard (so it would vanish under ``python -O``), or makes
the estimate non-deterministic.

The lineage helper depends on a sibling module (Builder A's lineage-graph
analysis). If that piece is mid-build, those tests SKIP via importorskip rather
than ERROR -- matching the Stage 7/8 convention.
"""

import math

import pytest

from registry.effective_trials import (
    effective_trials_from_correlation,
    effective_trials_with_lineage,
    estimate_effective_trials,
)
from registry.schema import LineageEdge
from registry.trial_registry import TrialRegistry


# ---------------------------------------------------------------------------
# estimate_effective_trials: raw-count default (still-true invariants)
# ---------------------------------------------------------------------------


def test_returns_raw_count_from_int():
    assert estimate_effective_trials(10) == 10.0
    assert isinstance(estimate_effective_trials(10), float)


def test_returns_raw_count_from_collection():
    assert estimate_effective_trials(["t1", "t2", "t3"]) == 3.0
    assert estimate_effective_trials([]) == 0.0


def test_returns_raw_count_from_generic_iterable():
    # A generic (non-Sized) iterable is consumed for its length.
    assert estimate_effective_trials(iter(["a", "b", "c", "d"])) == 4.0


def test_none_haircut_is_raw_count():
    # No correlation evidence -> raw count (the conservative no-evidence default).
    assert estimate_effective_trials(20, correlation_haircut=None) == 20.0


def test_bool_is_rejected():
    with pytest.raises(TypeError):
        estimate_effective_trials(True)


# ---------------------------------------------------------------------------
# estimate_effective_trials: REAL haircut behavior (replaces "hook is ignored")
# ---------------------------------------------------------------------------


def test_haircut_formula_numeric():
    # N=20, rho=0.5 -> 20 / (1 + 19*0.5) = 20 / 10.5.
    result = estimate_effective_trials(20, correlation_haircut=0.5)
    assert result == pytest.approx(20.0 / 10.5)


def test_haircut_zero_is_raw_count():
    # rho=0 means uncorrelated -> the full raw count, exactly.
    assert estimate_effective_trials(20, correlation_haircut=0.0) == 20.0


def test_haircut_near_one_collapses_toward_one():
    # rho just below 1 means near-identical trials -> close to a single bet.
    result = estimate_effective_trials(50, correlation_haircut=0.999)
    assert 1.0 <= result < 1.1


def test_haircut_result_bounds_one_to_n():
    # For any valid rho the effective count stays within [1, N].
    n = 30
    for rho in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999):
        result = estimate_effective_trials(n, correlation_haircut=rho)
        assert 1.0 <= result <= float(n)


def test_haircut_single_trial_stays_one():
    # One trial is always one bet regardless of rho.
    assert estimate_effective_trials(1, correlation_haircut=0.9) == 1.0


def test_haircut_rho_at_one_raises():
    with pytest.raises(ValueError):
        estimate_effective_trials(10, correlation_haircut=1.0)


def test_haircut_rho_above_one_raises():
    with pytest.raises(ValueError):
        estimate_effective_trials(10, correlation_haircut=1.5)


def test_haircut_rho_negative_raises():
    with pytest.raises(ValueError):
        estimate_effective_trials(10, correlation_haircut=-0.01)


def test_haircut_rho_non_finite_raises():
    with pytest.raises(ValueError):
        estimate_effective_trials(10, correlation_haircut=float("nan"))
    with pytest.raises(ValueError):
        estimate_effective_trials(10, correlation_haircut=float("inf"))


def test_haircut_rho_bool_rejected():
    with pytest.raises(TypeError):
        estimate_effective_trials(10, correlation_haircut=True)


def test_haircut_is_deterministic():
    # Identical inputs -> identical outputs.
    a = estimate_effective_trials(17, correlation_haircut=0.42)
    b = estimate_effective_trials(17, correlation_haircut=0.42)
    assert a == b


# ---------------------------------------------------------------------------
# effective_trials_from_correlation: eigenvalue participation ratio
# ---------------------------------------------------------------------------


def test_correlation_identity_is_full_count():
    # k orthogonal (uncorrelated) trials -> N_eff = k.
    np = pytest.importorskip("numpy")
    for k in (1, 2, 5, 8):
        r = np.eye(k)
        assert effective_trials_from_correlation(r) == pytest.approx(float(k))


def test_correlation_all_ones_is_one():
    # k perfectly correlated (identical) trials -> N_eff ~ 1.
    np = pytest.importorskip("numpy")
    for k in (2, 4, 7):
        r = np.ones((k, k))
        assert effective_trials_from_correlation(r) == pytest.approx(1.0, abs=1e-9)


def test_correlation_block_of_two_identical():
    # Two identical trials (a 2-block of all-ones, eigenvalues 2 and 0) plus
    # (k-2) independent ones (eigenvalues all 1). For k=5 the participation
    # ratio is (sum)^2 / sum(sq) = (2+0+1+1+1)^2 / (4+0+1+1+1) = 25/7 ~ 3.571,
    # i.e. it is BELOW k-1=4: the participation ratio weights the duplicated
    # pair more heavily than a naive "merge two into one" count would.
    np = pytest.importorskip("numpy")
    k = 5
    r = np.eye(k)
    r[0, 1] = r[1, 0] = 1.0  # trials 0 and 1 are perfectly correlated.
    result = effective_trials_from_correlation(r)
    assert result == pytest.approx(25.0 / 7.0)
    # Sanity: strictly fewer independent bets than the raw count, but more than
    # one (only one pair is duplicated).
    assert 1.0 < result < float(k)


def test_correlation_result_bounds():
    # A partially-correlated matrix lands strictly between 1 and k.
    np = pytest.importorskip("numpy")
    k = 4
    rho = 0.3
    r = np.full((k, k), rho)
    np.fill_diagonal(r, 1.0)
    result = effective_trials_from_correlation(r)
    assert 1.0 <= result <= float(k)
    assert result > 1.0  # not perfectly correlated
    assert result < float(k)  # not orthogonal


def test_correlation_clamps_tiny_negative_eigenvalue_noise():
    # All-ones matrix has a zero eigenvalue that float math can render as a tiny
    # negative; the estimator must clamp it and still return ~1, never NaN/blowup.
    np = pytest.importorskip("numpy")
    r = np.ones((6, 6))
    result = effective_trials_from_correlation(r)
    assert math.isfinite(result)
    assert result == pytest.approx(1.0, abs=1e-9)


def test_correlation_is_deterministic():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    base = rng.standard_normal((5, 5))
    r = base @ base.T
    d = np.sqrt(np.diag(r))
    r = r / np.outer(d, d)  # normalize to a correlation matrix
    a = effective_trials_from_correlation(r)
    b = effective_trials_from_correlation(r)
    assert a == b


def test_correlation_non_square_raises():
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError):
        effective_trials_from_correlation(np.ones((2, 3)))


def test_correlation_non_2d_raises():
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError):
        effective_trials_from_correlation(np.ones(4))


def test_correlation_empty_raises():
    np = pytest.importorskip("numpy")
    with pytest.raises(ValueError):
        effective_trials_from_correlation(np.empty((0, 0)))


def test_correlation_non_finite_raises():
    np = pytest.importorskip("numpy")
    r = np.eye(3)
    r[0, 0] = np.inf
    with pytest.raises(ValueError):
        effective_trials_from_correlation(r)


# ---------------------------------------------------------------------------
# effective_trials_with_lineage: per-family correlation summed over families
# ---------------------------------------------------------------------------


def _registry_with_family():
    """In-memory registry where strat_a -> strat_b -> strat_c form one family."""
    registry = TrialRegistry(db_path=None)
    from registry.lineage_graph import append_lineage_edge

    append_lineage_edge(
        registry,
        LineageEdge(
            parent_strategy="strat_a",
            child_strategy="strat_b",
            reason="tweak entry threshold",
            motivation="theory",
        ),
    )
    append_lineage_edge(
        registry,
        LineageEdge(
            parent_strategy="strat_b",
            child_strategy="strat_c",
            reason="tweak exit threshold",
            motivation="theory",
        ),
    )
    return registry


def test_lineage_none_correlation_is_raw_count():
    # Conservative default: no within-family discount without a stated rho.
    pytest.importorskip("registry.lineage_graph")
    registry = TrialRegistry(db_path=None)
    names = ["s1", "s2", "s3", "s4"]
    assert effective_trials_with_lineage(
        registry, names, within_family_correlation=None
    ) == 4.0


def test_lineage_family_discounted_with_rho():
    # Three strategies in one family with rho=0.5 collapse via 3/(1+2*0.5)=1.5;
    # an unrelated fourth strategy stays its own bet -> 1.5 + 1.0 = 2.5.
    pytest.importorskip("registry.lineage_graph")
    registry = _registry_with_family()
    names = ["strat_a", "strat_b", "strat_c", "loner"]
    result = effective_trials_with_lineage(
        registry, names, within_family_correlation=0.5
    )
    assert result == pytest.approx(1.5 + 1.0)


def test_lineage_independent_names_unaffected():
    # All names in no edge -> each is its own family -> raw count even with rho.
    pytest.importorskip("registry.lineage_graph")
    registry = TrialRegistry(db_path=None)
    names = ["x", "y", "z"]
    result = effective_trials_with_lineage(
        registry, names, within_family_correlation=0.9
    )
    assert result == pytest.approx(3.0)


def test_lineage_bounds_one_to_n():
    pytest.importorskip("registry.lineage_graph")
    registry = _registry_with_family()
    names = ["strat_a", "strat_b", "strat_c"]
    for rho in (0.0, 0.25, 0.5, 0.9, 0.999):
        result = effective_trials_with_lineage(
            registry, names, within_family_correlation=rho
        )
        assert 1.0 <= result <= float(len(names))


def test_lineage_empty_is_zero():
    pytest.importorskip("registry.lineage_graph")
    registry = TrialRegistry(db_path=None)
    assert effective_trials_with_lineage(
        registry, [], within_family_correlation=0.5
    ) == 0.0


def test_lineage_rho_guards_raise():
    pytest.importorskip("registry.lineage_graph")
    registry = _registry_with_family()
    names = ["strat_a", "strat_b"]
    with pytest.raises(ValueError):
        effective_trials_with_lineage(registry, names, within_family_correlation=1.0)
    with pytest.raises(ValueError):
        effective_trials_with_lineage(registry, names, within_family_correlation=-0.1)
    with pytest.raises(ValueError):
        effective_trials_with_lineage(
            registry, names, within_family_correlation=float("nan")
        )
    with pytest.raises(TypeError):
        effective_trials_with_lineage(
            registry, names, within_family_correlation=True
        )


def test_lineage_is_deterministic():
    pytest.importorskip("registry.lineage_graph")
    registry = _registry_with_family()
    names = ["strat_a", "strat_b", "strat_c", "loner"]
    a = effective_trials_with_lineage(registry, names, within_family_correlation=0.4)
    b = effective_trials_with_lineage(registry, names, within_family_correlation=0.4)
    assert a == b
