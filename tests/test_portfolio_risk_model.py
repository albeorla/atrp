"""Tests for the portfolio risk model (how strategies' returns move together).

These prove the covariance/correlation contract that Builder B's allocator and
Builder C's construction depend on: uncorrelated streams read as ~0 correlation,
identical streams as ~1, a hand-computable 2x2 case matches to tolerance, the
matrices are symmetric with a unit correlation diagonal, annualization scales
covariance by ``periods_per_year`` and volatility by its square root, diagonal
shrinkage pulls off-diagonals toward 0 while keeping the matrix positive
semidefinite, both a DataFrame and a dict of Series are accepted, every guard
RAISES ``ValueError`` (and survives ``python -O``), ``to_dict`` is JSON safe, and
identical inputs give identical outputs.

Offline and deterministic: synthetic returns come from ``numpy.random.default_rng``
with a fixed seed or from hand-built arrays. No network, no scipy.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from portfolio.risk_model import RiskModel, estimate_risk_model


def _frame(arrays: dict[str, np.ndarray]) -> pd.DataFrame:
    """Build a DataFrame of return columns from name -> array."""
    return pd.DataFrame(arrays)


def test_uncorrelated_streams_near_zero_off_diagonal():
    """Two independent random return streams read as ~0 correlation off-diagonal."""
    rng = np.random.default_rng(7)
    n = 4000
    a = rng.normal(0.0, 0.01, n)
    b = rng.normal(0.0, 0.02, n)
    rm = estimate_risk_model(_frame({"a": a, "b": b}))
    corr = rm.corr_matrix()
    assert abs(corr[0, 1]) < 0.05


def test_identical_streams_correlation_one():
    """Two identical return streams have correlation ~1 off-diagonal."""
    rng = np.random.default_rng(11)
    a = rng.normal(0.001, 0.01, 500)
    rm = estimate_risk_model(_frame({"a": a, "b": a.copy()}))
    corr = rm.corr_matrix()
    assert corr[0, 1] == pytest.approx(1.0, abs=1e-9)


def test_anticorrelated_streams_correlation_minus_one():
    """A stream and its negation read as correlation ~ -1."""
    rng = np.random.default_rng(13)
    a = rng.normal(0.0, 0.01, 500)
    rm = estimate_risk_model(_frame({"a": a, "b": -a}))
    corr = rm.corr_matrix()
    assert corr[0, 1] == pytest.approx(-1.0, abs=1e-9)


def test_known_2x2_case_matches_hand_computation():
    """A hand-built 2x2 case matches the sample covariance and correlation.

    Series x = [1, 2, 3, 4] (per-period units), y = [2, 4, 6, 8] = 2x.
    Mean x = 2.5, mean y = 5.0. With ddof=1 (divide by n-1 = 3):
      var(x)   = (2.25 + 0.25 + 0.25 + 2.25)/3 = 5/3
      var(y)   = 4 * var(x) = 20/3
      cov(x,y) = 2 * var(x) = 10/3
      corr(x,y)= cov / (sqrt(var x) * sqrt(var y)) = 1.0 exactly (y is a positive
                 linear transform of x).
    With periods_per_year = 1 the annualized covariance equals the per-period one.
    """
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = 2.0 * x
    rm = estimate_risk_model(_frame({"x": x, "y": y}), periods_per_year=1)
    cov = rm.cov_matrix()
    assert cov[0, 0] == pytest.approx(5.0 / 3.0)
    assert cov[1, 1] == pytest.approx(20.0 / 3.0)
    assert cov[0, 1] == pytest.approx(10.0 / 3.0)
    assert cov[1, 0] == pytest.approx(10.0 / 3.0)
    corr = rm.corr_matrix()
    assert corr[0, 1] == pytest.approx(1.0, abs=1e-12)
    # Per-period volatilities annualized by sqrt(1) == themselves.
    vols = rm.vol_vector()
    assert vols[0] == pytest.approx(np.sqrt(5.0 / 3.0))
    assert vols[1] == pytest.approx(np.sqrt(20.0 / 3.0))


def test_correlation_diagonal_is_exactly_one_and_matrices_symmetric():
    """Correlation diagonal is exactly 1 and both matrices are symmetric."""
    rng = np.random.default_rng(21)
    data = {name: rng.normal(0.0, scale, 300) for name, scale in
            (("a", 0.01), ("b", 0.02), ("c", 0.015))}
    # Inject some real co-movement so the off-diagonals are non-trivial.
    data["b"] = data["b"] + 0.5 * data["a"]
    rm = estimate_risk_model(_frame(data))
    corr = rm.corr_matrix()
    cov = rm.cov_matrix()
    assert np.allclose(np.diag(corr), 1.0, atol=0.0)
    assert np.array_equal(corr, corr.T)
    assert np.array_equal(cov, cov.T)


def test_annualization_scales_covariance_and_volatility():
    """Covariance scales by periods_per_year; volatility by its square root."""
    rng = np.random.default_rng(31)
    data = {"a": rng.normal(0.0, 0.01, 400), "b": rng.normal(0.0, 0.02, 400)}
    frame = _frame(data)
    base = estimate_risk_model(frame, periods_per_year=1)
    annual = estimate_risk_model(frame, periods_per_year=252)
    assert np.allclose(annual.cov_matrix(), base.cov_matrix() * 252.0)
    assert np.allclose(annual.vol_vector(), base.vol_vector() * np.sqrt(252.0))
    # Annualization must NOT change the correlation (the scale cancels in the
    # ratio), so the allocator sees the same co-movement shape at any cadence.
    assert np.allclose(annual.corr_matrix(), base.corr_matrix())


def test_shrinkage_pulls_off_diagonals_toward_zero():
    """Higher shrinkage moves off-diagonal covariance/correlation toward zero."""
    rng = np.random.default_rng(41)
    a = rng.normal(0.0, 0.01, 300)
    b = 0.7 * a + rng.normal(0.0, 0.01, 300)  # genuinely correlated with a
    frame = _frame({"a": a, "b": b})
    none = estimate_risk_model(frame, shrinkage=0.0)
    half = estimate_risk_model(frame, shrinkage=0.5)
    full = estimate_risk_model(frame, shrinkage=1.0)
    off_none = abs(none.cov_matrix()[0, 1])
    off_half = abs(half.cov_matrix()[0, 1])
    off_full = abs(full.cov_matrix()[0, 1])
    assert off_half < off_none
    assert off_full == pytest.approx(0.0, abs=1e-18)
    # Full shrinkage zeroes the off-diagonal correlation; diagonal stays 1.
    assert full.corr_matrix()[0, 1] == pytest.approx(0.0, abs=1e-12)
    # Diagonal variances are PRESERVED under any shrinkage (only off-diagonals move).
    assert np.allclose(np.diag(none.cov_matrix()), np.diag(full.cov_matrix()))


def test_shrinkage_keeps_covariance_psd():
    """Shrunk covariance stays positive semidefinite (all eigenvalues >= -tiny)."""
    rng = np.random.default_rng(43)
    # Fewer observations than strategies makes the raw sample rank-deficient; the
    # shrinkage regularizer is exactly what keeps it well-behaved.
    n_obs, n_strat = 6, 5
    data = {f"s{i}": rng.normal(0.0, 0.01, n_obs) for i in range(n_strat)}
    frame = _frame(data)
    for s in (0.0, 0.1, 0.5, 0.9, 1.0):
        rm = estimate_risk_model(frame, shrinkage=s)
        eigvals = np.linalg.eigvalsh(rm.cov_matrix())
        assert eigvals.min() >= -1e-10, f"non-PSD at shrinkage={s}: min eig {eigvals.min()}"


def test_accepts_dict_of_series_equals_dataframe():
    """A dict of Series gives the same risk model as the equivalent DataFrame."""
    rng = np.random.default_rng(51)
    idx = pd.date_range("2020-01-01", periods=200, freq="D")
    a = pd.Series(rng.normal(0.0, 0.01, 200), index=idx)
    b = pd.Series(rng.normal(0.0, 0.02, 200), index=idx)
    from_dict = estimate_risk_model({"a": a, "b": b})
    from_frame = estimate_risk_model(pd.DataFrame({"a": a, "b": b}))
    assert from_dict.strategies == from_frame.strategies
    assert np.allclose(from_dict.cov_matrix(), from_frame.cov_matrix())
    assert np.allclose(from_dict.corr_matrix(), from_frame.corr_matrix())


def test_dict_of_series_aligns_on_common_index():
    """A dict of misaligned Series is aligned on the common rows before estimating."""
    a = pd.Series([0.01, 0.02, -0.01, 0.0], index=[0, 1, 2, 3])
    b = pd.Series([0.0, 0.01, 0.02, -0.02], index=[1, 2, 3, 4])  # overlaps 1,2,3
    rm = estimate_risk_model({"a": a, "b": b})
    # Only indexes 1, 2, 3 are common to both -> 3 aligned observations.
    assert rm.n_observations == 3


def test_single_strategy_is_allowed():
    """A one-strategy 'portfolio' yields a 1x1 covariance and unit correlation."""
    rng = np.random.default_rng(61)
    a = rng.normal(0.0, 0.01, 100)
    rm = estimate_risk_model(_frame({"a": a}))
    assert rm.strategies == ("a",)
    assert rm.cov_matrix().shape == (1, 1)
    assert rm.corr_matrix()[0, 0] == pytest.approx(1.0)
    assert rm.vol_vector()[0] > 0.0


def test_zero_variance_strategy_correlation_is_finite():
    """A flat (zero-variance) stream gets a finite correlation, never NaN."""
    flat = np.zeros(50)
    rng = np.random.default_rng(71)
    moving = rng.normal(0.0, 0.01, 50)
    rm = estimate_risk_model(_frame({"flat": flat, "moving": moving}))
    corr = rm.corr_matrix()
    assert np.all(np.isfinite(corr))
    assert corr[0, 0] == pytest.approx(1.0)
    # Undefined co-movement with a constant series is reported as 0, not NaN.
    assert corr[0, 1] == pytest.approx(0.0)
    assert rm.vol_vector()[0] == pytest.approx(0.0)


def test_guard_too_few_observations_raises():
    """Fewer than 2 aligned observations RAISES ValueError."""
    with pytest.raises(ValueError):
        estimate_risk_model(_frame({"a": np.array([0.01]), "b": np.array([0.02])}))


def test_guard_no_strategies_raises():
    """An empty input (no strategies) RAISES ValueError."""
    with pytest.raises(ValueError):
        estimate_risk_model(pd.DataFrame())
    with pytest.raises(ValueError):
        estimate_risk_model({})


def test_guard_non_finite_returns_raises():
    """A non-finite (inf) return entry RAISES ValueError."""
    bad = np.array([0.01, np.inf, -0.01, 0.0])
    good = np.array([0.0, 0.01, 0.02, -0.02])
    with pytest.raises(ValueError):
        estimate_risk_model(_frame({"a": bad, "b": good}))


def test_guard_shrinkage_out_of_range_raises():
    """Shrinkage outside [0, 1] RAISES ValueError on both ends."""
    rng = np.random.default_rng(81)
    frame = _frame({"a": rng.normal(0, 0.01, 50), "b": rng.normal(0, 0.01, 50)})
    with pytest.raises(ValueError):
        estimate_risk_model(frame, shrinkage=-0.01)
    with pytest.raises(ValueError):
        estimate_risk_model(frame, shrinkage=1.01)
    with pytest.raises(ValueError):
        estimate_risk_model(frame, shrinkage=float("nan"))


def test_guard_bad_periods_per_year_raises():
    """periods_per_year that is not an int >= 1 RAISES ValueError."""
    rng = np.random.default_rng(91)
    frame = _frame({"a": rng.normal(0, 0.01, 50), "b": rng.normal(0, 0.01, 50)})
    with pytest.raises(ValueError):
        estimate_risk_model(frame, periods_per_year=0)
    with pytest.raises(ValueError):
        estimate_risk_model(frame, periods_per_year=-5)
    with pytest.raises(ValueError):
        estimate_risk_model(frame, periods_per_year=252.0)  # float, not int
    with pytest.raises(ValueError):
        estimate_risk_model(frame, periods_per_year=True)  # bool masquerading as int


def test_guard_unsupported_input_type_raises():
    """A non-DataFrame, non-dict input RAISES ValueError."""
    with pytest.raises(ValueError):
        estimate_risk_model([[0.01, 0.02], [0.0, -0.01]])


def test_guards_survive_python_O():
    """Every guard still RAISES under ``python -O`` (asserts are stripped there).

    This is the load-bearing discipline check: a guard implemented as a bare
    ``assert`` would vanish under -O and the violation would pass silently. We run
    a real -O subprocess that exercises each guard and expects a ValueError each
    time.
    """
    script = (
        "import numpy as np, pandas as pd\n"
        "from portfolio.risk_model import estimate_risk_model\n"
        "good = pd.DataFrame({'a':[0.0,0.01,0.02],'b':[0.0,-0.01,0.02]})\n"
        "def must_raise(fn):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        return\n"
        "    raise SystemExit('guard did not raise under -O')\n"
        "must_raise(lambda: estimate_risk_model(pd.DataFrame({'a':[0.01],'b':[0.02]})))\n"
        "must_raise(lambda: estimate_risk_model(pd.DataFrame()))\n"
        "must_raise(lambda: estimate_risk_model({}))\n"
        "must_raise(lambda: estimate_risk_model(good, shrinkage=-0.1))\n"
        "must_raise(lambda: estimate_risk_model(good, shrinkage=2.0))\n"
        "must_raise(lambda: estimate_risk_model(good, periods_per_year=0))\n"
        "must_raise(lambda: estimate_risk_model(good, periods_per_year=2.5))\n"
        "must_raise(lambda: estimate_risk_model([[0.01,0.02]]))\n"
        "must_raise(lambda: estimate_risk_model(pd.DataFrame({'a':[0.0,float('inf'),0.01],'b':[0.0,0.01,0.02]})))\n"
        "print('ok')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
        cwd=_repo_root(),
    )
    assert proc.returncode == 0, f"-O guard run failed: {proc.stderr or proc.stdout}"
    assert "ok" in proc.stdout


def _repo_root() -> str:
    """Return the repo root (two levels up from this test file)."""
    import os
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_to_dict_is_json_safe():
    """``to_dict`` round-trips through json.dumps with only built-in types."""
    rng = np.random.default_rng(101)
    data = {"a": rng.normal(0, 0.01, 120), "b": rng.normal(0, 0.02, 120)}
    rm = estimate_risk_model(_frame(data), shrinkage=0.3, periods_per_year=252)
    d = rm.to_dict()
    text = json.dumps(d)  # raises TypeError if any numpy scalar leaked through
    restored = json.loads(text)
    assert restored["strategies"] == ["a", "b"]
    assert restored["periods_per_year"] == 252
    assert restored["shrinkage"] == pytest.approx(0.3)
    assert restored["n_observations"] == 120
    # Every matrix entry must be a built-in float, not a numpy scalar.
    for row in d["covariance"]:
        for x in row:
            assert type(x) is float
    for v in d["volatilities"]:
        assert type(v) is float


def test_result_is_frozen():
    """The RiskModel dataclass is immutable (frozen)."""
    rng = np.random.default_rng(103)
    rm = estimate_risk_model(_frame({"a": rng.normal(0, 0.01, 30), "b": rng.normal(0, 0.01, 30)}))
    assert isinstance(rm, RiskModel)
    with pytest.raises(Exception):
        rm.strategies = ("x",)  # type: ignore[misc]


def test_determinism_identical_inputs_identical_outputs():
    """Identical inputs produce byte-identical to_dict output (deterministic)."""
    rng = np.random.default_rng(202)
    data = {"a": rng.normal(0, 0.01, 250), "b": rng.normal(0, 0.02, 250),
            "c": rng.normal(0, 0.015, 250)}
    frame = _frame(data)
    one = estimate_risk_model(frame, shrinkage=0.2, periods_per_year=252)
    two = estimate_risk_model(frame.copy(), shrinkage=0.2, periods_per_year=252)
    assert json.dumps(one.to_dict(), sort_keys=True) == json.dumps(two.to_dict(), sort_keys=True)


def test_accessors_return_numpy_arrays():
    """The accessors return numpy arrays of the right shape and dtype."""
    rng = np.random.default_rng(303)
    rm = estimate_risk_model(_frame({"a": rng.normal(0, 0.01, 40),
                                     "b": rng.normal(0, 0.01, 40),
                                     "c": rng.normal(0, 0.01, 40)}))
    assert isinstance(rm.cov_matrix(), np.ndarray)
    assert rm.cov_matrix().shape == (3, 3)
    assert rm.corr_matrix().shape == (3, 3)
    assert rm.vol_vector().shape == (3,)
    assert rm.cov_matrix().dtype == np.float64
