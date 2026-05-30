"""Tests for the deflated Sharpe ratio estimator (validation.deflated_sharpe).

Plain English: these tests prove the platform's primary "is the edge real?" check
actually punishes data mining. The load-bearing pair is the multiple-testing
flip: the SAME observed Sharpe that looks like a real edge after a single trial
gets DEMOTED to "not significant" once we account for thousands of trials having
been run - because trying enough things guarantees the luckiest one looks great by
chance. We also pin that the luck bar rises with the number of trials, that fat
tails and negative skew make a given Sharpe count for less, that the
non-annualized units contract round-trips, that every discipline guard RAISES (and
keeps raising under ``python -O``, which strips bare asserts), and that the result
object is deterministic and JSON-safe.

Numbers below were verified offline against the actual formula, not reverse-fit to
force a pass.

Run via:
    cd <repo> && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_deflated_sharpe.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest

from validation.deflated_sharpe import (
    DEFAULT_DSR_THRESHOLD,
    NOT_SIGNIFICANT,
    POSITIVE_AFTER_DEFLATION,
    DeflatedSharpeResult,
    annualize_sharpe,
    deannualize_sharpe,
    deflated_sharpe_ratio,
    expected_max_sharpe,
)

# A long daily track record (5 years) and a per-observation Sharpe corresponding
# to a strong annual Sharpe of 2.0. These are the shared scenario knobs.
_PPY = 252
_N_OBS = _PPY * 5  # 1260 daily observations
_STRONG_ANNUAL = 2.0
_STRONG_PER_OBS = _STRONG_ANNUAL / math.sqrt(_PPY)  # ~0.126
_SHARPE_VAR = 0.5


# ---------------------------------------------------------------------------
# (a) SR0 strictly increases with n_trials
# ---------------------------------------------------------------------------


def test_sr0_strictly_increases_with_n_trials():
    """The luck bar rises as more trials are tried (5 < 50 < 5000)."""
    sr0_5 = expected_max_sharpe(5, _SHARPE_VAR)
    sr0_50 = expected_max_sharpe(50, _SHARPE_VAR)
    sr0_5000 = expected_max_sharpe(5000, _SHARPE_VAR)
    assert sr0_5 < sr0_50 < sr0_5000
    # And all are positive once there is more than one trial.
    assert sr0_5 > 0.0


def test_sr0_single_trial_collapses_to_zero():
    """With exactly one trial there is no multiple-testing inflation: SR0 == 0."""
    assert expected_max_sharpe(1, _SHARPE_VAR) == 0.0
    # The bar with one trial is strictly below the bar with two.
    assert expected_max_sharpe(1, _SHARPE_VAR) < expected_max_sharpe(2, _SHARPE_VAR)


def test_sr0_scales_with_sharpe_variance():
    """More spread among the trial Sharpes raises the luck bar (monotone in var)."""
    assert expected_max_sharpe(100, 0.1) < expected_max_sharpe(100, 1.0)
    # Zero variance collapses the bar to exactly 0 (no dispersion, no luck inflation).
    assert expected_max_sharpe(100, 0.0) == 0.0


# ---------------------------------------------------------------------------
# (b)+(c) The multiple-testing flip: same Sharpe, different verdict
# ---------------------------------------------------------------------------


def test_strong_sharpe_single_trial_is_significant():
    """A strong per-obs Sharpe over a long sample with one trial clears the bar."""
    result = deflated_sharpe_ratio(
        _STRONG_PER_OBS,
        n_trials=1,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
    )
    assert result.dsr is not None
    assert result.dsr >= DEFAULT_DSR_THRESHOLD
    assert result.verdict == POSITIVE_AFTER_DEFLATION
    assert result.sr0 == 0.0  # single trial -> no luck inflation


def test_same_sharpe_collapses_after_many_trials():
    """The SAME observed Sharpe after thousands of trials drops below the bar."""
    single = deflated_sharpe_ratio(
        _STRONG_PER_OBS,
        n_trials=1,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
    )
    many = deflated_sharpe_ratio(
        _STRONG_PER_OBS,
        n_trials=5000,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
    )
    # The multiple-testing penalty bites: the luck bar rose and the DSR collapsed.
    assert many.sr0 > single.sr0
    assert many.dsr is not None
    assert many.dsr < single.dsr
    assert many.dsr < DEFAULT_DSR_THRESHOLD
    assert many.verdict == NOT_SIGNIFICANT
    assert single.verdict == POSITIVE_AFTER_DEFLATION


def test_dsr_monotonically_decreases_with_more_trials():
    """DSR falls (or holds) as trials grow: 1 >= 50 >= 5000 for a fixed Sharpe."""
    dsrs = []
    for n in (1, 50, 5000):
        r = deflated_sharpe_ratio(
            _STRONG_PER_OBS,
            n_trials=n,
            sharpe_variance=_SHARPE_VAR,
            n_observations=_N_OBS,
        )
        dsrs.append(r.dsr)
    assert dsrs[0] >= dsrs[1] >= dsrs[2]


# ---------------------------------------------------------------------------
# (d) Fat tails / negative skew lower the DSR
# ---------------------------------------------------------------------------


def test_fat_tails_lower_dsr_vs_gaussian():
    """Negative skew and excess kurtosis make the same Sharpe count for less."""
    gaussian = deflated_sharpe_ratio(
        _STRONG_PER_OBS,
        n_trials=1,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
        skew=0.0,
        kurtosis=3.0,
    )
    fat = deflated_sharpe_ratio(
        _STRONG_PER_OBS,
        n_trials=1,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
        skew=-1.0,
        kurtosis=10.0,
    )
    assert gaussian.dsr is not None and fat.dsr is not None
    assert fat.dsr < gaussian.dsr


def test_degenerate_denominator_is_no_go_not_a_pass():
    """An impossible skew/kurtosis combo yields dsr=None and the rejecting verdict."""
    # skew=5, kurtosis=1, obs=2 -> denom_inside = 1 - 10 + 0 = -9 (< 0).
    result = deflated_sharpe_ratio(
        2.0,
        n_trials=1,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
        skew=5.0,
        kurtosis=1.0,
    )
    assert result.dsr is None
    assert result.verdict == NOT_SIGNIFICANT
    assert "not computable" in result.reason.lower()


# ---------------------------------------------------------------------------
# (e) Units contract: de-annualize round-trip and realistic annual Sharpe
# ---------------------------------------------------------------------------


def test_deannualize_roundtrip():
    """Stripping and re-applying annualization recovers the original Sharpe."""
    annual = 1.3
    per_obs = deannualize_sharpe(annual, _PPY)
    assert annualize_sharpe(per_obs, _PPY) == pytest.approx(annual, rel=1e-12)


def test_realistic_annual_sharpe_deannualizes_correctly():
    """A realistic annual Sharpe ~1.0 over ~5 years maps to the expected per-obs."""
    per_obs = deannualize_sharpe(1.0, _PPY)
    # 1.0 / sqrt(252) ~ 0.0630.
    assert per_obs == pytest.approx(1.0 / math.sqrt(252), rel=1e-12)
    # Fed through the estimator (single trial) it is significant over a 5y sample.
    result = deflated_sharpe_ratio(
        per_obs,
        n_trials=1,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
    )
    assert result.dsr is not None and result.dsr >= DEFAULT_DSR_THRESHOLD


def test_passing_annualized_sharpe_by_mistake_inflates_result():
    """Documents the units trap: an annualized Sharpe is a different (larger) input.

    Plain English: this is not a feature, it is a guardrail-by-test. If a caller
    forgets to de-annualize and passes the big annual number, the luck bar it has
    to clear is the SAME but the standardized distance is far larger - proving the
    units matter and that de-annualizing is mandatory, not cosmetic.
    """
    per_obs = deannualize_sharpe(_STRONG_ANNUAL, _PPY)
    correct = deflated_sharpe_ratio(
        per_obs, n_trials=5000, sharpe_variance=_SHARPE_VAR, n_observations=_N_OBS
    )
    wrong = deflated_sharpe_ratio(
        _STRONG_ANNUAL, n_trials=5000, sharpe_variance=_SHARPE_VAR, n_observations=_N_OBS
    )
    # Same luck bar, but the mis-scaled input clears it spuriously.
    assert correct.sr0 == wrong.sr0
    assert wrong.dsr > correct.dsr


# ---------------------------------------------------------------------------
# (f) Guards raise, and survive python -O
# ---------------------------------------------------------------------------


def test_expected_max_sharpe_rejects_n_trials_below_one():
    with pytest.raises(ValueError):
        expected_max_sharpe(0, _SHARPE_VAR)


def test_expected_max_sharpe_rejects_bool_n_trials():
    with pytest.raises(ValueError):
        expected_max_sharpe(True, _SHARPE_VAR)


def test_expected_max_sharpe_rejects_negative_variance():
    with pytest.raises(ValueError):
        expected_max_sharpe(10, -0.1)


def test_expected_max_sharpe_rejects_nonfinite_variance():
    with pytest.raises(ValueError):
        expected_max_sharpe(10, float("inf"))


def test_dsr_rejects_n_observations_below_two():
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(
            0.1, n_trials=10, sharpe_variance=_SHARPE_VAR, n_observations=1
        )


def test_dsr_rejects_bool_n_observations():
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(
            0.1, n_trials=10, sharpe_variance=_SHARPE_VAR, n_observations=True
        )


def test_dsr_rejects_nonfinite_observed_sharpe():
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(
            float("nan"),
            n_trials=10,
            sharpe_variance=_SHARPE_VAR,
            n_observations=_N_OBS,
        )


def test_dsr_rejects_nonfinite_kurtosis():
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(
            0.1,
            n_trials=10,
            sharpe_variance=_SHARPE_VAR,
            n_observations=_N_OBS,
            kurtosis=float("inf"),
        )


def test_dsr_rejects_out_of_range_threshold():
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(
            0.1,
            n_trials=10,
            sharpe_variance=_SHARPE_VAR,
            n_observations=_N_OBS,
            threshold=1.5,
        )


def test_guards_survive_python_dash_O():
    """The same guards must STILL raise under ``python -O`` (asserts stripped).

    This runs a fresh optimized interpreter and asserts each guard raises
    ValueError - proving none of them is a bare ``assert`` that vanishes under -O.
    """
    script = (
        "import sys\n"
        "from validation.deflated_sharpe import expected_max_sharpe, deflated_sharpe_ratio\n"
        "def must_raise(fn):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        return\n"
        "    raise SystemExit('guard did not raise under -O')\n"
        "must_raise(lambda: expected_max_sharpe(0, 0.5))\n"
        "must_raise(lambda: expected_max_sharpe(True, 0.5))\n"
        "must_raise(lambda: expected_max_sharpe(10, -0.1))\n"
        "must_raise(lambda: deflated_sharpe_ratio(0.1, n_trials=10, sharpe_variance=0.5, n_observations=1))\n"
        "must_raise(lambda: deflated_sharpe_ratio(float('nan'), n_trials=10, sharpe_variance=0.5, n_observations=100))\n"
        "print('ok')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src"},
        cwd=_repo_root(),
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert proc.stdout.strip() == "ok"


def _repo_root() -> str:
    """Absolute path to the repo root (two levels up from this test file)."""
    import os

    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# (g) Determinism + JSON-safe to_dict
# ---------------------------------------------------------------------------


def test_determinism_identical_inputs_identical_output():
    """Identical inputs produce byte-identical result dicts (deterministic math)."""
    kwargs = dict(
        n_trials=37, sharpe_variance=_SHARPE_VAR, n_observations=_N_OBS, skew=-0.3
    )
    a = deflated_sharpe_ratio(_STRONG_PER_OBS, **kwargs)
    b = deflated_sharpe_ratio(_STRONG_PER_OBS, **kwargs)
    assert a == b
    assert a.to_dict() == b.to_dict()


def test_to_dict_is_json_safe():
    """The result dict round-trips through json.dumps/loads unchanged."""
    result = deflated_sharpe_ratio(
        _STRONG_PER_OBS,
        n_trials=100,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
        skew=-0.2,
        kurtosis=5.0,
    )
    d = result.to_dict()
    encoded = json.dumps(d)
    decoded = json.loads(encoded)
    assert decoded == d
    # Every value is a JSON primitive (no numpy scalars).
    for value in d.values():
        assert value is None or isinstance(value, (int, float, str, bool))


def test_to_dict_none_dsr_is_json_null():
    """A non-computable DSR serializes as JSON null, not a fabricated number."""
    result = deflated_sharpe_ratio(
        2.0,
        n_trials=1,
        sharpe_variance=_SHARPE_VAR,
        n_observations=_N_OBS,
        skew=5.0,
        kurtosis=1.0,
    )
    d = result.to_dict()
    assert d["dsr"] is None
    assert json.loads(json.dumps(d))["dsr"] is None


def test_sr0_override_is_used_and_variance_ignored():
    """An explicit sr0 override is used verbatim; sharpe_variance is then irrelevant."""
    # With sr0 forced very high, even a strong Sharpe fails to clear the bar.
    high_bar = deflated_sharpe_ratio(
        _STRONG_PER_OBS,
        n_trials=1,
        sharpe_variance=999.0,  # would be a huge bar, but sr0 override wins
        n_observations=_N_OBS,
        sr0=5.0,
    )
    assert high_bar.sr0 == 5.0
    assert high_bar.dsr is not None and high_bar.dsr < DEFAULT_DSR_THRESHOLD
    assert high_bar.verdict == NOT_SIGNIFICANT


def test_result_is_frozen():
    """The result dataclass is immutable (frozen) - it cannot be mutated post-hoc."""
    result = deflated_sharpe_ratio(
        _STRONG_PER_OBS, n_trials=1, sharpe_variance=_SHARPE_VAR, n_observations=_N_OBS
    )
    assert isinstance(result, DeflatedSharpeResult)
    with pytest.raises(Exception):
        result.dsr = 0.0  # type: ignore[misc]
