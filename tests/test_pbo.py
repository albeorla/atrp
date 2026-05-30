"""Tests for the Probability of Backtest Overfitting estimator (validation.pbo).

Plain English: these tests prove the overfitting detector behaves the way the
platform needs to reject lucky-but-fragile parameter searches. The estimator takes
a table of how every configuration performed over time and asks: how often does the
configuration you would have picked on the tune-half turn out to be a below-median
performer on the judge-half? We prove four regimes and the discipline guards:

  1. Pure noise (no configuration has any real skill) -> the in-sample winner is a
     coin flip out-of-sample, so PBO sits near 0.5.

  2. An OVERFIT table: one configuration is engineered to look best in-sample by
     pure luck with ZERO out-of-sample persistence -> PBO is high (>= threshold),
     verdict OVERFIT - exactly the fragile winner this platform exists to reject.

  3. A GENUINELY persistent winner (the same configuration is best both halves) ->
     PBO is low (< threshold), verdict NOT_OVERFIT.

  4. PBO always lands in [0, 1]; n_rows_dropped is reported honestly when the
     timeline does not divide evenly; the run is deterministic; to_dict round-trips
     through JSON; and every guard RAISES a real ValueError (so it survives the
     dedicated ``python -O`` run that strips bare asserts).

Offline + deterministic: all data is generated from a fixed-seed numpy Generator,
so identical inputs produce identical PBO. No network, no wall-clock.

Run via:
    cd <repo> && PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_pbo.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from validation.pbo import (
    NOT_OVERFIT,
    OVERFIT,
    PBOResult,
    probability_of_backtest_overfitting,
)


# ---------------------------------------------------------------------------
# Fixtures: each regime is a hand-constructed (T, N) performance table.
# ---------------------------------------------------------------------------

def _noise_matrix(t_obs: int = 1280, n_configs: int = 20, seed: int = 7) -> np.ndarray:
    """Pure i.i.d. noise: no configuration has any persistent edge.

    Every column is independent zero-mean Gaussian per-period returns, so whichever
    column looks best on one stretch of time is essentially random on another. The
    in-sample winner should land above or below the out-of-sample median about
    equally often, driving PBO toward 0.5.
    """
    rng = np.random.default_rng(seed)
    return rng.standard_normal((t_obs, n_configs))


def _overfit_matrix(t_obs: int = 1280, n_configs: int = 20, seed: int = 11) -> np.ndarray:
    """An overfit table: one column wins in-sample by LUCK, with no persistence.

    The base table is pure noise. We then split the timeline into many small
    segments and, in each segment, give a DIFFERENT randomly chosen column a large
    transient boost. Because the lucky column rotates segment to segment, whoever
    looks best on a given tune-half almost never stays best on the judge-half - the
    hallmark of selection overfitting. PBO should be high.
    """
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((t_obs, n_configs))
    # Many short segments; a fresh random column gets the boost in each, so the
    # in-sample winner is segment-specific luck that does not carry over.
    n_segments = 64
    seg_len = t_obs // n_segments
    boost = 6.0
    for s in range(n_segments):
        lucky = int(rng.integers(0, n_configs))
        start = s * seg_len
        end = start + seg_len
        matrix[start:end, lucky] += boost
    return matrix


def _persistent_matrix(t_obs: int = 1280, n_configs: int = 20, seed: int = 13) -> np.ndarray:
    """A genuinely skilled winner: one column is best in EVERY stretch of time.

    The base table is noise; column 0 gets a steady positive mean added across the
    WHOLE timeline. No matter how you split tune/judge, column 0 is the in-sample
    winner and remains a top out-of-sample performer, so PBO should be low.
    """
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((t_obs, n_configs))
    matrix[:, 0] += 0.8  # persistent edge across all periods
    return matrix


# ---------------------------------------------------------------------------
# 1. Pure noise -> PBO near 0.5.
# ---------------------------------------------------------------------------

def test_iid_noise_pbo_near_half():
    """No persistent skill -> the in-sample winner is a coin flip out-of-sample."""
    result = probability_of_backtest_overfitting(_noise_matrix(), n_splits=16)
    assert 0.0 <= result.pbo <= 1.0
    # Random in/out ranking centers PBO on 0.5; allow a generous band for sampling.
    assert 0.35 <= result.pbo <= 0.65, result.pbo
    # The logit center should also sit near zero for pure noise.
    assert abs(result.logit_median) < 1.0


# ---------------------------------------------------------------------------
# 2. Overfit table -> high PBO, verdict OVERFIT.
# ---------------------------------------------------------------------------

def test_overfit_matrix_high_pbo_and_verdict():
    """A lucky-but-fragile winner is caught: PBO is high and verdict is OVERFIT."""
    result = probability_of_backtest_overfitting(_overfit_matrix(), n_splits=16)
    assert result.pbo >= 0.5, result.pbo
    assert result.pbo >= result.threshold
    assert result.verdict == OVERFIT
    # An overfit winner systematically underperforms out-of-sample, so the logit
    # center is at or below zero.
    assert result.logit_median <= 0.0


# ---------------------------------------------------------------------------
# 3. Genuinely persistent winner -> low PBO, verdict NOT_OVERFIT.
# ---------------------------------------------------------------------------

def test_persistent_winner_low_pbo_not_overfit():
    """A configuration with a real, steady edge is not flagged as overfit."""
    result = probability_of_backtest_overfitting(_persistent_matrix(), n_splits=16)
    assert result.pbo < result.threshold, result.pbo
    assert result.verdict == NOT_OVERFIT
    # A genuine winner stays above the OOS median, so logits skew positive.
    assert result.logit_median > 0.0


# ---------------------------------------------------------------------------
# 4. PBO is always within [0, 1] across regimes and split counts.
# ---------------------------------------------------------------------------

def test_pbo_always_in_unit_interval():
    """Across regimes and split counts, PBO never leaves [0, 1]."""
    for builder in (_noise_matrix, _overfit_matrix, _persistent_matrix):
        for n_splits in (4, 8, 16):
            result = probability_of_backtest_overfitting(builder(), n_splits=n_splits)
            assert 0.0 <= result.pbo <= 1.0, (builder.__name__, n_splits, result.pbo)


# ---------------------------------------------------------------------------
# 5. Determinism: identical inputs -> identical PBO.
# ---------------------------------------------------------------------------

def test_determinism_same_matrix_same_pbo():
    """Identical inputs produce byte-identical results (offline + deterministic)."""
    m = _noise_matrix(seed=99)
    r1 = probability_of_backtest_overfitting(m, n_splits=16)
    r2 = probability_of_backtest_overfitting(m.copy(), n_splits=16)
    assert r1.to_dict() == r2.to_dict()
    assert r1.pbo == r2.pbo
    assert r1.logit_mean == r2.logit_mean


# ---------------------------------------------------------------------------
# 6. to_dict is JSON-safe and round-trips (no numpy scalars leak).
# ---------------------------------------------------------------------------

def test_to_dict_json_round_trips():
    """The result serializes to JSON and back with native Python types only."""
    result = probability_of_backtest_overfitting(_persistent_matrix(), n_splits=8)
    d = result.to_dict()
    encoded = json.dumps(d)
    decoded = json.loads(encoded)
    assert decoded == d
    # Native Python types only - nothing numpy-typed leaked through.
    assert isinstance(d["pbo"], float)
    assert isinstance(d["n_splits"], int)
    assert isinstance(d["n_combinations"], int)
    assert isinstance(d["n_configs"], int)
    assert isinstance(d["n_rows_used"], int)
    assert isinstance(d["n_rows_dropped"], int)
    assert isinstance(d["verdict"], str)
    assert isinstance(d["reason"], str)
    assert d["verdict"] in (OVERFIT, NOT_OVERFIT)


# ---------------------------------------------------------------------------
# 7. n_rows_dropped is reported honestly when T is not divisible by n_splits.
# ---------------------------------------------------------------------------

def test_rows_dropped_reported_when_not_divisible():
    """A trailing remainder is dropped to split evenly, and reported honestly."""
    # 1003 rows, 16 splits -> block_size 62, used 992, dropped 11.
    m = _noise_matrix(t_obs=1003, n_configs=10, seed=5)
    result = probability_of_backtest_overfitting(m, n_splits=16)
    assert result.n_rows_used == 992
    assert result.n_rows_dropped == 11
    assert result.n_rows_used % result.n_splits == 0
    assert result.n_rows_used + result.n_rows_dropped == 1003


def test_no_rows_dropped_when_divisible():
    """When T divides evenly, nothing is dropped."""
    m = _noise_matrix(t_obs=960, n_configs=10, seed=6)
    result = probability_of_backtest_overfitting(m, n_splits=16)
    assert result.n_rows_dropped == 0
    assert result.n_rows_used == 960


# ---------------------------------------------------------------------------
# 8. n_combinations matches C(S, S/2).
# ---------------------------------------------------------------------------

def test_n_combinations_is_central_binomial():
    """The number of symmetric splits equals C(S, S/2)."""
    import math as _math

    for n_splits in (4, 6, 8, 16):
        m = _noise_matrix(t_obs=320, n_configs=8, seed=n_splits)
        result = probability_of_backtest_overfitting(m, n_splits=n_splits)
        assert result.n_combinations == _math.comb(n_splits, n_splits // 2)


# ---------------------------------------------------------------------------
# 9. Loss-like metric (smaller is better) is handled by the orientation flag.
# ---------------------------------------------------------------------------

def test_metric_orientation_flag_inverts_ranking():
    """A persistent LOW-loss winner is found when metric_is_better_when_higher=False.

    We negate the persistent-winner table so column 0 now has the LOWEST values
    (best when smaller is better). Telling the estimator smaller is better must
    recover the same low-PBO, NOT_OVERFIT verdict as the higher-is-better case.
    """
    higher = probability_of_backtest_overfitting(
        _persistent_matrix(), n_splits=8, metric_is_better_when_higher=True
    )
    lower = probability_of_backtest_overfitting(
        -_persistent_matrix(), n_splits=8, metric_is_better_when_higher=False
    )
    assert higher.verdict == NOT_OVERFIT
    assert lower.verdict == NOT_OVERFIT
    assert lower.pbo == higher.pbo


# ---------------------------------------------------------------------------
# 10. Threshold drives the verdict at a fixed PBO.
# ---------------------------------------------------------------------------

def test_threshold_controls_verdict():
    """The same PBO flips verdict as the threshold crosses it."""
    m = _noise_matrix(seed=21)
    strict = probability_of_backtest_overfitting(m, n_splits=16, threshold=0.01)
    lenient = probability_of_backtest_overfitting(m, n_splits=16, threshold=0.99)
    # Same data -> same PBO regardless of the (verdict-only) threshold.
    assert strict.pbo == lenient.pbo
    assert strict.verdict == OVERFIT  # pbo (~0.5) >= 0.01
    assert lenient.verdict == NOT_OVERFIT  # pbo (~0.5) < 0.99


# ---------------------------------------------------------------------------
# 11. Guards RAISE ValueError (default NO-GO; never an accidental pass).
# ---------------------------------------------------------------------------

def test_guard_too_few_configs_raises():
    """Fewer than 2 configurations -> there is no choice to overfit; raise."""
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((100, 1)), n_splits=4)


def test_guard_too_few_observations_raises():
    """Fewer observations than blocks -> cannot fill every block; raise."""
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((3, 5)), n_splits=4)


def test_guard_odd_n_splits_raises():
    """An odd n_splits cannot form two equal halves; raise."""
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((100, 5)), n_splits=5)


def test_guard_n_splits_below_two_raises():
    """n_splits < 2 cannot form an in/out split; raise."""
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((100, 5)), n_splits=1)


def test_guard_non_finite_entries_raise():
    """A NaN/inf hole in the table cannot be ranked; raise rather than fabricate."""
    m = _noise_matrix(t_obs=160, n_configs=5, seed=3)
    bad = m.copy()
    bad[10, 2] = np.nan
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(bad, n_splits=4)
    worse = m.copy()
    worse[0, 0] = np.inf
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(worse, n_splits=4)


def test_guard_boolean_matrix_raises():
    """A boolean table is not per-period performance; raise (no silent 0/1 coercion)."""
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(
            np.ones((100, 5), dtype=bool), n_splits=4
        )


def test_guard_bool_n_splits_raises():
    """A bool sneaking in as n_splits (True == 1) is rejected explicitly."""
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((100, 5)), n_splits=True)


def test_guard_threshold_out_of_range_raises():
    """A threshold outside [0, 1] is nonsensical for a probability; raise."""
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((100, 5)), n_splits=4, threshold=1.5)
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((100, 5)), n_splits=4, threshold=-0.1)


def test_guard_non_2d_matrix_raises():
    """A 1-D or 3-D array is not a (T, N) performance table; raise."""
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros(100), n_splits=4)
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros((10, 10, 2)), n_splits=4)


def test_guard_max_combinations_raises_no_silent_sampling():
    """When the split count exceeds the cap, RAISE; never silently sample."""
    m = _noise_matrix(t_obs=320, n_configs=8, seed=4)
    # C(16, 8) = 12870 > 100, so the cap must trip rather than truncate.
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(m, n_splits=16, max_combinations=100)


# ---------------------------------------------------------------------------
# 12. Guards survive `python -O` (asserts stripped) - they are real raises.
# ---------------------------------------------------------------------------

def test_guards_survive_optimized_interpreter():
    """Under ``python -O`` the guards still raise (they are ``raise``, not assert).

    The full suite is also run under ``-O`` as a gate; this test exercises the
    optimized path directly so a guard built on a bare ``assert`` (which ``-O``
    strips) would be caught here as well.
    """
    program = (
        "import numpy as np\n"
        "from validation.pbo import probability_of_backtest_overfitting\n"
        "checks = [\n"
        "    lambda: probability_of_backtest_overfitting(np.zeros((100, 1)), n_splits=4),\n"
        "    lambda: probability_of_backtest_overfitting(np.zeros((3, 5)), n_splits=4),\n"
        "    lambda: probability_of_backtest_overfitting(np.zeros((100, 5)), n_splits=5),\n"
        "    lambda: probability_of_backtest_overfitting(np.ones((100, 5), dtype=bool), n_splits=4),\n"
        "    lambda: probability_of_backtest_overfitting(np.zeros((100, 5)), n_splits=4, threshold=2.0),\n"
        "]\n"
        "for fn in checks:\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise SystemExit('guard did not raise under -O')\n"
        "print('all guards raised')\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "-O", "-c", program],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        env={"PYTHONPATH": str(repo_root / "src")},
    )
    assert completed.returncode == 0, completed.stderr
    assert "all guards raised" in completed.stdout


# ---------------------------------------------------------------------------
# Result-object sanity: PBOResult is frozen.
# ---------------------------------------------------------------------------

def test_result_is_frozen():
    """PBOResult is immutable (frozen dataclass) - results cannot be tampered with."""
    result = probability_of_backtest_overfitting(_noise_matrix(t_obs=160), n_splits=4)
    assert isinstance(result, PBOResult)
    with pytest.raises(Exception):
        result.pbo = 0.0  # type: ignore[misc]
