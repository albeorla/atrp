"""Tests for the candidate-vs-baseline comparison harness (charter section 10).

What these tests defend, in plain English:

  * All five mandatory comparators are always present. The harness returns a
    baselines dict with EXACTLY the five keys cash, buy_and_hold, fixed_parameter,
    sma_crossover, walk_forward, each with a finite numeric score (net of realistic
    costs) and a full metric bundle. No path returns fewer than five.

  * The walk-forward bar cannot be silently skipped. Calling the harness without a
    walk_forward_spec raises, naming the mandatory non-ML walk-forward baseline.

  * Strict-beat is strict. A candidate that ties a baseline (e.g. a do-nothing
    candidate tying the do-nothing cash floor at 0.0) does NOT count as beating it:
    beats_all_baselines is False and the tied baseline is listed in beaten_by.

  * Determinism. Running the harness twice on the same data/params yields an
    identical comparison.

All data is offline and deterministic (the synthetic adapter), like the existing
backtest/walk-forward tests.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

# Sibling modules may build in parallel; SKIP (not ERROR) if briefly absent.
bc = pytest.importorskip("evaluation.baseline_comparison")
pytest.importorskip("strategies.baselines")
pytest.importorskip("optimization.walk_forward")
pytest.importorskip("backtest.engine")

from data.downloader import SyntheticAdapter  # noqa: E402
from optimization.walk_forward_windows import WalkForwardSpec  # noqa: E402
from strategies.baselines import CashBaseline  # noqa: E402
from strategies.library import MovingAverageCrossover  # noqa: E402

compare_against_baselines = bc.compare_against_baselines
BaselineComparison = bc.BaselineComparison
BASELINE_KEYS = bc.BASELINE_KEYS


SYMBOLS = ["AAA", "BBB"]
START = "2022-01-01"
END = "2024-12-31"
SEED = 7

_EXPECTED_KEYS = {
    "cash",
    "buy_and_hold",
    "fixed_parameter",
    "sma_crossover",
    "walk_forward",
}


def _data() -> pd.DataFrame:
    """A multi-year deterministic synthetic series (comfortably > one WF window)."""
    return SyntheticAdapter(seed=SEED, annual_drift=0.10, annual_vol=0.25).fetch(
        SYMBOLS, START, END
    )


def _spec() -> WalkForwardSpec:
    """Train comfortably exceeds the largest indicator window (slow MA = 100)."""
    return WalkForwardSpec(train_size=150, test_size=40, step_size=40, mode="rolling")


# ---------------------------------------------------------------------------
# 1) ALL FIVE BASELINES ALWAYS PRESENT, EACH WITH A FINITE SCORE
# ---------------------------------------------------------------------------


def test_returns_exactly_the_five_mandatory_baselines_with_finite_scores():
    """The baselines dict carries exactly the five keys, each finite & net of costs."""
    data = _data()
    candidate = MovingAverageCrossover()
    params = candidate.parameter_grid()[0]

    comparison = compare_against_baselines(
        candidate, params, data, walk_forward_spec=_spec(), seed=SEED
    )

    assert isinstance(comparison, BaselineComparison)
    assert set(comparison.baselines) == _EXPECTED_KEYS
    assert tuple(BASELINE_KEYS) == (
        "cash",
        "buy_and_hold",
        "fixed_parameter",
        "sma_crossover",
        "walk_forward",
    )

    for name in _EXPECTED_KEYS:
        leg = comparison.baselines[name]
        assert "score" in leg and "metrics" in leg
        assert isinstance(leg["score"], float)
        assert math.isfinite(leg["score"]), f"{name} score is not finite"
        # The full metric bundle carries the ranking metric.
        assert "sharpe_net_costs" in leg["metrics"]

    assert comparison.ranking_metric == "sharpe_net_costs"
    assert math.isfinite(comparison.candidate_score)

    # to_dict() is JSON-safe and round-trips the five keys.
    payload = comparison.to_dict()
    assert set(payload["baselines"]) == _EXPECTED_KEYS
    assert payload["candidate_score"] == comparison.candidate_score


# ---------------------------------------------------------------------------
# 2) WALK-FORWARD BAR CANNOT BE SILENTLY SKIPPED
# ---------------------------------------------------------------------------


def test_missing_walk_forward_spec_raises_naming_the_mandatory_baseline():
    """No walk_forward_spec -> ValueError naming the mandatory non-ML baseline."""
    data = _data()
    candidate = MovingAverageCrossover()
    params = candidate.parameter_grid()[0]

    with pytest.raises(ValueError, match="walk_forward|walk-forward"):
        compare_against_baselines(
            candidate, params, data, walk_forward_spec=None, seed=SEED
        )


# ---------------------------------------------------------------------------
# 3) STRICT-BEAT IS STRICT (a tie is NOT a win)
# ---------------------------------------------------------------------------


def test_candidate_tying_cash_floor_does_not_beat_it():
    """A do-nothing candidate ties cash at 0.0: NOT a win, and cash is in beaten_by.

    Using the cash baseline itself as the candidate makes the candidate's score
    exactly 0.0 - identical to the cash baseline leg. Under strict-beat semantics a
    tie is not a win, so beats_all_baselines must be False and 'cash' must appear in
    beaten_by. (Were the comparison non-strict, this would flip to True and the test
    would fail - that is what makes it non-vacuous.)
    """
    data = _data()
    candidate = CashBaseline()

    comparison = compare_against_baselines(
        candidate, {}, data, walk_forward_spec=_spec(), seed=SEED
    )

    assert comparison.candidate_score == 0.0
    assert comparison.baselines["cash"]["score"] == 0.0
    assert comparison.beats_all_baselines is False, (
        "tying the cash floor must NOT count as beating it (strict-beat)."
    )
    assert "cash" in comparison.beaten_by, (
        "a baseline the candidate did not STRICTLY beat must be listed in beaten_by."
    )


def test_beats_all_baselines_consistent_with_beaten_by():
    """beats_all_baselines is True iff beaten_by is empty (internal consistency)."""
    data = _data()
    candidate = MovingAverageCrossover()
    params = candidate.parameter_grid()[0]

    comparison = compare_against_baselines(
        candidate, params, data, walk_forward_spec=_spec(), seed=SEED
    )

    assert comparison.beats_all_baselines == (len(comparison.beaten_by) == 0)
    # Every name in beaten_by is a real baseline whose score is >= the candidate's.
    for name in comparison.beaten_by:
        assert name in _EXPECTED_KEYS
        assert comparison.baselines[name]["score"] >= comparison.candidate_score


# ---------------------------------------------------------------------------
# 4) DETERMINISM
# ---------------------------------------------------------------------------


def test_comparison_is_deterministic_across_two_runs():
    """Same data/params -> identical candidate score, baseline scores, and verdict."""
    data = _data()
    candidate = MovingAverageCrossover()
    params = candidate.parameter_grid()[0]
    spec = _spec()

    c1 = compare_against_baselines(
        candidate, params, data, walk_forward_spec=spec, seed=SEED
    )
    c2 = compare_against_baselines(
        candidate, params, data, walk_forward_spec=spec, seed=SEED
    )

    assert c1.candidate_score == c2.candidate_score
    assert c1.beats_all_baselines == c2.beats_all_baselines
    assert c1.beaten_by == c2.beaten_by
    assert set(c1.baselines) == set(c2.baselines)
    for name in c1.baselines:
        assert c1.baselines[name]["score"] == c2.baselines[name]["score"]
    assert c1.to_dict() == c2.to_dict()
