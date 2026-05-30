"""Lock the effective-trials placeholder's honesty contract (charter 4.5).

Plain English: until Stage 9 builds the real "how many independent tries did we
really take" estimator, this function must just return the raw count and must
NOT pretend a correlation haircut shrank it. These tests fail if anyone quietly
makes the placeholder claim to be the real thing.
"""

import pytest

from registry.effective_trials import estimate_effective_trials


def test_returns_raw_count_from_int():
    assert estimate_effective_trials(10) == 10.0
    assert isinstance(estimate_effective_trials(10), float)


def test_returns_raw_count_from_collection():
    assert estimate_effective_trials(["t1", "t2", "t3"]) == 3.0
    assert estimate_effective_trials([]) == 0.0


def test_correlation_haircut_hook_is_ignored():
    # The hook is accepted but must NOT change the result at foundation altitude.
    assert estimate_effective_trials(20, correlation_haircut=0.9) == 20.0
    assert estimate_effective_trials(20, correlation_haircut=None) == 20.0


def test_bool_is_rejected():
    with pytest.raises(TypeError):
        estimate_effective_trials(True)
