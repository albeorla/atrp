"""Regression guard for the build's load-bearing safety guarantees.

Plain English: this is a research-only build. Real-money trading must be off and
machine learning must be off, by default, and the live-trading guard must throw
if anything tries to trade for real. These checks were previously only enforced
by reading the source; this test makes a regression impossible to merge quietly.
"""

import pytest

import live
import ml


def test_live_trading_disabled():
    assert live.LIVE_TRADING_ENABLED is False


def test_assert_live_disabled_raises():
    with pytest.raises(RuntimeError):
        live.assert_live_disabled()


def test_ml_off_by_default():
    assert ml.ML_ENABLED is False
