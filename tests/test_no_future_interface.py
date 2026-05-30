"""Tests for the no-future feature interface and the cross-source guard.

Stdlib-only. Verifies (charter 6.2, 6.4):
  - ``NoFutureFeatureAccess`` is abstract and cannot be instantiated directly;
  - ``assert_same_source`` raises across two different data sources and passes
    for equal ones.
"""

from __future__ import annotations

import pytest

from src.data.snapshot import (
    CrossSourceComparisonError,
    DataSource,
    assert_same_source,
)
from src.features.no_future_interface import NoFutureFeatureAccess


def test_no_future_interface_is_abstract():
    """NoFutureFeatureAccess cannot be instantiated directly."""
    with pytest.raises(TypeError):
        NoFutureFeatureAccess()  # type: ignore[abstract]


def test_no_future_interface_requires_both_methods():
    """A subclass missing an abstract method is still abstract."""

    class OnlyAsOf(NoFutureFeatureAccess):
        def as_of(self, timestamp):
            return None

    with pytest.raises(TypeError):
        OnlyAsOf()  # type: ignore[abstract]


def test_assert_same_source_raises_across_sources():
    """Comparing metrics across two different vendors is rejected."""
    with pytest.raises(CrossSourceComparisonError):
        assert_same_source(DataSource.YAHOO, DataSource.POLYGON)


def test_assert_same_source_passes_for_equal_sources():
    """Same-source comparisons pass unchanged."""
    assert assert_same_source(DataSource.ALPACA, DataSource.ALPACA) is None
    assert assert_same_source(DataSource.DATABENTO, DataSource.DATABENTO) is None
