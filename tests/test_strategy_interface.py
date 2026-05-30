"""Tests for the strategy interface, registry, and short-block guardrail.

Stdlib-only. Verifies (charter 6.1):
  - ``Strategy`` is abstract and cannot be instantiated directly;
  - a concrete long-only strategy registers and is retrievable by name;
  - ``assert_shorting_modeled`` rejects an unmodeled short-enabled strategy and
    passes for long-only and cost-modeled strategies.
"""

from __future__ import annotations

import pytest

from src.strategies.base import (
    ShortingNotModeledError,
    SignalFrame,
    Strategy,
    assert_shorting_modeled,
)
from src.strategies.registry import StrategyRegistry


class DummyLongOnly(Strategy):
    """Minimal concrete long-only strategy used for interface tests."""

    name = "dummy_long_only"

    def parameter_grid(self) -> list[dict]:
        return [{"window": 10}, {"window": 20}]

    def generate_signals(self, data, params: dict) -> SignalFrame:
        frame = SignalFrame()
        frame.set_target("2026-01-01T00:00:00Z", "AAPL", 1.0)
        return frame


class UnmodeledShort(Strategy):
    """Short-enabled strategy with NO shorting cost model (must be rejected)."""

    name = "unmodeled_short"
    long_only = False
    short_enabled = True

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data, params: dict) -> SignalFrame:
        return SignalFrame()


class ModeledShort(Strategy):
    """Short-enabled strategy that declares a modeled shorting cost path."""

    name = "modeled_short"
    long_only = False
    short_enabled = True
    shorting_costs_modeled = True

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data, params: dict) -> SignalFrame:
        return SignalFrame()


def test_strategy_is_abstract():
    """The Strategy ABC cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Strategy()  # type: ignore[abstract]


def test_concrete_strategy_registers_and_is_retrievable():
    """A concrete long-only strategy registers and is fetched back by name."""
    registry = StrategyRegistry()
    registry.register(DummyLongOnly)

    assert "dummy_long_only" in registry.all_names()
    assert registry.get("dummy_long_only") is DummyLongOnly

    instance = registry.get("dummy_long_only")()
    assert instance.long_only is True
    assert instance.short_enabled is False
    assert instance.parameter_grid() == [{"window": 10}, {"window": 20}]


def test_get_unknown_strategy_raises():
    """Fetching an unregistered name raises KeyError."""
    registry = StrategyRegistry()
    with pytest.raises(KeyError):
        registry.get("nope")


def test_register_duplicate_name_with_different_class_raises():
    """Two different classes cannot share one registered name."""
    registry = StrategyRegistry()
    registry.register(DummyLongOnly)

    class Other(Strategy):
        name = "dummy_long_only"

        def parameter_grid(self) -> list[dict]:
            return [{}]

        def generate_signals(self, data, params: dict) -> SignalFrame:
            return SignalFrame()

    with pytest.raises(ValueError):
        registry.register(Other)


def test_assert_shorting_modeled_rejects_unmodeled_short():
    """A short-enabled strategy with no cost model is rejected."""
    with pytest.raises(ShortingNotModeledError):
        assert_shorting_modeled(UnmodeledShort())


def test_assert_shorting_modeled_passes_long_only():
    """A long-only strategy passes the short-block guard."""
    assert_shorting_modeled(DummyLongOnly()) is None


def test_assert_shorting_modeled_passes_modeled_short():
    """A short-enabled strategy with a declared cost model passes."""
    assert_shorting_modeled(ModeledShort()) is None


def test_signal_frame_column_contract_and_targets():
    """SignalFrame exposes the documented column contract and stores targets."""
    frame = SignalFrame()
    assert frame.columns == ("timestamp", "symbol", "target")

    frame.set_target("2026-01-01T00:00:00Z", "AAPL", 0.5)
    assert frame.get_target("2026-01-01T00:00:00Z", "AAPL") == 0.5
    assert frame.get_target("2026-01-01T00:00:00Z", "MSFT") == 0.0
    assert len(frame) == 1
    assert frame.has_short_positions() is False

    frame.set_target("2026-01-02T00:00:00Z", "MSFT", -0.25)
    assert frame.has_short_positions() is True
