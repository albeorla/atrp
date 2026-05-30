"""Tests for the promotion gate: the chokepoint that blocks unmodeled shorts.

Plain English: before the platform spends a real search or backtest on a
strategy, it has to clear one bouncer. If a strategy claims it can short but
has not modeled what shorting costs (borrow/locate/financing/PDT), the bouncer
turns it away. Long-only strategies and short strategies that HAVE modeled
their costs walk straight through.

These tests pin that behaviour and prove the guard is a real ``raise`` (not a
bare ``assert``), so it still blocks under an optimized interpreter
(``python -O``), where assertions are stripped out.

Offline + deterministic: no data, no network, no wall-clock reads. Bare-root
imports under ``pythonpath=src``.
"""

from __future__ import annotations

import pytest

from strategies.base import ShortingNotModeledError, SignalFrame, Strategy
from strategies.registry import StrategyRegistry, validate_for_promotion


class PromoLongOnly(Strategy):
    """Minimal long-only strategy: should always pass the promotion gate."""

    name = "promo_long_only"

    def parameter_grid(self) -> list[dict]:
        return [{"window": 10}]

    def generate_signals(self, data, params: dict) -> SignalFrame:
        return SignalFrame()


class PromoUnmodeledShort(Strategy):
    """Short-enabled strategy with NO shorting cost model: must be rejected."""

    name = "promo_unmodeled_short"
    long_only = False
    short_enabled = True

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data, params: dict) -> SignalFrame:
        return SignalFrame()


class PromoModeledShort(Strategy):
    """Short-enabled strategy that declares a modeled shorting cost path."""

    name = "promo_modeled_short"
    long_only = False
    short_enabled = True
    shorting_costs_modeled = True

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data, params: dict) -> SignalFrame:
        return SignalFrame()


def test_validate_for_promotion_rejects_unmodeled_short():
    """A short-enabled strategy with no cost model is blocked from promotion."""
    with pytest.raises(ShortingNotModeledError):
        validate_for_promotion(PromoUnmodeledShort())


def test_validate_for_promotion_passes_long_only():
    """A long-only strategy clears the gate; the call returns None, no raise."""
    assert validate_for_promotion(PromoLongOnly()) is None


def test_validate_for_promotion_passes_modeled_short():
    """A cost-modeled short strategy clears the gate; no raise."""
    assert validate_for_promotion(PromoModeledShort()) is None


class PromoContradictory(Strategy):
    """Incoherent declaration: long_only AND short_enabled both True."""

    name = "promo_contradictory"
    long_only = True
    short_enabled = True

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data, params: dict) -> SignalFrame:
        return SignalFrame()


def test_validate_for_promotion_rejects_contradictory_declaration():
    """long_only=True AND short_enabled=True is self-contradictory and refused."""
    with pytest.raises(ValueError):
        validate_for_promotion(PromoContradictory())


def test_register_for_promotion_rejects_unmodeled_short():
    """The registry's promotion entrypoint also blocks an unmodeled short."""
    registry = StrategyRegistry()
    with pytest.raises(ShortingNotModeledError):
        registry.register_for_promotion(PromoUnmodeledShort())


def test_register_for_promotion_returns_instance_when_valid():
    """A valid strategy passes through register_for_promotion unchanged."""
    registry = StrategyRegistry()
    instance = PromoLongOnly()
    assert registry.register_for_promotion(instance) is instance

    modeled = PromoModeledShort()
    assert registry.register_for_promotion(modeled) is modeled


def test_guard_survives_optimized_interpreter():
    """The block is a real ``raise``, so it holds even when asserts are stripped.

    Under ``python -O`` the interpreter sets ``__debug__`` to False and removes
    ``assert`` statements. A short-block built on ``assert`` would silently let
    an unmodeled short through. We assert the guard still raises regardless of
    ``__debug__``, and the dedicated ``-O`` test run (see the runner command)
    exercises the actually-optimized path end to end.
    """
    with pytest.raises(ShortingNotModeledError):
        validate_for_promotion(PromoUnmodeledShort())
