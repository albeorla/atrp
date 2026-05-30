"""Strategy registry: a name -> class lookup for the strategy library.

Plain English: this is the phone book of available strategies. Code that wants
to run "the MACD-RSI strategy" looks it up here by name instead of importing the
class directly, which keeps the global trial space honest: every strategy the
platform can run is registered in one place.

Foundation altitude: stdlib-only. The registry stores strategy CLASSES (not
instances) keyed by their ``name`` attribute (charter 6.1).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from strategies.base import ShortingNotModeledError, assert_shorting_modeled

if TYPE_CHECKING:
    from strategies.base import Strategy


class StrategyRegistry:
    """Maps a strategy name to its class.

    Plain English: register a strategy once, then fetch it anywhere by name.
    Registration is keyed by the class's ``name`` attribute; re-registering a
    different class under the same name is refused so two strategies can't
    silently collide in the global search space.
    """

    def __init__(self) -> None:
        self._by_name: dict[str, type["Strategy"]] = {}

    def register(self, strategy_cls: type["Strategy"]) -> type["Strategy"]:
        """Register a Strategy subclass under its ``name`` attribute.

        Returns the class unchanged so this also works as a decorator.

        Raises:
            ValueError: if the class has no non-empty ``name``, or if a
                DIFFERENT class is already registered under that name.
        """
        name = getattr(strategy_cls, "name", None)
        if not name or not isinstance(name, str):
            raise ValueError(
                f"Strategy class {strategy_cls!r} must define a non-empty "
                "string 'name' attribute before it can be registered."
            )
        existing = self._by_name.get(name)
        if existing is not None and existing is not strategy_cls:
            raise ValueError(
                f"A different strategy is already registered under name '{name}': "
                f"{existing!r}. Names must be unique in the global search space."
            )
        self._by_name[name] = strategy_cls
        return strategy_cls

    def get(self, name: str) -> type["Strategy"]:
        """Return the strategy class registered under ``name``.

        Raises:
            KeyError: if no strategy is registered under that name.
        """
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"No strategy registered under name '{name}'.") from None

    def all_names(self) -> list[str]:
        """Return all registered strategy names (sorted for determinism)."""
        return sorted(self._by_name)

    def register_for_promotion(self, strategy: "Strategy") -> "Strategy":
        """Validate a strategy INSTANCE before it may be promoted to a real run.

        Plain English: registration by class (``register``) only puts a strategy
        in the phone book. THIS is the gate a concrete, parameterised strategy
        must clear before the platform is allowed to spend a real search or
        backtest on it. A strategy that says it can short but has not modeled
        what shorting costs (borrow/locate/financing/PDT) is refused here, so an
        unmodeled short can never reach a live search.

        Returns the same instance unchanged when it passes, so this can wrap an
        instance inline at the promotion call site.

        Raises:
            ShortingNotModeledError: if the strategy is short-enabled but its
                shorting costs are not modeled (delegated to
                ``validate_for_promotion``).
        """
        validate_for_promotion(strategy)
        return strategy


def validate_for_promotion(strategy: "Strategy") -> None:
    """Single chokepoint a strategy must pass before any real search/backtest.

    Plain English: this is the bouncer on the promotion path. Before the
    platform commits a strategy to a real run, it asks one fail-closed question:
    if you claim you can short, have you actually modeled what being short
    costs? If not, you do not get in. Long-only strategies and short strategies
    that have modeled their costs pass through untouched.

    This is a hard guard, so it RAISES rather than asserts: assertions are
    stripped under ``python -O`` and a stripped short-block guard would silently
    let an unmodeled short strategy reach a live backtest. By raising, the block
    survives optimized interpreters.

    Args:
        strategy: a Strategy instance about to be promoted to a real run.

    Raises:
        ValueError: if ``strategy`` declares the contradictory combination
            ``long_only=True`` AND ``short_enabled=True`` (an incoherent
            declaration that must not silently reach a run).
        ShortingNotModeledError: if ``strategy`` is short-enabled but has not
            declared a modeled shorting cost path.
    """
    # Fail closed on a self-contradictory declaration: a strategy cannot be
    # both long-only and short-enabled. Catching it here (rather than trusting
    # the author) keeps the promotion path honest about a strategy's intent.
    if getattr(strategy, "long_only", True) and getattr(strategy, "short_enabled", False):
        raise ValueError(
            f"Strategy '{getattr(strategy, 'name', type(strategy).__name__)}' "
            "declares both long_only=True and short_enabled=True, which is "
            "contradictory. Set long_only=False to enable shorting (and model "
            "its costs), or keep it long-only."
        )
    assert_shorting_modeled(strategy)


__all__ = [
    "StrategyRegistry",
    "validate_for_promotion",
    "ShortingNotModeledError",
]
