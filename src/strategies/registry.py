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
