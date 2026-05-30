"""Strategy interface and the short-block guardrail.

Plain English: a strategy is a recipe that turns point-in-time market data into
target positions. Every strategy in the platform is LONG-ONLY by default.
Short-selling is BLOCKED from promotion until the costs of being short
(borrow fees, locate, financing, pattern-day-trader limits) are actually
modeled. This module fixes the shape every strategy must follow (charter 6.1)
and provides the guard that refuses an unmodeled short strategy.

Foundation altitude: this file defines the abstract contract plus a lightweight,
stdlib-only container for the positions a strategy targets (``SignalFrame``).
The full pandas-backed signal machinery arrives in Stage 3; the container here
documents the column contract so callers and later stages agree on field names.

NOTE: no pandas/numpy imports at module top level. Foundation modules must be
importable with only the Python standard library + pytest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # heavy / forward-only hints; never imported at runtime
    from typing import Any


class ShortingNotModeledError(Exception):
    """Raised when a short-enabled strategy has no shorting cost model.

    Short strategies are BLOCKED from promotion until borrow/locate/financing/
    PDT are modeled (charter section 0 and 6.1). The promotion path calls
    ``assert_shorting_modeled`` to enforce this fail-closed.
    """


# Documented column contract for a SignalFrame row. A "target position" is the
# weight (fraction of capital) the strategy wants to hold in one symbol as of
# one timestamp, using ONLY data available at/<= that timestamp.
#
#   timestamp : point-in-time bar boundary the target is decided at (ISO-8601
#               UTC string or a comparable timestamp; pandas Timestamp in Stage 3)
#   symbol    : instrument identifier the target applies to
#   target    : target position weight for (timestamp, symbol). Long-only
#               strategies emit target >= 0. Negative targets imply shorting and
#               are only valid for a short-enabled, cost-modeled strategy.
#
# Stage 3 replaces this dict-of-rows holder with a pandas DataFrame indexed by
# (timestamp, symbol). The COLUMN NAMES above are the durable contract and must
# not drift between this placeholder and the Stage 3 implementation.
SIGNAL_FRAME_COLUMNS: tuple[str, ...] = ("timestamp", "symbol", "target")


@dataclass
class SignalFrame:
    """Lightweight, stdlib-only container of target positions.

    Holds target position weights keyed by ``(timestamp, symbol)``. This is the
    foundation placeholder for what becomes a pandas DataFrame in Stage 3; the
    column contract (``SIGNAL_FRAME_COLUMNS``) is the part that must stay stable.

    Plain English: this is "what the strategy wants to hold, and when." Each
    entry says: at this point in time, hold this fraction of capital in this
    symbol. Positions are decided using only information available at or before
    the timestamp (no peeking at the future); the no-future feature interface in
    ``src/features/no_future_interface.py`` enforces that upstream.

    Attributes:
        targets: mapping from ``(timestamp, symbol)`` to a target weight (float).
            Long-only strategies use non-negative weights. A pandas-backed
            implementation arrives in Stage 3; this dict form keeps the
            foundation importable with only the standard library.
    """

    targets: dict[tuple[Any, str], float] = field(default_factory=dict)

    @property
    def columns(self) -> tuple[str, ...]:
        """Return the documented column contract for a signal row."""
        return SIGNAL_FRAME_COLUMNS

    def set_target(self, timestamp: Any, symbol: str, target: float) -> None:
        """Record a target position weight for one ``(timestamp, symbol)`` cell."""
        self.targets[(timestamp, symbol)] = float(target)

    def get_target(self, timestamp: Any, symbol: str) -> float:
        """Return the target weight for ``(timestamp, symbol)`` (0.0 if unset)."""
        return self.targets.get((timestamp, symbol), 0.0)

    def has_short_positions(self) -> bool:
        """Return True if any target position is negative (i.e. a short)."""
        return any(weight < 0 for weight in self.targets.values())

    def __len__(self) -> int:
        return len(self.targets)


class Strategy(ABC):
    """Abstract base for every trading strategy (charter 6.1).

    Plain English: subclasses describe HOW to trade. They expose the grid of
    parameter combinations the platform may search over, and a function that
    turns market data + one parameter choice into target positions. The platform
    treats every parameter combination as part of one global search space, so a
    strategy never silently expands the things being tested.

    Class attributes (the short-block contract):
        name: human-readable strategy identifier.
        long_only: True by default. Short strategies are blocked from promotion.
        short_enabled: False by default. Setting it True requires risk-gate
            approval and a real shorting cost model; the promotion path calls
            ``assert_shorting_modeled`` to enforce this.
    """

    name: str
    long_only: bool = True
    short_enabled: bool = False

    @abstractmethod
    def parameter_grid(self) -> list[dict]:
        """Return the full grid of parameter combinations to search.

        Each element is one parameter set (a plain dict). The platform logs the
        whole grid as part of the global trial space; expanding it after seeing
        results spends from the error budget (charter section 5).
        """

    @abstractmethod
    def generate_signals(self, data, params: dict) -> "SignalFrame":
        """Turn point-in-time ``data`` plus one ``params`` set into a SignalFrame.

        Implementations MUST use only information available at/<= each bar's
        timestamp (no future bars, no centered windows, no full-sample fitting).
        The full pandas-backed implementation arrives in Stage 3.
        """


def shorting_cost_modeled(strategy: Strategy) -> bool:
    """Return True if ``strategy`` declares a modeled shorting cost path.

    Plain English: this checks whether the strategy has actually accounted for
    what it costs to be short (borrow/locate/financing/PDT). Foundation
    convention: a strategy signals this by exposing a truthy
    ``shorting_costs_modeled`` attribute (the real cost model wires in at a later
    stage). Absent or falsy means "not modeled," which keeps the guard
    fail-closed: an unmodeled short strategy is rejected.
    """
    return bool(getattr(strategy, "shorting_costs_modeled", False))


def assert_shorting_modeled(strategy: Strategy) -> None:
    """Reject a short-enabled strategy that has not modeled shorting costs.

    Plain English: if a strategy says it can go short but has not modeled the
    cost of being short, this stops it cold. Long-only strategies and
    cost-modeled short strategies pass unchanged.

    Raises:
        ShortingNotModeledError: if ``strategy.short_enabled`` is True but no
            shorting cost model is declared.
    """
    if getattr(strategy, "short_enabled", False) and not shorting_cost_modeled(strategy):
        raise ShortingNotModeledError(
            f"Strategy '{getattr(strategy, 'name', type(strategy).__name__)}' is "
            "short-enabled but its shorting costs (borrow/locate/financing/PDT) "
            "are not modeled. Short strategies are BLOCKED from promotion until "
            "modeled (charter section 0)."
        )
