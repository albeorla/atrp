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

    Holds target position weights keyed by ``(timestamp, symbol)``. The native
    storage is a stdlib dict (so this module stays importable with only the
    standard library); :meth:`to_dataframe` / :meth:`from_dataframe` provide the
    Stage 3 pandas-backed view via a lazy import. The column contract
    (``SIGNAL_FRAME_COLUMNS``) is the part that must stay stable across both.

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

    def assert_long_only(self) -> None:
        """Reject any negative target weight (the signal-level short block).

        Plain English: a long-only strategy is only allowed to say "hold this
        much" or "hold nothing" in a symbol, never "be short it." This walks
        every target the strategy emitted and refuses the whole frame if even
        one weight is negative, because a negative weight means an illegal short
        slipped through at the signal level (charter section 0 / 6.1).

        This is enforced in code (not just documented) so the "long-only by
        construction" claim is real.

        Raises:
            ValueError: if any stored target weight is < 0.
        """
        for (timestamp, symbol), weight in self.targets.items():
            if weight < 0:
                raise ValueError(
                    "SignalFrame contains a negative target weight "
                    f"{weight!r} for (timestamp={timestamp!r}, symbol={symbol!r}). "
                    "Long-only strategies must emit target >= 0; a negative "
                    "target is an illegal short and is BLOCKED at the signal "
                    "level (charter section 0)."
                )

    def to_dataframe(self):
        """Return the stored targets as a pandas DataFrame (lazy pandas import).

        Plain English: turn the "what to hold, and when" map into a tidy table
        with one row per ``(timestamp, symbol)`` target. This is the Stage 3
        pandas-backed view of the same column contract the foundation documented.

        The DataFrame columns are exactly ``SIGNAL_FRAME_COLUMNS``
        (``timestamp``, ``symbol``, ``target``). Rows are sorted by
        ``(timestamp, symbol)`` so the output is deterministic regardless of
        insertion order. An empty container yields an empty DataFrame that still
        carries those three columns.

        Returns:
            pandas.DataFrame: one row per target, sorted by (timestamp, symbol).
        """
        import pandas as pd  # lazy: keep module top-level stdlib-only

        columns = list(SIGNAL_FRAME_COLUMNS)
        rows = [
            {"timestamp": timestamp, "symbol": symbol, "target": weight}
            for (timestamp, symbol), weight in self.targets.items()
        ]
        if not rows:
            return pd.DataFrame(columns=columns)
        df = pd.DataFrame(rows, columns=columns)
        # Deterministic order: sort by (timestamp, symbol), then drop the old
        # index so callers get a clean 0..n-1 RangeIndex.
        df = df.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
        return df

    @classmethod
    def from_dataframe(cls, df) -> "SignalFrame":
        """Build a SignalFrame from a DataFrame (lazy pandas import).

        Plain English: read a tidy table of targets back into the container,
        the inverse of :meth:`to_dataframe`. The table must carry the documented
        columns (``timestamp``, ``symbol``, ``target``); a missing column is a
        contract violation and is refused rather than silently filled.

        Args:
            df: a pandas DataFrame with at least the ``SIGNAL_FRAME_COLUMNS``.

        Returns:
            SignalFrame: targets keyed by ``(timestamp, symbol)``.

        Raises:
            ValueError: if any required column is missing.
        """
        import pandas as pd  # lazy: keep module top-level stdlib-only

        if not isinstance(df, pd.DataFrame):
            raise ValueError(
                f"from_dataframe expects a pandas DataFrame, got {type(df).__name__}."
            )
        missing = [c for c in SIGNAL_FRAME_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"DataFrame is missing required SignalFrame columns: {missing}. "
                f"Required columns are {list(SIGNAL_FRAME_COLUMNS)}."
            )
        frame = cls()
        for timestamp, symbol, target in zip(
            df["timestamp"], df["symbol"], df["target"], strict=False
        ):
            frame.set_target(timestamp, symbol, target)
        return frame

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
