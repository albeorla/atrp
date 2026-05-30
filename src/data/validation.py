"""Snapshot validation interface (data-quality gates before use).

Plain English: bad data quietly ruins a backtest. Before any snapshot is allowed
into an experiment it must clear quality checks: no gaps where there should be
bars, no obviously bad prices (zero/negative, impossible jumps), no duplicate
timestamps, no silent timezone drift, and so on. This module will run those
checks and refuse a snapshot that fails. A snapshot that does not pass validation
is not usable, which keeps the platform fail-closed.

Foundation altitude: interface ABC + result shape + signatures + docstrings
only. The real checks arrive in Stage 1. Do not import heavy libs here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class DataValidationError(Exception):
    """Raised when a snapshot fails a mandatory data-quality check.

    A snapshot that fails validation must not be used by any experiment
    (fail-closed). Behavior arrives in Stage 1.
    """


@dataclass
class ValidationReport:
    """Result of validating one snapshot.

    Attributes:
        ok: True only if every mandatory check passed.
        problems: human-readable descriptions of each failed/flagged check.
    """

    ok: bool
    problems: list[str] = field(default_factory=list)


class SnapshotValidator(ABC):
    """Abstract data-quality gate for snapshots.

    Plain English: inspects a snapshot for gaps, bad prices, duplicate or
    out-of-order timestamps, and timezone drift, and reports whether it is fit to
    use. Concrete checks arrive in Stage 1.
    """

    @abstractmethod
    def validate(self, snapshot, raw) -> "ValidationReport":
        """Run all mandatory checks and return a ``ValidationReport``.

        Real implementation arrives in Stage 1.
        """
        raise NotImplementedError("Stage 1")
