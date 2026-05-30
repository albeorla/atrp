"""Error budget tests (charter section 4.4).

Proves the family-wise alpha budget behaves: spending reduces what remains,
require_available raises BudgetExhaustedError on an overdraw, and is_exhausted
flips at zero. Stdlib-only; in-memory SQLite.
"""

from __future__ import annotations

import pytest

from registry.error_budget import ErrorBudget
from registry.schema import BudgetExhaustedError, RegistryError
from registry.trial_registry import TrialRegistry


def _budget(alpha_total: float = 0.05) -> ErrorBudget:
    return ErrorBudget(TrialRegistry(), name="default", alpha_total=alpha_total)


def test_default_total_is_point_oh_five():
    """The default family-wise budget is 0.05 with nothing spent yet."""
    b = _budget()
    assert b.alpha_total == 0.05
    assert b.alpha_spent == 0.0
    assert b.remaining() == pytest.approx(0.05)
    assert b.is_exhausted() is False


def test_spend_reduces_remaining_and_persists():
    """Each spend lowers remaining and records a ledger entry."""
    b = _budget(0.05)
    b.spend(0.02, reason="paper promotion of sma_cross")
    assert b.remaining() == pytest.approx(0.03)
    b.spend(0.01, reason="holdout touch")
    assert b.remaining() == pytest.approx(0.02)
    assert b.alpha_spent == pytest.approx(0.03)
    # Two ledger rows recorded.
    n = b.conn.execute("SELECT COUNT(*) AS n FROM budget_ledger").fetchone()["n"]
    assert n == 2


def test_require_available_raises_on_overdraw():
    """A prospective spend bigger than what remains raises BudgetExhaustedError."""
    b = _budget(0.05)
    b.spend(0.04, reason="first promotion")
    # 0.01 remains; asking for 0.02 must be refused before any write.
    with pytest.raises(BudgetExhaustedError):
        b.require_available(0.02)
    # And spend() itself fails closed (nothing written, remaining unchanged).
    with pytest.raises(BudgetExhaustedError):
        b.spend(0.02, reason="too big")
    assert b.remaining() == pytest.approx(0.01)


def test_is_exhausted_flips_at_zero():
    """Spending the whole budget flips is_exhausted to True; remaining == 0."""
    b = _budget(0.05)
    b.spend(0.05, reason="spend it all")
    assert b.remaining() == pytest.approx(0.0)
    assert b.is_exhausted() is True
    # No further spend is allowed once exhausted.
    with pytest.raises(BudgetExhaustedError):
        b.spend(0.001, reason="one more")


def test_non_positive_spend_rejected():
    """A zero or negative alpha delta is a misuse and is rejected."""
    b = _budget()
    with pytest.raises(RegistryError):
        b.require_available(0.0)
    with pytest.raises(RegistryError):
        b.spend(-0.01, reason="nonsense")


def test_budget_state_resumes_across_reopen():
    """Re-opening the same on-disk registry resumes the running spend total."""
    import os
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        reg = TrialRegistry(path)
        b1 = ErrorBudget(reg, name="default", alpha_total=0.05)
        b1.spend(0.03, reason="promotion")
        reg.close()

        reg2 = TrialRegistry(path)
        b2 = ErrorBudget(reg2, name="default", alpha_total=0.05)
        assert b2.alpha_spent == pytest.approx(0.03)
        assert b2.remaining() == pytest.approx(0.02)
        reg2.close()
    finally:
        os.remove(path)
