"""Family-wise error budget: the platform's finite supply of "chances to be wrong."

Plain-English purpose: every time the platform promotes a strategy or peeks at
the locked holdout set, it spends a little of a fixed statistical budget (its
tolerance for being fooled by luck across all the tests it runs). When that
budget runs out, no more promotions are allowed without an explicit, logged
reset. This class tracks how much of that budget has been spent and refuses
spends that would overdraw it. Default total budget is 0.05 (charter 4.4).

Each spend is persisted as a ledger row (the ``budget_ledger`` table) and the
running total is kept on the budget's own row (the ``error_budget`` table), so
the spend history is fully auditable. Stdlib-only.
"""

from __future__ import annotations

from typing import Optional

from registry.schema import BudgetExhaustedError, RegistryError
from registry.trial_registry import _short_hash, _utcnow_iso

# Local import type only; ErrorBudget binds to a TrialRegistry's connection.
from registry.trial_registry import TrialRegistry


class ErrorBudget:
    """A named family-wise alpha budget, persisted in the registry database.

    Construct with the owning :class:`TrialRegistry` so it shares one SQLite
    connection. On construction the budget row is created if absent (idempotent)
    or loaded if it already exists, so re-opening a registry resumes the running
    spend total rather than resetting it.
    """

    def __init__(
        self,
        registry: TrialRegistry,
        name: str = "default",
        alpha_total: float = 0.05,
    ) -> None:
        self.registry = registry
        self.conn = registry.conn
        self.name = name
        self.budget_id = f"budget_{name}_{_short_hash(name, length=8)}"
        self._ensure_row(alpha_total)

    # ----------------------------------------------------------------- storage

    def _ensure_row(self, alpha_total: float) -> None:
        """Create the budget row if missing; otherwise leave existing state."""
        row = self.conn.execute(
            "SELECT * FROM error_budget WHERE budget_id = ?", (self.budget_id,)
        ).fetchone()
        if row is None:
            now = _utcnow_iso()
            self.conn.execute(
                """
                INSERT INTO error_budget (
                    budget_id, name, alpha_total, alpha_spent, created_at, updated_at
                ) VALUES (?,?,?,?,?,?)
                """,
                (self.budget_id, self.name, float(alpha_total), 0.0, now, now),
            )
            self.conn.commit()

    def _row(self):
        """Return the current budget row (raises if it vanished)."""
        row = self.conn.execute(
            "SELECT * FROM error_budget WHERE budget_id = ?", (self.budget_id,)
        ).fetchone()
        if row is None:
            raise RegistryError(f"budget {self.budget_id!r} missing")
        return row

    @property
    def alpha_total(self) -> float:
        """Total alpha allotted to this family of tests."""
        return float(self._row()["alpha_total"])

    @property
    def alpha_spent(self) -> float:
        """Alpha spent so far across all logged promotions/holdout touches."""
        return float(self._row()["alpha_spent"])

    # -------------------------------------------------------------- accounting

    def remaining(self) -> float:
        """Return alpha left to spend (``alpha_total - alpha_spent``)."""
        row = self._row()
        return float(row["alpha_total"]) - float(row["alpha_spent"])

    def is_exhausted(self) -> bool:
        """True once nothing is left to spend (remaining <= 0)."""
        return self.remaining() <= 0.0

    def require_available(self, alpha_delta: float) -> None:
        """Raise :class:`BudgetExhaustedError` if spending would overdraw.

        Checks the *prospective* spend: a spend is allowed only if it does not
        push the running total past the allotment. A non-positive delta is
        rejected as a misuse (you cannot "spend" zero or negative alpha to gain
        a chance).
        """
        if alpha_delta <= 0.0:
            raise RegistryError(
                f"alpha_delta must be positive, got {alpha_delta!r}"
            )
        if self.remaining() - alpha_delta < 0.0:
            raise BudgetExhaustedError(
                f"spending {alpha_delta} would overdraw budget {self.name!r}: "
                f"remaining {self.remaining()}"
            )

    def spend(
        self,
        alpha_delta: float,
        reason: str,
        decision_id: Optional[str] = None,
        holdout_touch_id: Optional[str] = None,
    ) -> None:
        """Spend ``alpha_delta`` against this budget, recording a ledger entry.

        Fail-closed: calls :meth:`require_available` first, so an overdraw raises
        :class:`BudgetExhaustedError` and nothing is written. On success the
        running total is increased and an auditable ledger row is appended,
        optionally linked to the decision or holdout touch that caused the spend.
        """
        self.require_available(alpha_delta)
        now = _utcnow_iso()
        entry_id = f"ledger_{_short_hash(self.budget_id, reason, now, length=10)}"
        self.conn.execute(
            """
            INSERT INTO budget_ledger (
                entry_id, budget_id, decision_id, holdout_touch_id,
                alpha_delta, reason, created_at
            ) VALUES (?,?,?,?,?,?,?)
            """,
            (
                entry_id,
                self.budget_id,
                decision_id,
                holdout_touch_id,
                float(alpha_delta),
                reason,
                now,
            ),
        )
        self.conn.execute(
            """
            UPDATE error_budget
               SET alpha_spent = alpha_spent + ?, updated_at = ?
             WHERE budget_id = ?
            """,
            (float(alpha_delta), now, self.budget_id),
        )
        self.conn.commit()
