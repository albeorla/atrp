"""Holdout touch log: a record of every time the locked holdout set is peeked at.

Plain-English purpose: the holdout set is the platform's one truly clean slice
of data, the final exam a strategy must pass on data it has never seen. Every
look at it "uses up" some of its credibility, so each touch must be logged. This
module provides the bookkeeping (append a touch, list touches); the real
holdout-engine behavior (computing the result, charging the right amount of
error budget) arrives in Stage 11. Foundation provides schema + append API only.
See docs/foundation_charter.md section 4.1.

Functions take a :class:`TrialRegistry` so they share its SQLite connection.
Stdlib-only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from registry.schema import HoldoutTouch
from registry.trial_registry import _dumps, _loads, _short_hash, _utcnow_iso

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry


def append_holdout_touch(registry: "TrialRegistry", touch: HoldoutTouch) -> str:
    """Append one holdout touch row; return its ``holdout_touch_id``.

    Schema-only at foundation altitude: this records THAT the holdout was
    touched and the candidate/metric/threshold/window it was touched for. It
    does NOT compute the result or decide how much error budget the touch costs;
    Stage 11 fills that behavior. ``result_json`` and ``alpha_spent`` are stored
    as supplied (default empty/zero).
    """
    if touch.created_at is None:
        touch.created_at = _utcnow_iso()
    if touch.holdout_touch_id is None:
        suffix = _short_hash(
            touch.prereg_id, touch.candidate_desc, touch.created_at, length=10
        )
        touch.holdout_touch_id = f"holdout_{suffix}"
    registry.conn.execute(
        """
        INSERT INTO holdout_touches (
            holdout_touch_id, prereg_id, candidate_desc, metric, threshold_json,
            as_of_start, as_of_end, result_json, alpha_spent, created_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?)
        """,
        (
            touch.holdout_touch_id,
            touch.prereg_id,
            touch.candidate_desc,
            touch.metric,
            _dumps(touch.threshold_json),
            touch.as_of_start,
            touch.as_of_end,
            _dumps(touch.result_json),
            float(touch.alpha_spent),
            touch.created_at,
        ),
    )
    registry.conn.commit()
    return touch.holdout_touch_id


def list_holdout_touches(
    registry: "TrialRegistry", prereg_id: str | None = None
) -> list[HoldoutTouch]:
    """Return holdout touches (optionally filtered by pre-registration), oldest first."""
    if prereg_id is None:
        rows = registry.conn.execute(
            "SELECT * FROM holdout_touches ORDER BY created_at ASC, holdout_touch_id ASC"
        ).fetchall()
    else:
        rows = registry.conn.execute(
            "SELECT * FROM holdout_touches WHERE prereg_id = ? "
            "ORDER BY created_at ASC, holdout_touch_id ASC",
            (prereg_id,),
        ).fetchall()
    return [
        HoldoutTouch(
            holdout_touch_id=r["holdout_touch_id"],
            prereg_id=r["prereg_id"],
            candidate_desc=r["candidate_desc"],
            metric=r["metric"],
            threshold_json=_loads(r["threshold_json"]),
            as_of_start=r["as_of_start"],
            as_of_end=r["as_of_end"],
            result_json=_loads(r["result_json"]),
            alpha_spent=float(r["alpha_spent"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]
