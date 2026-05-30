"""Lineage graph: records how strategies are derived from one another.

Plain-English purpose: most "new" strategies are really tweaks of older ones,
and that family resemblance matters: ten variations of one idea are not ten
independent discoveries. This module records each parent -> child derivation
(what changed and why) so a later stage can use the family tree to discount
near-duplicate trials when judging significance. Foundation provides schema +
append/list API only; the Stage-9 graph fills the analysis (the haircut used by
the effective-trials estimator). See docs/foundation_charter.md section 4.1.

Functions take a :class:`TrialRegistry` so they share its SQLite connection.
Stdlib-only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from registry.schema import LineageEdge
from registry.trial_registry import _dumps, _loads, _short_hash, _utcnow_iso

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry


def append_lineage_edge(registry: "TrialRegistry", edge: LineageEdge) -> str:
    """Append one lineage edge (a parent -> child derivation); return its ``edge_id``.

    Schema-only at foundation altitude: records that ``child_strategy`` was
    derived from ``parent_strategy``, the human ``reason``, the ``motivation``
    category (theory | failed_result | post_holdout | other), and any parameter
    changes. It does NOT yet analyze the graph; Stage 9 fills that.
    """
    if edge.created_at is None:
        edge.created_at = _utcnow_iso()
    if edge.edge_id is None:
        suffix = _short_hash(
            edge.parent_strategy, edge.child_strategy, edge.created_at, length=10
        )
        edge.edge_id = f"edge_{suffix}"
    registry.conn.execute(
        """
        INSERT INTO lineage_edges (
            edge_id, parent_strategy, child_strategy, reason, motivation,
            param_changes_json, created_at
        ) VALUES (?,?,?,?,?,?,?)
        """,
        (
            edge.edge_id,
            edge.parent_strategy,
            edge.child_strategy,
            edge.reason,
            edge.motivation,
            _dumps(edge.param_changes_json),
            edge.created_at,
        ),
    )
    registry.conn.commit()
    return edge.edge_id


def list_lineage_edges(
    registry: "TrialRegistry",
    parent_strategy: str | None = None,
    child_strategy: str | None = None,
) -> list[LineageEdge]:
    """Return lineage edges, optionally filtered by parent and/or child, oldest first."""
    clauses: list[str] = []
    values: list[str] = []
    if parent_strategy is not None:
        clauses.append("parent_strategy = ?")
        values.append(parent_strategy)
    if child_strategy is not None:
        clauses.append("child_strategy = ?")
        values.append(child_strategy)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = registry.conn.execute(
        f"SELECT * FROM lineage_edges{where} ORDER BY created_at ASC, edge_id ASC",
        values,
    ).fetchall()
    return [
        LineageEdge(
            edge_id=r["edge_id"],
            parent_strategy=r["parent_strategy"],
            child_strategy=r["child_strategy"],
            reason=r["reason"],
            motivation=r["motivation"],
            param_changes_json=_loads(r["param_changes_json"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]
