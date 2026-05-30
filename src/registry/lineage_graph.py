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

from typing import TYPE_CHECKING, Iterable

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


# ---------------------------------------------------------------------------
# Stage-9 analysis: connected-component (family) clustering
# ---------------------------------------------------------------------------
#
# Plain-English idea: every parent -> child derivation is an undirected link
# between two strategies. A "family" is a maximal set of strategies you can
# reach from one another by hopping along those links (a connected component).
# Ten tweaks of one idea collapse into one family, which is the structural
# evidence that they are not ten independent bets. The clustering ignores edge
# direction on purpose: parent and child are equally "the same idea" for the
# purpose of counting independent tries.


def _component_index(registry: "TrialRegistry") -> dict[str, frozenset[str]]:
    """Build a name -> its-family map from every lineage edge (read-only).

    Uses union-find over the undirected parent--child graph. Returns a dict that
    maps each strategy appearing in at least one edge to the frozenset of names
    that make up its connected component. Pure: reads the registry, mutates
    nothing in it.
    """
    # union-find parent pointers, keyed by strategy name
    parent: dict[str, str] = {}

    def find(name: str) -> str:
        # path-compression find; iterative to avoid recursion limits
        root = name
        while parent[root] != root:
            root = parent[root]
        while parent[name] != root:
            parent[name], name = root, parent[name]
        return root

    def add(name: str) -> None:
        if name not in parent:
            parent[name] = name

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # deterministic merge: smaller name becomes the root so ordering is stable
        if ra <= rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for edge in list_lineage_edges(registry):
        add(edge.parent_strategy)
        add(edge.child_strategy)
        union(edge.parent_strategy, edge.child_strategy)

    # bucket members by their root
    members: dict[str, set[str]] = {}
    for name in parent:
        members.setdefault(find(name), set()).add(name)

    frozen: dict[str, frozenset[str]] = {}
    for group in members.values():
        component = frozenset(group)
        for name in group:
            frozen[name] = component
    return frozen


def strategy_families(registry: "TrialRegistry") -> list[frozenset[str]]:
    """Return the strategy families (connected components of the lineage graph).

    Plain English: groups every strategy that appears in at least one derivation
    edge into families, where a family is the set of strategies linked by any
    chain of parent--child derivations. Strategies that appear in no edge are not
    included (they have no recorded family). The returned list is sorted by each
    family's smallest member name so the output is deterministic for identical
    inputs. Read-only: does not mutate the registry.
    """
    index = _component_index(registry)
    components = set(index.values())
    return sorted(components, key=lambda comp: min(comp))


def family_of(registry: "TrialRegistry", strategy_name: str) -> frozenset[str]:
    """Return the family containing ``strategy_name`` (its connected component).

    Plain English: gives back every strategy linked to this one by any chain of
    derivations, including itself. If the strategy appears in no lineage edge it
    is its own one-member family, so this returns ``frozenset({strategy_name})``.
    Read-only: does not mutate the registry.
    """
    if not isinstance(strategy_name, str):
        raise TypeError(
            f"strategy_name must be a str, got {type(strategy_name).__name__}"
        )
    index = _component_index(registry)
    return index.get(strategy_name, frozenset({strategy_name}))


def count_independent_families(
    registry: "TrialRegistry", strategy_names: Iterable[str]
) -> int:
    """Count distinct families spanned by ``strategy_names`` (independent-bet count).

    Plain English: groups the given strategy names by which family (connected
    component) they belong to and counts how many distinct families that is. A
    name that appears in no lineage edge is its own family. This is the
    structural answer to "how many genuinely independent ideas are in this set",
    which downstream multiple-testing math uses instead of the raw name count.
    Read-only: does not mutate the registry.

    Duplicate names in the input collapse into the same family and are not
    double-counted. An empty input yields 0.
    """
    index = _component_index(registry)
    seen_families: set[frozenset[str]] = set()
    for name in strategy_names:
        if not isinstance(name, str):
            raise TypeError(
                f"strategy_names must contain str, got {type(name).__name__}"
            )
        seen_families.add(index.get(name, frozenset({name})))
    return len(seen_families)
