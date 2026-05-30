"""Family-clustering tests for the Stage-9 lineage graph (Builder A).

What these tests defend, in plain English:

  * Two strategies joined by one derivation link are one family. The whole point
    of lineage is that a tweak of an idea belongs with its parent, not as a
    separate independent bet.

  * A chain of derivations (p -> c1 -> c2) is a single family, even though the
    grandparent and grandchild are never directly linked. Families are the
    transitive closure of the parent--child links.

  * Two unrelated derivation trees stay two families, and a strategy that was
    never derived from (or into) anything is its own one-member family.

  * The independent-bet count over a mix of names correctly counts distinct
    families, collapses duplicates, and treats edge-less names as singletons.

  * The output ordering is deterministic and the functions never mutate the
    registry (read-only analysis).

All registries are in-memory (db_path=None); no temp files, no network.
"""

from __future__ import annotations

import pytest

from registry.schema import LineageEdge
from registry.trial_registry import TrialRegistry

# Builder A owns lineage_graph; guard the import so a brief sibling absence is a
# SKIP, not a collection error (matching the Stage 7/8 convention).
lineage_graph = pytest.importorskip("registry.lineage_graph")

append_lineage_edge = lineage_graph.append_lineage_edge
list_lineage_edges = lineage_graph.list_lineage_edges
strategy_families = lineage_graph.strategy_families
family_of = lineage_graph.family_of
count_independent_families = lineage_graph.count_independent_families


def _edge(parent: str, child: str) -> LineageEdge:
    """Build a minimal lineage edge (parent derived into child)."""
    return LineageEdge(
        parent_strategy=parent,
        child_strategy=child,
        reason="tweak",
        motivation="theory",
    )


def _registry(*edges: tuple[str, str]) -> TrialRegistry:
    """An in-memory registry pre-loaded with the given (parent, child) edges."""
    reg = TrialRegistry(db_path=None)
    for parent, child in edges:
        append_lineage_edge(reg, _edge(parent, child))
    return reg


# ---------------------------------------------------------------------------
# strategy_families
# ---------------------------------------------------------------------------


def test_single_edge_is_one_two_member_family():
    reg = _registry(("p", "c"))
    families = strategy_families(reg)
    assert families == [frozenset({"c", "p"})]


def test_chain_is_one_three_member_family():
    # p -> c1 -> c2 : grandparent and grandchild are never directly linked but
    # still share one family via the transitive closure.
    reg = _registry(("p", "c1"), ("c1", "c2"))
    families = strategy_families(reg)
    assert families == [frozenset({"c1", "c2", "p"})]


def test_two_disjoint_trees_are_two_families():
    reg = _registry(("a", "b"), ("x", "y"))
    families = strategy_families(reg)
    assert families == [frozenset({"a", "b"}), frozenset({"x", "y"})]


def test_branching_tree_merges_all_children():
    # One parent with two children plus a grandchild is still a single family.
    reg = _registry(("root", "left"), ("root", "right"), ("left", "leaf"))
    families = strategy_families(reg)
    assert families == [frozenset({"left", "leaf", "right", "root"})]


def test_diamond_merges_into_one_family():
    # Two independent-looking chains that rejoin at a common descendant are one
    # family (a diamond): top -> l, top -> r, l -> bottom, r -> bottom.
    reg = _registry(("top", "l"), ("top", "r"), ("l", "bottom"), ("r", "bottom"))
    families = strategy_families(reg)
    assert families == [frozenset({"bottom", "l", "r", "top"})]


def test_empty_registry_has_no_families():
    reg = TrialRegistry(db_path=None)
    assert strategy_families(reg) == []


def test_families_sorted_by_minimum_member_name():
    # Insert in an order whose component minima are NOT already sorted, to prove
    # the sort is by min member name and not by insertion order.
    reg = _registry(("zeta", "yan"), ("alpha", "beta"), ("mid", "near"))
    families = strategy_families(reg)
    minima = [min(f) for f in families]
    assert minima == sorted(minima)
    assert minima == ["alpha", "mid", "yan"]


def test_strategy_families_is_deterministic():
    # Same edges, two independent registries -> identical family lists.
    edges = (("a", "b"), ("b", "c"), ("x", "y"))
    first = strategy_families(_registry(*edges))
    second = strategy_families(_registry(*edges))
    assert first == second


def test_undirected_clustering_ignores_edge_direction():
    # Linking b->a (child-first) must give the same family as a->b.
    forward = strategy_families(_registry(("a", "b")))
    reverse = strategy_families(_registry(("b", "a")))
    assert forward == reverse == [frozenset({"a", "b"})]


# ---------------------------------------------------------------------------
# family_of
# ---------------------------------------------------------------------------


def test_family_of_returns_component_for_linked_strategy():
    reg = _registry(("p", "c1"), ("c1", "c2"))
    assert family_of(reg, "c2") == frozenset({"c1", "c2", "p"})


def test_family_of_edgeless_strategy_is_singleton():
    # A name never seen in any edge is its own one-member family.
    reg = _registry(("p", "c"))
    assert family_of(reg, "loner") == frozenset({"loner"})


def test_family_of_on_empty_registry_is_singleton():
    reg = TrialRegistry(db_path=None)
    assert family_of(reg, "solo") == frozenset({"solo"})


# ---------------------------------------------------------------------------
# count_independent_families
# ---------------------------------------------------------------------------


def test_count_five_names_spanning_two_families():
    # Family 1: {a,b,c} (a->b->c). Family 2: {x,y} (x->y). Five names, 2 bets.
    reg = _registry(("a", "b"), ("b", "c"), ("x", "y"))
    assert count_independent_families(reg, ["a", "b", "c", "x", "y"]) == 2


def test_count_edgeless_names_each_count_as_one():
    reg = TrialRegistry(db_path=None)
    assert count_independent_families(reg, ["lone1", "lone2", "lone3"]) == 3


def test_count_collapses_duplicate_names_in_same_family():
    reg = _registry(("a", "b"))
    # a and b are the same family; listing them (with a repeat) is still 1 bet.
    assert count_independent_families(reg, ["a", "b", "a"]) == 1


def test_count_mixes_families_and_singletons():
    # {a,b} is one family; "solo" is an edge-less singleton -> 2 distinct bets.
    reg = _registry(("a", "b"))
    assert count_independent_families(reg, ["a", "b", "solo"]) == 2


def test_count_empty_input_is_zero():
    reg = _registry(("a", "b"))
    assert count_independent_families(reg, []) == 0


# ---------------------------------------------------------------------------
# read-only / purity
# ---------------------------------------------------------------------------


def test_analysis_does_not_mutate_registry():
    reg = _registry(("a", "b"), ("b", "c"))
    before = list_lineage_edges(reg)
    strategy_families(reg)
    family_of(reg, "a")
    count_independent_families(reg, ["a", "b", "c"])
    after = list_lineage_edges(reg)
    assert [e.edge_id for e in before] == [e.edge_id for e in after]
    assert len(after) == 2


# ---------------------------------------------------------------------------
# guard survival under -O (asserts stripped; guards must still raise)
# ---------------------------------------------------------------------------


def test_family_of_rejects_non_string_under_optimize():
    reg = TrialRegistry(db_path=None)
    with pytest.raises(TypeError):
        family_of(reg, 123)  # type: ignore[arg-type]


def test_count_rejects_non_string_member_under_optimize():
    reg = TrialRegistry(db_path=None)
    with pytest.raises(TypeError):
        count_independent_families(reg, ["ok", 5])  # type: ignore[list-item]
