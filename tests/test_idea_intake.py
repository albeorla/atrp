"""Idea intake tests: the wall that turns an idea file into an OPEN pre-registration.

Plain-English purpose: these tests prove that a complete mechanism-first idea gets locked
into the registry as an OPEN pre-registration, and that a thin idea -- one missing who
loses money on the other side, or missing a falsifier -- is refused before anything is
written. They also prove the example idea file parses into every field and that a
real-money gate is still refused by the registry (charter sections 4.1, 4.3, and 5).

Every test is non-vacuous: removing the guard under test makes the test fail.

Stdlib-only; uses an in-memory SQLite registry like the other registry tests.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from intake.idea_schema import Idea, IdeaIncompleteError, validate_idea
from intake.ingest import ingest_idea, load_idea_file
from registry.schema import RegistryError
from registry.trial_registry import TrialRegistry

_EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "ideas" / "example_idea.toml"


def _registry() -> TrialRegistry:
    return TrialRegistry(db_path=None)


def _complete_idea(**overrides: object) -> Idea:
    base = dict(
        id="idea_test",
        created_at="2026-05-30T00:00:00+00:00",
        source="opus-direct",
        hypothesis="Forced index buying lifts newly added names above fair value.",
        losing_counterparty="Index funds and their investors, who buy price-insensitively.",
        why_persists="Funds are mandated to track the index, not to get a good price.",
        why_not_arbitraged="Limited capacity and noisy reversal timing keep the gap open.",
        falsifier="No post-inclusion underperformance vs a control basket after costs.",
        candidate_desc="Avoid the inflated added name; hold a matched control basket.",
        metric="deflated_sharpe_net_of_costs",
        threshold={"min_deflated_sharpe": 0.5, "max_drawdown": 0.15},
        symbol_set=["SPX_INCLUSION_EVENTS_US_LARGECAP"],
        window={"kind": "walk_forward", "train": "2010:2018", "test": "2019:2024"},
        notes="",
    )
    base.update(overrides)
    return Idea(**base)  # type: ignore[arg-type]


def test_complete_idea_ingests_to_an_open_preregistration() -> None:
    reg = _registry()
    idea = _complete_idea()
    prereg_id = ingest_idea(reg, idea, experiment_id="exp_inclusion")

    fetched = reg.get_preregistration(prereg_id)
    assert fetched.status == "open"
    assert fetched.consumed_by_trial_id is None
    assert fetched.experiment_id == "exp_inclusion"
    assert fetched.metric == "deflated_sharpe_net_of_costs"
    assert fetched.threshold_json == {"min_deflated_sharpe": 0.5, "max_drawdown": 0.15}
    # The mechanism-first fields are carried into the hypothesis text, not lost.
    assert "LOSING COUNTERPARTY:" in fetched.hypothesis
    assert "FALSIFIER:" in fetched.hypothesis
    reg.close()


def test_caller_supplied_created_at_is_preserved() -> None:
    reg = _registry()
    idea = _complete_idea(created_at="2026-05-30T12:34:56+00:00")
    prereg_id = ingest_idea(reg, idea, experiment_id="exp_ts")

    assert reg.get_preregistration(prereg_id).created_at == "2026-05-30T12:34:56+00:00"
    reg.close()


@pytest.mark.parametrize(
    "blank_field",
    ["losing_counterparty", "falsifier", "why_persists", "hypothesis", "candidate_desc"],
)
def test_idea_missing_mechanism_field_is_rejected(blank_field: str) -> None:
    reg = _registry()
    idea = _complete_idea(**{blank_field: "   "})
    with pytest.raises(IdeaIncompleteError) as excinfo:
        ingest_idea(reg, idea, experiment_id="exp_bad")
    assert blank_field in str(excinfo.value)
    # Nothing was written because validation runs before the registry write-door.
    assert reg.conn.execute("SELECT COUNT(*) AS n FROM pre_registrations").fetchone()["n"] == 0
    reg.close()


def test_empty_threshold_is_rejected_as_not_fixed() -> None:
    idea = _complete_idea(threshold={})
    with pytest.raises(IdeaIncompleteError) as excinfo:
        validate_idea(idea)
    assert "threshold" in str(excinfo.value)


def test_example_idea_file_parses_all_fields() -> None:
    idea = load_idea_file(str(_EXAMPLE_PATH))
    assert idea.id == "idea_sp500_index_inclusion_2026-05-30"
    assert idea.source == "opus-direct"
    assert "index" in idea.hypothesis.lower()
    assert idea.losing_counterparty.strip()
    assert idea.why_persists.strip()
    assert idea.why_not_arbitraged.strip()
    assert idea.falsifier.strip()
    assert idea.metric == "deflated_sharpe_net_of_costs"
    assert idea.threshold["min_deflated_sharpe"] == pytest.approx(0.5)
    assert idea.symbol_set == ["SPX_INCLUSION_EVENTS_US_LARGECAP"]
    assert idea.window["kind"] == "walk_forward"
    # The packaged example is itself a complete, ingestable idea.
    validate_idea(idea)


def test_example_idea_file_ingests_into_the_registry() -> None:
    reg = _registry()
    idea = load_idea_file(str(_EXAMPLE_PATH))
    prereg_id = ingest_idea(reg, idea, experiment_id="exp_example")
    assert reg.get_preregistration(prereg_id).status == "open"
    reg.close()


def test_forbidden_real_money_gate_is_refused_by_registry() -> None:
    reg = _registry()
    idea = _complete_idea()
    with pytest.raises(RegistryError):
        ingest_idea(reg, idea, experiment_id="exp_live", gate="small_live")
    reg.close()


def test_idea_is_a_plain_dataclass_that_builds_invalid() -> None:
    # Mirrors PreRegistration: construction never validates; only validate_idea does.
    thin = Idea(
        id="x",
        created_at="",
        source="",
        hypothesis="",
        losing_counterparty="",
        why_persists="",
        why_not_arbitraged="",
        falsifier="",
        candidate_desc="",
        metric="",
    )
    assert dataclasses.is_dataclass(thin)
    with pytest.raises(IdeaIncompleteError):
        validate_idea(thin)
