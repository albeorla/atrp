"""Read an idea file and lock it into the registry as an OPEN pre-registration.

Plain-English purpose: this is the one sanctioned path from a generator-written idea file
to a locked entry in the Global Trial Registry. It parses the file, runs the
mechanism-first completeness check, and then hands the idea to the registry's
pre-registration write-door. After that the idea is frozen and the existing validation
gauntlet owns it (charter sections 4.1, 4.3, and 5).

The wall is physical: this module imports nothing from the generator, calls no model, and
makes no network calls. Its only input is a file on disk (format spec in
docs/idea_generator_design.md).

Stdlib-only by contract (foundation altitude): TOML is read with the standard-library
tomllib (Python >= 3.11). Nothing here imports numpy/pandas/yaml.
"""

from __future__ import annotations

import tomllib
from typing import TYPE_CHECKING, Any

from registry.schema import PreRegistration

from intake.idea_schema import Idea, validate_idea

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry


def load_idea_file(path: str) -> Idea:
    """Parse a TOML idea file into an Idea (no validation; that happens at ingest).

    Missing optional fields default to empty; missing required fields stay empty so that
    validate_idea, not the parser, produces the clear rejection message.
    """
    with open(path, "rb") as fh:
        data: dict[str, Any] = tomllib.load(fh)
    return Idea(
        id=str(data.get("id", "")),
        created_at=str(data.get("created_at", "")),
        source=str(data.get("source", "")),
        hypothesis=str(data.get("hypothesis", "")),
        losing_counterparty=str(data.get("losing_counterparty", "")),
        why_persists=str(data.get("why_persists", "")),
        why_not_arbitraged=str(data.get("why_not_arbitraged", "")),
        falsifier=str(data.get("falsifier", "")),
        candidate_desc=str(data.get("candidate_desc", "")),
        metric=str(data.get("metric", "")),
        threshold=dict(data.get("threshold", {})),
        symbol_set=list(data.get("symbol_set", [])),
        window=dict(data.get("window", {})),
        notes=str(data.get("notes", "")),
    )


def _mechanism_hypothesis(idea: Idea) -> str:
    """Fold the mechanism-first fields into one structured hypothesis string.

    The registry's pre-registration table has no dedicated columns for who-loses,
    why-it-persists, why-not-arbitraged, or the falsifier, so we carry them inside the
    hypothesis text as labeled lines. Nothing from the idea is lost on the way in.
    """
    lines = [
        f"HYPOTHESIS: {idea.hypothesis.strip()}",
        f"LOSING COUNTERPARTY: {idea.losing_counterparty.strip()}",
        f"WHY IT PERSISTS: {idea.why_persists.strip()}",
    ]
    if idea.why_not_arbitraged.strip():
        lines.append(f"WHY NOT ARBITRAGED AWAY: {idea.why_not_arbitraged.strip()}")
    lines.append(f"FALSIFIER: {idea.falsifier.strip()}")
    if idea.source.strip():
        lines.append(f"SOURCE: {idea.source.strip()}")
    return "\n".join(lines)


def ingest_idea(
    registry: "TrialRegistry",
    idea: Idea,
    experiment_id: str,
    gate: str = "research",
) -> str:
    """Validate an idea and lock it as an OPEN pre-registration; return the prereg_id.

    Validation runs first (raises IdeaIncompleteError on a thin idea), then the registry's
    own write-door runs (which re-checks its four locked fields and refuses real-money
    gates). The caller owns the experiment_id string -- the registry never looks it up.
    """
    validate_idea(idea)
    prereg = PreRegistration(
        experiment_id=experiment_id,
        candidate_desc=idea.candidate_desc,
        metric=idea.metric,
        threshold_json=idea.threshold,
        hypothesis=_mechanism_hypothesis(idea),
        symbol_set_json=idea.symbol_set or None,
        window_json=idea.window or None,
        gate=gate,
        created_at=idea.created_at or None,
    )
    return registry.create_preregistration(prereg)
