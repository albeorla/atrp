"""Idea shape and completeness check: the mechanism-first contract every idea must meet.

Plain-English purpose: this is what a trading idea has to contain before finsys will even
consider it. The point is to block fluent-but-empty ideas -- a confident paragraph with
no testable substance. An idea only counts if it names a real-world effect, says who is
on the losing side of the trade, explains why that edge survives instead of being
competed away, and states a single observation that would prove the idea wrong. Missing
any of those is an instant rejection (charter sections 4.1 and 5; the no-fluent-fakes
rule and the format spec live in docs/idea_generator_design.md).

Stdlib-only by contract (foundation altitude): nothing here imports numpy/pandas/yaml.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class IdeaIncompleteError(Exception):
    """Raised when an idea is missing a mechanism-first required field.

    A complete-looking idea that cannot name its losing counterparty, its persistence
    reason, or a falsifier is not an idea we can validate -- it is a story. This error is
    the wall that keeps those out of the registry.
    """


@dataclass
class Idea:
    """A mechanism-first trading idea, as written by an outside generator.

    Plain @dataclass on purpose (like registry.schema.PreRegistration): construction never
    validates. Validation happens only in validate_idea, so a half-filled idea can be built
    and then rejected with a clear message.
    """

    # Identity and provenance.
    id: str
    created_at: str
    source: str

    # The mechanism-first core: this is the substance the wall protects.
    hypothesis: str
    losing_counterparty: str
    why_persists: str
    why_not_arbitraged: str
    falsifier: str

    # The registrable experiment shape (maps onto the registry pre-registration).
    candidate_desc: str
    metric: str
    threshold: dict[str, Any] = field(default_factory=dict)
    symbol_set: list[str] = field(default_factory=list)
    window: dict[str, Any] = field(default_factory=dict)

    # Free-form extra context; never required.
    notes: str = ""


# Each entry is (field_name, why_it_is_required_in_plain_english).
# These are the fields without which an idea cannot be validated, no matter how fluent.
_REQUIRED_TEXT_FIELDS: list[tuple[str, str]] = [
    (
        "hypothesis",
        "the real-world effect being claimed; without it there is nothing to test",
    ),
    (
        "losing_counterparty",
        "who systematically loses money on the other side; an edge with no loser is a "
        "story, not a trade",
    ),
    (
        "why_persists",
        "why the edge is not competed away (a structural reason, not 'others have not "
        "noticed'); this is the wall against wishful thinking",
    ),
    (
        "candidate_desc",
        "enough detail to reconstruct the strategy; a vague description cannot be backtested",
    ),
    (
        "metric",
        "the single primary ranking metric, fixed before any search (charter section 5)",
    ),
    (
        "falsifier",
        "one observation that would prove the idea wrong; an unfalsifiable idea can never "
        "fail and so can never be trusted",
    ),
]


def validate_idea(idea: Idea) -> None:
    """Raise IdeaIncompleteError if any mechanism-first field is missing or blank.

    Required text fields fail if empty or whitespace-only. The threshold must be a
    non-empty dict of machine-checkable numbers; an empty threshold is treated as
    'not fixed' and rejected, matching the registry's anti-goalpost-moving rule
    (charter section 4.3). Returns None on a complete idea.
    """
    missing: list[str] = []
    for name, _why in _REQUIRED_TEXT_FIELDS:
        value = getattr(idea, name)
        if not isinstance(value, str) or not value.strip():
            missing.append(name)
    if not isinstance(idea.threshold, dict) or idea.threshold == {}:
        missing.append("threshold")
    if missing:
        raise IdeaIncompleteError("idea incomplete: must fix " + ", ".join(missing))
    return None
