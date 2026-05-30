"""Record schemas, SQLite DDL, typed exceptions, and the trial-kind enum for the
Global Trial Registry.

Plain-English purpose: this file defines exactly what the platform writes down
about every experiment it runs. The registry is the platform's memory of every
strategy, parameter sweep, holdout peek, and promotion decision, so that no
strategy can ever claim a result that was not logged. This module fixes the
shape of those records (the dataclasses), the database tables that store them
(the DDL strings), the errors raised when something tries to run off the books
(the exceptions), and the fixed list of experiment kinds (the enum).

Stdlib-only by contract (foundation altitude): nothing here imports numpy,
pandas, or pyyaml. See docs/foundation_charter.md section 4.1.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Typed exceptions
# ---------------------------------------------------------------------------


class RegistryError(Exception):
    """Base error for any registry rule violation.

    Raised when a write would be invalid (e.g. a trial missing one of the five
    mandatory provenance fields), or when a referenced record is in the wrong
    state to be acted on.
    """


class UnregisteredExperimentError(RegistryError):
    """Raised when code tries to run an experiment with no matching OPEN
    pre-registration.

    This is the fail-closed mechanism: unregistered experiments are impossible
    by default. See docs/foundation_charter.md section 4.3.
    """


class BudgetExhaustedError(RegistryError):
    """Raised when a spend would overdraw the family-wise error budget.

    When the alpha budget is exhausted, no further promotion is allowed without
    an explicit, logged reset/re-derivation protocol. See charter section 4.4.
    """


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TrialKind(str, enum.Enum):
    """The fixed set of experiment kinds a trial row may record.

    Inherits from ``str`` so values serialize directly as their text in SQLite
    and JSON without extra conversion. See charter section 4.1 (trials.kind).
    """

    BACKTEST = "backtest"
    SEARCH = "search"
    WALK_FORWARD = "walk_forward"
    ROBUSTNESS = "robustness"
    REGIME = "regime"
    HOLDOUT_TOUCH = "holdout_touch"
    ML = "ml"
    PORTFOLIO = "portfolio"
    REALITY_CHECK = "reality_check"
    OTHER = "other"


# Backwards/forwards-compatible alias: the charter refers to "the kind enum".
Kind = TrialKind


# ---------------------------------------------------------------------------
# Canonical decision/gate vocabularies (write-door guards)
# ---------------------------------------------------------------------------

# The only verdicts a decision row may carry. Exact uppercase canonical strings;
# the registry stores them byte-identical (no trimming, casing, or aliasing).
VALID_VERDICTS: frozenset[str] = frozenset({"GO", "NO_GO", "HOLD"})

# The four named promotion gates in the charter (research -> paper -> small_live
# -> scale).
VALID_GATES: frozenset[str] = frozenset({"research", "paper", "small_live", "scale"})

# The only gates a row may be persisted at in this research-only build. The two
# real-money gates are design-only and unreachable here (real money disabled;
# paper is the ceiling).
RESEARCH_BUILD_GATES: frozenset[str] = frozenset({"research", "paper"})

# Real-money gates: known names, but DESIGN-ONLY in this build. A write at one of
# these is refused even though the gate name is recognized.
FORBIDDEN_GATES: frozenset[str] = frozenset({"small_live", "scale"})


def canonical_kind(kind: TrialKind | str) -> str:
    """Validate a trial ``kind`` and return its canonical string value.

    Accepts a :class:`TrialKind` member or a string exactly equal to one of the
    TrialKind values (e.g. ``"backtest"``). Rejects anything else - an unknown
    name, wrong casing (``"Backtest"``), or an empty string - by raising
    :class:`RegistryError` naming the bad kind and listing the valid kinds. No
    normalization (no trimming or casing): the match must be exact. Stdlib-only.
    """
    if isinstance(kind, TrialKind):
        return kind.value
    valid = tuple(k.value for k in TrialKind)
    if isinstance(kind, str) and kind in valid:
        return kind
    raise RegistryError(
        f"invalid trial kind {kind!r}: must be a TrialKind or one of "
        + ", ".join(valid)
    )


def validate_gate(gate: str) -> None:
    """Raise :class:`RegistryError` unless ``gate`` is a persistable gate here.

    Two layers of guard, in order:
    - Unknown gate (not one of the four charter gates) -> RegistryError.
    - A recognized real-money gate (``small_live`` / ``scale``) -> RegistryError
      that REFUSES to persist the row because this is a research-only build
      (real money is disabled; paper trading is the ceiling). This fires even
      though the gate name is "known". Net effect: only research/paper persist.

    Stdlib-only; used by both the decision and pre-registration write-doors.
    """
    if gate not in VALID_GATES:
        raise RegistryError(
            f"unknown gate {gate!r}: must be one of "
            + ", ".join(sorted(VALID_GATES))
        )
    if gate in FORBIDDEN_GATES:
        raise RegistryError(
            f"refusing to persist a real-money-gate decision at gate {gate!r}: "
            "this is a research-only build (real money is disabled, paper "
            "trading is the ceiling); only "
            + " / ".join(sorted(RESEARCH_BUILD_GATES))
            + " gates are persistable"
        )


# ---------------------------------------------------------------------------
# Record dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TrialRecord:
    """One logged experiment run (a row of the ``trials`` table).

    The five provenance fields (``data_source``, ``data_hash``, ``code_version``,
    ``seed``, ``config_hash``) are mandatory and non-null on every trial; a trial
    missing any of them is rejected at write time (charter section 4.1).

    JSON-shaped fields are carried as plain Python objects (dict/list) on the
    dataclass and serialized to TEXT columns by the registry; ``None`` means the
    column stays NULL.
    """

    experiment_id: str
    kind: TrialKind | str
    strategy_name: str
    # Mandatory non-null provenance fields:
    data_source: str
    data_hash: str
    code_version: str
    seed: int
    config_hash: str
    # Optional / nullable fields:
    trial_id: Optional[str] = None
    prereg_id: Optional[str] = None
    params_json: Optional[dict[str, Any]] = None
    symbol_set_json: Optional[list[Any]] = None
    window_json: Optional[dict[str, Any]] = None
    code_dirty: bool = False
    ranking_metric: Optional[str] = None
    objective: Optional[str] = None
    thresholds_json: Optional[dict[str, Any]] = None
    result_json: Optional[dict[str, Any]] = None
    created_at: Optional[str] = None
    notes: Optional[str] = None


@dataclass
class PreRegistration:
    """A pre-registration: what a candidate must commit to BEFORE seeing results.

    A pre-registration must fix ``candidate_desc``, ``metric``, and a
    ``threshold`` before it can be consumed by a trial (charter section 4.2/4.3).
    ``status`` moves open -> consumed (or open -> rejected).
    """

    experiment_id: str
    candidate_desc: str
    metric: str
    threshold_json: dict[str, Any]
    prereg_id: Optional[str] = None
    hypothesis: Optional[str] = None
    symbol_set_json: Optional[list[Any]] = None
    window_json: Optional[dict[str, Any]] = None
    gate: str = "research"  # research | paper | small_live | scale
    created_at: Optional[str] = None
    status: str = "open"  # open | consumed | rejected
    consumed_by_trial_id: Optional[str] = None


@dataclass
class Decision:
    """A logged GO / NO_GO / HOLD verdict for an experiment at a gate.

    Every promotion decision spends from the family-wise error budget; the
    amount spent is recorded in ``alpha_spent`` and (when persisted) in the
    budget ledger. See charter sections 4.1 and 7.
    """

    experiment_id: str
    verdict: str  # GO | NO_GO | HOLD
    gate: str
    rationale: str
    decision_id: Optional[str] = None
    prereg_id: Optional[str] = None
    evidence_json: Optional[dict[str, Any]] = None
    alpha_spent: float = 0.0
    created_at: Optional[str] = None


@dataclass
class ErrorBudgetRow:
    """One named family-wise alpha budget (a row of the ``error_budget`` table).

    Tracks total alpha allotted and the running amount spent. Default
    ``alpha_total`` is 0.05 (charter section 4.4).
    """

    name: str
    alpha_total: float = 0.05
    alpha_spent: float = 0.0
    budget_id: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


@dataclass
class HoldoutTouch:
    """A record that the locked holdout set was touched for a candidate.

    Schema only at foundation altitude; the Stage-11 holdout engine fills the
    behavior. Foundation provides the schema plus an append/list API.
    See charter section 4.1.
    """

    prereg_id: str
    candidate_desc: str
    metric: str
    threshold_json: dict[str, Any]
    as_of_start: str
    as_of_end: str
    holdout_touch_id: Optional[str] = None
    result_json: Optional[dict[str, Any]] = None
    alpha_spent: float = 0.0
    created_at: Optional[str] = None


@dataclass
class LineageEdge:
    """A parent -> child relationship between strategies (a derivation step).

    Schema only at foundation altitude; the Stage-9 lineage graph fills the
    analysis (used to haircut effective trial counts). Foundation provides the
    schema plus an append/list API. See charter section 4.1.
    """

    parent_strategy: str
    child_strategy: str
    reason: str
    motivation: str  # theory | failed_result | post_holdout | other
    edge_id: Optional[str] = None
    param_changes_json: Optional[dict[str, Any]] = None
    created_at: Optional[str] = None


# ---------------------------------------------------------------------------
# Mandatory-field contract for trials
# ---------------------------------------------------------------------------

# The five provenance fields that must be present and non-null on every trial.
# Used by TrialRegistry.register_trial to reject off-the-books experiments.
MANDATORY_TRIAL_FIELDS: tuple[str, ...] = (
    "data_source",
    "data_hash",
    "code_version",
    "seed",
    "config_hash",
)


# ---------------------------------------------------------------------------
# SQLite DDL strings (one CREATE TABLE per registry table)
# ---------------------------------------------------------------------------

DDL_TRIALS = """
CREATE TABLE IF NOT EXISTS trials (
    trial_id        TEXT PRIMARY KEY,
    experiment_id   TEXT NOT NULL,
    prereg_id       TEXT,
    kind            TEXT NOT NULL,
    strategy_name   TEXT,
    params_json     TEXT,
    symbol_set_json TEXT,
    window_json     TEXT,
    data_source     TEXT NOT NULL,
    data_hash       TEXT NOT NULL,
    code_version    TEXT NOT NULL,
    code_dirty      INTEGER NOT NULL DEFAULT 0,
    seed            INTEGER NOT NULL,
    config_hash     TEXT NOT NULL,
    ranking_metric  TEXT,
    objective       TEXT,
    thresholds_json TEXT,
    result_json     TEXT,
    created_at      TEXT,
    notes           TEXT
);
"""

DDL_PRE_REGISTRATIONS = """
CREATE TABLE IF NOT EXISTS pre_registrations (
    prereg_id            TEXT PRIMARY KEY,
    experiment_id        TEXT NOT NULL,
    hypothesis           TEXT,
    candidate_desc       TEXT NOT NULL,
    metric               TEXT NOT NULL,
    threshold_json       TEXT NOT NULL,
    symbol_set_json      TEXT,
    window_json          TEXT,
    gate                 TEXT NOT NULL DEFAULT 'research',
    created_at           TEXT,
    status               TEXT NOT NULL DEFAULT 'open',
    consumed_by_trial_id TEXT
);
"""

DDL_DECISIONS = """
CREATE TABLE IF NOT EXISTS decisions (
    decision_id   TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    prereg_id     TEXT,
    verdict       TEXT NOT NULL,
    gate          TEXT NOT NULL,
    rationale     TEXT,
    evidence_json TEXT,
    alpha_spent   REAL NOT NULL DEFAULT 0.0,
    created_at    TEXT
);
"""

DDL_ERROR_BUDGET = """
CREATE TABLE IF NOT EXISTS error_budget (
    budget_id   TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    alpha_total REAL NOT NULL,
    alpha_spent REAL NOT NULL DEFAULT 0.0,
    created_at  TEXT,
    updated_at  TEXT
);
"""

DDL_BUDGET_LEDGER = """
CREATE TABLE IF NOT EXISTS budget_ledger (
    entry_id         TEXT PRIMARY KEY,
    budget_id        TEXT NOT NULL,
    decision_id      TEXT,
    holdout_touch_id TEXT,
    alpha_delta      REAL NOT NULL,
    reason           TEXT,
    created_at       TEXT
);
"""

DDL_HOLDOUT_TOUCHES = """
CREATE TABLE IF NOT EXISTS holdout_touches (
    holdout_touch_id TEXT PRIMARY KEY,
    prereg_id        TEXT,
    candidate_desc   TEXT,
    metric           TEXT,
    threshold_json   TEXT,
    as_of_start      TEXT,
    as_of_end        TEXT,
    result_json      TEXT,
    alpha_spent      REAL NOT NULL DEFAULT 0.0,
    created_at       TEXT
);
"""

DDL_LINEAGE_EDGES = """
CREATE TABLE IF NOT EXISTS lineage_edges (
    edge_id            TEXT PRIMARY KEY,
    parent_strategy    TEXT NOT NULL,
    child_strategy     TEXT NOT NULL,
    reason             TEXT,
    motivation         TEXT,
    param_changes_json TEXT,
    created_at         TEXT
);
"""

# Ordered list of every DDL statement; the registry runs these to build the
# full schema idempotently.
ALL_DDL: tuple[str, ...] = (
    DDL_TRIALS,
    DDL_PRE_REGISTRATIONS,
    DDL_DECISIONS,
    DDL_ERROR_BUDGET,
    DDL_BUDGET_LEDGER,
    DDL_HOLDOUT_TOUCHES,
    DDL_LINEAGE_EDGES,
)
