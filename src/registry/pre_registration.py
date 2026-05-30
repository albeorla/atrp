"""Pre-registration: commit to what a candidate must beat BEFORE seeing results.

Plain-English purpose: before a strategy is allowed to run, the researcher must
write down, up front, what they are testing (the candidate), which number
decides success (the metric), and the bar it must clear (the threshold). Only
then can a trial "consume" that pre-registration. This stops the platform from
moving the goalposts after seeing results, which is the single most common way
backtests lie. See docs/foundation_charter.md sections 4.2 and 4.3.

Functions here take a :class:`TrialRegistry` so they share its single SQLite
connection. Stdlib-only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from registry.schema import PreRegistration, RegistryError, validate_gate
from registry.trial_registry import _dumps, _loads, _short_hash, _utcnow_iso

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry


def _slug(text: str) -> str:
    """Make a short, file-safe slug from free text for use inside an id."""
    keep = []
    for ch in (text or "").lower():
        if ch.isalnum():
            keep.append(ch)
        elif ch in (" ", "-", "_") and keep and keep[-1] != "_":
            keep.append("_")
    slug = "".join(keep).strip("_")
    return (slug or "candidate")[:24]


def _require_prereg_fields(p: PreRegistration) -> None:
    """Raise if a pre-registration has not fixed candidate, metric, threshold.

    A pre-registration must fix ``candidate_desc`` + ``metric`` + ``threshold``
    before it can be created/consumed (charter 4.3). Empty strings and empty
    threshold dicts count as not-fixed.
    """
    missing = []
    if not (p.candidate_desc and p.candidate_desc.strip()):
        missing.append("candidate_desc")
    if not (p.metric and p.metric.strip()):
        missing.append("metric")
    if p.threshold_json is None or p.threshold_json == {}:
        missing.append("threshold_json")
    if missing:
        raise RegistryError(
            "pre-registration incomplete: must fix " + ", ".join(missing)
        )


def create_preregistration(registry: "TrialRegistry", p: PreRegistration) -> str:
    """Insert a new OPEN pre-registration; return its ``prereg_id``.

    Enforces that candidate description, metric, and threshold are all fixed up
    front (charter 4.3). The gate must be a known charter gate and not a
    real-money gate (``small_live`` / ``scale``), which this research-only build
    refuses to persist. A freshly created pre-registration is always ``open``.
    """
    _require_prereg_fields(p)
    validate_gate(p.gate)

    if p.created_at is None:
        p.created_at = _utcnow_iso()
    if p.prereg_id is None:
        suffix = _short_hash(p.experiment_id, p.candidate_desc, p.metric, length=6)
        date = p.created_at[:10].replace("-", "")
        p.prereg_id = f"prereg_{date}_{_slug(p.candidate_desc)}_{suffix}"
    # A new pre-registration is open and unconsumed by contract.
    p.status = "open"
    p.consumed_by_trial_id = None

    registry.conn.execute(
        """
        INSERT INTO pre_registrations (
            prereg_id, experiment_id, hypothesis, candidate_desc, metric,
            threshold_json, symbol_set_json, window_json, gate, created_at,
            status, consumed_by_trial_id
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        (
            p.prereg_id,
            p.experiment_id,
            p.hypothesis,
            p.candidate_desc,
            p.metric,
            _dumps(p.threshold_json),
            _dumps(p.symbol_set_json),
            _dumps(p.window_json),
            p.gate,
            p.created_at,
            p.status,
            p.consumed_by_trial_id,
        ),
    )
    registry.conn.commit()
    return p.prereg_id


def get_preregistration(registry: "TrialRegistry", prereg_id: str) -> PreRegistration:
    """Fetch one pre-registration by id; raise if not found."""
    row = registry.conn.execute(
        "SELECT * FROM pre_registrations WHERE prereg_id = ?", (prereg_id,)
    ).fetchone()
    if row is None:
        raise RegistryError(f"no pre-registration with id {prereg_id!r}")
    return PreRegistration(
        prereg_id=row["prereg_id"],
        experiment_id=row["experiment_id"],
        hypothesis=row["hypothesis"],
        candidate_desc=row["candidate_desc"],
        metric=row["metric"],
        threshold_json=_loads(row["threshold_json"]),
        symbol_set_json=_loads(row["symbol_set_json"]),
        window_json=_loads(row["window_json"]),
        gate=row["gate"],
        created_at=row["created_at"],
        status=row["status"],
        consumed_by_trial_id=row["consumed_by_trial_id"],
    )


def consume_preregistration(
    registry: "TrialRegistry", prereg_id: str, trial_id: str
) -> None:
    """Move a pre-registration from open -> consumed, linking the trial.

    Raises :class:`RegistryError` if the pre-registration does not exist or is
    not currently open (it cannot be consumed twice, nor after rejection), and
    re-checks that candidate/metric/threshold were fixed.
    """
    p = get_preregistration(registry, prereg_id)
    if p.status != "open":
        raise RegistryError(
            f"pre-registration {prereg_id!r} is {p.status!r}, not open; "
            "cannot consume"
        )
    _require_prereg_fields(p)
    registry.conn.execute(
        """
        UPDATE pre_registrations
           SET status = 'consumed', consumed_by_trial_id = ?
         WHERE prereg_id = ? AND status = 'open'
        """,
        (trial_id, prereg_id),
    )
    registry.conn.commit()
