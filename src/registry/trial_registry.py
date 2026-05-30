"""The Global Trial Registry: SQLite-backed source of truth for every experiment.

Plain-English purpose: this is the platform's logbook. Before any backtest,
parameter sweep, or holdout peek can run, it must be written here, and every
result and promotion decision lands here too. Nothing is allowed to run "off the
books." This class owns the single SQLite file (or an in-memory database for
tests) and provides the read/write API the rest of the platform depends on.

Stdlib-only by contract: uses ``sqlite3``, ``json``, ``hashlib``, ``datetime``.
See docs/foundation_charter.md section 4.2.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

from registry.schema import (
    ALL_DDL,
    MANDATORY_TRIAL_FIELDS,
    Decision,
    PreRegistration,
    VALID_VERDICTS,
    RegistryError,
    TrialKind,
    TrialRecord,
    canonical_kind,
    validate_gate,
)


# ---------------------------------------------------------------------------
# Small stdlib helpers (shared shape used across registry modules)
# ---------------------------------------------------------------------------


def _utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string.

    Used only to stamp ``created_at`` when a caller did not supply one. The
    reproducibility standard prefers caller-supplied timestamps for logged
    decision-critical records (charter section 3); this is a convenience
    fallback for bookkeeping rows.
    """
    return datetime.now(timezone.utc).isoformat()


def _dumps(value: Any) -> Optional[str]:
    """Serialize a JSON-shaped field to canonical text, or None -> NULL."""
    if value is None:
        return None
    return json.dumps(value, sort_keys=True, ensure_ascii=True)


def _loads(text: Optional[str]) -> Any:
    """Deserialize a TEXT JSON column, tolerating NULL."""
    if text is None:
        return None
    return json.loads(text)


def _short_hash(*parts: Any, length: int = 8) -> str:
    """Return the first ``length`` hex chars of the SHA-256 of the joined parts.

    Used to build deterministic id suffixes from a trial/prereg's content.
    """
    payload = "|".join("" if p is None else str(p) for p in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


class TrialRegistry:
    """SQLite-backed Global Trial Registry.

    Pass ``db_path=None`` or ``":memory:"`` for an in-memory database (used by
    tests). The connection is opened on construction and reused; callers should
    treat one ``TrialRegistry`` instance as one open registry.
    """

    def __init__(self, db_path: str | None = None) -> None:
        # None or ":memory:" both mean an in-memory database.
        self.db_path = db_path if db_path not in (None, ":memory:") else ":memory:"
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        # Enforce foreign-keyless integrity through application logic; keep
        # connection in autocommit-by-statement mode via explicit commits.
        self.init_schema()

    # ------------------------------------------------------------------ schema

    def init_schema(self) -> None:
        """Create every registry table if it does not already exist (idempotent)."""
        cur = self.conn.cursor()
        for ddl in ALL_DDL:
            cur.execute(ddl)
        self.conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()

    # ------------------------------------------------------------------ trials

    def _new_trial_id(self, record: TrialRecord) -> str:
        """Build a deterministic trial id from the record's content."""
        suffix = _short_hash(
            record.experiment_id,
            record.config_hash,
            record.data_hash,
            record.seed,
            record.created_at or "",
            length=8,
        )
        return f"trial_{record.experiment_id}_{suffix}"

    def register_trial(self, record: TrialRecord) -> str:
        """Validate and insert a trial; return its ``trial_id``.

        Rejects (raises :class:`RegistryError`) if any of the five mandatory
        provenance fields is missing or null: ``data_source``, ``data_hash``,
        ``code_version``, ``seed``, ``config_hash``. ``seed`` of ``0`` is a valid
        seed and is NOT treated as missing; only ``None`` (and empty strings for
        the text fields) count as missing.
        """
        missing = []
        for fname in MANDATORY_TRIAL_FIELDS:
            value = getattr(record, fname, None)
            if value is None:
                missing.append(fname)
            elif isinstance(value, str) and value.strip() == "":
                missing.append(fname)
        if missing:
            raise RegistryError(
                "trial rejected: missing mandatory non-null field(s): "
                + ", ".join(missing)
            )

        # Validate the kind: a TrialKind member or an exact TrialKind value
        # string. Anything else (unknown name, wrong case, empty) is rejected.
        kind_value = canonical_kind(record.kind)

        if record.created_at is None:
            record.created_at = _utcnow_iso()
        if record.trial_id is None:
            record.trial_id = self._new_trial_id(record)

        self.conn.execute(
            """
            INSERT INTO trials (
                trial_id, experiment_id, prereg_id, kind, strategy_name,
                params_json, symbol_set_json, window_json,
                data_source, data_hash, code_version, code_dirty, seed,
                config_hash, ranking_metric, objective, thresholds_json,
                result_json, created_at, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                record.trial_id,
                record.experiment_id,
                record.prereg_id,
                kind_value,
                record.strategy_name,
                _dumps(record.params_json),
                _dumps(record.symbol_set_json),
                _dumps(record.window_json),
                record.data_source,
                record.data_hash,
                record.code_version,
                1 if record.code_dirty else 0,
                record.seed,
                record.config_hash,
                record.ranking_metric,
                record.objective,
                _dumps(record.thresholds_json),
                _dumps(record.result_json),
                record.created_at,
                record.notes,
            ),
        )
        self.conn.commit()
        return record.trial_id

    def _row_to_trial(self, row: sqlite3.Row) -> TrialRecord:
        """Rebuild a :class:`TrialRecord` from a ``trials`` row."""
        return TrialRecord(
            trial_id=row["trial_id"],
            experiment_id=row["experiment_id"],
            prereg_id=row["prereg_id"],
            kind=row["kind"],
            strategy_name=row["strategy_name"],
            params_json=_loads(row["params_json"]),
            symbol_set_json=_loads(row["symbol_set_json"]),
            window_json=_loads(row["window_json"]),
            data_source=row["data_source"],
            data_hash=row["data_hash"],
            code_version=row["code_version"],
            code_dirty=bool(row["code_dirty"]),
            seed=row["seed"],
            config_hash=row["config_hash"],
            ranking_metric=row["ranking_metric"],
            objective=row["objective"],
            thresholds_json=_loads(row["thresholds_json"]),
            result_json=_loads(row["result_json"]),
            created_at=row["created_at"],
            notes=row["notes"],
        )

    def get_trial(self, trial_id: str) -> TrialRecord:
        """Fetch one trial by id; raise :class:`RegistryError` if not found."""
        row = self.conn.execute(
            "SELECT * FROM trials WHERE trial_id = ?", (trial_id,)
        ).fetchone()
        if row is None:
            raise RegistryError(f"no trial with id {trial_id!r}")
        return self._row_to_trial(row)

    @staticmethod
    def _filter_clause(filters: dict[str, Any]) -> tuple[str, list[Any]]:
        """Build a parameterized WHERE clause from simple equality filters.

        Only known scalar trial columns are accepted as filter keys; this keeps
        the query safe and predictable. Unknown keys raise to surface typos.
        """
        allowed = {
            "experiment_id",
            "prereg_id",
            "kind",
            "strategy_name",
            "data_source",
            "data_hash",
            "code_version",
            "seed",
            "config_hash",
            "ranking_metric",
            "objective",
        }
        clauses: list[str] = []
        values: list[Any] = []
        for key, value in filters.items():
            if key not in allowed:
                raise RegistryError(f"unknown trial filter {key!r}")
            if isinstance(value, TrialKind):
                value = value.value
            clauses.append(f"{key} = ?")
            values.append(value)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, values

    def list_trials(self, **filters: Any) -> list[TrialRecord]:
        """Return trials matching equality filters, oldest first."""
        where, values = self._filter_clause(filters)
        rows = self.conn.execute(
            f"SELECT * FROM trials{where} ORDER BY created_at ASC, trial_id ASC",
            values,
        ).fetchall()
        return [self._row_to_trial(r) for r in rows]

    def count_trials(self, **filters: Any) -> int:
        """Return the number of trials matching equality filters."""
        where, values = self._filter_clause(filters)
        row = self.conn.execute(
            f"SELECT COUNT(*) AS n FROM trials{where}", values
        ).fetchone()
        return int(row["n"])

    # --------------------------------------------------------------- decisions

    def log_decision(self, decision: Decision) -> str:
        """Insert a GO/NO_GO/HOLD decision; return its ``decision_id``.

        Validates BEFORE any write, so a rejected decision leaves no row:
        - ``verdict`` must be EXACTLY one of ``GO`` / ``NO_GO`` / ``HOLD`` (no
          trimming, casing, or aliasing; the stored verdict is byte-identical).
        - ``gate`` must be a known charter gate and must not be a real-money
          gate (``small_live`` / ``scale``), which this research-only build
          refuses to persist. See :func:`registry.schema.validate_gate`.
        """
        if decision.verdict not in VALID_VERDICTS:
            raise RegistryError(
                f"invalid decision verdict {decision.verdict!r}: must be exactly "
                "one of " + ", ".join(sorted(VALID_VERDICTS))
            )
        validate_gate(decision.gate)
        if decision.created_at is None:
            decision.created_at = _utcnow_iso()
        if decision.decision_id is None:
            suffix = _short_hash(
                decision.experiment_id,
                decision.verdict,
                decision.gate,
                decision.created_at,
                length=6,
            )
            date = decision.created_at[:10].replace("-", "")
            decision.decision_id = f"dec_{date}_{suffix}"
        self.conn.execute(
            """
            INSERT INTO decisions (
                decision_id, experiment_id, prereg_id, verdict, gate,
                rationale, evidence_json, alpha_spent, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                decision.decision_id,
                decision.experiment_id,
                decision.prereg_id,
                decision.verdict,
                decision.gate,
                decision.rationale,
                _dumps(decision.evidence_json),
                decision.alpha_spent,
                decision.created_at,
            ),
        )
        self.conn.commit()
        return decision.decision_id

    def _row_to_decision(self, row: sqlite3.Row) -> Decision:
        """Rebuild a :class:`Decision` from a ``decisions`` row.

        Parses the ``evidence_json`` TEXT column back to a Python object and
        casts ``alpha_spent`` to ``float`` so the reconstructed dataclass is
        byte-equivalent in shape to what was logged. This is the read side the
        reproducibility audit relies on: the recorded verdict plus the stored
        evidence must be enough to re-derive the GO/NO-GO call.
        """
        return Decision(
            experiment_id=row["experiment_id"],
            verdict=row["verdict"],
            gate=row["gate"],
            rationale=row["rationale"],
            decision_id=row["decision_id"],
            prereg_id=row["prereg_id"],
            evidence_json=_loads(row["evidence_json"]),
            alpha_spent=float(row["alpha_spent"]),
            created_at=row["created_at"],
        )

    def get_decision(self, decision_id: str) -> Decision:
        """Fetch one decision by id; raise :class:`RegistryError` if not found."""
        row = self.conn.execute(
            "SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)
        ).fetchone()
        if row is None:
            raise RegistryError(f"no decision with id {decision_id!r}")
        return self._row_to_decision(row)

    @staticmethod
    def _decision_filter_clause(filters: dict[str, Any]) -> tuple[str, list[Any]]:
        """Build a parameterized WHERE clause from simple equality filters.

        Only the scalar decision columns a reviewer would slice on are accepted
        as filter keys (``experiment_id`` / ``verdict`` / ``gate`` /
        ``prereg_id``); this keeps the query safe and predictable. Unknown keys
        raise to surface typos, mirroring the trials filter style.
        """
        allowed = {
            "experiment_id",
            "verdict",
            "gate",
            "prereg_id",
        }
        clauses: list[str] = []
        values: list[Any] = []
        for key, value in filters.items():
            if key not in allowed:
                raise RegistryError(f"unknown decision filter {key!r}")
            clauses.append(f"{key} = ?")
            values.append(value)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, values

    def list_decisions(self, **filters: Any) -> list[Decision]:
        """Return decisions matching equality filters, oldest first.

        Optionally narrowed by any of ``experiment_id`` / ``verdict`` / ``gate``
        / ``prereg_id``. Ordered ``created_at`` ascending then ``decision_id``
        ascending so a reviewer reads decisions in the order they were made.
        """
        where, values = self._decision_filter_clause(filters)
        rows = self.conn.execute(
            f"SELECT * FROM decisions{where} ORDER BY created_at ASC, decision_id ASC",
            values,
        ).fetchall()
        return [self._row_to_decision(r) for r in rows]

    # -------------------------------------------------- pre-registration (thin)

    def create_preregistration(self, p: PreRegistration) -> str:
        """Create a pre-registration. Delegates to the pre_registration module."""
        from registry.pre_registration import create_preregistration

        return create_preregistration(self, p)

    def get_preregistration(self, prereg_id: str) -> PreRegistration:
        """Fetch a pre-registration. Delegates to the pre_registration module."""
        from registry.pre_registration import get_preregistration

        return get_preregistration(self, prereg_id)

    def consume_preregistration(self, prereg_id: str, trial_id: str) -> None:
        """Mark a pre-registration consumed. Delegates to pre_registration."""
        from registry.pre_registration import consume_preregistration

        consume_preregistration(self, prereg_id, trial_id)
