"""Fail-closed guard: makes unregistered experiments impossible by default.

Plain-English purpose: this is the gate every experiment must pass through to
run. You cannot enter it without having pre-registered (committed up front to
what you are testing and the bar it must clear). If the experiment finishes
cleanly, its result is logged and the pre-registration is marked used up. If the
experiment crashes mid-run, the attempt is STILL logged (so nobody can quietly
re-run until they get a result they like) but no result is recorded. This is the
Stage-6 promotion gate, previewed at foundation stage. See charter section 4.3.

The guard accepts ``run_metadata`` as any object exposing the mandatory fields
(duck-typed), so this module does not need to import ``src/core``. Stdlib-only.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Optional

from registry.schema import (
    RegistryError,
    TrialKind,
    TrialRecord,
    UnregisteredExperimentError,
)

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry


# The run_metadata fields the guard requires before any experiment may run.
# These mirror the five mandatory non-null trial fields (charter 4.1) plus the
# experiment id used to tie the trial to its pre-registration.
_REQUIRED_METADATA_FIELDS: tuple[str, ...] = (
    "experiment_id",
    "data_source",
    "data_hash",
    "code_version",
    "seed",
    "config_hash",
)


def _require_metadata(run_metadata: Any) -> None:
    """Raise if run_metadata is missing any mandatory field (duck-typed check).

    A field counts as missing if the attribute is absent, ``None``, or (for the
    text fields) an empty/whitespace string. ``seed`` of ``0`` is valid.
    """
    if run_metadata is None:
        raise RegistryError("run_metadata is required and may not be None")
    missing = []
    for fname in _REQUIRED_METADATA_FIELDS:
        if not hasattr(run_metadata, fname):
            missing.append(fname)
            continue
        value = getattr(run_metadata, fname)
        if value is None:
            missing.append(fname)
        elif isinstance(value, str) and value.strip() == "":
            missing.append(fname)
    if missing:
        raise RegistryError(
            "run_metadata missing mandatory field(s): " + ", ".join(missing)
        )


class _TrialContext:
    """Handle yielded inside a ``registered_experiment`` block.

    The body calls :meth:`record_result` on success to attach the experiment's
    result before the trial row is written. If the body never records a result
    (or raises), the trial is logged with no result.
    """

    def __init__(self) -> None:
        self.result: Optional[dict[str, Any]] = None
        self.trial_id: Optional[str] = None
        self._recorded = False

    def record_result(self, result: dict[str, Any]) -> None:
        """Attach the experiment result to be written into the trial row."""
        self.result = result
        self._recorded = True

    @property
    def has_result(self) -> bool:
        """True if the body recorded a result before exiting cleanly."""
        return self._recorded


def _build_trial(
    prereg,
    run_metadata: Any,
    kind: TrialKind,
    result: Optional[dict[str, Any]],
    notes: Optional[str],
) -> TrialRecord:
    """Assemble a :class:`TrialRecord` from the prereg + run metadata."""
    return TrialRecord(
        experiment_id=getattr(run_metadata, "experiment_id"),
        kind=kind,
        strategy_name=getattr(run_metadata, "strategy_name", prereg.candidate_desc),
        data_source=getattr(run_metadata, "data_source"),
        data_hash=getattr(run_metadata, "data_hash"),
        code_version=getattr(run_metadata, "code_version"),
        seed=getattr(run_metadata, "seed"),
        config_hash=getattr(run_metadata, "config_hash"),
        prereg_id=prereg.prereg_id,
        code_dirty=bool(getattr(run_metadata, "code_dirty", False)),
        params_json=getattr(run_metadata, "params", None),
        symbol_set_json=prereg.symbol_set_json,
        window_json=prereg.window_json,
        ranking_metric=prereg.metric,
        thresholds_json=prereg.threshold_json,
        result_json=result,
        created_at=getattr(run_metadata, "created_at", None),
        notes=notes,
    )


@contextmanager
def registered_experiment(
    registry: "TrialRegistry",
    prereg_id: str,
    run_metadata: Any,
    kind: TrialKind | str = TrialKind.BACKTEST,
) -> Iterator[_TrialContext]:
    """Fail-closed context manager guarding an experiment run (charter 4.3).

    On entry:
      - there must be an existing OPEN pre-registration whose id matches, else
        :class:`UnregisteredExperimentError` is raised;
      - ``run_metadata`` must carry all mandatory fields, else
        :class:`RegistryError` is raised.

    On clean exit:
      - a trial row is written (with the body's recorded result, if any) and the
        pre-registration is consumed (open -> consumed, linked to the trial).

    If the body raises:
      - the attempt is still logged as a trial with no result and a failure note
        (so experiments cannot run off the books), the pre-registration is left
        OPEN (the run did not legitimately complete), and the original exception
        propagates.
    """
    # --- entry guards (fail closed) ---------------------------------------
    try:
        prereg = registry.get_preregistration(prereg_id)
    except RegistryError as exc:
        raise UnregisteredExperimentError(
            f"no pre-registration {prereg_id!r}; experiments may not run "
            "unregistered"
        ) from exc
    if prereg.status != "open":
        raise UnregisteredExperimentError(
            f"pre-registration {prereg_id!r} is {prereg.status!r}, not open; "
            "experiments may not run unregistered"
        )
    _require_metadata(run_metadata)

    kind_enum = kind if isinstance(kind, TrialKind) else TrialKind(str(kind))
    ctx = _TrialContext()

    try:
        yield ctx
    except BaseException as exc:
        # Body failed: log the attempt with no result, leave prereg OPEN.
        failed_trial = _build_trial(
            prereg,
            run_metadata,
            kind_enum,
            result=None,
            notes=f"FAILED: {type(exc).__name__}: {exc}",
        )
        ctx.trial_id = registry.register_trial(failed_trial)
        raise
    else:
        # Clean exit: write the trial (with result if recorded) and consume.
        trial = _build_trial(
            prereg,
            run_metadata,
            kind_enum,
            result=ctx.result,
            notes=None,
        )
        ctx.trial_id = registry.register_trial(trial)
        registry.consume_preregistration(prereg_id, ctx.trial_id)
