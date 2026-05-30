"""Frozen walk-forward window schedule: pure calendar logic, no backtests.

Plain English: this module decides, up front and only from the trading calendar,
which bars are "learn from these" (train) and which are "judge me on these"
(test) for each step of a rolling walk-forward study. It never looks at a
backtest result, an equity value, or a metric. The schedule is a pure function
of the list of bar dates plus a small spec (how many bars to train on, how many
to test on, how far to step forward each time). We then serialize that schedule
to canonical JSON and hash it, so a reviewer can prove the windows were fixed
*before* any results were seen -- the core integrity claim of Stage 7.

The integrity invariant this file protects: the test window is ALWAYS strictly
after the train window (no look-ahead in the schedule), and the schedule depends
on nothing but (timestamps, spec). Parameter selection on training data and the
out-of-sample estimate on the test window live in the optimizer module that
imports this one; this file only draws the boundaries.

Stdlib-only plus ``core.repro.config_hash``. No backtest engine, no pandas, no
result objects. Timestamps are treated as opaque ordered values and serialized
via their ISO-8601 string form.

Charter: Stage 7 gate "windows are frozen and hashed before any results are
seen" (docs/stage_gates.md).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from core.repro import config_hash

__all__ = [
    "WalkForwardSpec",
    "WalkForwardWindow",
    "FrozenWindowPlan",
    "build_windows",
    "freeze_window_plan",
]

_VALID_MODES = ("rolling", "anchored")


@dataclass(frozen=True)
class WalkForwardSpec:
    """How to slice the calendar: train/test/step lengths in BARS, and the mode.

    ``train_size`` bars are used to pick parameters; the next ``test_size`` bars
    are the strictly-later out-of-sample window; each successive window advances
    by ``step_size`` bars. ``mode`` is ``"rolling"`` (train window slides) or
    ``"anchored"`` (train window always starts at bar 0 and grows).

    Guards RAISE ``ValueError`` (never bare ``assert``) so they survive
    ``python -O``: every size must be >= 1 and the mode must be recognized.
    """

    train_size: int
    test_size: int
    step_size: int
    mode: str = "rolling"

    def __post_init__(self) -> None:
        for field_name in ("train_size", "test_size", "step_size"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(
                    f"WalkForwardSpec.{field_name} must be an int, "
                    f"got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(
                    f"WalkForwardSpec.{field_name} must be >= 1, got {value}"
                )
        if self.mode not in _VALID_MODES:
            raise ValueError(
                f"WalkForwardSpec.mode must be one of {_VALID_MODES}, "
                f"got {self.mode!r}"
            )


@dataclass(frozen=True)
class WalkForwardWindow:
    """One train/test slice, expressed as positions into the sorted timestamps.

    ``*_idx`` are positions into the sorted unique timestamp list; ``*_end_idx``
    are EXCLUSIVE. ``*_ts`` are ISO-8601 strings of the boundary bars:
    ``train_start_ts`` is the first training bar, ``train_end_ts`` the last
    training bar (position ``train_end_idx - 1``), ``test_start_ts`` the first
    test bar, ``test_end_ts`` the last test bar (position ``test_end_idx - 1``).
    """

    index: int
    train_start_idx: int
    train_end_idx: int
    test_start_idx: int
    test_end_idx: int
    train_start_ts: str
    train_end_ts: str
    test_start_ts: str
    test_end_ts: str


@dataclass(frozen=True)
class FrozenWindowPlan:
    """The full frozen schedule plus its canonical serialization and hash.

    ``window_json`` is the canonical-JSON record of (spec fields + each window's
    idx/ts boundaries); ``config_hash`` is the 12-hex fingerprint of that same
    record. Both are computed ONLY from (timestamps, spec) -- a reviewer can
    recompute them with zero backtest results, which is the freeze-before-results
    proof Stage 7 demands.

    The hash covers the EMITTED windows, not the raw bar count: trailing
    timestamps that no window consumes (a 1-to-(test_size-1) bar tail too short
    to form another window) leave the schedule -- and therefore the hash --
    identical. This is correct, not a bug: the fingerprint honestly describes the
    train/test geometry that was actually frozen, so a longer calendar that adds
    no new window is genuinely the same plan.
    """

    spec: WalkForwardSpec
    windows: tuple[WalkForwardWindow, ...]
    window_json: str
    config_hash: str


def _to_iso(timestamp: object) -> str:
    """Return a stable ISO-8601 string for a timestamp without importing pandas.

    Accepts anything with an ``isoformat()`` method (``datetime``,
    ``pandas.Timestamp``, ``numpy.datetime64`` wrapped objects, etc.). Falls back
    to ``str()`` for plain strings or other ordered, stringifiable values so this
    module stays free of any heavy date dependency.
    """
    iso = getattr(timestamp, "isoformat", None)
    if callable(iso):
        return str(iso())
    return str(timestamp)


def build_windows(
    timestamps: Sequence[object],
    spec: WalkForwardSpec,
) -> list[WalkForwardWindow]:
    """Tile the calendar into train/test windows. Pure, deterministic, no results.

    ``timestamps`` is an ordered sequence of the unique bar timestamps. For
    window ``i`` (i = 0, 1, ...):

    - ``"rolling"`` mode: train = ``[i*step, i*step + train_size)``
    - ``"anchored"`` mode: train = ``[0, i*step + train_size)``

    and in both modes test = ``[train_end, train_end + test_size)``. Windows are
    emitted while ``test_end_idx <= len(timestamps)``. Raises ``ValueError`` if
    not even one full window fits the calendar.

    No backtest, equity, or metric ever enters this function -- the boundaries
    are a pure function of the timestamp count and the spec.
    """
    n = len(timestamps)

    windows: list[WalkForwardWindow] = []
    i = 0
    while True:
        if spec.mode == "anchored":
            train_start_idx = 0
        else:  # "rolling"; spec already validated the mode
            train_start_idx = i * spec.step_size
        train_end_idx = i * spec.step_size + spec.train_size
        test_start_idx = train_end_idx
        test_end_idx = test_start_idx + spec.test_size

        if test_end_idx > n:
            break

        windows.append(
            WalkForwardWindow(
                index=i,
                train_start_idx=train_start_idx,
                train_end_idx=train_end_idx,
                test_start_idx=test_start_idx,
                test_end_idx=test_end_idx,
                train_start_ts=_to_iso(timestamps[train_start_idx]),
                train_end_ts=_to_iso(timestamps[train_end_idx - 1]),
                test_start_ts=_to_iso(timestamps[test_start_idx]),
                test_end_ts=_to_iso(timestamps[test_end_idx - 1]),
            )
        )
        i += 1

    if not windows:
        raise ValueError(
            "calendar too short for even one walk-forward window: "
            f"need train_size + test_size = {spec.train_size + spec.test_size} "
            f"bars, have {n}"
        )
    return windows


def _plan_payload(
    spec: WalkForwardSpec,
    windows: tuple[WalkForwardWindow, ...],
) -> dict:
    """Build the plain-dict record that is both serialized and hashed.

    Keeping one builder for both ``window_json`` and ``config_hash`` guarantees
    they always describe the exact same schedule.
    """
    return {
        "spec": {
            "train_size": spec.train_size,
            "test_size": spec.test_size,
            "step_size": spec.step_size,
            "mode": spec.mode,
        },
        "windows": [
            {
                "index": w.index,
                "train_start_idx": w.train_start_idx,
                "train_end_idx": w.train_end_idx,
                "test_start_idx": w.test_start_idx,
                "test_end_idx": w.test_end_idx,
                "train_start_ts": w.train_start_ts,
                "train_end_ts": w.train_end_ts,
                "test_start_ts": w.test_start_ts,
                "test_end_ts": w.test_end_ts,
            }
            for w in windows
        ],
    }


def freeze_window_plan(
    timestamps: Sequence[object],
    spec: WalkForwardSpec,
) -> FrozenWindowPlan:
    """Freeze the schedule: build windows, serialize canonically, and hash.

    The returned ``window_json`` is sorted-key, separator-tight JSON of the spec
    fields plus every window's idx/ts boundaries; ``config_hash`` is
    ``core.repro.config_hash`` over the identical dict. Both are derived ONLY
    from (timestamps, spec), so identical inputs always yield identical
    ``window_json`` and ``config_hash``, and any spec change (e.g. a different
    ``train_size``) produces a different hash. No result ever feeds this.
    """
    windows = tuple(build_windows(timestamps, spec))
    payload = _plan_payload(spec, windows)
    window_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return FrozenWindowPlan(
        spec=spec,
        windows=windows,
        window_json=window_json,
        config_hash=config_hash(payload),
    )
