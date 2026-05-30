"""Run metadata: the record every experiment must pin to be reproducible.

Plain-English purpose: before any experiment's result can be trusted, we must
know exactly what it ran against - which data snapshot, which code revision,
which config, which random seed, on which machine. This module defines that
record (``RunMetadata``) and a helper (``capture_run_metadata``) that fills the
machine-derived parts (Python version, OS/arch, git revision) while making the
caller supply everything that must not depend on the wall clock or hidden state
(timestamp, seed, data source, hashes, ids).

Charter section 3 (reproducibility standard) fixes the field names verbatim.

Stdlib-only: dataclasses, sys, platform, and the project's own repro helpers.
No numpy/pandas/pyyaml here.
"""

from __future__ import annotations

import platform as _platform
import sys
from dataclasses import dataclass

from core.repro import git_commit

__all__ = ["RunMetadata", "capture_run_metadata"]


@dataclass
class RunMetadata:
    """Everything an experiment pins so its GO/NO-GO verdict is re-derivable.

    Bit-for-bit reproduction is not required; decision-reproducibility is. A
    reviewer reading these fields plus the registry trial can confirm two runs
    saw the same inputs. Field set and names match charter section 3 exactly.
    """

    experiment_id: str
    code_version: str  # git commit SHA, or "uncommitted+<sha>" if working tree dirty
    code_dirty: bool  # working tree had uncommitted changes
    data_source: str  # e.g. "yahoo", "alpaca", "polygon", "databento"
    data_hash: str  # snapshot content hash
    seed: int
    config_hash: str
    python_version: str
    platform: str  # OS / arch
    key_package_versions: dict[str, str]  # numpy, pandas, etc. when used
    created_at: str  # ISO-8601 UTC, caller-supplied (never wall-clock magic)
    prereg_id: str | None = None


def capture_run_metadata(
    *,
    experiment_id: str,
    created_at: str,
    seed: int,
    data_source: str,
    data_hash: str,
    config_hash: str,
    prereg_id: str | None = None,
    key_package_versions: dict[str, str] | None = None,
) -> RunMetadata:
    """Assemble a ``RunMetadata`` record for an experiment about to run.

    Machine-derived fields are filled here:
      - ``python_version`` from ``sys.version``
      - ``platform`` from the standard ``platform`` module (OS + architecture)
      - ``code_version`` / ``code_dirty`` from ``core.repro.git_commit()``;
        when the tree is dirty, ``code_version`` is prefixed ``uncommitted+``
        per charter section 3.

    Everything that must not depend on the wall clock or hidden state is
    caller-supplied: ``created_at`` (ISO-8601 UTC string), ``seed``,
    ``data_source``, ``data_hash``, ``config_hash``, ``experiment_id``, and the
    optional ``prereg_id``. The time rule (charter section 3) forbids silently
    reading the wall clock for any logged field, so ``created_at`` is required
    from the caller and never defaulted to "now".

    ``key_package_versions`` records library versions (numpy, pandas, etc.)
    when used; foundation callers may pass ``None`` (recorded as an empty dict)
    since heavy libraries are not imported at this stage.
    """
    sha, dirty = git_commit()
    code_version = f"uncommitted+{sha}" if dirty else sha

    return RunMetadata(
        experiment_id=experiment_id,
        code_version=code_version,
        code_dirty=dirty,
        data_source=data_source,
        data_hash=data_hash,
        seed=seed,
        config_hash=config_hash,
        python_version=sys.version,
        platform=_platform.platform(),
        key_package_versions=dict(key_package_versions or {}),
        created_at=created_at,
        prereg_id=prereg_id,
    )
