"""Config loading, freezing, and hashing.

Plain-English purpose: experiment settings live in YAML files - a shared
``base.yaml`` plus per-experiment override files. This module reads those files
and deep-merges the override on top of the base (so an experiment only states
what it changes), then lets you freeze the result so nobody can quietly mutate
a config after it has been hashed and logged. The "frozen-before-search" rule
(charter section 5) is why freezing matters: ranking metric, score weights,
hard constraints, walk-forward windows, and the symbol universe must be fixed
and hashed BEFORE any results are seen.

PyYAML is imported lazily inside ``load_config`` only, so the hashing and
freezing helpers - and every unit test that uses them - need no third-party
dependency installed. ``config_hash`` is re-exported here from
``core.repro`` for convenience.

Charter section 5 (config contracts) fixes this behavior.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

from core.repro import config_hash

__all__ = ["load_config", "freeze", "config_hash"]


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict with ``override`` deep-merged on top of ``base``.

    Nested dicts are merged key-by-key; for any other value type the override
    wins outright. Inputs are not mutated.
    """
    merged: dict = dict(base)
    for key, override_value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            merged[key] = _deep_merge(base_value, override_value)
        else:
            merged[key] = override_value
    return merged


def load_config(path) -> dict:
    """Load a YAML config at ``path``, deep-merging a sibling ``base.yaml``.

    Behavior (charter section 5: ``base.yaml`` + experiment overrides):
      - Parse the YAML file at ``path`` (an empty file parses to an empty dict).
      - If a ``base.yaml`` sits in the same directory and ``path`` is not that
        base, parse it too and deep-merge the override file on top of the base.
      - Return a plain ``dict`` (not frozen) so the caller can inspect it before
        freezing and hashing.

    PyYAML is imported here, inside the function, so that the rest of this
    module - and the hashing/freezing unit tests - stay stdlib-only.
    """
    import pathlib

    import yaml  # lazy import: PyYAML only needed at actual load time

    config_path = pathlib.Path(path)
    override = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(override, dict):
        raise ValueError(
            f"config at {config_path} must parse to a mapping, got {type(override).__name__}"
        )

    base_path = config_path.parent / "base.yaml"
    if base_path.name != config_path.name and base_path.exists():
        base = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
        if not isinstance(base, dict):
            raise ValueError(
                f"base config at {base_path} must parse to a mapping, "
                f"got {type(base).__name__}"
            )
        return _deep_merge(base, override)

    return override


def freeze(config: dict) -> Mapping[str, Any]:
    """Return a recursively read-only view of ``config``.

    Nested dicts become read-only mappings (``types.MappingProxyType``) too, so
    that no top-level or nested key can be reassigned, added, or deleted after a
    config has been frozen, hashed, and logged. Attempting to mutate the
    returned mapping raises ``TypeError``. The original dict is left untouched.
    """

    def _freeze(value: Any) -> Any:
        if isinstance(value, dict):
            return MappingProxyType({k: _freeze(v) for k, v in value.items()})
        if isinstance(value, (list, tuple)):
            return tuple(_freeze(v) for v in value)
        return value

    return _freeze(config)
