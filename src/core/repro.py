"""Reproducibility primitives: content hashing, config hashing, git fingerprint.

Plain-English purpose: this module gives every experiment a way to prove what
data, code, and configuration it ran against. It turns raw bytes into a stable
fingerprint (content hash), turns a config dict into a short stable fingerprint
(config hash), and reads the current code revision from git. A reviewer can use
these fingerprints to confirm two runs saw the same inputs even if floats differ.

Charter sections 2 (naming) and 3 (reproducibility standard) fix these rules.

Stdlib-only: hashlib, json, subprocess. No numpy/pandas/pyyaml here.
"""

from __future__ import annotations

import hashlib
import json
import subprocess

__all__ = [
    "content_hash",
    "config_hash",
    "git_commit",
    "make_experiment_id",
]


def content_hash(data: bytes) -> str:
    """Return the full SHA-256 hex digest (64 chars) of raw bytes.

    Used to fingerprint data snapshots. Charter: ``data_hash`` is the full
    64-hex SHA-256 of snapshot content; the first 12 chars feed snapshot ids.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("content_hash expects bytes, got " + type(data).__name__)
    return hashlib.sha256(bytes(data)).hexdigest()


def config_hash(config: dict) -> str:
    """Return the first 12 hex chars of the SHA-256 of a canonicalized config.

    Canonical form is sorted-key, separator-tight, UTF-8 JSON, so two configs
    with identical content but different key order hash to the same value.
    Charter section 2: ``config_hash`` is the first 12 hex chars of the
    SHA-256 of the canonicalized (sorted-keys, UTF-8 JSON) frozen config.
    """
    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:12]


def git_commit() -> tuple[str, bool]:
    """Return ``(sha, dirty)`` for the current git checkout.

    ``sha`` is the full commit hash; ``dirty`` is True if the working tree has
    uncommitted changes. Tolerant of non-git directories, missing git, and
    repositories with no commits yet: in any of those cases it returns
    ``("unknown", False)`` rather than raising.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return ("unknown", False)

    if not sha:
        return ("unknown", False)

    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        dirty = bool(status.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        # We have a sha but cannot determine cleanliness; report not-dirty.
        dirty = False

    return (sha, dirty)


def make_experiment_id(slug: str, config_hash: str, date_str: str) -> str:
    """Build an experiment id of the form ``exp_<YYYYMMDD>_<slug>_<8hex>``.

    Charter section 2 naming convention. ``date_str`` is the registration date
    as ``YYYYMMDD`` (caller-supplied, never read from the wall clock here).
    ``config_hash`` is the 12-hex config fingerprint; only its first 8 chars
    enter the id, matching the charter example
    ``exp_20260529_macd_rsi_a1b2c3d4``.
    """
    short_hash = config_hash[:8]
    return f"exp_{date_str}_{slug}_{short_hash}"
