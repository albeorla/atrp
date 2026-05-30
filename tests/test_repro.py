"""Tests for the reproducibility primitives (core.repro).

Stdlib + pytest only. Run via:
    cd <repo> && PYTHONPATH=src python3 -m pytest -q
"""

from __future__ import annotations

from core.repro import config_hash, content_hash, git_commit, make_experiment_id


def test_content_hash_is_deterministic():
    payload = b"point-in-time bar data"
    assert content_hash(payload) == content_hash(payload)


def test_content_hash_differs_on_changed_bytes():
    assert content_hash(b"abc") != content_hash(b"abd")


def test_content_hash_is_sha256_hex_length():
    # SHA-256 hex digest is 64 characters.
    assert len(content_hash(b"anything")) == 64


def test_config_hash_stable_under_key_reordering():
    a = {"alpha": 1, "beta": 2, "gamma": {"x": 10, "y": 20}}
    b = {"gamma": {"y": 20, "x": 10}, "beta": 2, "alpha": 1}
    assert config_hash(a) == config_hash(b)


def test_config_hash_is_twelve_hex_chars():
    h = config_hash({"metric": "dsr_sharpe", "seed": 7})
    assert len(h) == 12
    assert all(c in "0123456789abcdef" for c in h)


def test_git_commit_returns_tuple_and_does_not_raise():
    result = git_commit()
    assert isinstance(result, tuple)
    assert len(result) == 2
    sha, dirty = result
    assert isinstance(sha, str)
    assert isinstance(dirty, bool)


def test_make_experiment_id_shape():
    # Charter: exp_<YYYYMMDD>_<slug>_<8hex>, e.g. exp_20260529_macd_rsi_a1b2c3d4
    exp_id = make_experiment_id("macd_rsi", "a1b2c3d4e5f6", "20260529")
    assert exp_id == "exp_20260529_macd_rsi_a1b2c3d4"
