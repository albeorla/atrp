"""Tests for config hashing and freezing (config.loader).

These tests are stdlib + pytest only - they never touch PyYAML, proving the
hashing/freezing API operates on plain dicts (charter section 5). Run via:
    cd <repo> && PYTHONPATH=src python3 -m pytest -q
"""

from __future__ import annotations

import pytest

from config.loader import config_hash, freeze


def test_same_content_different_key_order_hash_equal():
    a = {"ranking_metric": "dsr_sharpe", "seed": 42, "weights": {"sharpe": 0.7, "dd": 0.3}}
    b = {"weights": {"dd": 0.3, "sharpe": 0.7}, "seed": 42, "ranking_metric": "dsr_sharpe"}
    assert config_hash(a) == config_hash(b)


def test_changed_value_changes_hash():
    base = {"ranking_metric": "dsr_sharpe", "seed": 42}
    changed = {"ranking_metric": "dsr_sharpe", "seed": 43}
    assert config_hash(base) != config_hash(changed)


def test_freeze_prevents_top_level_mutation():
    frozen = freeze({"ranking_metric": "dsr_sharpe", "seed": 42})
    with pytest.raises(TypeError):
        frozen["seed"] = 99


def test_freeze_prevents_nested_mutation():
    frozen = freeze({"weights": {"sharpe": 0.7, "dd": 0.3}})
    with pytest.raises(TypeError):
        frozen["weights"]["sharpe"] = 1.0
