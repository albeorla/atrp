"""Tests for the pandas-backed SignalFrame view and the long-only signal guard.

Covers the Stage 3 additions to ``strategies.base.SignalFrame`` (charter 6.1):
  - ``to_dataframe`` emits exactly the documented column contract, the right
    rows, and a deterministic ``(timestamp, symbol)`` sort; an empty container
    yields an empty frame that still carries those columns;
  - ``from_dataframe(to_dataframe(sf))`` round-trips to the same targets;
  - ``from_dataframe`` refuses a DataFrame that is missing a required column;
  - ``assert_long_only`` passes for non-negative targets and raises for any
    negative target (the signal-level short block);
  - ``strategies.base`` imports with ONLY the standard library: importing it in
    a fresh subprocess does NOT pull pandas into ``sys.modules`` (the pandas
    import inside ``to_dataframe``/``from_dataframe`` is lazy, not module-level).

Stdlib + pandas only; no network, no credentials, no wall-clock reads. The
target weights are fixed literals, so the suite is fully deterministic.
"""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

from strategies.base import SIGNAL_FRAME_COLUMNS, SignalFrame


def _populated_frame() -> SignalFrame:
    """A small frame with mixed symbols/timestamps, inserted OUT of sort order.

    Insertion order is deliberately not sorted so that any test asserting a
    sorted ``to_dataframe`` is actually exercising the sort, not luck.
    """
    frame = SignalFrame()
    frame.set_target("2026-01-02T00:00:00Z", "MSFT", 0.25)
    frame.set_target("2026-01-01T00:00:00Z", "MSFT", 0.10)
    frame.set_target("2026-01-01T00:00:00Z", "AAPL", 0.50)
    frame.set_target("2026-01-02T00:00:00Z", "AAPL", 0.40)
    return frame


def test_to_dataframe_columns_rows_and_sort():
    """to_dataframe has the contract columns, the right rows, deterministic sort."""
    frame = _populated_frame()
    df = frame.to_dataframe()

    # Exactly the documented column contract, in order.
    assert tuple(df.columns) == SIGNAL_FRAME_COLUMNS == ("timestamp", "symbol", "target")
    assert len(df) == 4

    # Deterministic sort by (timestamp, symbol) regardless of insertion order.
    expected = [
        ("2026-01-01T00:00:00Z", "AAPL", 0.50),
        ("2026-01-01T00:00:00Z", "MSFT", 0.10),
        ("2026-01-02T00:00:00Z", "AAPL", 0.40),
        ("2026-01-02T00:00:00Z", "MSFT", 0.25),
    ]
    actual = list(
        zip(df["timestamp"], df["symbol"], df["target"], strict=True)
    )
    assert actual == expected

    # Clean 0..n-1 index for callers.
    assert list(df.index) == [0, 1, 2, 3]


def test_to_dataframe_empty_has_columns():
    """An empty container yields an empty DataFrame that still carries columns."""
    df = SignalFrame().to_dataframe()
    assert tuple(df.columns) == SIGNAL_FRAME_COLUMNS
    assert len(df) == 0


def test_from_dataframe_round_trips():
    """from_dataframe(to_dataframe(sf)) reproduces the same targets exactly."""
    frame = _populated_frame()
    rebuilt = SignalFrame.from_dataframe(frame.to_dataframe())
    assert rebuilt.targets == frame.targets


def test_from_dataframe_empty_round_trips():
    """An empty frame round-trips to an empty frame."""
    empty = SignalFrame()
    rebuilt = SignalFrame.from_dataframe(empty.to_dataframe())
    assert rebuilt.targets == {}
    assert len(rebuilt) == 0


def test_from_dataframe_missing_column_raises():
    """A DataFrame missing a required column is refused, not silently filled."""
    df = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z"],
            "symbol": ["AAPL"],
            # "target" deliberately omitted
        }
    )
    with pytest.raises(ValueError):
        SignalFrame.from_dataframe(df)


def test_from_dataframe_rejects_non_dataframe():
    """A non-DataFrame argument is rejected with ValueError."""
    with pytest.raises(ValueError):
        SignalFrame.from_dataframe({"timestamp": [], "symbol": [], "target": []})


def test_assert_long_only_passes_for_non_negative():
    """All-non-negative targets (including zero) pass the long-only guard."""
    frame = SignalFrame()
    frame.set_target("2026-01-01T00:00:00Z", "AAPL", 0.0)
    frame.set_target("2026-01-01T00:00:00Z", "MSFT", 1.0)
    # Returns None and does not raise.
    assert frame.assert_long_only() is None


def test_assert_long_only_raises_on_negative_target():
    """A single negative target weight raises ValueError (illegal short)."""
    frame = SignalFrame()
    frame.set_target("2026-01-01T00:00:00Z", "AAPL", 0.5)
    frame.set_target("2026-01-02T00:00:00Z", "MSFT", -0.25)
    with pytest.raises(ValueError):
        frame.assert_long_only()


def test_assert_long_only_empty_passes():
    """An empty frame has no negative targets and passes."""
    assert SignalFrame().assert_long_only() is None


def test_base_module_does_not_import_pandas_at_load():
    """Importing strategies.base must NOT pull pandas into sys.modules.

    Honest proof that the pandas import inside to_dataframe/from_dataframe is
    lazy (method-level), not module-level: a fresh subprocess imports the module
    and asserts 'pandas' is absent from sys.modules immediately afterward. Run in
    a subprocess so the already-imported pandas in THIS test process can't
    pollute the check.
    """
    code = (
        "import sys; "
        "import strategies.base; "
        "assert 'pandas' not in sys.modules, sorted(m for m in sys.modules if 'pandas' in m); "
        "print('OK')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src"},
        cwd=_repo_root(),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


def _repo_root() -> str:
    """Absolute repo root (the dir that contains the ``src`` package tree)."""
    import pathlib

    # tests/ lives directly under the repo root.
    return str(pathlib.Path(__file__).resolve().parent.parent)
