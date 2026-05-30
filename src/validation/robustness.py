"""Robustness sweeps: catch an edge that only works in one lucky corner.

Plain English (why this exists): a trading strategy that only makes money because
of one lucky stock, one good month, one market mood, or one exact parameter dial
is fragile and will not survive real trading. This module re-runs the same
strategy across four different "stress slices" and flags an edge that lives in a
tiny island:

  - Leave one symbol out: if dropping a single stock from the universe kills the
    edge, the edge was really just that one stock (charter "depends on one
    symbol").
  - Split the timeline into chunks: if only one chunk of time carried the whole
    edge, the edge was really just one good stretch (charter "depends on one
    month").
  - Bucket by market regime: if the edge only shows up in one kind of market
    (calm vs. volatile, trending vs. choppy) and dies everywhere else, it is
    regime-dependent, not a real edge.
  - Nudge the parameters one grid-step: if the edge collapses the moment you move
    the dial slightly off the chosen setting, it lives in a tiny parameter island
    and was almost certainly curve-fit (charter "lives only in a tiny parameter
    island").

The platform's whole job is to REJECT bad strategies, so the default posture here
is NO-GO. Any dimension we cannot honestly assess (too few symbols, too little
history, a degenerate grid) is treated conservatively: it can NEVER confirm
robustness, and if NOTHING can be assessed the verdict is FRAGILE, not an
accidental ROBUST. None is the honest value for a number we cannot compute; we
never fabricate one.

Edge definition (single, documented choice): the "edge" of a run is its
annualized Sharpe ratio net of realistic trading costs
(``backtest.metrics.sharpe_net_costs``, surfaced as ``sharpe_net_costs`` in the
engine's metric bundle). A POSITIVE edge means Sharpe strictly greater than 0; an
edge is "destroyed"/"collapsed" when it goes non-positive (<= 0). Every interior
backtest this module runs is a throwaway MECHANICS run
(``allow_unregistered=True``) so it is never logged as a standalone trial; only
the registered entry point ``run_robustness_check`` logs exactly one robustness
trial that summarizes the whole sweep.

Stage 8: numpy/pandas are available here (this layer runs on real market data).
Discipline guards RAISE ``ValueError`` (never bare ``assert``, which ``python -O``
strips), so they survive the suite's ``python -O`` gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from backtest.engine import BacktestEngine
from registry.schema import (
    RegistryError,
    TrialKind,
    UnregisteredExperimentError,
)

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry
    from strategies.base import Strategy

__all__ = [
    "ROBUST",
    "FRAGILE",
    "SIGNATURE_SINGLE_SYMBOL",
    "SIGNATURE_SINGLE_WINDOW",
    "SIGNATURE_SINGLE_REGIME",
    "SIGNATURE_PARAMETER_ISLAND",
    "EDGE_METRIC",
    "RobustnessResult",
    "robustness_sweep",
    "run_robustness_check",
]

# Verdict constants (the only strings a result's ``verdict`` may carry).
ROBUST = "ROBUST"
FRAGILE = "FRAGILE"

# The specific fragility signatures a FRAGILE result names in its reason. These
# are reported in ``tripped_signatures`` and woven into the plain-English reason.
SIGNATURE_SINGLE_SYMBOL = "single_symbol"
SIGNATURE_SINGLE_WINDOW = "single_window"
SIGNATURE_SINGLE_REGIME = "single_regime"
SIGNATURE_PARAMETER_ISLAND = "parameter_island"

# The metric key in the engine's bundle that defines the "edge" (see module docstring).
EDGE_METRIC = "sharpe_net_costs"

# An edge counts as present only when strictly above this floor. Sharpe of exactly
# 0.0 is the engine's documented "no demonstrated risk-adjusted return" value, so
# it is NOT a positive edge.
_POSITIVE_EDGE_FLOOR = 0.0


def _is_positive_edge(value: Optional[float]) -> bool:
    """True only when ``value`` is a finite number strictly above the edge floor.

    None (not computable) and non-finite values are NOT a positive edge -- the
    conservative reading, so an uncomputable slice never accidentally looks good.
    """
    if value is None:
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    if v != v:  # NaN
        return False
    if v in (float("inf"), float("-inf")):
        return False
    return v > _POSITIVE_EDGE_FLOOR


@dataclass(frozen=True)
class RobustnessResult:
    """Frozen verdict of one robustness sweep across symbols, time, regime, params.

    Plain English: this is the report card. It records, for each stress slice we
    were able to run, how the edge held up, names which fragility signature (if
    any) tripped, and gives a plain-English reason a non-technical reader
    understands. ``fragile`` is the load-bearing boolean; ``verdict`` is the
    matching string constant (``ROBUST`` / ``FRAGILE``).

    Fields:
        per_symbol: leave-one-symbol-out edges, keyed by the symbol that was
            DROPPED -> the remaining edge with it removed (float or None). Empty
            when there are not enough symbols to assess (single-symbol universe).
        per_window: one entry per contiguous time slice, each a dict with the
            slice bounds and that slice's edge (float or None).
        per_regime: per-regime edges (regime label -> edge float/None), or None
            when no regime labeler was supplied (dimension not assessed).
        neighborhood: parameter-neighbor edges (a small summary dict), or None
            when there were no neighbors to evaluate (dimension not assessed).
        positive_window_fraction: fraction of time slices with a positive edge
            (0..1), or None if no slice was assessable.
        worst_slice_edge: the smallest edge seen across all assessed time slices
            (float), or None if none were assessable.
        fragile: True if any fragility signature tripped, OR if nothing could be
            assessed (the conservative default NO-GO).
        verdict: ``ROBUST`` or ``FRAGILE`` (mirrors ``fragile``).
        tripped_signatures: the specific signatures that fired (subset of the
            module ``SIGNATURE_*`` constants), in a stable order.
        base_edge: the full-sample edge (all symbols, full history, chosen
            params) -- the thing every slice is compared against. float or None.
        reason: plain-English explanation of the verdict.
    """

    per_symbol: dict[str, Optional[float]]
    per_window: list[dict[str, Any]]
    per_regime: Optional[dict[str, Optional[float]]]
    neighborhood: Optional[dict[str, Any]]
    positive_window_fraction: Optional[float]
    worst_slice_edge: Optional[float]
    fragile: bool
    verdict: str
    tripped_signatures: list[str] = field(default_factory=list)
    base_edge: Optional[float] = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict (no numpy scalars; None preserved as null).

        Plain English: a serialization-safe snapshot of the report card, so it can
        be written into a registry trial's result payload without losing the
        honest ``None`` for anything that was not computable.
        """
        return {
            "per_symbol": {
                str(sym): (None if edge is None else float(edge))
                for sym, edge in self.per_symbol.items()
            },
            "per_window": [
                {
                    "index": int(w["index"]),
                    "start": str(w["start"]),
                    "end": str(w["end"]),
                    "n_bars": int(w["n_bars"]),
                    "edge": (None if w["edge"] is None else float(w["edge"])),
                }
                for w in self.per_window
            ],
            "per_regime": (
                None
                if self.per_regime is None
                else {
                    str(regime): (None if edge is None else float(edge))
                    for regime, edge in self.per_regime.items()
                }
            ),
            "neighborhood": _neighborhood_to_dict(self.neighborhood),
            "positive_window_fraction": (
                None
                if self.positive_window_fraction is None
                else float(self.positive_window_fraction)
            ),
            "worst_slice_edge": (
                None if self.worst_slice_edge is None else float(self.worst_slice_edge)
            ),
            "fragile": bool(self.fragile),
            "verdict": str(self.verdict),
            "tripped_signatures": [str(s) for s in self.tripped_signatures],
            "base_edge": (None if self.base_edge is None else float(self.base_edge)),
            "edge_metric": EDGE_METRIC,
            "reason": str(self.reason),
        }


def _neighborhood_to_dict(neighborhood: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """JSON-safe form of the parameter-neighborhood summary (or None)."""
    if neighborhood is None:
        return None
    neighbors = [
        {
            "params": dict(entry["params"]),
            "edge": (None if entry["edge"] is None else float(entry["edge"])),
        }
        for entry in neighborhood.get("neighbors", [])
    ]
    return {
        "n_neighbors": int(neighborhood.get("n_neighbors", len(neighbors))),
        "n_positive": int(neighborhood.get("n_positive", 0)),
        "neighbors": neighbors,
    }


# ---------------------------------------------------------------------------
# Interior mechanics: measure the edge of one (strategy, params, data) slice.
# ---------------------------------------------------------------------------


def _measure_edge(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    *,
    cost_model: Any,
    initial_capital: float,
    seed: int,
) -> Optional[float]:
    """Run one MECHANICS backtest and return its edge, or None if not computable.

    Plain English: replay the strategy on this slice of data and read off its
    Sharpe-after-costs. This is a throwaway mechanics run -- it passes
    ``allow_unregistered=True`` so it is NEVER logged as a standalone trial; only
    the outer registered entry point logs the one robustness trial.

    Returns None (honest "not computable") when the slice is too small/degenerate
    for the engine to produce a usable metric, so a slice we cannot judge is never
    counted as a positive edge.
    """
    if data is None or len(data) == 0:
        return None
    # A backtest needs at least a couple of distinct bars to form any return.
    n_bars = pd.DatetimeIndex(data.index).nunique()
    if n_bars < 2:
        return None
    try:
        result = BacktestEngine().run(
            strategy,
            dict(params),
            data,
            cost_model,
            initial_capital=initial_capital,
            seed=seed,
            allow_unregistered=True,
        )
    except (ValueError, KeyError, ZeroDivisionError):
        # A degenerate slice can make the engine or a metric unable to produce a
        # number. The honest, conservative answer is "not computable", never a
        # fabricated edge.
        return None
    edge = result.metrics.get(EDGE_METRIC)
    if edge is None:
        return None
    try:
        return float(edge)
    except (TypeError, ValueError):
        return None


def _symbols_of(data: "pd.DataFrame") -> list[str]:
    """Sorted distinct symbols in a canonical frame (empty if no symbol column)."""
    if "symbol" not in data.columns:
        return []
    return sorted(str(s) for s in pd.unique(data["symbol"]))


# ---------------------------------------------------------------------------
# (a) Leave-one-symbol-out
# ---------------------------------------------------------------------------


def _leave_one_symbol_out(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    symbols: list[str],
    *,
    base_positive: bool,
    cost_model: Any,
    initial_capital: float,
    seed: int,
) -> tuple[dict[str, Optional[float]], bool]:
    """Recompute the edge dropping each symbol; flag single-symbol dependence.

    Plain English: pull out each stock one at a time and see whether the edge
    survives on the rest. If the full universe has a positive edge but removing
    ONE stock makes the remaining edge non-positive, the edge really lived in that
    one stock -- single-symbol dependence.

    Returns ``(per_symbol, tripped)`` where ``per_symbol`` maps the dropped symbol
    to the remaining edge (or None), and ``tripped`` is True if the signature
    fired. With fewer than two symbols the dimension cannot be assessed and
    ``per_symbol`` is empty / ``tripped`` is False (it can never CONFIRM
    robustness, but it does not fabricate fragility either).
    """
    per_symbol: dict[str, Optional[float]] = {}
    if len(symbols) < 2:
        return per_symbol, False

    tripped = False
    for dropped in symbols:
        remaining = data[data["symbol"] != dropped]
        edge = _measure_edge(
            strategy,
            params,
            remaining,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
        )
        per_symbol[dropped] = edge
        # Single-symbol dependence: the whole universe had an edge, but it
        # evaporates the moment this one symbol is removed.
        if base_positive and not _is_positive_edge(edge):
            tripped = True
    return per_symbol, tripped


# ---------------------------------------------------------------------------
# (b) Time windows
# ---------------------------------------------------------------------------


def _contiguous_time_slices(
    data: "pd.DataFrame", time_windows: int
) -> list["pd.DataFrame"]:
    """Split the sample into ``time_windows`` contiguous, equal-bar slices.

    Plain English: cut the timeline into N back-to-back chunks (oldest first) so
    we can ask whether the edge shows up across the whole history or only in one
    chunk. Slices are by distinct bar date, so a multi-symbol frame keeps all
    symbols inside each time chunk.
    """
    bars = pd.DatetimeIndex(data.index).unique().sort_values()
    n = len(bars)
    if n == 0:
        return []
    slices: list[pd.DataFrame] = []
    # numpy.array_split-style contiguous partition of the ordered bar dates.
    base = n // time_windows
    remainder = n % time_windows
    start = 0
    for i in range(time_windows):
        size = base + (1 if i < remainder else 0)
        if size == 0:
            continue
        chunk_bars = bars[start : start + size]
        start += size
        chunk = data[data.index.isin(chunk_bars)]
        slices.append(chunk)
    return slices


def _time_windows_sweep(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    time_windows: int,
    *,
    min_positive_fraction: float,
    cost_model: Any,
    initial_capital: float,
    seed: int,
) -> tuple[list[dict[str, Any]], Optional[float], Optional[float], bool]:
    """Per-window edge, positive fraction, worst slice; flag single-window concentration.

    Plain English: run the strategy on each back-to-back time chunk, report each
    chunk's edge and how many chunks carried a positive edge. If only a thin
    minority of chunks (below ``min_positive_fraction``) carried the edge, the
    edge was concentrated in one stretch -- single-window / one-month dependence.

    Returns ``(per_window, positive_fraction, worst_slice_edge, tripped)``. If no
    chunk is assessable, ``positive_fraction`` and ``worst_slice_edge`` are None
    and the dimension cannot confirm robustness.
    """
    slices = _contiguous_time_slices(data, time_windows)
    per_window: list[dict[str, Any]] = []
    assessable_edges: list[float] = []
    n_positive = 0

    for i, chunk in enumerate(slices):
        chunk_bars = pd.DatetimeIndex(chunk.index).unique().sort_values()
        edge = _measure_edge(
            strategy,
            params,
            chunk,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
        )
        per_window.append(
            {
                "index": i,
                "start": chunk_bars[0] if len(chunk_bars) else None,
                "end": chunk_bars[-1] if len(chunk_bars) else None,
                "n_bars": int(len(chunk_bars)),
                "edge": edge,
            }
        )
        if edge is not None:
            assessable_edges.append(float(edge))
            if _is_positive_edge(edge):
                n_positive += 1

    if not assessable_edges:
        # No chunk could be judged: cannot confirm robustness on this dimension.
        return per_window, None, None, False

    # Positive fraction is measured over the chunks we could actually assess.
    positive_fraction = n_positive / len(assessable_edges)
    worst_slice_edge = min(assessable_edges)
    # Single-window concentration: the edge lives in too few chunks. Only a
    # meaningful trip when there is more than one assessable chunk (one chunk
    # cannot demonstrate concentration vs. breadth).
    tripped = (
        len(assessable_edges) >= 2 and positive_fraction < float(min_positive_fraction)
    )
    return per_window, positive_fraction, worst_slice_edge, tripped


# ---------------------------------------------------------------------------
# (c) Regime buckets (optional)
# ---------------------------------------------------------------------------


def _regime_sweep(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    regime_labeler: Any,
    symbols: list[str],
    *,
    base_positive: bool,
    cost_model: Any,
    initial_capital: float,
    seed: int,
) -> tuple[Optional[dict[str, Optional[float]]], bool]:
    """Bucket bars by point-in-time regime label and report per-regime edge.

    Plain English: ask the regime labeler which market mood each day was in
    (point-in-time, no peeking ahead), group the days by mood, and re-run the
    strategy inside each mood. If the strategy had an overall edge but that edge
    is positive in only ONE mood and dead in every other assessable mood, the edge
    is regime-dependent.

    Returns ``(per_regime, tripped)`` or ``(None, False)`` when no labeler was
    supplied (dimension not assessed). The labeler is asked through a per-symbol
    point-in-time source (``features.no_future_interface.FrameFeatureSource``) so
    the label for a bar uses only that bar and earlier bars.
    """
    if regime_labeler is None:
        return None, False
    if not symbols:
        return None, False

    from features.no_future_interface import FrameFeatureSource

    bars = pd.DatetimeIndex(data.index).unique().sort_values()
    if len(bars) == 0:
        return {}, False

    # Label each bar by majority vote across symbols. A point-in-time source per
    # symbol guarantees the label at a bar uses only data at/<= that bar.
    sources = {sym: FrameFeatureSource(data, symbol=sym) for sym in symbols}
    bar_to_regime: dict[Any, str] = {}
    for ts in bars:
        votes: dict[str, int] = {}
        for sym in symbols:
            try:
                label = regime_labeler.label(sources[sym], ts)
            except (ValueError, KeyError):
                continue
            votes[label] = votes.get(label, 0) + 1
        if not votes:
            continue
        # Deterministic tie-break: highest count, then lexicographic label.
        best = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        bar_to_regime[ts] = best

    # Group bars by their assigned regime label.
    regime_to_bars: dict[str, list[Any]] = {}
    for ts, label in bar_to_regime.items():
        regime_to_bars.setdefault(label, []).append(ts)

    per_regime: dict[str, Optional[float]] = {}
    assessable_positive = 0
    n_assessable = 0
    for label in sorted(regime_to_bars):
        regime_bars = pd.DatetimeIndex(regime_to_bars[label]).sort_values()
        chunk = data[data.index.isin(regime_bars)]
        edge = _measure_edge(
            strategy,
            params,
            chunk,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
        )
        per_regime[label] = edge
        if edge is not None:
            n_assessable += 1
            if _is_positive_edge(edge):
                assessable_positive += 1

    # Regime-dependence: the overall edge was positive, more than one regime was
    # assessable, but the edge survives in exactly one regime and is dead in all
    # the others. A single assessable regime cannot demonstrate dependence.
    tripped = (
        base_positive and n_assessable >= 2 and assessable_positive == 1
    )
    return per_regime, tripped


# ---------------------------------------------------------------------------
# (d) Parameter neighborhood
# ---------------------------------------------------------------------------


def _neighborhood_sweep(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    neighbor_grid: Optional[list[dict]],
    *,
    base_positive: bool,
    cost_model: Any,
    initial_capital: float,
    seed: int,
) -> tuple[Optional[dict[str, Any]], bool]:
    """Evaluate parameter neighbors; flag a tiny parameter island.

    Plain English: take the parameter settings near the chosen one (either the
    caller's ``neighbor_grid`` or the strategy's own ``parameter_grid()`` minus the
    chosen point) and re-run the strategy at each. If the chosen point has an edge
    but EVERY neighbor's edge collapses to non-positive, the edge lives on a tiny
    island one grid-step wide and was almost certainly curve-fit.

    Returns ``(neighborhood, tripped)`` or ``(None, False)`` when there are no
    neighbors to evaluate (dimension not assessed -- cannot confirm robustness,
    does not fabricate fragility).
    """
    neighbors = _resolve_neighbors(strategy, params, neighbor_grid)
    if not neighbors:
        return None, False

    evaluated: list[dict[str, Any]] = []
    n_positive = 0
    for neighbor in neighbors:
        edge = _measure_edge(
            strategy,
            neighbor,
            data,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
        )
        evaluated.append({"params": dict(neighbor), "edge": edge})
        if _is_positive_edge(edge):
            n_positive += 1

    neighborhood = {
        "n_neighbors": len(evaluated),
        "n_positive": n_positive,
        "neighbors": evaluated,
    }
    # Tiny parameter island: the chosen point had an edge, but not a single
    # neighbor keeps a positive edge.
    tripped = base_positive and n_positive == 0
    return neighborhood, tripped


def _resolve_neighbors(
    strategy: "Strategy", params: dict, neighbor_grid: Optional[list[dict]]
) -> list[dict]:
    """Pick the neighbor parameter sets to evaluate (explicit grid or strategy grid).

    Uses ``neighbor_grid`` when supplied; otherwise falls back to
    ``strategy.parameter_grid()``. Either way the CHOSEN ``params`` itself is
    excluded (we are testing its neighbors, not re-testing it), and exact
    duplicates are dropped while preserving order.
    """
    if neighbor_grid is not None:
        candidates = list(neighbor_grid)
    else:
        grid_fn = getattr(strategy, "parameter_grid", None)
        candidates = list(grid_fn()) if callable(grid_fn) else []

    chosen = dict(params)
    out: list[dict] = []
    seen: set[str] = set()
    for cand in candidates:
        cand_dict = dict(cand)
        if cand_dict == chosen:
            continue
        # Stable de-dup key (sorted items so order does not create false distinctness).
        key = repr(sorted(cand_dict.items(), key=lambda kv: str(kv[0])))
        if key in seen:
            continue
        seen.add(key)
        out.append(cand_dict)
    return out


# ---------------------------------------------------------------------------
# Verdict assembly
# ---------------------------------------------------------------------------


def _build_reason(
    base_edge: Optional[float],
    base_positive: bool,
    tripped: list[str],
    *,
    nothing_assessed: bool,
    positive_window_fraction: Optional[float],
    min_positive_fraction: float,
) -> str:
    """Plain-English explanation of the verdict (no code shorthand)."""
    if nothing_assessed:
        return (
            "Could not assess robustness on any dimension (too few symbols, too "
            "little history, and no usable parameter neighbors or regimes). The "
            "platform's default posture is NO-GO, so this is treated as fragile "
            "until it can be stress-tested."
        )
    if not base_positive:
        return (
            "No positive edge to defend on the full sample (Sharpe after costs "
            f"is {base_edge}), so there is nothing for the stress slices to break. "
            "The strategy is not robust because there is no demonstrated edge in "
            "the first place."
        )
    if not tripped:
        return (
            "The edge held up across every stress slice that could be assessed: "
            "dropping any single symbol, splitting the timeline into chunks, and "
            "nudging the parameters one step did not destroy it. No fragility "
            "signature tripped."
        )

    parts: list[str] = []
    if SIGNATURE_SINGLE_SYMBOL in tripped:
        parts.append(
            "the edge depends on one symbol (removing a single stock turns the "
            "remaining edge non-positive)"
        )
    if SIGNATURE_SINGLE_WINDOW in tripped:
        parts.append(
            "the edge is concentrated in too few time chunks (only "
            f"{positive_window_fraction} of the assessable chunks were positive, "
            f"below the required {min_positive_fraction})"
        )
    if SIGNATURE_SINGLE_REGIME in tripped:
        parts.append(
            "the edge lives in only one market regime and dies in the others"
        )
    if SIGNATURE_PARAMETER_ISLAND in tripped:
        parts.append(
            "the edge lives on a tiny parameter island (every neighboring "
            "parameter setting collapses to a non-positive edge)"
        )
    return "Fragile: " + "; ".join(parts) + "."


def robustness_sweep(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    *,
    time_windows: int = 4,
    regime_labeler: Any = None,
    min_positive_fraction: float = 0.5,
    neighbor_grid: Optional[list[dict]] = None,
    cost_model: Any = None,
    initial_capital: float = 100_000.0,
    seed: int = 0,
) -> RobustnessResult:
    """Run the full robustness sweep and return a frozen :class:`RobustnessResult`.

    Plain English: re-run the strategy across four stress slices -- leaving each
    symbol out, splitting the timeline into chunks, bucketing by market regime
    (only if a labeler is given), and nudging the parameters one grid-step -- and
    flag the edge as FRAGILE if it only survives in one lucky corner. The default
    posture is NO-GO: a dimension that cannot be assessed can never confirm
    robustness, and if nothing can be assessed the verdict is FRAGILE.

    Args:
        strategy: a ``Strategy`` instance.
        params: the chosen parameter set whose edge is being stress-tested.
        data: a canonical long-format OHLCV frame (UTC ``timestamp`` index,
            columns including ``symbol, open, close, volume``).
        time_windows: number of contiguous time chunks to split the sample into
            (default 4). Must be >= 1.
        regime_labeler: optional point-in-time regime labeler (e.g.
            ``features.regimes.VolatilityTrendRegimeLabeler``). When None the
            regime dimension is not assessed.
        min_positive_fraction: the minimum fraction of assessable time chunks that
            must carry a positive edge to avoid the single-window flag (default
            0.5). Must be in (0, 1].
        neighbor_grid: optional explicit list of neighbor parameter sets. When
            None the sweep falls back to ``strategy.parameter_grid()``.
        cost_model: optional cost model passed to every interior backtest; when
            None the engine charges its pessimistic realistic model. Interior runs
            are mechanics-only (``allow_unregistered=True``).
        initial_capital: starting cash for each interior backtest (default
            100,000).
        seed: seed recorded on each interior backtest (the replay is
            deterministic).

    Raises:
        ValueError: if ``time_windows`` < 1, ``min_positive_fraction`` is not in
            (0, 1], or ``data`` is missing the required ``symbol`` column. These
            guards RAISE (never ``assert``) so they survive ``python -O``.
    """
    # --- Discipline guards (RAISE, never assert -- survive python -O). --------
    if not isinstance(time_windows, int) or time_windows < 1:
        raise ValueError(
            f"time_windows must be an integer >= 1, got {time_windows!r}."
        )
    if not isinstance(min_positive_fraction, (int, float)) or not (
        0.0 < float(min_positive_fraction) <= 1.0
    ):
        raise ValueError(
            "min_positive_fraction must be a number in (0, 1], got "
            f"{min_positive_fraction!r}."
        )
    if not isinstance(data, pd.DataFrame) or "symbol" not in data.columns:
        raise ValueError(
            "robustness_sweep requires a canonical OHLCV DataFrame with a "
            "'symbol' column; cannot stress-test an edge without one."
        )

    symbols = _symbols_of(data)

    # Full-sample edge: the thing every stress slice is measured against.
    base_edge = _measure_edge(
        strategy,
        params,
        data,
        cost_model=cost_model,
        initial_capital=initial_capital,
        seed=seed,
    )
    base_positive = _is_positive_edge(base_edge)

    # (a) Leave-one-symbol-out.
    per_symbol, sym_tripped = _leave_one_symbol_out(
        strategy,
        params,
        data,
        symbols,
        base_positive=base_positive,
        cost_model=cost_model,
        initial_capital=initial_capital,
        seed=seed,
    )

    # (b) Time windows.
    per_window, positive_window_fraction, worst_slice_edge, window_tripped = (
        _time_windows_sweep(
            strategy,
            params,
            data,
            time_windows,
            min_positive_fraction=min_positive_fraction,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
        )
    )

    # (c) Regime buckets (optional).
    per_regime, regime_tripped = _regime_sweep(
        strategy,
        params,
        data,
        regime_labeler,
        symbols,
        base_positive=base_positive,
        cost_model=cost_model,
        initial_capital=initial_capital,
        seed=seed,
    )

    # (d) Parameter neighborhood.
    neighborhood, island_tripped = _neighborhood_sweep(
        strategy,
        params,
        data,
        neighbor_grid,
        base_positive=base_positive,
        cost_model=cost_model,
        initial_capital=initial_capital,
        seed=seed,
    )

    tripped: list[str] = []
    if sym_tripped:
        tripped.append(SIGNATURE_SINGLE_SYMBOL)
    if window_tripped:
        tripped.append(SIGNATURE_SINGLE_WINDOW)
    if regime_tripped:
        tripped.append(SIGNATURE_SINGLE_REGIME)
    if island_tripped:
        tripped.append(SIGNATURE_PARAMETER_ISLAND)

    # Did ANY dimension produce an assessable judgement? Default NO-GO: if nothing
    # could be assessed we cannot confirm robustness, so the verdict is FRAGILE.
    any_assessed = (
        len(per_symbol) > 0
        or positive_window_fraction is not None
        or per_regime is not None
        or neighborhood is not None
    )
    nothing_assessed = not any_assessed

    # FRAGILE if a signature tripped, OR a positive edge could not be defended
    # because nothing was assessable, OR there is no positive base edge at all
    # (no demonstrated edge => not robust).
    fragile = bool(tripped) or nothing_assessed or (not base_positive)
    verdict = FRAGILE if fragile else ROBUST

    reason = _build_reason(
        base_edge,
        base_positive,
        tripped,
        nothing_assessed=nothing_assessed,
        positive_window_fraction=positive_window_fraction,
        min_positive_fraction=float(min_positive_fraction),
    )

    return RobustnessResult(
        per_symbol=per_symbol,
        per_window=per_window,
        per_regime=per_regime,
        neighborhood=neighborhood,
        positive_window_fraction=positive_window_fraction,
        worst_slice_edge=worst_slice_edge,
        fragile=fragile,
        verdict=verdict,
        tripped_signatures=tripped,
        base_edge=base_edge,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Registered entry point (fail-closed, mirrors the engine contract verbatim).
# ---------------------------------------------------------------------------


def run_robustness_check(
    strategy: "Strategy",
    params: dict,
    data: "pd.DataFrame",
    *,
    registry: Optional["TrialRegistry"] = None,
    prereg_id: Optional[str] = None,
    run_metadata: Any = None,
    allow_unregistered: bool = False,
    time_windows: int = 4,
    regime_labeler: Any = None,
    min_positive_fraction: float = 0.5,
    neighbor_grid: Optional[list[dict]] = None,
    cost_model: Any = None,
    initial_capital: float = 100_000.0,
    seed: int = 0,
) -> RobustnessResult:
    """Run the robustness sweep and log it as exactly one robustness trial.

    Plain English: this is the on-the-books wrapper. It runs the same stress sweep
    as :func:`robustness_sweep`, but when handed a registry, a matching OPEN
    pre-registration, and a run-metadata fingerprint, it records the whole sweep as
    one ``robustness`` entry in the trial registry so a robustness verdict can
    never be produced off the books. The interior per-slice backtests stay
    throwaway mechanics runs and are NOT logged as standalone trials.

    Registry behavior (FAIL-CLOSED -- mirrors ``backtest.engine.BacktestEngine.run``
    verbatim; an experiment may NEVER run off the books):
      - All three registry args supplied: the sweep runs inside the fail-closed
        ``registry.guard.registered_experiment(...)`` context as one
        ``kind="robustness"`` trial, and the sweep summary is recorded via the
        context's ``record_result(...)``. (Passing ``allow_unregistered=True``
        together with the full registry args is incoherent and raises
        ``ValueError``.)
      - Some but not all three supplied: a partial, misconfigured registration ->
        ``RegistryError`` naming the missing argument(s); never silently
        downgraded.
      - No registry args and ``allow_unregistered=True``: the UNREGISTERED
        mechanics path runs (the only way to run unregistered, and it must be
        explicit). Never admissible as research or promotion evidence.
      - No registry args and ``allow_unregistered=False`` (the default):
        ``UnregisteredExperimentError`` -- experiments may not run off the books.

    Raises:
        ValueError: if both full registry args AND ``allow_unregistered=True`` are
            passed (incoherent), or from the sweep's own input guards.
        RegistryError: if only SOME of the three registry args are supplied.
        UnregisteredExperimentError: if no registry args are supplied and
            ``allow_unregistered`` is False.
    """
    reg_args = {
        "registry": registry,
        "prereg_id": prereg_id,
        "run_metadata": run_metadata,
    }
    present = [name for name, value in reg_args.items() if value is not None]
    all_reg = len(present) == 3
    any_reg = len(present) > 0

    def _do_sweep() -> RobustnessResult:
        return robustness_sweep(
            strategy,
            params,
            data,
            time_windows=time_windows,
            regime_labeler=regime_labeler,
            min_positive_fraction=min_positive_fraction,
            neighbor_grid=neighbor_grid,
            cost_model=cost_model,
            initial_capital=initial_capital,
            seed=seed,
        )

    if all_reg:
        if allow_unregistered:
            # Incoherent: asking to both register AND skip registration.
            raise ValueError(
                "run_robustness_check() was given full registry arguments AND "
                "allow_unregistered=True; these are contradictory -- a run cannot "
                "both be registered and skip registration. Pass the registry args "
                "to register, OR allow_unregistered=True for a throwaway "
                "unregistered run, never both."
            )
        from registry.guard import registered_experiment

        with registered_experiment(
            registry, prereg_id, run_metadata, kind=TrialKind.ROBUSTNESS
        ) as trial_ctx:
            result = _do_sweep()
            trial_ctx.record_result(
                {
                    "robustness": result.to_dict(),
                    "params": dict(params),
                    "seed": int(seed),
                }
            )
        return result

    if any_reg:
        # Partial registration is a misconfiguration; never silently downgrade.
        missing = [name for name in reg_args if name not in present]
        raise RegistryError(
            "run_robustness_check() was given a PARTIAL registration: "
            f"{', '.join(present)} supplied but {', '.join(missing)} missing. "
            "A registered run requires ALL of registry, prereg_id and "
            "run_metadata; the check refuses to silently downgrade a partial "
            "registration to an unregistered run."
        )

    if allow_unregistered:
        # The ONLY way to run without registering, and it is explicit. Never
        # admissible research evidence.
        return _do_sweep()

    # No registry args and no explicit opt-out: refuse to run off the books.
    raise UnregisteredExperimentError(
        "run_robustness_check() refused: experiments may not run off the books. "
        "Pass a registry, a matching OPEN prereg_id, and run_metadata to register "
        "this robustness check as a logged trial, OR set allow_unregistered=True "
        "ONLY for a throwaway mechanics/unit-test run that is never admissible as "
        "research or promotion evidence."
    )
