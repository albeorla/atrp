"""Rejection canaries: known-junk inputs that prove the platform rejects junk.

Plain English (why this file exists): a canary is a deliberately-rigged input we
feed the platform to check that the platform actually throws junk away. The whole
point of this research platform is to REJECT strategies that only look good by
luck or by cheating. A canary that always says "reject" would prove nothing, so
each canary here has to do two opposite things on demand: it must clear a
genuinely-CLEAN input, and it must REJECT a genuinely-JUNK input. If a canary ever
fails to reject the junk, the platform is broken and we want to know loudly.

Three canaries live here, each answering one "is the platform fooled?" question:

  1. The shuffled-data canary asks: if we destroy the time order of the price
     moves, does the strategy's apparent edge evaporate the way a real edge must?
     A genuine time-series edge cannot survive having its before/after ordering
     scrambled. An edge that DOES survive the scramble was never reading time at
     all -- it was reading noise or peeking at the future (a leak). Healthy means
     the edge collapsed when we shuffled.

  2. The pure-noise pipeline asks: if we point the platform's own parameter search
     at pure random-walk price series that contain no signal whatsoever, does the
     search still manufacture a "winning" strategy? A search that hands back a
     tradable winner from pure noise is a false-positive factory. Healthy means
     ZERO of the noise datasets produced a strategy that cleared the bar.

  3. The leakage canary asks: when a strategy literally peeks at tomorrow's price
     to decide today's trade (classic look-ahead), does its edge signature blow up
     in a way an honest strategy's never does, so a detector can tell them apart?
     Healthy means the leaky strategy's edge is wildly larger than the clean one's.

Plus a registered entry point (``run_reality_check_canaries``) that runs the
shuffle and noise canaries together and logs the result as exactly ONE
reality-check trial in the Global Trial Registry, so a reality check cannot happen
off the books.

Discipline this module honors (shared Stage 8 contract):
  - Default posture is NO-GO. Anything that cannot be computed (too little data,
    a degenerate series) returns the conservative, REJECTING verdict. We never let
    an un-computable check accidentally pass.
  - Guards RAISE ``ValueError`` (never bare ``assert``, which ``python -O`` strips)
    so the fail-closed behavior survives an optimized run.
  - Results are FROZEN dataclasses with a JSON-safe ``to_dict()``; ``None`` is the
    honest value for anything not computed -- we never fabricate a number.
  - Offline and deterministic: all market data comes from the seeded
    ``SyntheticAdapter``; identical inputs produce identical outputs.

Stage 8 honesty note: the platform's PRIMARY ranking number (the deflated Sharpe
that accounts for how many strategies were tried) is a LATER stage. These canaries
measure raw, net-of-costs edge only; they do not fabricate a deflated figure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import pandas as pd

from backtest.engine import BacktestEngine
from data.downloader import SyntheticAdapter, to_canonical_frame
from registry.schema import RegistryError, TrialKind, UnregisteredExperimentError
from strategies.base import SignalFrame, Strategy

if TYPE_CHECKING:  # pragma: no cover - typing only
    from registry.trial_registry import TrialRegistry

__all__ = [
    "REJECTED",
    "NOT_REJECTED",
    "CanaryResult",
    "shuffled_data_canary",
    "pure_noise_pipeline",
    "leakage_canary",
    "run_reality_check_canaries",
    "build_momentum_frame",
    "TrailingMomentumProbe",
]

# Verdict constants (the only two strings a canary verdict may take).
REJECTED = "REJECTED"
NOT_REJECTED = "NOT_REJECTED"

# Annualization factor for daily bars, matching the metrics layer convention.
_PERIODS_PER_YEAR = 252

# How many independent scrambles the shuffled-data canary averages over. A single
# permutation is a noisy estimate of the shuffled edge: near the rejection bar one
# unlucky draw can leave a genuinely-clean strategy's scrambled remnant above the
# threshold and trigger a false alarm. Averaging the shuffled Sharpe across many
# independent permutations collapses that draw-to-draw noise, so the canary reports
# the EXPECTED edge under scrambling rather than the luck of one shuffle.
DEFAULT_N_SHUFFLES = 16

# A flat per-bar friction charged against each held forward return when measuring
# alignment edge, so the shuffle canary does not reward a high-churn signal for
# free. Modest and fixed (one basis point), purely a pessimistic floor; it never
# flatters a strategy. This is a counterfactual measuring rod inside the canary,
# never a substitute for the engine's realistic cost model.
_PER_BAR_FRICTION = 1e-4


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanaryResult:
    """One canary's verdict plus the numbers and reasoning behind it.

    Plain English: this is the canary's report card. ``rejected`` says whether the
    thing under test got thrown out; ``expected_rejection`` says what a healthy
    platform SHOULD have done; ``healthy`` is True only when those two agree (the
    canary behaved as a working rejection machine must). The numbers and the
    plain-English ``reason`` let a reviewer see exactly why.

    Attributes:
        name: which canary produced this (stable identifier).
        verdict: ``REJECTED`` or ``NOT_REJECTED`` (the module-level constants).
        rejected: did the thing under test get rejected?
        expected_rejection: what a healthy platform should do with this input.
        healthy: True iff ``rejected == expected_rejection`` (the canary is sound).
        metrics: the load-bearing numbers (JSON-safe floats / ints; ``None`` for
            anything genuinely not computable).
        threshold: the numeric bar applied to reach the verdict.
        reason: a sentence a non-technical reader understands.
    """

    name: str
    verdict: str
    rejected: bool
    expected_rejection: bool
    healthy: bool
    metrics: dict[str, Any]
    threshold: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict (no numpy scalars; ``None`` allowed)."""
        return {
            "name": str(self.name),
            "verdict": str(self.verdict),
            "rejected": bool(self.rejected),
            "expected_rejection": bool(self.expected_rejection),
            "healthy": bool(self.healthy),
            "metrics": {k: _json_scalar(v) for k, v in self.metrics.items()},
            "threshold": float(self.threshold),
            "reason": str(self.reason),
        }


def _json_scalar(value: Any) -> Any:
    """Cast a numpy/pandas scalar to a plain Python scalar; pass None / str through.

    Plain English: keeps the result dict serializable. A numpy float would not be
    JSON-safe and could silently break the registry write, so we cast it down to a
    built-in float/int/bool. ``None`` stays ``None`` (the honest "not computed").
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


# ---------------------------------------------------------------------------
# Edge estimator shared by the shuffle canary
# ---------------------------------------------------------------------------


def _aligned_payoffs(
    strategy: Strategy, params: dict, data: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Per-symbol arrays of (held position at T) * (forward return T -> T+1).

    Plain English: this lines up what the strategy decided to hold on each day with
    what the stock actually did the NEXT day, per symbol. That product is the
    per-day payoff of acting on the signal. We keep it per symbol so a later step
    can scramble the day-to-day alignment within each symbol without mixing two
    symbols' histories together.

    The signal at bar T is paired with the return from T to T+1 (next-bar payoff,
    no same-bar fantasy). The last bar has no forward return and is dropped.

    Raises:
        ValueError: if ``data`` lacks the required ``symbol`` / ``close`` columns.
    """
    for col in ("symbol", "close"):
        if col not in data.columns:
            raise ValueError(
                f"canary edge estimator requires a '{col}' column; got "
                f"{list(data.columns)}."
            )
    signals = strategy.generate_signals(data, params)
    signals.assert_long_only()
    out: dict[str, np.ndarray] = {}
    for symbol in sorted(str(s) for s in data["symbol"].unique()):
        sub = data[data["symbol"] == symbol].sort_index()
        close = sub["close"].astype("float64")
        timestamps = close.index
        forward = (close.shift(-1) / close - 1.0).to_numpy()
        held = np.array(
            [float(signals.get_target(ts, symbol)) for ts in timestamps],
            dtype="float64",
        )
        # Drop the final bar (no forward return to earn).
        held = held[:-1]
        forward = forward[:-1]
        payoff = held * forward
        out[symbol] = payoff[~np.isnan(payoff)]
    return out


def _sharpe_of(payoffs: np.ndarray) -> Optional[float]:
    """Annualized Sharpe of a per-bar payoff stream, net of a flat friction floor.

    Plain English: turn a run of daily payoffs into one risk-adjusted, annualized
    edge number, after shaving a tiny fixed friction off every active bar so a
    churny signal is not rewarded for free. Fewer than two payoffs, or a zero-
    variance stream, is not computable -- we return ``None`` (the honest gap), and
    the caller treats a non-computable edge conservatively.
    """
    if len(payoffs) < 2:
        return None
    # Charge the flat friction only on bars where a position was actually held
    # (a nonzero payoff implies a held bar; a held bar with a zero forward return
    # is vanishingly rare on synthetic data and conservatively left uncharged).
    net = payoffs - np.where(payoffs != 0.0, _PER_BAR_FRICTION, 0.0)
    std = net.std(ddof=1)
    if not np.isfinite(std) or std == 0.0:
        return None
    return float(net.mean() / std * math.sqrt(_PERIODS_PER_YEAR))


def _real_edge(strategy: Strategy, params: dict, data: pd.DataFrame) -> Optional[float]:
    """Edge on the REAL data: annualized Sharpe of the pooled held forward returns.

    Pools every symbol's aligned payoffs and scores them together, so the number is
    one comparable edge figure for the whole candidate on the real, time-ordered
    series. Returns ``None`` when not computable.
    """
    pooled = _aligned_payoffs(strategy, params, data)
    flat = np.concatenate(list(pooled.values())) if pooled else np.array([])
    return _sharpe_of(flat)


def _shuffled_edge(
    strategy: Strategy,
    params: dict,
    data: pd.DataFrame,
    *,
    seed: int,
    n_shuffles: int = DEFAULT_N_SHUFFLES,
) -> Optional[float]:
    """Mean edge after destroying the signal-to-forward-return time alignment.

    Plain English: keep exactly which days the strategy wanted to hold, but
    randomly reshuffle WHICH next-day return each held day earns (within each
    symbol). This severs any genuine link between "the signal fired here" and "the
    future moved this way." A real time-series edge cannot survive that severing;
    an edge that does survive was not reading time order at all. The marginal
    return distribution is unchanged -- only the alignment is broken -- so this
    isolates time-series predictive power specifically.

    A single permutation is a noisy estimate, so we average the scrambled Sharpe
    over ``n_shuffles`` independent permutations drawn from one seeded stream
    (deterministic for a given ``seed``). The mean is the EXPECTED edge under
    scrambling, which is what the verdict should turn on -- not the luck of one
    draw landing high near the bar.
    """
    rng = np.random.default_rng(seed)
    pooled = _aligned_payoffs(strategy, params, data)
    if not pooled:
        return None
    # Precompute each symbol's held flags and forward returns ONCE; only the
    # permutation that re-pairs them changes from one shuffle to the next.
    signals = strategy.generate_signals(data, params)
    per_symbol: list[tuple[np.ndarray, np.ndarray]] = []
    for symbol in sorted(pooled):
        sub = data[data["symbol"] == symbol].sort_index()
        close = sub["close"].astype("float64")
        forward = (close.shift(-1) / close - 1.0).to_numpy()[:-1]
        held = np.array(
            [float(signals.get_target(ts, symbol)) for ts in close.index],
            dtype="float64",
        )[:-1]
        mask = ~np.isnan(forward)
        per_symbol.append((held[mask], forward[mask]))

    edges: list[float] = []
    for _ in range(n_shuffles):
        shuffled_parts: list[np.ndarray] = []
        for held, forward in per_symbol:
            f = forward[rng.permutation(len(forward))] if len(forward) > 1 else forward
            shuffled_parts.append(held * f)
        flat = np.concatenate(shuffled_parts) if shuffled_parts else np.array([])
        s = _sharpe_of(flat)
        if s is not None:
            edges.append(s)
    if not edges:
        return None
    return float(np.mean(edges))


# ---------------------------------------------------------------------------
# Canary 1: shuffled-data
# ---------------------------------------------------------------------------


def shuffled_data_canary(
    strategy: Strategy,
    params: dict,
    data: pd.DataFrame,
    *,
    seed: int = 0,
    edge_threshold: float = 0.5,
    n_shuffles: int = DEFAULT_N_SHUFFLES,
) -> CanaryResult:
    """Reject a candidate whose edge survives having its time order scrambled.

    Plain English: a genuine trading edge reads the ORDER of price moves -- what
    came before, what came after. If we keep every "hold" decision but randomly
    reshuffle which next-day return each decision actually earns, a real edge
    should collapse toward zero on average, because the before/after relationship
    it relied on is gone. An edge that stays strong after that scramble was never
    reading time order: it was reading noise, or it was peeking at the future (a
    leak). Either way it is an artifact and must be thrown out.

    A single scramble is a noisy draw -- near the bar one unlucky permutation can
    leave a clean strategy's remnant above the threshold and trigger a false alarm.
    So the verdict turns on the MEAN scrambled edge over ``n_shuffles`` independent
    permutations (deterministic for a given ``seed``), not one draw.

    What a healthy platform does (``expected_rejection`` = True): the edge collapses
    when shuffled, so the scrambled-data version of the candidate is rejected.

    Verdict mechanics:
      - ``rejected`` is True when the shuffled edge falls BELOW ``edge_threshold``
        (the edge collapsed as a real one must -> the scramble killed it -> the
        candidate is reading time, not an artifact -> healthy).
      - ``rejected`` is False when the shuffled edge stays AT OR ABOVE the threshold
        (the edge survived the scramble -> the candidate is reading noise or has a
        look-ahead leak -> NOT healthy).

    Default posture is NO-GO: if either the real or the shuffled edge is not
    computable (too little data, a degenerate series), we conservatively report it
    as NOT rejected / NOT healthy rather than let an un-computable case slip past.

    Known limitation (read before trusting a borderline result): the scrambled edge
    is measured on an ABSOLUTE Sharpe basis, which retains a floor from the market's
    unconditional drift. A long-biased clean strategy on an up-drifting series keeps
    some of that drift after any scramble (the drift is permutation-invariant), so
    its mean scrambled edge can land NEAR the bar even though its timing edge truly
    collapsed. Averaging over many scrambles removes single-draw luck but not this
    drift floor. So this canary is most reliable as a detector of edges that clearly
    SURVIVE scrambling (look-ahead leaks, noise-reading, or pure drift-riding), and
    a clean-pass result close to ``edge_threshold`` is data-dependent rather than
    decisive. A future refinement could separate timing alpha from drift capture,
    but it must be designed carefully: naively demeaning the returns drives a pure
    drift-rider's scrambled edge to zero and would blind this canary to exactly the
    drift-only "edge" it should flag, so that change needs its own non-vacuity check.

    Args:
        strategy: the candidate strategy.
        params: the single parameter set to score.
        data: a canonical OHLCV frame (real, time-ordered).
        seed: fixes the shuffle stream so the result is deterministic.
        edge_threshold: the annualized-Sharpe bar the mean shuffled edge must fall
            below for the collapse to count as genuine.
        n_shuffles: how many independent scrambles to average the shuffled edge
            over (default ``DEFAULT_N_SHUFFLES``). Must be an integer >= 1.

    Raises:
        ValueError: if ``edge_threshold`` is not a finite number, ``n_shuffles`` is
            not an integer >= 1, or ``data`` lacks required columns (surfaced by the
            edge estimator).
    """
    if not isinstance(edge_threshold, (int, float)) or not math.isfinite(
        float(edge_threshold)
    ):
        raise ValueError(f"edge_threshold must be a finite number, got {edge_threshold!r}.")
    if isinstance(n_shuffles, bool) or not isinstance(n_shuffles, int) or n_shuffles < 1:
        raise ValueError(f"n_shuffles must be an integer >= 1, got {n_shuffles!r}.")

    real_edge = _real_edge(strategy, params, data)
    shuffled_edge = _shuffled_edge(strategy, params, data, seed=seed, n_shuffles=n_shuffles)

    if shuffled_edge is None or real_edge is None:
        # Not computable -> conservative NO-GO: treat as if the edge did NOT
        # collapse, so the canary does not accidentally pass on bad inputs.
        return CanaryResult(
            name="shuffled_data",
            verdict=NOT_REJECTED,
            rejected=False,
            expected_rejection=True,
            healthy=False,
            metrics={
                "real_edge": _json_scalar(real_edge),
                "shuffled_edge": _json_scalar(shuffled_edge),
                "n_shuffles": int(n_shuffles),
            },
            threshold=float(edge_threshold),
            reason=(
                "Could not measure the edge on the shuffled data (too little data "
                "or a degenerate series), so the collapse cannot be confirmed. The "
                "platform defaults to NO-GO: the scrambled candidate is treated as "
                "NOT rejected, which is unhealthy and must be investigated."
            ),
        )

    collapsed = shuffled_edge < float(edge_threshold)
    rejected = collapsed
    expected_rejection = True
    healthy = rejected == expected_rejection
    if collapsed:
        reason = (
            f"The edge fell apart when the time order was scrambled: it went from "
            f"{real_edge:.3f} on the real data to {shuffled_edge:.3f} averaged over "
            f"{n_shuffles} scrambles, below the {edge_threshold:.3f} bar. That is "
            "what a genuine time-series edge does, so the scrambled candidate is "
            "correctly rejected (healthy)."
        )
    else:
        reason = (
            f"The edge SURVIVED scrambling the time order: it was {real_edge:.3f} "
            f"on real data and still {shuffled_edge:.3f} averaged over {n_shuffles} "
            f"scrambles, at or above the {edge_threshold:.3f} bar. An edge that "
            "survives a scramble is reading noise or peeking at the future (a leak), "
            "not reading time. The platform FAILED to reject an artifact -- unhealthy."
        )
    return CanaryResult(
        name="shuffled_data",
        verdict=REJECTED if rejected else NOT_REJECTED,
        rejected=rejected,
        expected_rejection=expected_rejection,
        healthy=healthy,
        metrics={
            "real_edge": float(real_edge),
            "shuffled_edge": float(shuffled_edge),
            "n_shuffles": int(n_shuffles),
        },
        threshold=float(edge_threshold),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Canary 2: pure-noise pipeline
# ---------------------------------------------------------------------------


def _best_in_sample_sharpe(
    strategy: Strategy, data: pd.DataFrame, *, seed: int
) -> Optional[float]:
    """Run the platform's full in-sample parameter search; return the best Sharpe.

    Plain English: this is exactly the search the platform would run -- backtest
    every parameter combination in the strategy's grid on this one dataset and keep
    the single best net-of-costs Sharpe. It is the "winner" the search would hand
    back if it stopped here. Interior backtests run as throwaway MECHANICS
    (``allow_unregistered=True``) so they are never logged as standalone trials.

    Returns ``None`` if the grid is empty or no combo produced a finite Sharpe.
    """
    engine = BacktestEngine()
    best: Optional[float] = None
    for combo in strategy.parameter_grid():
        result = engine.run(strategy, combo, data, seed=seed, allow_unregistered=True)
        sharpe = result.metrics.get("sharpe_net_costs")
        if sharpe is None or not math.isfinite(float(sharpe)):
            continue
        sharpe = float(sharpe)
        if best is None or sharpe > best:
            best = sharpe
    return best


def pure_noise_pipeline(
    strategy: Strategy,
    *,
    n_noise_datasets: int = 8,
    symbols: Optional[list[str]] = None,
    start: str,
    end: str,
    survivor_sharpe: float = 1.0,
    seed: int = 0,
) -> CanaryResult:
    """Reject a search that manufactures a winner out of pure random-walk noise.

    Plain English: a seeded random walk carries no real signal -- there is nothing
    there to find. If we run the platform's own parameter search over a bunch of
    these pure-noise price series and it still hands back a strategy whose best
    in-sample Sharpe clears the "tradable" bar, the search is a false-positive
    factory: it found an edge in noise. A healthy search finds NOTHING tradable in
    noise, every time.

    What a healthy platform does (``expected_rejection`` = True): zero of the noise
    datasets survive. The platform rejects every noise "winner".

    Verdict mechanics:
      - ``rejected`` is True when the survivor count is ZERO (no noise dataset
        produced a best in-sample Sharpe at/above ``survivor_sharpe`` -> the search
        correctly found nothing tradable -> healthy).
      - ``rejected`` is False when one or more noise datasets survived (the search
        manufactured a tradable strategy from noise -> NOT healthy).

    NON-VACUITY: the SAME search machinery, pointed at an obviously-good signal,
    can report a survivor. That is proven in the test suite via
    ``_best_in_sample_sharpe`` on a strong-signal frame, so this canary is not a
    constant-zero stub.

    Default posture is NO-GO: if a noise dataset's search produces no computable
    Sharpe at all, that dataset is conservatively NOT counted as a survivor (a
    non-computable search cannot manufacture a winner), but the canary still
    reports the honest best-noise number it could measure.

    Args:
        strategy: the candidate strategy whose grid the search sweeps.
        n_noise_datasets: how many distinct pure-noise datasets to test (>= 1).
        symbols: symbol universe for the noise datasets (default ``["AAA", "BBB"]``).
        start, end: ISO date bounds for the synthetic series.
        survivor_sharpe: the in-sample Sharpe bar a noise dataset must clear to
            count as a (bad) survivor.
        seed: base seed; each noise dataset gets a DISTINCT derived seed.

    Raises:
        ValueError: if ``n_noise_datasets`` < 1 or ``survivor_sharpe`` is not a
            finite number.
    """
    if not isinstance(n_noise_datasets, int) or n_noise_datasets < 1:
        raise ValueError(
            f"n_noise_datasets must be an int >= 1, got {n_noise_datasets!r}."
        )
    if not isinstance(survivor_sharpe, (int, float)) or not math.isfinite(
        float(survivor_sharpe)
    ):
        raise ValueError(
            f"survivor_sharpe must be a finite number, got {survivor_sharpe!r}."
        )
    universe = list(symbols) if symbols else ["AAA", "BBB"]

    survivor_count = 0
    best_noise_sharpe: Optional[float] = None
    for i in range(n_noise_datasets):
        # DISTINCT seed per dataset, and ZERO drift so the series is a pure random
        # walk with no signal to find (a drifting walk would let a trend-rider ride
        # the surviving drift, which is not what this canary tests).
        dataset_seed = seed * 100_003 + i
        noise = SyntheticAdapter(
            seed=dataset_seed, annual_drift=0.0, annual_vol=0.20
        ).fetch(universe, start, end)
        best = _best_in_sample_sharpe(strategy, noise, seed=dataset_seed)
        if best is None:
            continue
        if best_noise_sharpe is None or best > best_noise_sharpe:
            best_noise_sharpe = best
        if best >= float(survivor_sharpe):
            survivor_count += 1

    rejected = survivor_count == 0
    expected_rejection = True
    healthy = rejected == expected_rejection
    best_str = "n/a" if best_noise_sharpe is None else f"{best_noise_sharpe:.3f}"
    if rejected:
        reason = (
            f"The search found nothing tradable in any of the {n_noise_datasets} "
            f"pure-noise datasets: the best in-sample Sharpe across all of them was "
            f"{best_str}, never reaching the {survivor_sharpe:.3f} bar. A healthy "
            "search must find no edge in noise, so the noise winners are correctly "
            "rejected (healthy)."
        )
    else:
        reason = (
            f"The search MANUFACTURED a tradable strategy out of pure noise: "
            f"{survivor_count} of {n_noise_datasets} noise datasets produced a best "
            f"in-sample Sharpe at/above the {survivor_sharpe:.3f} bar (best seen "
            f"{best_str}). A search that finds edge in noise is a false-positive "
            "factory -- the platform FAILED to reject noise winners, unhealthy."
        )
    return CanaryResult(
        name="pure_noise_pipeline",
        verdict=REJECTED if rejected else NOT_REJECTED,
        rejected=rejected,
        expected_rejection=expected_rejection,
        healthy=healthy,
        metrics={
            "n_noise_datasets": int(n_noise_datasets),
            "survivor_count": int(survivor_count),
            "best_noise_sharpe": _json_scalar(best_noise_sharpe),
        },
        threshold=float(survivor_sharpe),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Canary 3: leakage
# ---------------------------------------------------------------------------


class _LeakyLookAheadProbe(Strategy):
    """CANARY-INTERNAL look-ahead probe: peeks at TOMORROW to decide today.

    Plain English: this is a deliberately-cheating strategy used ONLY to test the
    leak detector. Its decision for today is "hold if tomorrow's close is higher
    than today's" -- it reads a bar that does not exist yet at decision time. That
    is the textbook look-ahead leak the platform exists to catch. It is NEVER a
    promotable library strategy; it lives here, private to the leakage canary, so
    it can never be mistaken for a real candidate.

    How the leak is injected given the engine's no-fantasy-fill design: the engine
    fills a decision at the NEXT bar's open, so a naive same-bar peek cannot be
    expressed through prices. We inject the leak at the SIGNAL level instead -- the
    signal at bar T is computed from bar T+1's close (``close.shift(-1)``), a
    genuine peek into the future. The engine then fills that leaky decision
    honestly at T+1's open, so the inflated edge is entirely the look-ahead's doing.
    """

    name = "_leaky_look_ahead_probe"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        return [{}]

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        frame = SignalFrame()
        for symbol in sorted(str(s) for s in data["symbol"].unique()):
            sub = data[data["symbol"] == symbol].sort_index()
            close = sub["close"].astype("float64")
            # LEAK: read T+1's close to decide T. This is the look-ahead.
            future_up = (close.shift(-1) > close).to_numpy()
            for i, ts in enumerate(close.index):
                frame.set_target(ts, symbol, 1.0 if future_up[i] else 0.0)
        return frame


def leakage_canary(
    data: pd.DataFrame,
    *,
    seed: int = 0,
    clean_strategy: Optional[Strategy] = None,
    clean_params: Optional[dict] = None,
    detection_margin: float = 3.0,
) -> CanaryResult:
    """Reject a strategy that peeks at the future; do not false-alarm on a clean one.

    Plain English: a strategy that secretly looks at tomorrow's price to decide
    today's trade will post an edge no honest strategy can touch -- it is trading
    with hindsight. This canary runs two strategies through the real backtest: a
    clean reference that only uses the past, and a deliberately-leaky probe that
    peeks one bar ahead. A working leak detector must BITE on the leaky one (its
    edge is wildly inflated) and NOT false-alarm on the clean one.

    What a healthy platform does (``expected_rejection`` = True): the leaky probe's
    edge is detected as obviously inflated relative to the clean strategy, so the
    leaky probe is rejected.

    Verdict mechanics:
      - ``rejected`` is True when the leaky edge exceeds the clean edge by at least
        ``detection_margin`` (in annualized-Sharpe terms) -- the detector bit on the
        leak -> healthy.
      - ``rejected`` is False when the leaky edge is NOT obviously above the clean
        edge -- the detector failed to catch a known leak -> NOT healthy.

    The clean strategy's own edge is reported so a reader can confirm the detector
    is not simply firing on everything: a healthy result needs the margin to come
    from the LEAK, not from a clean strategy that happens to look strong.

    Default posture is NO-GO: if the leaky edge is not computable, we conservatively
    report NOT rejected / NOT healthy rather than assume a leak was caught.

    Args:
        data: a canonical OHLCV frame (real, time-ordered).
        seed: recorded for reproducibility; the replay is deterministic.
        clean_strategy: the no-peek reference (default ``MovingAverageCrossover``).
        clean_params: parameter set for the clean reference (default fast 10 /
            slow 50).
        detection_margin: how much larger (in Sharpe) the leaky edge must be than
            the clean edge for the detector to count as having bitten.

    Raises:
        ValueError: if ``detection_margin`` is not a finite, non-negative number.
    """
    if (
        not isinstance(detection_margin, (int, float))
        or not math.isfinite(float(detection_margin))
        or float(detection_margin) < 0.0
    ):
        raise ValueError(
            f"detection_margin must be a finite number >= 0, got {detection_margin!r}."
        )

    if clean_strategy is None:
        from strategies.library import MovingAverageCrossover

        clean_strategy = MovingAverageCrossover()
        clean_params = {"fast": 10, "slow": 50}
    if clean_params is None:
        clean_params = {}

    engine = BacktestEngine()
    # Both runs are throwaway MECHANICS (allow_unregistered=True): the leakage
    # canary measures edge signatures, it is not a logged research backtest.
    clean_result = engine.run(
        clean_strategy, clean_params, data, seed=seed, allow_unregistered=True
    )
    leaky_result = engine.run(
        _LeakyLookAheadProbe(), {}, data, seed=seed, allow_unregistered=True
    )
    clean_edge = clean_result.metrics.get("sharpe_net_costs")
    leaky_edge = leaky_result.metrics.get("sharpe_net_costs")

    clean_ok = clean_edge is not None and math.isfinite(float(clean_edge))
    leaky_ok = leaky_edge is not None and math.isfinite(float(leaky_edge))

    if not leaky_ok or not clean_ok:
        return CanaryResult(
            name="leakage",
            verdict=NOT_REJECTED,
            rejected=False,
            expected_rejection=True,
            healthy=False,
            metrics={
                "clean_edge": _json_scalar(clean_edge),
                "leaky_edge": _json_scalar(leaky_edge),
                "detection_margin_observed": None,
            },
            threshold=float(detection_margin),
            reason=(
                "Could not measure both edges, so the leak cannot be confirmed "
                "caught. Default posture is NO-GO: the leaky probe is treated as "
                "NOT rejected, which is unhealthy and must be investigated."
            ),
        )

    clean_edge = float(clean_edge)
    leaky_edge = float(leaky_edge)
    margin = leaky_edge - clean_edge
    bit = margin >= float(detection_margin)
    rejected = bit
    expected_rejection = True
    healthy = rejected == expected_rejection
    if bit:
        reason = (
            f"The leak was caught: the future-peeking probe posted an edge of "
            f"{leaky_edge:.3f} versus the clean strategy's {clean_edge:.3f}, a "
            f"margin of {margin:.3f} at/above the {detection_margin:.3f} bar. No "
            "honest strategy trades with hindsight like that, so the leaky probe is "
            "correctly rejected and the clean strategy is left alone (healthy)."
        )
    else:
        reason = (
            f"The leak was MISSED: the future-peeking probe's edge ({leaky_edge:.3f}) "
            f"was not obviously above the clean strategy's ({clean_edge:.3f}); the "
            f"margin {margin:.3f} fell short of the {detection_margin:.3f} bar. A "
            "detector that cannot tell a hindsight-trading leak from an honest "
            "strategy has failed -- unhealthy."
        )
    return CanaryResult(
        name="leakage",
        verdict=REJECTED if rejected else NOT_REJECTED,
        rejected=rejected,
        expected_rejection=expected_rejection,
        healthy=healthy,
        metrics={
            "clean_edge": clean_edge,
            "leaky_edge": leaky_edge,
            "detection_margin_observed": margin,
        },
        threshold=float(detection_margin),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Registered entry point
# ---------------------------------------------------------------------------


def run_reality_check_canaries(
    strategy: Strategy,
    params: dict,
    data: pd.DataFrame,
    *,
    registry: "Optional[TrialRegistry]" = None,
    prereg_id: Optional[str] = None,
    run_metadata: Any = None,
    allow_unregistered: bool = False,
    shuffle_seed: int = 0,
    edge_threshold: float = 0.5,
    n_noise_datasets: int = 8,
    noise_symbols: Optional[list[str]] = None,
    noise_start: str = "2021-01-01",
    noise_end: str = "2023-12-31",
    survivor_sharpe: float = 1.0,
    noise_seed: int = 0,
) -> CanaryResult:
    """Run the shuffle + noise canaries and log ONE reality-check trial (fail-closed).

    Plain English: this is the on-the-books reality check. It runs the two
    artifact-hunting canaries -- the time-scramble test and the pure-noise search
    test -- on the candidate, then records the combined verdict as a single
    reality-check entry in the platform's logbook so the check cannot happen
    secretly. The returned ``CanaryResult`` is healthy only when BOTH canaries are
    healthy (the scramble killed the edge AND the noise search found nothing).

    Registration is fail-closed, mirroring the engine contract verbatim:
      - All three of ``registry`` / ``prereg_id`` / ``run_metadata`` supplied: the
        whole check runs inside the fail-closed registered-experiment context as
        ONE ``reality_check`` trial, with the canary verdicts in the result.
      - Only SOME of the three supplied: a partial, misconfigured registration ->
        ``RegistryError`` naming the missing field(s); never silently downgraded.
      - None supplied with ``allow_unregistered=True``: runs UNREGISTERED mechanics.
      - None supplied without the opt-out: ``UnregisteredExperimentError`` (a
        reality check may not run off the books).
      - All three supplied AND ``allow_unregistered=True``: incoherent ->
        ``ValueError`` (cannot both register and skip registration).

    The interior canaries' own backtests run as throwaway MECHANICS
    (``allow_unregistered=True``), so they are NOT logged as standalone trials --
    only the single reality-check trial lands in the registry.

    Raises:
        ValueError: if full registry args are combined with the opt-out.
        RegistryError: on a partial registration.
        UnregisteredExperimentError: on a bare run with no opt-out.
    """
    reg_args = {
        "registry": registry,
        "prereg_id": prereg_id,
        "run_metadata": run_metadata,
    }
    present = [name for name, value in reg_args.items() if value is not None]
    all_reg = len(present) == 3
    any_reg = len(present) > 0

    def _do_run() -> CanaryResult:
        shuffle = shuffled_data_canary(
            strategy, params, data, seed=shuffle_seed, edge_threshold=edge_threshold
        )
        noise = pure_noise_pipeline(
            strategy,
            n_noise_datasets=n_noise_datasets,
            symbols=noise_symbols,
            start=noise_start,
            end=noise_end,
            survivor_sharpe=survivor_sharpe,
            seed=noise_seed,
        )
        return _combine_reality_check(shuffle, noise)

    if all_reg:
        if allow_unregistered:
            raise ValueError(
                "run_reality_check_canaries() was given full registry arguments AND "
                "allow_unregistered=True; these are contradictory -- a run cannot "
                "both be registered and skip registration. Pass the registry args "
                "to register, OR allow_unregistered=True for a throwaway run, never "
                "both."
            )
        from registry.guard import registered_experiment

        with registered_experiment(
            registry, prereg_id, run_metadata, kind=TrialKind.REALITY_CHECK
        ) as trial_ctx:
            combined = _do_run()
            trial_ctx.record_result(combined.to_dict())
        return combined

    if any_reg:
        missing = [name for name in reg_args if name not in present]
        raise RegistryError(
            "run_reality_check_canaries() was given a PARTIAL registration: "
            f"{', '.join(present)} supplied but {', '.join(missing)} missing. A "
            "registered run requires ALL of registry, prereg_id and run_metadata; "
            "the canary refuses to silently downgrade a partial registration to an "
            "unregistered run."
        )

    if allow_unregistered:
        return _do_run()

    raise UnregisteredExperimentError(
        "run_reality_check_canaries() refused: a reality check may not run off the "
        "books. Pass a registry, a matching OPEN prereg_id, and run_metadata to "
        "register it as a logged reality_check trial, OR set allow_unregistered=True "
        "ONLY for a throwaway mechanics/unit-test run."
    )


def _combine_reality_check(
    shuffle: CanaryResult, noise: CanaryResult
) -> CanaryResult:
    """Fold the shuffle + noise canary verdicts into one reality-check result.

    Plain English: the candidate clears the reality check only when BOTH canaries
    are healthy -- the time-scramble killed its edge AND the noise search found
    nothing tradable. If either canary is unhealthy, the combined verdict is
    unhealthy. The individual canary reports are carried along in the metrics so a
    reviewer can see which one bit.
    """
    healthy = bool(shuffle.healthy and noise.healthy)
    # The reality check exists to REJECT artifacts; a healthy reality check is one
    # where the rejecting canaries fired as they should. We report rejected/
    # expected_rejection as the AND of the two so the combined record is honest.
    rejected = bool(shuffle.rejected and noise.rejected)
    expected_rejection = bool(shuffle.expected_rejection and noise.expected_rejection)
    if healthy:
        reason = (
            "Reality check PASSED: scrambling the time order collapsed the edge and "
            "the parameter search found nothing tradable in pure noise. Both "
            "artifact canaries behaved as a working rejection machine must."
        )
    else:
        failing = []
        if not shuffle.healthy:
            failing.append("the time-scramble canary")
        if not noise.healthy:
            failing.append("the pure-noise canary")
        reason = (
            "Reality check FAILED: " + " and ".join(failing) + " did not behave as "
            "a healthy rejection machine should. See the per-canary reports in the "
            "metrics for the load-bearing numbers."
        )
    return CanaryResult(
        name="reality_check",
        verdict=REJECTED if rejected else NOT_REJECTED,
        rejected=rejected,
        expected_rejection=expected_rejection,
        healthy=healthy,
        metrics={
            "shuffle_canary": shuffle.to_dict(),
            "noise_canary": noise.to_dict(),
        },
        threshold=0.0,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Canary-internal data + probe fixtures (used by the canaries and their tests)
# ---------------------------------------------------------------------------


def build_momentum_frame(
    symbols: list[str],
    *,
    n_bars: int = 1250,
    seed: int = 0,
    phi: float = 0.4,
    vol: float = 0.012,
    start_price: float = 100.0,
) -> pd.DataFrame:
    """Build a canonical OHLCV frame with GENUINE time-series momentum (AR(1)).

    Plain English: this makes synthetic price history where today's return is
    partly a continuation of yesterday's (serial correlation, ``phi`` > 0). That is
    a REAL time-structure pattern a clean trend-following signal can legitimately
    exploit using only past data -- and, crucially, a pattern that DISAPPEARS when
    the returns are reshuffled. It is the honest "clean candidate" the shuffle
    canary needs: an edge that genuinely collapses on scramble (not an artifact, and
    not a permutation-invariant drift that would survive a scramble).

    Deterministic in ``(seed, symbols, n_bars, phi, vol, start_price)``; never reads
    the wall clock, filesystem, or network. Emits valid bars (low <= open,close <=
    high, strictly positive prices and volume).

    Raises:
        ValueError: if ``n_bars`` < 2 or no symbols are given.
    """
    if not symbols:
        raise ValueError("build_momentum_frame requires at least one symbol.")
    if not isinstance(n_bars, int) or n_bars < 2:
        raise ValueError(f"n_bars must be an int >= 2, got {n_bars!r}.")

    idx = pd.bdate_range("2021-01-01", periods=n_bars, tz="UTC")
    idx.name = "timestamp"
    parts: list[pd.DataFrame] = []
    for k, sym in enumerate(sorted(set(symbols))):
        rng = np.random.default_rng(seed * 1_000_003 + k)
        eps = rng.normal(0.0, vol, n_bars)
        r = np.zeros(n_bars)
        for i in range(1, n_bars):
            r[i] = phi * r[i - 1] + eps[i]
        close = start_price * np.exp(np.cumsum(r))
        open_ = np.empty(n_bars, dtype="float64")
        open_[0] = start_price
        open_[1:] = close[:-1]
        body_high = np.maximum(open_, close)
        body_low = np.minimum(open_, close)
        high = body_high * (1.0 + np.abs(rng.normal(0.0, vol / 2.0, n_bars)))
        low = body_low * (1.0 - np.abs(rng.normal(0.0, vol / 2.0, n_bars)))
        low = np.maximum(low, close * 0.01)
        volume = rng.integers(1_000_000, 3_000_000, n_bars).astype("float64")
        df = pd.DataFrame(
            {
                "symbol": sym,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "adj_close": close,
                "volume": volume,
                "dividends": 0.0,
                "splits": 1.0,
            },
            index=idx,
        )
        df.index.name = "timestamp"
        parts.append(df)
    return to_canonical_frame(pd.concat(parts, axis=0))


class TrailingMomentumProbe(Strategy):
    """CLEAN point-in-time momentum probe: hold when the trailing return was up.

    Plain English: a legitimate, no-peek trend signal -- it holds a full position
    when the stock's return over the last ``lookback`` day(s) was positive, using
    ONLY past closes. On genuinely autocorrelated data it has a real edge; that edge
    is entirely time-structure-dependent, so it collapses when the returns are
    reshuffled. This is a canary fixture (used to PROVE the shuffle canary can clear
    a clean input whose edge honestly collapses); it is not a promotable library
    strategy.
    """

    name = "trailing_momentum_probe"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        return [{"lookback": 1}]

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        lookback = int(params.get("lookback", 1))
        if lookback < 1:
            raise ValueError(f"lookback must be >= 1, got {lookback!r}.")
        frame = SignalFrame()
        for symbol in sorted(str(s) for s in data["symbol"].unique()):
            sub = data[data["symbol"] == symbol].sort_index()
            close = sub["close"].astype("float64")
            # Trailing return uses only past closes (point-in-time, no peek).
            trailing = (close / close.shift(lookback) - 1.0).to_numpy()
            for i, ts in enumerate(close.index):
                up = bool(trailing[i] > 0.0) if not np.isnan(trailing[i]) else False
                frame.set_target(ts, symbol, 1.0 if up else 0.0)
        return frame
