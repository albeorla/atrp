"""Effective-trial significance: turn the real independent-bet count into a verdict.

Plain English: when you run hundreds of related backtests, they are NOT hundreds
of independent bets. Most are tweaks of one idea, so they move together. The
deflated-Sharpe honesty check must use the number of INDEPENDENT bets, not the
raw count, or it will punish a strategy for variants that were never really
separate tries. This module is the final wiring of Stage 9: it takes an already
estimated effective-trial count (correlation-aware, from the lineage graph or a
stated correlation), feeds it into the deflated Sharpe, and LOGS the result as a
GO / NO-GO decision in the registry. This is where ``dsr_adjusted_sharpe`` -
honestly ``None`` until now because no real effective count existed - finally
gets computed and recorded.

UNITS CONTRACT (load-bearing): the metrics layer reports an ANNUALIZED Sharpe,
but the deflated-Sharpe math wants the PER-OBSERVATION (non-annualized) Sharpe.
This module de-annualizes the observed annual Sharpe via
``validation.deflated_sharpe.deannualize_sharpe`` before calling the estimator.
Skipping that step would silently inflate the result; a test proves we did it.

ROUND-AND-FLOOR: the deflated-Sharpe estimator needs an integer trial count
>= 1. The effective count is fractional (e.g. 4.7 independent bets), so we pass
``n_trials = max(1, round(effective_trials))`` - round to the nearest whole bet,
then floor at 1 because there is always at least one trial.

CONSERVATIVE / NO-GO posture: the effective count must be a finite number that
is at least 1 and no more than the raw count. You cannot have MORE independent
bets than trials run, and fewer than one is nonsense; either case raises
``ValueError``. When no correlation evidence exists, callers should pass the raw
count as the effective count (the harshest, most honest penalty).

THE LOAD-BEARING IDEA: holding the observed Sharpe fixed, a SMALLER effective
count yields a HIGHER deflated Sharpe (a lower luck bar to clear), so honestly
accounting for correlated variants gives a real strategy MORE credit than
pretending every variant was an independent discovery.

Guards RAISE (``ValueError``/``TypeError``), never a bare ``assert`` (``python
-O`` strips asserts and the suite is gated under ``-O``). Stdlib plus the
deflated-Sharpe module; ASCII-only docstrings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from validation.deflated_sharpe import (
    POSITIVE_AFTER_DEFLATION,
    deannualize_sharpe,
    deflated_sharpe_ratio,
)

__all__ = [
    "EffectiveSignificanceResult",
    "assess_effective_significance",
    "assess_from_registry",
    "log_significance_decision",
]


def _reject_bool(value: object, name: str) -> None:
    """Raise if ``value`` is a bool where a real number was expected.

    Plain English: ``True``/``False`` are also ints in Python (``True == 1``), so
    a caller fat-fingering a flag where a count or Sharpe belongs would otherwise
    pass silently and corrupt the math. We refuse it loudly. RAISES (not a bare
    ``assert``) so the guard survives ``python -O``.
    """
    if isinstance(value, bool):
        raise TypeError(f"{name} must not be a bool, got {value!r}.")


@dataclass(frozen=True)
class EffectiveSignificanceResult:
    """The full record of one effective-trial significance call (frozen, JSON-safe).

    Plain English: everything that went into deciding whether a strategy's edge
    survives the multiple-testing penalty once we count INDEPENDENT bets instead
    of raw trials - the raw count, the smaller effective count actually used, the
    observed annual Sharpe and the per-observation Sharpe it was converted to, the
    shape of the returns, and the resulting deflated-Sharpe probability, threshold,
    plain-English verdict, and reason.

    ``dsr is None`` is the HONEST report when the deflated Sharpe is not computable
    (a degenerate skew/kurtosis combination); the verdict is then the rejecting
    one. We never fabricate a probability to force a pass.

    Fields:
        raw_trials: how many trials were actually run (the raw count).
        effective_trials: the correlation-aware independent-bet count (fractional;
            >= 1 and <= raw_trials).
        observed_annual_sharpe: the strategy's ANNUALIZED Sharpe as reported.
        per_observation_sharpe: that Sharpe de-annualized to per-observation units
            (what the deflated-Sharpe math actually consumes).
        n_observations: number of return observations the Sharpe was measured over.
        skew: skewness of the returns used (0.0 == symmetric).
        kurtosis: full (non-excess) kurtosis of the returns (3.0 == normal).
        sharpe_variance: variance of the per-trial Sharpe estimates (the luck-bar
            spread term).
        periods_per_year: annualization factor used to de-annualize (252 daily).
        dsr: probability the true Sharpe beats the luck bar, in [0, 1], or ``None``
            if not honestly computable.
        threshold: the confidence bar ``dsr`` had to clear (default 0.95).
        verdict: POSITIVE_AFTER_DEFLATION or NOT_SIGNIFICANT_AFTER_DEFLATION,
            mirrored straight from the deflated-Sharpe estimator.
        reason: plain-English explanation of the call.
    """

    raw_trials: int
    effective_trials: float
    observed_annual_sharpe: float
    per_observation_sharpe: float
    n_observations: int
    skew: float
    kurtosis: float
    sharpe_variance: float
    periods_per_year: int
    dsr: Optional[float]
    threshold: float
    verdict: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-floats/ints/strings dict (``json.dumps`` round-trips it).

        ``dsr`` may be ``None`` (the honest value when not computable); JSON encodes
        that as ``null``. Everything else is cast off any numpy scalar to a built-in
        so the persisted evidence is portable.
        """
        return {
            "raw_trials": int(self.raw_trials),
            "effective_trials": float(self.effective_trials),
            "observed_annual_sharpe": float(self.observed_annual_sharpe),
            "per_observation_sharpe": float(self.per_observation_sharpe),
            "n_observations": int(self.n_observations),
            "skew": float(self.skew),
            "kurtosis": float(self.kurtosis),
            "sharpe_variance": float(self.sharpe_variance),
            "periods_per_year": int(self.periods_per_year),
            "dsr": None if self.dsr is None else float(self.dsr),
            "threshold": float(self.threshold),
            "verdict": str(self.verdict),
            "reason": str(self.reason),
        }


def assess_effective_significance(
    *,
    observed_annual_sharpe: float,
    n_observations: int,
    raw_trials: int,
    effective_trials: float,
    sharpe_variance: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: int = 252,
    threshold: float = 0.95,
) -> EffectiveSignificanceResult:
    """Judge an edge using the EFFECTIVE (independent-bet) trial count, not the raw.

    Plain English: take a strategy's reported annual Sharpe and the real number of
    independent bets, convert the Sharpe into the per-observation units the
    deflated-Sharpe math needs, and ask whether the edge survives the
    multiple-testing penalty at that smaller, honest count. Returns the full record
    including the deflated-Sharpe probability and the GO/NO-GO-flavored verdict.

    Steps:
      1. De-annualize ``observed_annual_sharpe`` via ``deannualize_sharpe`` with
         ``periods_per_year`` (UNITS contract - the estimator wants per-observation
         Sharpe; passing the annual value would inflate the result).
      2. Pass ``n_trials = max(1, round(effective_trials))`` to
         ``deflated_sharpe_ratio`` (the estimator needs an int >= 1; round to the
         nearest whole bet, then floor at 1). Note: an effective count in [1, 1.5)
         floors to ``n_trials = 1``, which sets the luck bar (SR0) to exactly 0 -
         the no-multiple-testing-penalty regime. That is the most generous the math
         allows, but it is bounded: the ``effective_trials >= 1`` guard caps it, and
         it only happens when the variants are estimated to be essentially one bet.
      3. Copy through the estimator's ``dsr``, ``threshold``, ``verdict``, and
         ``reason`` unchanged.

    Args:
        observed_annual_sharpe: the strategy's ANNUALIZED Sharpe (finite).
        n_observations: return observations the Sharpe was measured over; int >= 2
            (the deflated-Sharpe estimator enforces this).
        raw_trials: how many trials were actually run; int >= 1 (bool rejected).
        effective_trials: the correlation-aware independent-bet count. Must be a
            finite number, >= 1, and <= ``raw_trials`` (you cannot have more
            independent bets than trials, and fewer than one is nonsense).
        sharpe_variance: variance of the per-trial Sharpe estimates, finite >= 0.
        skew: skewness of the returns (default 0.0). Must be finite.
        kurtosis: full (non-excess) kurtosis (default 3.0, normal). Must be finite.
        periods_per_year: annualization factor for the de-annualization step; int
            >= 1 (default 252 for daily bars).
        threshold: the confidence bar the deflated Sharpe must clear (default 0.95).

    Returns:
        EffectiveSignificanceResult carrying the raw and effective counts, both
        Sharpe representations, the return shape, the deflated-Sharpe probability
        (or ``None``), the threshold, the verdict, and a plain-English reason.

    Raises:
        ValueError: if ``raw_trials`` is not an int >= 1; if ``effective_trials`` is
            not a finite number in ``[1, raw_trials]``; or any error the underlying
            ``deannualize_sharpe`` / ``deflated_sharpe_ratio`` raise (non-finite
            inputs, ``n_observations`` < 2, etc.).
        TypeError: if a bool is passed where a count/number was expected.
    """
    _reject_bool(raw_trials, "raw_trials")
    if not isinstance(raw_trials, int) or raw_trials < 1:
        raise ValueError(f"raw_trials must be an int >= 1, got {raw_trials!r}.")

    _reject_bool(effective_trials, "effective_trials")
    if not isinstance(effective_trials, (int, float)) or not math.isfinite(
        float(effective_trials)
    ):
        raise ValueError(
            f"effective_trials must be a finite number, got {effective_trials!r}."
        )
    effective_trials = float(effective_trials)
    if effective_trials < 1.0:
        raise ValueError(
            "effective_trials must be >= 1 (fewer than one independent bet is "
            f"nonsense), got {effective_trials!r}."
        )
    if effective_trials > float(raw_trials):
        raise ValueError(
            "effective_trials must be <= raw_trials (you cannot have more "
            f"independent bets than trials run): effective {effective_trials!r} "
            f"> raw {raw_trials!r}."
        )

    # UNITS: convert the annual Sharpe to per-observation units before the math.
    per_observation_sharpe = deannualize_sharpe(
        observed_annual_sharpe, periods_per_year
    )

    # ROUND-AND-FLOOR: the deflated-Sharpe estimator needs an int >= 1. Round the
    # fractional effective count to the nearest whole bet, then floor at 1.
    n_trials = max(1, round(effective_trials))

    dsr_result = deflated_sharpe_ratio(
        per_observation_sharpe,
        n_trials=n_trials,
        sharpe_variance=sharpe_variance,
        n_observations=n_observations,
        skew=skew,
        kurtosis=kurtosis,
        threshold=threshold,
    )

    return EffectiveSignificanceResult(
        raw_trials=int(raw_trials),
        effective_trials=effective_trials,
        observed_annual_sharpe=float(observed_annual_sharpe),
        per_observation_sharpe=float(per_observation_sharpe),
        n_observations=int(dsr_result.n_observations),
        skew=float(dsr_result.skew),
        kurtosis=float(dsr_result.kurtosis),
        sharpe_variance=float(sharpe_variance),
        periods_per_year=int(periods_per_year),
        dsr=dsr_result.dsr,
        threshold=float(dsr_result.threshold),
        verdict=dsr_result.verdict,
        reason=dsr_result.reason,
    )


def assess_from_registry(
    registry: Any,
    strategy_names: Iterable[str],
    *,
    observed_annual_sharpe: float,
    n_observations: int,
    sharpe_variance: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    periods_per_year: int = 252,
    threshold: float = 0.95,
    within_family_correlation: Optional[float] = None,
) -> EffectiveSignificanceResult:
    """Assess an edge using lineage families to compute the effective trial count.

    Plain English: instead of being handed the effective count, this derives it
    from the registry's lineage graph - it groups the given strategies into
    families (variants of one idea) and counts independent bets accordingly, then
    runs the same deflated-Sharpe check. The raw count is just how many strategy
    names you passed; the effective count is how many INDEPENDENT bets those
    families represent.

    The effective count comes from
    ``registry.effective_trials.effective_trials_with_lineage``. By that module's
    conservative contract, when ``within_family_correlation`` is ``None`` no
    within-family discount is applied and the effective count equals the raw count
    (the harshest penalty); pass a stated correlation to discount near-duplicate
    variants within each family.

    Args:
        registry: a ``TrialRegistry`` sharing the SQLite connection that holds the
            lineage edges.
        strategy_names: the strategy names whose trials are being judged together.
        observed_annual_sharpe: the strategy's ANNUALIZED Sharpe (finite).
        n_observations: return observations the Sharpe was measured over; int >= 2.
        sharpe_variance: variance of the per-trial Sharpe estimates, finite >= 0.
        skew: skewness of the returns (default 0.0).
        kurtosis: full (non-excess) kurtosis (default 3.0, normal).
        periods_per_year: annualization factor for de-annualization (default 252).
        threshold: the confidence bar the deflated Sharpe must clear (default 0.95).
        within_family_correlation: assumed average pairwise correlation among
            variants WITHIN a family. ``None`` (default) is the conservative
            no-discount case (effective == raw).

    Returns:
        EffectiveSignificanceResult, identical in shape to
        ``assess_effective_significance``.

    Raises:
        ValueError / TypeError: propagated from the effective-trials estimator or
            from ``assess_effective_significance`` (same guards).
    """
    # Import here (not at module top) so this module imports cleanly even before
    # the Stage-9 sibling estimator has landed; callers that do not use the
    # registry path never trigger it.
    from registry.effective_trials import effective_trials_with_lineage

    names = list(strategy_names)
    raw_trials = len(names)
    effective_trials = effective_trials_with_lineage(
        registry, names, within_family_correlation=within_family_correlation
    )

    return assess_effective_significance(
        observed_annual_sharpe=observed_annual_sharpe,
        n_observations=n_observations,
        raw_trials=raw_trials,
        effective_trials=effective_trials,
        sharpe_variance=sharpe_variance,
        skew=skew,
        kurtosis=kurtosis,
        periods_per_year=periods_per_year,
        threshold=threshold,
    )


def log_significance_decision(
    registry: Any,
    *,
    experiment_id: str,
    result: EffectiveSignificanceResult,
    gate: str = "paper",
    prereg_id: Optional[str] = None,
    rationale: Optional[str] = None,
) -> str:
    """Persist the effective-trial estimate + deflated Sharpe as a logged decision.

    Plain English: this is the gate's "the effective estimate was LOGGED and USED
    in a real decision" evidence. It writes a GO / NO-GO row into the registry's
    decisions table, with the full significance record (raw count, effective count,
    deflated Sharpe, verdict) stored as the decision's evidence so it can be read
    back and audited later.

    The verdict is GO only when the deflated-Sharpe verdict is
    POSITIVE_AFTER_DEFLATION (the edge survived the multiple-testing penalty);
    otherwise it is NO_GO. The persisted evidence is exactly ``result.to_dict()``.

    Args:
        registry: a ``TrialRegistry`` to write the decision into.
        experiment_id: the experiment this decision belongs to.
        result: the significance record to persist as evidence.
        gate: the gate this decision is taken at (default ``"paper"``).
        prereg_id: optional pre-registration id this decision answers.
        rationale: optional human override for the decision rationale; defaults to
            the significance result's plain-English reason.

    Returns:
        The ``decision_id`` of the logged decision (so callers can reference it).
    """
    from registry.schema import Decision

    verdict = "GO" if result.verdict == POSITIVE_AFTER_DEFLATION else "NO_GO"
    decision = Decision(
        experiment_id=experiment_id,
        verdict=verdict,
        gate=gate,
        rationale=rationale if rationale is not None else result.reason,
        prereg_id=prereg_id,
        evidence_json=result.to_dict(),
    )
    return registry.log_decision(decision)
