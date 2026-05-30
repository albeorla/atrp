"""Deflated Sharpe ratio: the platform's primary "is the edge real?" estimator.

Plain English: if you try many strategies, the luckiest one is GUARANTEED to look
great purely by chance. The deflated Sharpe ratio knocks an observed Sharpe down
to account for two honesty problems at once - (1) how many things were tried (the
more you try, the higher a Sharpe has to be before it means anything), and (2) the
fat tails and lopsidedness of real returns (which make a high Sharpe less
trustworthy than the textbook normal-distribution case assumes). After that
penalty it asks one question: is the strategy's TRUE Sharpe plausibly above the
bar that pure luck would clear? The answer is a probability in [0, 1]. A high
number (>= the threshold, default 0.95) means the edge survives the
multiple-testing penalty; anything less is NOT significant and the platform's
default verdict is NO-GO.

This module is the STANDALONE estimator (Bailey & Lopez de Prado, "The Deflated
Sharpe Ratio"). It RUNS given an explicit trial count. It deliberately does NOT
wire itself into the backtest metric bundle: ``compute_metrics`` keeps
``dsr_adjusted_sharpe = None`` on purpose, because feeding it the real
correlation-aware effective-trial count from the registry is a later stage
(Stage 9). Here you pass the trial count in directly.

UNITS CONTRACT (load-bearing - read this before calling):
  Every Sharpe value this module consumes is the NON-ANNUALIZED, PER-OBSERVATION
  Sharpe: the mean of per-period returns divided by their standard deviation, with
  NO sqrt(periods_per_year) annualization factor applied. The formula below is
  derived in per-observation units; passing an annualized Sharpe (e.g. the
  ``sharpe_net_costs`` the metrics layer reports, which IS annualized) would
  silently inflate the result. Use ``deannualize_sharpe`` to convert an annual
  Sharpe to the per-observation Sharpe this module wants.

  ``kurtosis`` is the FULL (non-excess) kurtosis: a normal distribution has
  kurtosis == 3.0 (that is the default). ``skew`` defaults to 0.0 (symmetric).

Stdlib + numpy/pandas are allowed by the package contract, but this estimator is
pure arithmetic and needs only ``math`` and ``statistics.NormalDist`` (scipy is
not installed). Guards RAISE ``ValueError`` (never a bare ``assert``, which
``python -O`` strips), so they cannot silently vanish under the optimized run that
gates the suite. The default posture is NO-GO: anything that cannot be honestly
computed returns ``dsr = None`` and the rejecting verdict, never an accidental
pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Optional

__all__ = [
    "EULER_MASCHERONI",
    "DEFAULT_DSR_THRESHOLD",
    "POSITIVE_AFTER_DEFLATION",
    "NOT_SIGNIFICANT",
    "DeflatedSharpeResult",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "deannualize_sharpe",
    "annualize_sharpe",
]

# Euler-Mascheroni constant, used in the expected-maximum-Sharpe approximation.
EULER_MASCHERONI = 0.5772156649015329

# The probability bar a deflated Sharpe must clear to be called a real edge. 0.95
# means "we are at least 95% confident the true Sharpe beats what luck alone would
# produce across this many trials." A pre-set discipline threshold, not a knob to
# loosen until a strategy passes.
DEFAULT_DSR_THRESHOLD = 0.95

# Verdict strings (the shared vocabulary a caller logs / asserts on).
POSITIVE_AFTER_DEFLATION = "POSITIVE_AFTER_DEFLATION"
NOT_SIGNIFICANT = "NOT_SIGNIFICANT_AFTER_DEFLATION"

# One shared normal distribution; NormalDist is stateless, so reusing it is fine.
_NORMAL = NormalDist()


def _reject_bool(value: object, name: str) -> None:
    """Raise if ``value`` is a bool where a real int/float was expected.

    Plain English: ``True``/``False`` are sneakily also integers in Python
    (``True == 1``), so a caller fat-fingering a flag where a count belongs would
    otherwise pass silently and corrupt the math. We refuse it loudly. RAISES (not
    a bare ``assert``) so the guard survives ``python -O``.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must not be a bool, got {value!r}.")


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected MAXIMUM Sharpe under the null of zero true skill (call it SR0).

    Plain English: imagine you ran ``n_trials`` strategies that ALL have zero real
    edge, and you wrote down the best Sharpe you happened to see. Even with no
    skill anywhere, that best-of-N number is positive and grows as you try more
    things - pure luck guarantees it. SR0 is that expected best-of-luck Sharpe. It
    is the BAR a real strategy's observed Sharpe has to clear before we believe the
    edge is anything more than the luckiest draw. More trials -> a higher bar.

    Formula (Bailey & Lopez de Prado approximation):

        SR0 = sqrt(sharpe_variance) * [ (1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N*e)) ]

    where ``g`` is the Euler-Mascheroni constant, ``Z`` is the inverse normal CDF
    (the quantile function), ``e`` is Euler's number, and ``N == n_trials``.
    ``sharpe_variance`` is the variance of the Sharpe estimates ACROSS the trials
    (how spread out the things you tried were); larger spread -> a higher luck bar.

    Single-trial collapse (documented choice): ``N == 1`` is allowed. With exactly
    one trial there is no multiple-testing inflation to correct for, and the formula
    would call ``Z(1 - 1/1) = Z(0)``, which is negative infinity / undefined. The
    honest expected value of a single mean-zero null Sharpe draw is 0.0, so SR0
    collapses to 0.0: with one trial the bar does NOT rise at all. This matches the
    intent ("more trials -> larger SR0") at the N=1 boundary.

    Args:
        n_trials: number of (effectively independent) trials, an int >= 1. Stage 9
            supplies the correlation-aware effective count here; for now pass the
            raw count (e.g. from ``registry.effective_trials.estimate_effective_trials``,
            cast to int) - the raw count is the conservative choice.
        sharpe_variance: variance of the per-trial Sharpe estimates, finite and
            >= 0 (a variance is never negative).

    Returns:
        SR0, the expected maximum Sharpe under the null, as a float >= 0.

    Raises:
        ValueError: if ``n_trials`` is not an int >= 1 (bool rejected), or
            ``sharpe_variance`` is not a finite number >= 0.
    """
    _reject_bool(n_trials, "n_trials")
    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError(f"n_trials must be an int >= 1, got {n_trials!r}.")
    _reject_bool(sharpe_variance, "sharpe_variance")
    if not isinstance(sharpe_variance, (int, float)):
        raise ValueError(
            f"sharpe_variance must be a finite number >= 0, got {sharpe_variance!r}."
        )
    sharpe_variance = float(sharpe_variance)
    if not math.isfinite(sharpe_variance) or sharpe_variance < 0.0:
        raise ValueError(
            f"sharpe_variance must be a finite number >= 0, got {sharpe_variance!r}."
        )

    if n_trials == 1:
        # No multiple-testing inflation with a single trial; the bar does not rise.
        return 0.0

    z1 = _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    z2 = _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    bracket = (1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2
    return math.sqrt(sharpe_variance) * bracket


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """The verdict of one deflated-Sharpe estimate (frozen, JSON-safe via to_dict).

    Plain English: the inputs that went into the calculation, the luck bar the
    observed Sharpe had to clear (``sr0``), the resulting confidence that the true
    edge beats that bar (``dsr``, a probability in [0, 1] or ``None`` when it cannot
    be honestly computed), the threshold that confidence was compared against, the
    plain-English call (``verdict``), and a one-line ``reason`` a non-technical
    reader understands.

    ``dsr is None`` is the HONEST report when the math is not computable (a
    degenerate fat-tails denominator, etc.); in that case the verdict is the
    rejecting one. We never fabricate a probability to force a pass.

    Fields:
        observed_sharpe: the strategy's PER-OBSERVATION (non-annualized) Sharpe.
        sr0: the expected best-of-luck Sharpe across the trials (the bar to clear).
        n_trials: how many trials the luck bar accounted for.
        n_observations: how many return observations the Sharpe was measured over.
        skew: skewness of the returns used (0.0 == symmetric).
        kurtosis: full (non-excess) kurtosis of the returns (3.0 == normal).
        dsr: probability the true Sharpe exceeds ``sr0``, in [0, 1], or ``None`` if
            not honestly computable.
        threshold: the confidence bar ``dsr`` had to clear (default 0.95).
        verdict: POSITIVE_AFTER_DEFLATION (dsr >= threshold) or
            NOT_SIGNIFICANT_AFTER_DEFLATION (dsr < threshold or not computable).
        reason: plain-English explanation of the call.
    """

    observed_sharpe: float
    sr0: float
    n_trials: int
    n_observations: int
    skew: float
    kurtosis: float
    dsr: Optional[float]
    threshold: float
    verdict: str
    reason: str

    def to_dict(self) -> dict:
        """Return a plain-floats/ints/strings dict (json.dumps round-trips it).

        ``dsr`` may be ``None`` (the honest value when not computable); JSON encodes
        that as ``null``. Everything else is cast off any numpy scalar to a built-in.
        """
        return {
            "observed_sharpe": float(self.observed_sharpe),
            "sr0": float(self.sr0),
            "n_trials": int(self.n_trials),
            "n_observations": int(self.n_observations),
            "skew": float(self.skew),
            "kurtosis": float(self.kurtosis),
            "dsr": None if self.dsr is None else float(self.dsr),
            "threshold": float(self.threshold),
            "verdict": str(self.verdict),
            "reason": str(self.reason),
        }


def deflated_sharpe_ratio(
    observed_sharpe: float,
    *,
    n_trials: int,
    sharpe_variance: float,
    n_observations: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    sr0: Optional[float] = None,
    threshold: float = DEFAULT_DSR_THRESHOLD,
) -> DeflatedSharpeResult:
    """Estimate the probability a strategy's TRUE Sharpe beats the luck bar.

    Plain English: this is the platform's primary "is the edge real?" check. It
    takes the strategy's observed risk-adjusted return, the bar that pure luck
    across this many trials would clear (``sr0``), and the shape of the returns
    (how long the track record is, how lopsided and fat-tailed the returns are),
    and returns the probability the strategy's TRUE Sharpe is above that bar. A
    probability at or above the threshold (default 0.95) means the edge survives
    the multiple-testing penalty; below it, the result is NOT significant and the
    verdict is NO-GO.

    Formula (Bailey & Lopez de Prado):

        DSR = NormalCDF( (observed_sharpe - SR0) * sqrt(n_observations - 1)
                         / sqrt(1 - skew*observed_sharpe
                                + ((kurtosis - 1) / 4) * observed_sharpe**2) )

    where SR0 is ``expected_max_sharpe(n_trials, sharpe_variance)`` unless an
    explicit ``sr0`` override is passed. The denominator widens (lowering DSR) when
    returns are negatively skewed or fat-tailed (kurtosis above the normal 3.0) -
    exactly the honesty correction that makes a high Sharpe on ugly returns count
    for less than the same Sharpe on clean ones.

    UNITS: ``observed_sharpe`` MUST be the per-observation (non-annualized) Sharpe;
    see the module docstring. ``kurtosis`` is the full (non-excess) kurtosis
    (normal == 3.0). Use ``deannualize_sharpe`` to convert an annual Sharpe first.

    Default posture is NO-GO. If the variance term under the square root is
    non-finite or <= 0 (a degenerate skew/kurtosis combination, e.g. very high
    skew with sub-normal kurtosis), the DSR cannot be honestly computed: we return
    ``dsr = None`` and the rejecting verdict with a reason, NEVER a pass. ``sr0`` is
    still recorded faithfully when it is computable.

    Args:
        observed_sharpe: per-observation Sharpe of the strategy (finite).
        n_trials: number of trials for the luck bar; int >= 1 (bool rejected).
            Stage 9 supplies the correlation-aware effective count; pass the raw
            int for now (it is the conservative choice).
        sharpe_variance: variance of the per-trial Sharpe estimates, finite >= 0
            (only used when ``sr0`` is not overridden).
        n_observations: number of return observations the Sharpe was measured over;
            int >= 2 (bool rejected). Fewer than two carries no dispersion evidence.
        skew: skewness of the returns (default 0.0, symmetric). Must be finite.
        kurtosis: full (non-excess) kurtosis of the returns (default 3.0, normal).
            Must be finite.
        sr0: optional explicit luck bar. If ``None`` (default) it is computed via
            ``expected_max_sharpe``; if provided it must be a finite number and
            ``sharpe_variance`` is then ignored for the SR0 computation.
        threshold: the confidence bar DSR must clear (default 0.95).

    Returns:
        DeflatedSharpeResult carrying the inputs, sr0, the DSR probability (or
        ``None``), the threshold, the verdict, and a plain-English reason.

    Raises:
        ValueError: if ``observed_sharpe`` is non-finite; ``n_observations`` is not
            an int >= 2 (bool rejected); ``sharpe_variance`` is not finite >= 0;
            ``skew`` or ``kurtosis`` is non-finite; ``sr0`` is provided but
            non-finite; or ``threshold`` is not a finite number in [0, 1].
    """
    _reject_bool(observed_sharpe, "observed_sharpe")
    if not isinstance(observed_sharpe, (int, float)) or not math.isfinite(
        float(observed_sharpe)
    ):
        raise ValueError(
            f"observed_sharpe must be a finite number, got {observed_sharpe!r}."
        )
    observed_sharpe = float(observed_sharpe)

    _reject_bool(n_observations, "n_observations")
    if not isinstance(n_observations, int) or n_observations < 2:
        raise ValueError(
            f"n_observations must be an int >= 2, got {n_observations!r}."
        )

    _reject_bool(skew, "skew")
    if not isinstance(skew, (int, float)) or not math.isfinite(float(skew)):
        raise ValueError(f"skew must be a finite number, got {skew!r}.")
    skew = float(skew)

    _reject_bool(kurtosis, "kurtosis")
    if not isinstance(kurtosis, (int, float)) or not math.isfinite(float(kurtosis)):
        raise ValueError(f"kurtosis must be a finite number, got {kurtosis!r}.")
    kurtosis = float(kurtosis)

    _reject_bool(threshold, "threshold")
    if (
        not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise ValueError(
            f"threshold must be a finite number in [0, 1], got {threshold!r}."
        )
    threshold = float(threshold)

    # Resolve the luck bar. An explicit override is validated; otherwise compute it
    # (which validates n_trials and sharpe_variance via expected_max_sharpe).
    if sr0 is None:
        sr0_value = expected_max_sharpe(n_trials, sharpe_variance)
    else:
        _reject_bool(sr0, "sr0")
        if not isinstance(sr0, (int, float)) or not math.isfinite(float(sr0)):
            raise ValueError(f"sr0 must be a finite number, got {sr0!r}.")
        # Still validate n_trials so the recorded count is meaningful, even though
        # sharpe_variance is not used when sr0 is overridden.
        _reject_bool(n_trials, "n_trials")
        if not isinstance(n_trials, int) or n_trials < 1:
            raise ValueError(f"n_trials must be an int >= 1, got {n_trials!r}.")
        sr0_value = float(sr0)

    # The variance term under the square root (the denominator of the test
    # statistic). It widens with negative skew and fat tails. If it is non-finite or
    # not strictly positive, the standardization is undefined: default posture is
    # NO-GO, so report dsr=None and the rejecting verdict (never an accidental pass).
    denom_inside = (
        1.0 - skew * observed_sharpe + ((kurtosis - 1.0) / 4.0) * observed_sharpe**2
    )
    if not math.isfinite(denom_inside) or denom_inside <= 0.0:
        return DeflatedSharpeResult(
            observed_sharpe=observed_sharpe,
            sr0=sr0_value,
            n_trials=int(n_trials),
            n_observations=int(n_observations),
            skew=skew,
            kurtosis=kurtosis,
            dsr=None,
            threshold=threshold,
            verdict=NOT_SIGNIFICANT,
            reason=(
                "Deflated Sharpe is not computable: the skew/kurtosis combination "
                "makes the test-statistic denominator non-positive, so no honest "
                "probability exists. Default posture is NO-GO."
            ),
        )

    z = (observed_sharpe - sr0_value) * math.sqrt(n_observations - 1) / math.sqrt(
        denom_inside
    )
    dsr = _NORMAL.cdf(z)

    if dsr >= threshold:
        verdict = POSITIVE_AFTER_DEFLATION
        reason = (
            f"Edge survives the multiple-testing penalty: after deflating for "
            f"{n_trials} trial(s) the chance the true Sharpe beats the luck bar "
            f"({sr0_value:.3f}) is {dsr:.3f}, at or above the {threshold:.2f} bar."
        )
    else:
        verdict = NOT_SIGNIFICANT
        reason = (
            f"Edge does NOT survive the multiple-testing penalty: after deflating "
            f"for {n_trials} trial(s) the chance the true Sharpe beats the luck bar "
            f"({sr0_value:.3f}) is only {dsr:.3f}, below the {threshold:.2f} bar."
        )

    return DeflatedSharpeResult(
        observed_sharpe=observed_sharpe,
        sr0=sr0_value,
        n_trials=int(n_trials),
        n_observations=int(n_observations),
        skew=skew,
        kurtosis=kurtosis,
        dsr=float(dsr),
        threshold=threshold,
        verdict=verdict,
        reason=reason,
    )


def deannualize_sharpe(annual_sharpe: float, periods_per_year: int) -> float:
    """Convert an ANNUALIZED Sharpe to the per-observation Sharpe this module wants.

    Plain English: the metrics layer reports an annualized Sharpe (scaled up by
    sqrt of the number of periods per year). The deflated-Sharpe math is derived in
    per-observation units, so before calling ``deflated_sharpe_ratio`` you must
    strip that annualization back off. This divides by sqrt(periods_per_year) to do
    exactly that. For daily bars, ``periods_per_year = 252``.

    Args:
        annual_sharpe: the annualized Sharpe (finite).
        periods_per_year: the annualization factor used (int >= 1; 252 for daily).

    Returns:
        The per-observation (non-annualized) Sharpe.

    Raises:
        ValueError: if ``annual_sharpe`` is non-finite, or ``periods_per_year`` is
            not an int >= 1 (bool rejected).
    """
    _reject_bool(annual_sharpe, "annual_sharpe")
    if not isinstance(annual_sharpe, (int, float)) or not math.isfinite(
        float(annual_sharpe)
    ):
        raise ValueError(
            f"annual_sharpe must be a finite number, got {annual_sharpe!r}."
        )
    _reject_bool(periods_per_year, "periods_per_year")
    if not isinstance(periods_per_year, int) or periods_per_year < 1:
        raise ValueError(
            f"periods_per_year must be an int >= 1, got {periods_per_year!r}."
        )
    return float(annual_sharpe) / math.sqrt(periods_per_year)


def annualize_sharpe(per_observation_sharpe: float, periods_per_year: int) -> float:
    """Convert a per-observation Sharpe back to an ANNUALIZED Sharpe (inverse).

    Plain English: the mirror of ``deannualize_sharpe`` - multiplies by
    sqrt(periods_per_year). Provided so callers can round-trip cleanly and so the
    units relationship is testable in both directions. Not used by the DSR math
    itself, which always wants per-observation units.

    Args:
        per_observation_sharpe: the per-observation (non-annualized) Sharpe (finite).
        periods_per_year: the annualization factor (int >= 1; 252 for daily).

    Returns:
        The annualized Sharpe.

    Raises:
        ValueError: if ``per_observation_sharpe`` is non-finite, or
            ``periods_per_year`` is not an int >= 1 (bool rejected).
    """
    _reject_bool(per_observation_sharpe, "per_observation_sharpe")
    if not isinstance(per_observation_sharpe, (int, float)) or not math.isfinite(
        float(per_observation_sharpe)
    ):
        raise ValueError(
            "per_observation_sharpe must be a finite number, got "
            f"{per_observation_sharpe!r}."
        )
    _reject_bool(periods_per_year, "periods_per_year")
    if not isinstance(periods_per_year, int) or periods_per_year < 1:
        raise ValueError(
            f"periods_per_year must be an int >= 1, got {periods_per_year!r}."
        )
    return float(per_observation_sharpe) * math.sqrt(periods_per_year)
