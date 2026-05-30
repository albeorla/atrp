"""Portfolio risk model: how the strategies' returns move together.

Plain English: a portfolio is several strategies held at the same time. To
understand the combined risk you cannot just add up each strategy's risk in
isolation, because the strategies move together to some degree. Two strategies
that rise and fall in lockstep give you no diversification; two that move
independently cancel some of each other's swings. This module measures exactly
that. Given each strategy's stream of periodic returns (already net of costs,
straight from the engine's equity curves), it computes:

  - the covariance matrix (how each pair of strategies' returns co-vary),
  - the correlation matrix (the same relationship rescaled to the -1..+1 band so
    you can read "do these two move together" at a glance), and
  - each strategy's standalone volatility (the spread of its own returns).

All three are ANNUALIZED so they read in the usual per-year units: covariance is
scaled by the number of periods per year, volatility by the square root of it.
The covariance is the object the allocator (Builder B) actually optimizes
against -- inverse-vol, risk-parity, and min-variance weighting all consume it --
so getting it right and keeping it well-formed matters.

Two honesty rules sit at the center of this module:

  1. The covariance must stay POSITIVE SEMIDEFINITE (PSD). A real covariance
     matrix has no negative variance in any direction, so every eigenvalue is
     >= 0. The sample covariance is PSD by construction, and shrinking it toward
     its own diagonal (a convex blend with a strictly PSD diagonal) preserves
     that. We never apply a transform that could break it.

  2. Shrinkage is an honest, documented regularizer, not a knob to flatter the
     numbers. With few observations the off-diagonal correlations are estimated
     noisily; pulling the covariance toward its diagonal (``shrinkage`` in
     [0, 1], 0 == pure sample, 1 == diagonal only) damps that noise toward
     "assume less co-movement than the noisy sample claims". It shrinks the
     off-diagonals toward zero and leaves the variances on the diagonal intact.

Guards RAISE ``ValueError`` (never a bare ``assert`` -- ``python -O`` strips
asserts and the suite is gated under -O, so an assert-only guard would silently
vanish). Stdlib + numpy + pandas only; no scipy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "RiskModel",
    "estimate_risk_model",
]


@dataclass(frozen=True)
class RiskModel:
    """How a set of strategies' returns move together (frozen, JSON-safe).

    Plain English: this bundle captures the co-movement structure of the
    portfolio's strategies in annualized units. ``volatilities`` is each
    strategy's own per-year return spread; ``covariance`` is the full per-year
    co-movement matrix the allocator optimizes against; ``correlation`` is that
    same matrix rescaled to the -1..+1 readability band. Strategies are listed in
    ``strategies`` in the exact column order the matrices use, so row/column ``i``
    of every matrix is ``strategies[i]``.

    All matrices are stored as plain ``list[list[float]]`` so the object is JSON
    safe; use the ``.cov_matrix()`` / ``.corr_matrix()`` / ``.vol_vector()``
    accessors when you want numpy arrays back for math.

    Fields:
        strategies: strategy names in matrix row/column order.
        covariance: annualized covariance matrix as nested lists (symmetric, PSD).
        correlation: annualized-invariant correlation matrix as nested lists
            (symmetric, unit diagonal, entries in [-1, 1]).
        volatilities: per-strategy annualized volatility, same order as
            ``strategies``.
        periods_per_year: annualization factor used (252 == daily convention).
        shrinkage: the diagonal-shrinkage intensity applied, in [0, 1].
        n_observations: number of aligned return rows the estimate was built from.
    """

    strategies: tuple[str, ...]
    covariance: tuple[tuple[float, ...], ...]
    correlation: tuple[tuple[float, ...], ...]
    volatilities: tuple[float, ...]
    periods_per_year: int
    shrinkage: float
    n_observations: int

    def cov_matrix(self) -> np.ndarray:
        """Return the annualized covariance as a float64 numpy array."""
        return np.array(self.covariance, dtype=float)

    def corr_matrix(self) -> np.ndarray:
        """Return the correlation matrix as a float64 numpy array."""
        return np.array(self.correlation, dtype=float)

    def vol_vector(self) -> np.ndarray:
        """Return the per-strategy annualized volatilities as a float64 array."""
        return np.array(self.volatilities, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-types dict that ``json.dumps`` round-trips.

        Every numpy scalar is cast to a built-in ``float``/``int`` so the
        persisted risk model is portable. Matrices become nested lists of plain
        floats; the strategy names become a list of plain strings.
        """
        return {
            "strategies": [str(s) for s in self.strategies],
            "covariance": [[float(x) for x in row] for row in self.covariance],
            "correlation": [[float(x) for x in row] for row in self.correlation],
            "volatilities": [float(v) for v in self.volatilities],
            "periods_per_year": int(self.periods_per_year),
            "shrinkage": float(self.shrinkage),
            "n_observations": int(self.n_observations),
        }


def _returns_to_frame(returns) -> pd.DataFrame:
    """Coerce the accepted return inputs into an aligned float DataFrame.

    Accepts a pandas DataFrame (columns == strategy names) or a dict mapping
    strategy name -> pandas Series. A dict of Series is aligned on the union of
    indexes the same way a DataFrame is built from it: rows present in some
    series but missing in others become NaN, and those rows are dropped later by
    the common-observation guard. RAISES ``ValueError`` on an unsupported type or
    an empty/column-less input.
    """
    if isinstance(returns, pd.DataFrame):
        frame = returns.copy()
    elif isinstance(returns, dict):
        if not returns:
            raise ValueError("estimate_risk_model: empty returns dict (need >= 1 strategy)")
        cols = {}
        for name, series in returns.items():
            if not isinstance(series, pd.Series):
                raise ValueError(
                    "estimate_risk_model: dict values must be pandas Series; "
                    f"column {name!r} is {type(series).__name__}"
                )
            cols[str(name)] = series
        frame = pd.DataFrame(cols)
    else:
        raise ValueError(
            "estimate_risk_model: returns must be a pandas DataFrame or dict of "
            f"Series, got {type(returns).__name__}"
        )

    if frame.shape[1] < 1:
        raise ValueError("estimate_risk_model: need >= 1 strategy (got 0 columns)")

    # Coerce to float so a non-numeric column surfaces as NaN and then trips the
    # non-finite guard rather than silently being treated as object dtype.
    return frame.astype(float)


def estimate_risk_model(
    returns,
    *,
    shrinkage: float = 0.0,
    periods_per_year: int = 252,
) -> RiskModel:
    """Estimate how a set of strategies' returns move together.

    Plain English: given each strategy's stream of periodic returns, measure the
    sample covariance (how each pair co-varies), optionally shrink it toward its
    own diagonal to damp noisy off-diagonal estimates, annualize it, and derive
    the correlation matrix and per-strategy annualized volatility from it. The
    covariance this returns is the object the allocator optimizes against.

    Args:
        returns: a pandas DataFrame of per-strategy periodic returns (columns ==
            strategy names, rows == aligned timestamps) OR a dict mapping
            strategy name -> pandas Series of returns. A dict is aligned on the
            union of indexes; rows that are not common to all strategies are
            dropped before estimation.
        shrinkage: diagonal-shrinkage intensity in [0, 1]. 0 == pure sample
            covariance; 1 == keep only the diagonal (variances), zero the
            off-diagonals. Intermediate values blend:
            ``cov = (1 - shrinkage) * sample + shrinkage * diag(sample)``.
        periods_per_year: annualization factor (>= 1 integer). Covariance is
            scaled by this; volatility by its square root. 252 == daily.

    Returns:
        A frozen ``RiskModel`` with annualized covariance, correlation, and
        volatilities, plus the metadata needed to reproduce the estimate.

    Raises:
        ValueError: fewer than 2 aligned return observations; fewer than 1
            strategy; any non-finite return entry after alignment; ``shrinkage``
            outside [0, 1]; ``periods_per_year`` not an int >= 1.
    """
    # --- validate the scalar knobs first (cheap, no data needed) ---
    # bool is a subclass of int; reject it explicitly so True/False cannot pose
    # as a period count.
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, (int, np.integer)):
        raise ValueError(
            "estimate_risk_model: periods_per_year must be an int >= 1, got "
            f"{periods_per_year!r}"
        )
    periods_per_year = int(periods_per_year)
    if periods_per_year < 1:
        raise ValueError(
            f"estimate_risk_model: periods_per_year must be >= 1, got {periods_per_year}"
        )

    if isinstance(shrinkage, bool) or not isinstance(shrinkage, (int, float, np.floating, np.integer)):
        raise ValueError(
            f"estimate_risk_model: shrinkage must be a number in [0, 1], got {shrinkage!r}"
        )
    shrinkage = float(shrinkage)
    if not np.isfinite(shrinkage) or shrinkage < 0.0 or shrinkage > 1.0:
        raise ValueError(
            f"estimate_risk_model: shrinkage must be in [0, 1], got {shrinkage}"
        )

    # --- shape the return data ---
    frame = _returns_to_frame(returns)
    strategies = tuple(str(c) for c in frame.columns)

    # Align on common observations: a dict of unequal-length series (or a
    # DataFrame with holes) introduces NaN rows; drop any row that is not present
    # for every strategy so the covariance is built on a clean common window.
    frame = frame.dropna(axis=0, how="any")

    n_obs = int(frame.shape[0])
    if n_obs < 2:
        raise ValueError(
            "estimate_risk_model: need >= 2 aligned return observations to estimate "
            f"a covariance (got {n_obs})"
        )

    values = frame.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        # dropna handled NaN; this catches +/-inf, which is not a valid return.
        raise ValueError(
            "estimate_risk_model: return stream contains non-finite values "
            "(inf); cannot estimate a covariance"
        )

    # --- sample covariance (ddof=1) ---
    # rowvar=False: each column is a variable (a strategy), each row an
    # observation. numpy.cov with ddof=1 is the unbiased sample covariance.
    sample = np.cov(values, rowvar=False, ddof=1)
    # numpy.cov returns a 0-d array for a single column; force a 2-d matrix so the
    # single-strategy path behaves like the general one.
    sample = np.atleast_2d(np.asarray(sample, dtype=float))

    if not np.all(np.isfinite(sample)):
        raise ValueError(
            "estimate_risk_model: sample covariance has non-finite entries "
            "(degenerate return stream)"
        )

    # --- diagonal shrinkage (PSD-preserving) ---
    # diag(sample) is a strictly-PSD matrix (non-negative variances on its
    # diagonal); a convex blend of two PSD matrices is PSD, so the shrunk
    # covariance stays a valid covariance. Shrinkage only touches off-diagonals:
    # on the diagonal (1 - s) * v + s * v == v, so variances are preserved.
    diag_only = np.diag(np.diag(sample))
    cov = (1.0 - shrinkage) * sample + shrinkage * diag_only

    # Symmetrize against floating-point drift so the stored matrix is exactly
    # symmetric (cov is symmetric in exact arithmetic; this removes ~1e-18 noise).
    cov = 0.5 * (cov + cov.T)

    # --- annualize covariance ---
    cov_annual = cov * float(periods_per_year)

    # --- volatilities (annualized) ---
    variances = np.diag(cov)  # per-period variances (pre-annualization)
    # Clip tiny negative variances that can appear from floating-point error on a
    # truly-zero-variance stream; a real variance is never negative.
    variances = np.where(variances < 0.0, 0.0, variances)
    vol_per_period = np.sqrt(variances)
    vol_annual = vol_per_period * np.sqrt(float(periods_per_year))

    # --- correlation derived from covariance ---
    # corr[i,j] = cov[i,j] / (vol_i * vol_j). Annualization cancels in the ratio,
    # so the correlation is identical whether built from the per-period or the
    # annualized covariance -- we derive it from cov to make that explicit.
    n = cov.shape[0]
    corr = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(n):
            denom = vol_per_period[i] * vol_per_period[j]
            if denom <= 0.0:
                # A zero-variance strategy has undefined correlation with anything
                # except itself. Report 1.0 on the diagonal, 0.0 off it -- the
                # honest "no measurable co-movement" reading rather than a NaN.
                corr[i, j] = 1.0 if i == j else 0.0
            else:
                corr[i, j] = cov[i, j] / denom

    # Clamp into [-1, 1] (floating-point can nudge an exact +/-1 slightly past it)
    # and force the diagonal to exactly 1.0.
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    return RiskModel(
        strategies=strategies,
        covariance=tuple(tuple(float(x) for x in row) for row in cov_annual),
        correlation=tuple(tuple(float(x) for x in row) for row in corr),
        volatilities=tuple(float(v) for v in vol_annual),
        periods_per_year=periods_per_year,
        shrinkage=shrinkage,
        n_observations=n_obs,
    )
