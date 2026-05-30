"""Effective number of trials: the correlation-aware independent-bet estimator.

Plain-English purpose: when you run hundreds of related backtests, they are not
hundreds of truly independent bets; many are near-duplicates of each other, so
the real "number of independent tries" is smaller than the raw count. That
smaller number is what the statistics (deflated Sharpe, multiple-testing
corrections) should use. This module turns the raw count into that smaller,
honest count using three escalating sources of evidence:

  1. A stated average pairwise correlation (rho) among the trials.
  2. A measured correlation matrix of the trials' returns (eigenvalue
     participation ratio).
  3. The lineage family tree (variations of one idea collapse toward one bet).

Conservative posture: with NO correlation evidence the estimate equals the RAW
count, which assumes every trial was independent and makes the multiple-testing
penalty as harsh as possible (it never flatters a strategy). We only discount
the count when there is explicit evidence. The effective count is always clamped
to the closed range [1, N] for a non-empty set: you can never have more
independent bets than trials, and a non-empty set always contains at least one
bet. See docs/foundation_charter.md section 4.5.

Stdlib + numpy (numpy only for the correlation-matrix eigenvalues).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable, Optional, Sized

if TYPE_CHECKING:
    from registry.trial_registry import TrialRegistry


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _raw_count(trials: "Iterable | int") -> int:
    """Return the raw trial count N from a count, a Sized, or any iterable.

    Rejects bool (an int subclass) so a stray True/False can never masquerade as
    a count of 1 or 0.
    """
    if isinstance(trials, bool):  # guard: bool is an int subclass
        raise TypeError("trials must be a count or a collection, not a bool")
    if isinstance(trials, int):
        return trials
    if isinstance(trials, Sized):
        return len(trials)
    # Fall back to consuming a generic iterable.
    return sum(1 for _ in trials)


def _validate_rho(rho: float) -> float:
    """Validate an assumed average pairwise correlation rho in [0, 1).

    Raises ValueError when rho is non-finite, negative, or >= 1 (a haircut of 1
    would erase all trials). Rejects bool. These are RAISE guards, not asserts,
    so they survive ``python -O``.
    """
    if isinstance(rho, bool):
        raise TypeError("correlation rho must be a real number, not a bool")
    rho = float(rho)
    if not math.isfinite(rho):
        raise ValueError(f"correlation rho must be finite, got {rho!r}")
    if rho < 0.0:
        raise ValueError(f"correlation rho must be >= 0, got {rho!r}")
    if rho >= 1.0:
        raise ValueError(
            f"correlation rho must be < 1 (rho=1 erases all trials), got {rho!r}"
        )
    return rho


def _neff_from_rho(n: int, rho: float) -> float:
    """Effective count for n trials with assumed average pairwise correlation rho.

    Formula: N_eff = n / (1 + (n - 1) * rho). rho=0 -> n; rho -> 1 -> 1. For
    n <= 1 the family is already a single bet, so the result is just float(n)
    (0.0 for empty, 1.0 for one).
    """
    if n <= 1:
        return float(n)
    return n / (1.0 + (n - 1) * rho)


# ---------------------------------------------------------------------------
# Public estimators
# ---------------------------------------------------------------------------


def estimate_effective_trials(
    trials: "Iterable | int",
    correlation_haircut: Optional[float] = None,
) -> float:
    """Return the effective number of trials, honoring an assumed correlation.

    ``correlation_haircut`` is the assumed average pairwise correlation rho among
    the trials:

      * ``None`` -> return the raw count N. This is the conservative no-evidence
        default (assume independence; maximally harsh penalty). Backward
        compatible with the foundation placeholder.
      * ``rho`` in ``[0, 1)`` -> ``N_eff = N / (1 + (N - 1) * rho)``. rho=0 gives
        back the raw count; rho approaching 1 collapses the count toward 1.

    The result is always in the closed range ``[1, N]`` for N >= 1 (and 0.0 for
    an empty set): you can never have more independent bets than trials.

    Args:
        trials: a collection of trial records/ids (its length is used) or an
            already-computed integer count.
        correlation_haircut: assumed average pairwise correlation rho, or None
            for the conservative raw-count default.

    Returns:
        The effective trial count as a float.

    Raises:
        TypeError: if ``trials`` or ``correlation_haircut`` is a bool.
        ValueError: if rho is non-finite, negative, or >= 1.
    """
    n = _raw_count(trials)
    if correlation_haircut is None:
        return float(n)
    rho = _validate_rho(correlation_haircut)
    return _neff_from_rho(n, rho)


def effective_trials_from_correlation(correlation_matrix) -> float:
    """Effective number of trials from a measured correlation matrix R.

    Uses the eigenvalue participation ratio: with R's eigenvalues lambda_i,
    ``N_eff = (sum lambda_i)^2 / sum(lambda_i^2)``. Intuition:

      * Identity R (orthogonal, uncorrelated trials) -> N_eff = k (the full
        count: every trial is its own bet).
      * All-ones R (perfectly correlated, identical trials) -> N_eff ~ 1 (one
        bet repeated k times).
      * One perfectly-correlated pair plus (k - 2) independent trials -> the exact
        participation ratio, which is HARSHER than the naive "merge the duplicates"
        count of (k - 1). For k = 5 the eigenvalues are {2, 0, 1, 1, 1}, so
        N_eff = 5^2 / 7 = 25/7 ~ 3.571, not 4. The ratio always errs toward FEWER
        independent bets than a round-number intuition would suggest, which is the
        safe (more conservative) direction for a multiple-testing penalty.

    R is a real symmetric correlation matrix, so its eigenvalues are real; we use
    the symmetric eigensolver and clamp tiny-negative eigenvalues (float noise)
    to 0 before forming the ratio.

    Args:
        correlation_matrix: a square, 2-D, k x k array-like (coerced to float64).

    Returns:
        The participation-ratio effective count as a float.

    Raises:
        ValueError: if the matrix is not square 2-D, is empty (k < 1), or holds
            a non-finite entry.
    """
    import numpy as np

    r = np.asarray(correlation_matrix, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"correlation matrix must be 2-D, got ndim={r.ndim}")
    if r.shape[0] != r.shape[1]:
        raise ValueError(f"correlation matrix must be square, got shape={r.shape}")
    k = r.shape[0]
    if k < 1:
        raise ValueError("correlation matrix must have at least one row/column")
    if not np.all(np.isfinite(r)):
        raise ValueError("correlation matrix must be finite")

    # Symmetric eigensolver: real symmetric R has real eigenvalues. Symmetrize
    # to absorb tiny float asymmetry before solving.
    eigvals = np.linalg.eigvalsh((r + r.T) / 2.0)
    # Clamp tiny-negative eigenvalues (float noise) to 0.
    eigvals = np.clip(eigvals, 0.0, None)

    total = float(eigvals.sum())
    sum_sq = float(np.square(eigvals).sum())
    if sum_sq <= 0.0:
        # Degenerate (all eigenvalues clamped to 0): treat as a single bet.
        return 1.0
    n_eff = (total * total) / sum_sq
    # Clamp to [1, k]: float noise can push the ratio a hair outside.
    return float(min(max(n_eff, 1.0), float(k)))


def effective_trials_with_lineage(
    registry: "TrialRegistry",
    strategy_names: Iterable[str],
    *,
    within_family_correlation: Optional[float] = None,
) -> float:
    """Effective trial count given the lineage family tree of the strategies.

    Groups ``strategy_names`` into families using the lineage graph's connected
    components (variations of one idea share a family). Cross-family trials are
    assumed independent. Within each family of size m we apply the same
    correlation formula ``m / (1 + (m - 1) * rho)`` with rho =
    ``within_family_correlation``, then sum over families.

    Conservative default: ``within_family_correlation is None`` returns the RAW
    count ``len(list(strategy_names))`` with NO within-family discount. We refuse
    to shrink the count without a stated correlation, because assuming
    independence keeps the multiple-testing penalty maximally harsh. A caller who
    knows (or measured) how tightly a family's members move must pass an explicit
    rho to earn the discount.

    Args:
        registry: the TrialRegistry whose lineage edges define the families.
        strategy_names: the strategy names whose trials are being counted.
        within_family_correlation: assumed average pairwise correlation rho among
            members of the same family, or None for the conservative raw count.

    Returns:
        The effective trial count as a float, always in ``[1, N]`` for N >= 1
        (0.0 for an empty set).

    Raises:
        TypeError: if rho is a bool.
        ValueError: if rho is non-finite, negative, or >= 1.
    """
    names = list(strategy_names)
    n = len(names)
    if within_family_correlation is None:
        # Conservative: no discount without a stated within-family correlation.
        return float(n)
    rho = _validate_rho(within_family_correlation)
    if n == 0:
        return 0.0

    # Imported lazily so a brief absence of Builder A's analysis functions does
    # not break import of this module; tests guard with pytest.importorskip.
    from registry.lineage_graph import family_of

    # Group the requested names by their connected component. Names sharing a
    # family collapse together; a name in no edge is its own singleton family.
    # We key families by the frozenset returned by family_of so identical
    # components merge, and count how many of the REQUESTED names land in each.
    family_sizes: dict[frozenset[str], int] = {}
    for name in names:
        family = family_of(registry, name)
        family_sizes[family] = family_sizes.get(family, 0) + 1

    total = 0.0
    for size in family_sizes.values():
        total += _neff_from_rho(size, rho)

    # Sum of per-family N_eff is in [number_of_families, n]; clamp to [1, n] for
    # safety against float drift on a non-empty set.
    return float(min(max(total, 1.0), float(n)))
