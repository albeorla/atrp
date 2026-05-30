"""Probability of Backtest Overfitting (PBO) via Combinatorially Symmetric Cross-Validation.

Plain English: when you try many parameter configurations and keep the one that
looked best on your historical data, you are very likely to have picked a winner
that was best by LUCK, not skill - and luck does not repeat. This module measures
how badly that selection process is fooling you. It takes a table of how every
configuration performed over time, repeatedly splits the timeline into a "tune on
this half" part and a "judged on the other half" part (every symmetric way of
doing so), and for each split it picks the configuration that looked best on the
tune-half and then checks where that exact configuration actually RANKED on the
judged-half. The Probability of Backtest Overfitting is simply: how often does the
configuration you would have chosen turn out to be a below-median performer when
you finally judge it honestly out of sample?

A HIGH PBO means your "best" configuration is mostly an artifact of overfitting -
it wins in-sample and then falls apart out-of-sample - so any winner the search
hands you is untrustworthy. The paper gate (Bailey, Borwein, Lopez de Prado, Zhu,
2017) REJECTS at PBO >= 20%. This platform exists to reject bad strategies, so the
default posture here is conservative: if PBO cannot be honestly computed (too few
configurations, too few observations, degenerate or non-finite inputs), we RAISE
rather than return a flattering, accidental "not overfit."

Method (CSCV, Bailey et al. 2017, "The Probability of Backtest Overfitting"):
  1. Split the T time observations into S equal, disjoint, contiguous blocks
     (dropping a small trailing remainder so S divides T evenly - reported
     honestly, never hidden).
  2. For each of the C(S, S/2) ways to choose S/2 blocks as in-sample (IS), the
     complementary S/2 blocks are out-of-sample (OOS). This is "symmetric": every
     IS choice is mirrored by its complement, so IS and OOS play equal roles.
  3. On the IS rows, score every configuration and pick the IS-best one. On the
     OOS rows, score every configuration and find the relative RANK of that
     IS-best configuration among all N (rank in [0, 1], 1 == best out-of-sample).
  4. Map each rank to a logit w = log(rank / (1 - rank)). A logit <= 0 means the
     chosen configuration landed at or below the OOS median - i.e. the choice did
     not survive honest evaluation.
  5. PBO = fraction of splits whose logit <= 0. It lies in [0, 1].

This is a STANDALONE estimator (mechanics altitude): it consumes a precomputed
performance table and computes a number. It runs no backtests and touches no
registry. numpy is the only heavy dependency; stdlib otherwise.

Guards RAISE ``ValueError`` (never bare ``assert``, which ``python -O`` strips),
so they cannot silently vanish under the optimized-interpreter gate run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

__all__ = [
    "PBOResult",
    "probability_of_backtest_overfitting",
    "OVERFIT",
    "NOT_OVERFIT",
]

# Verdict strings: the shared vocabulary a caller logs / asserts on.
OVERFIT = "OVERFIT"
NOT_OVERFIT = "NOT_OVERFIT"

# Clamp the OOS rank away from {0, 1} before taking the logit, so a chosen
# configuration that ranks dead-last (rank 0) or dead-first (rank 1) does not
# produce -inf / +inf and poison the mean. 1e-6 is far smaller than any rank a
# realistic N produces (the coarsest non-trivial rank step is 1/(N-1)), so it
# never changes which side of the median a configuration lands on - it only keeps
# the logit finite. Documented epsilon, not a hidden knob.
_RANK_EPSILON = 1e-6


@dataclass(frozen=True)
class PBOResult:
    """The verdict of one PBO (overfitting-probability) measurement (frozen, JSON-safe).

    Plain English: the headline is ``pbo`` - the estimated probability, between 0
    and 1, that the configuration you would have selected in-sample turns out to be
    a below-median performer out-of-sample. The closer to 1, the more your
    selection process is just chasing luck; the closer to 0, the more the winner
    genuinely persists. ``verdict`` is the call (OVERFIT / NOT_OVERFIT) made against
    ``threshold`` (the paper gate is 0.20). The remaining fields record exactly how
    the number was produced so the result is auditable: how the timeline was split,
    how many symmetric splits were evaluated, how many configurations and rows took
    part, how many trailing rows had to be dropped to split evenly, and the
    center of the logit distribution (its mean and median - a logit center at or
    below 0 is itself a sign of overfitting).

    Fields:
        pbo: probability of backtest overfitting, in [0, 1] (fraction of splits
            whose in-sample winner ranked at or below the out-of-sample median).
        n_splits: S, the number of equal time blocks the timeline was cut into.
        n_combinations: C(S, S/2), the number of symmetric in/out splits evaluated.
        n_configs: N, the number of configurations (columns) compared.
        n_rows_used: how many of the T observations actually took part (a multiple
            of S).
        n_rows_dropped: trailing observations dropped so S divides the rows evenly
            (0 when T was already a multiple of S) - reported honestly.
        logit_mean: mean of the per-split logits (a center at/below 0 signals
            systematic out-of-sample underperformance of the in-sample winner).
        logit_median: median of the per-split logits.
        threshold: the PBO level at or above which the verdict is OVERFIT.
        verdict: OVERFIT (pbo >= threshold) or NOT_OVERFIT (pbo < threshold).
        reason: a plain-English sentence a non-technical reader understands.
    """

    pbo: float
    n_splits: int
    n_combinations: int
    n_configs: int
    n_rows_used: int
    n_rows_dropped: int
    logit_mean: float
    logit_median: float
    threshold: float
    verdict: str
    reason: str

    def to_dict(self) -> dict:
        """Return a plain-floats/ints/strings dict (``json.dumps`` round-trips it).

        Every numpy scalar is cast to a Python ``float``/``int`` so nothing
        numpy-typed leaks into a JSON payload or a registry record.
        """
        return {
            "pbo": float(self.pbo),
            "n_splits": int(self.n_splits),
            "n_combinations": int(self.n_combinations),
            "n_configs": int(self.n_configs),
            "n_rows_used": int(self.n_rows_used),
            "n_rows_dropped": int(self.n_rows_dropped),
            "logit_mean": float(self.logit_mean),
            "logit_median": float(self.logit_median),
            "threshold": float(self.threshold),
            "verdict": str(self.verdict),
            "reason": str(self.reason),
        }


def _config_scores(block_rows: np.ndarray, *, metric_is_better_when_higher: bool) -> np.ndarray:
    """Score each configuration over a set of rows; higher score == better.

    Plain English: a configuration's score on a stretch of time is its average
    per-period performance, scaled down by how choppy that performance was (a
    Sharpe-like reward-to-risk number). Steady gains beat the same gains earned in
    a wild, lurching ride. We divide the mean by the standard deviation when that
    standard deviation is positive; when a configuration's performance never varied
    over these rows (zero spread), there is no risk to divide by, so we fall back to
    the raw mean - which still orders flat-but-different configurations sensibly.

    When ``metric_is_better_when_higher`` is False (the table holds something like a
    drawdown or a loss, where SMALLER is better), we negate so that "higher score"
    consistently means "better" for the ranking that follows.

    ``block_rows`` is a 2-D float array shaped (rows, n_configs). Returns a 1-D
    array of length n_configs.
    """
    mean = block_rows.mean(axis=0)
    std = block_rows.std(axis=0)
    # Sharpe-like score where there is dispersion to divide by; raw mean where a
    # configuration was perfectly flat (std == 0) so we never divide by zero.
    score = np.where(std > 0.0, mean / np.where(std > 0.0, std, 1.0), mean)
    if not metric_is_better_when_higher:
        score = -score
    return score


def probability_of_backtest_overfitting(
    performance_matrix,
    *,
    n_splits: int = 16,
    metric_is_better_when_higher: bool = True,
    threshold: float = 0.20,
    max_combinations: int | None = None,
) -> PBOResult:
    """Estimate the probability that an in-sample-best configuration overfits.

    Plain English: hand this function a table of how every parameter configuration
    performed over time - one row per period, one column per configuration - and it
    tells you how often the configuration you would have picked as the in-sample
    winner turns out to be a below-median performer when judged honestly on the
    held-out periods. That fraction is the Probability of Backtest Overfitting. A
    high value means your search is mostly selecting luck, so its "winner" should
    not be trusted; the paper gate rejects at PBO >= 0.20.

    Algorithm (Combinatorially Symmetric Cross-Validation; see module docstring):
    cut the timeline into ``n_splits`` equal contiguous blocks (dropping a small
    trailing remainder so it divides evenly), then for every symmetric way of using
    half the blocks to tune and the other half to judge, pick the tune-half winner
    and record where it ranked on the judge-half. PBO is the share of those splits
    where the winner ranked at or below the judge-half median.

    Args:
        performance_matrix: array-like shaped (T_observations, N_configs) of
            per-configuration, per-period performance (e.g. each configuration's
            per-period returns). Coerced to a 2-D float64 numpy array.
        n_splits: S, the number of equal time blocks (default 16 -> C(16,8) = 12870
            symmetric splits). Must be an even integer >= 2.
        metric_is_better_when_higher: True when a larger table value is better (the
            usual case for returns); False for loss-like metrics (drawdown), which
            are negated so "best" always means "highest score" internally.
        threshold: the PBO level at or above which the verdict is OVERFIT (default
            0.20, the paper gate). Must be in [0, 1].
        max_combinations: optional safety cap. If C(S, S/2) exceeds this, RAISE
            rather than silently sampling or truncating - the caller must lower
            ``n_splits`` or raise the cap deliberately. None (default) imposes no
            cap (S=16's 12870 splits are cheap).

    Returns:
        A frozen ``PBOResult`` with the probability, the split bookkeeping, the
        logit center, the threshold, the verdict, and a plain-English reason.

    Raises (default NO-GO - never an accidental flattering pass):
        ValueError: if ``n_splits`` is not an even integer >= 2; if there are fewer
            than 2 configurations (nothing to choose between); if there are fewer
            observations than ``n_splits`` (cannot fill every block); if any entry
            is non-finite (NaN/inf); if a boolean array sneaks in where numeric
            performance is expected; if ``threshold`` is outside [0, 1]; or if the
            number of symmetric splits would exceed ``max_combinations``.
    """
    # --- Guards: every failure mode RAISES (survives `python -O`). ---
    if not isinstance(n_splits, int) or isinstance(n_splits, bool):
        raise ValueError(
            f"n_splits must be a plain int, got {type(n_splits).__name__} {n_splits!r}."
        )
    if n_splits < 2:
        raise ValueError(
            f"n_splits must be >= 2 to form an in-sample/out-of-sample split, got {n_splits}."
        )
    if n_splits % 2 != 0:
        raise ValueError(
            f"n_splits must be EVEN so the timeline can be cut into two equal halves "
            f"(S/2 in-sample, S/2 out-of-sample), got {n_splits}."
        )

    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ValueError(
            f"threshold must be a real number in [0, 1], got "
            f"{type(threshold).__name__} {threshold!r}."
        )
    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be a finite number in [0, 1], got {threshold!r}.")

    # Reject booleans BEFORE coercion: a bool array would otherwise quietly become
    # 0.0/1.0 float performance, which is never a real per-period metric.
    arr_check = np.asarray(performance_matrix)
    if arr_check.dtype == np.bool_:
        raise ValueError(
            "performance_matrix is boolean; a True/False table is not per-period "
            "performance. Pass real numeric returns/scores."
        )

    matrix = np.asarray(performance_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(
            f"performance_matrix must be 2-D (T_observations, N_configs), got "
            f"{matrix.ndim}-D with shape {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "performance_matrix contains non-finite values (NaN or inf); a hole in "
            "the performance table cannot be ranked, and guessing one would be a "
            "fabricated number. Clean the inputs."
        )

    t_obs, n_configs = matrix.shape
    if n_configs < 2:
        raise ValueError(
            f"need at least 2 configurations to measure selection overfitting, got "
            f"{n_configs}: with one column there is no choice to overfit."
        )
    if t_obs < n_splits:
        raise ValueError(
            f"need at least n_splits={n_splits} observations to fill every time "
            f"block, got {t_obs}."
        )

    n_combinations = math.comb(n_splits, n_splits // 2)
    if max_combinations is not None and n_combinations > max_combinations:
        raise ValueError(
            f"C({n_splits}, {n_splits // 2}) = {n_combinations} symmetric splits "
            f"exceeds max_combinations={max_combinations}; lower n_splits or raise "
            f"the cap deliberately. We refuse to silently sample/truncate the splits."
        )

    # --- Partition rows into S equal, contiguous blocks (drop trailing remainder). ---
    block_size = t_obs // n_splits
    n_rows_used = block_size * n_splits
    n_rows_dropped = t_obs - n_rows_used
    used = matrix[:n_rows_used]
    # blocks[i] is the i-th contiguous time block, shaped (block_size, n_configs).
    blocks = [used[i * block_size:(i + 1) * block_size] for i in range(n_splits)]

    all_block_ids = range(n_splits)
    half = n_splits // 2

    logits: list[float] = []
    for is_ids in combinations(all_block_ids, half):
        is_set = set(is_ids)
        oos_ids = [b for b in all_block_ids if b not in is_set]

        is_rows = np.concatenate([blocks[b] for b in is_ids], axis=0)
        oos_rows = np.concatenate([blocks[b] for b in oos_ids], axis=0)

        is_scores = _config_scores(
            is_rows, metric_is_better_when_higher=metric_is_better_when_higher
        )
        oos_scores = _config_scores(
            oos_rows, metric_is_better_when_higher=metric_is_better_when_higher
        )

        # The configuration we WOULD have chosen on the tune-half.
        best_is = int(np.argmax(is_scores))

        # Relative rank of that exact configuration on the judge-half, in [0, 1]
        # where 1 == strictly best out-of-sample. Count how many configurations it
        # beat or tied (average-rank handling of ties), then normalize by N-1 so a
        # last-place finish maps to 0 and first place to 1.
        chosen_oos = oos_scores[best_is]
        n_below = int(np.sum(oos_scores < chosen_oos))
        n_equal = int(np.sum(oos_scores == chosen_oos))  # includes itself (>= 1)
        # Average rank position among equals: midpoint of the tied band.
        rank_position = n_below + (n_equal - 1) / 2.0
        rank = rank_position / (n_configs - 1)

        # Clamp away from {0, 1} so the logit stays finite (documented epsilon).
        rank = min(max(rank, _RANK_EPSILON), 1.0 - _RANK_EPSILON)
        logits.append(math.log(rank / (1.0 - rank)))

    logits_arr = np.asarray(logits, dtype=np.float64)
    # PBO: fraction of splits whose chosen configuration ranked at or below the
    # out-of-sample median (logit <= 0). This is the overfitting probability.
    pbo = float(np.mean(logits_arr <= 0.0))
    logit_mean = float(np.mean(logits_arr))
    logit_median = float(np.median(logits_arr))

    if pbo >= threshold:
        verdict = OVERFIT
        reason = (
            f"The in-sample-best configuration landed at or below the out-of-sample "
            f"median in {pbo:.0%} of the {n_combinations} symmetric splits, at or "
            f"above the {threshold:.0%} overfitting threshold. The selection process "
            f"is mostly chasing luck, so its 'winner' is untrustworthy."
        )
    else:
        verdict = NOT_OVERFIT
        reason = (
            f"The in-sample-best configuration stayed above the out-of-sample median "
            f"in most of the {n_combinations} symmetric splits; it underperformed in "
            f"only {pbo:.0%}, below the {threshold:.0%} overfitting threshold. The "
            f"winner persists out of sample rather than being a selection artifact."
        )

    return PBOResult(
        pbo=pbo,
        n_splits=n_splits,
        n_combinations=n_combinations,
        n_configs=n_configs,
        n_rows_used=n_rows_used,
        n_rows_dropped=n_rows_dropped,
        logit_mean=logit_mean,
        logit_median=logit_median,
        threshold=float(threshold),
        verdict=verdict,
        reason=reason,
    )
