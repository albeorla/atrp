"""Portfolio allocator: pick weights by a scheme, then enforce HARD limits.

Plain English: this module turns a risk model (how the strategies move together)
plus a frozen construction recipe into a single set of target weights -- how much
of the portfolio each strategy gets. It does two jobs. First it computes RAW
weights from a chosen weighting scheme: equal-weight, weight-by-inverse-vol
(quieter strategies get more), risk-parity (each strategy contributes roughly the
same risk), or a long-only minimum-variance approximation. Second -- and this is
the load-bearing part -- it PROJECTS those raw weights onto the platform's hard
limits and reports honestly whether each limit holds:

  - long-only: every weight >= 0 (shorting is blocked platform-wide);
  - concentration cap: no single strategy may exceed ``max_weight``;
  - gross-exposure cap: the weights sum to at most ``max_gross_exposure``;
  - turnover cap: versus a prior weight vector, the total of |new - old| moves
    may not exceed ``max_turnover``.

The recipe (scheme + the three caps + covariance estimator id + rebalance cadence)
is FROZEN and HASHED before any returns are looked at, exactly like the Stage 7
walk-forward window schedule: ``PortfolioSpec.freeze()`` is a pure function of the
spec fields alone, so its 12-hex fingerprint is recomputable with zero returns or
backtests in scope and never moves when the return data changes. That is what
stops anyone from quietly trying several portfolio recipes and reporting only the
one that looked best.

Honesty notes:
  - risk-parity uses a documented iterative equal-risk-contribution solve; it is
    an approximation that converges, not a closed-form optimum.
  - minimum-variance uses a documented projected/iterative long-only
    approximation of Sigma^-1 * 1; it is NOT claimed to be the exact constrained
    optimum (there is no QP solver here: stdlib + numpy + pandas only).
  - the ConstraintReport's ``satisfied`` flag is COMPUTED from the final weights,
    never hard-coded. If the feasible set is empty (e.g. the concentration cap is
    so tight that even maxing every strategy cannot reach the required gross),
    the relevant check is reported NOT satisfied -- default posture is NO-GO, we
    never emit violating weights and label them satisfied.

Discipline guards RAISE ``ValueError`` (never bare ``assert``) so they survive
``python -O``, which strips asserts. Stdlib + numpy only in this module.

Charter: Stage 10 gate "construction spec frozen and hashed before returns are
seen; hard constraints actually enforced or honestly reported violated".
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from core.repro import config_hash

__all__ = [
    "PortfolioSpec",
    "ConstraintReport",
    "AllocationResult",
    "allocate",
]

# Weighting schemes the allocator knows how to compute raw weights for.
_VALID_SCHEMES = ("equal", "inverse_vol", "risk_parity", "min_variance")

# Numerical tolerance for "satisfied" checks and feasibility. Constraints are
# enforced by construction up to floating-point noise; we allow a tiny slack so a
# weight that is 1.0000000002 of a 1.0 cap does not read as a violation.
_TOL = 1e-9

# Iteration caps for the iterative schemes (risk_parity, min_variance projection).
_RP_MAX_ITERS = 1000
_RP_TOL = 1e-10
_MV_MAX_ITERS = 1000
_MV_TOL = 1e-12


@dataclass(frozen=True)
class PortfolioSpec:
    """The frozen construction recipe: how to weight and what limits to enforce.

    Plain English: this is the portfolio-building recipe that must be committed to
    BEFORE any returns are seen. It names the weighting scheme, the three hard
    limits (most-in-one-strategy, total-exposure, how-much-the-weights-may-move),
    which covariance estimator to use, and how often to rebalance. Freezing it (see
    :meth:`freeze`) produces a fingerprint that depends ONLY on these fields, so a
    reviewer can prove the recipe was fixed up front.

    Fields:
        weighting_scheme: one of ``"equal"``, ``"inverse_vol"``, ``"risk_parity"``,
            ``"min_variance"``.
        max_weight: concentration cap, the most any single strategy may hold, in
            ``(0, 1]``.
        max_gross_exposure: the cap on the sum of weights, in ``(0, 1]``; default
            ``1.0`` (fully invested, no leverage).
        max_turnover: the cap on the sum of absolute weight changes versus a prior
            weight vector, ``>= 0``; default ``2.0`` which is effectively
            unconstrained for a long-only book (a full flip is at most 2.0).
        covariance_estimator: string id selecting the covariance estimator, e.g.
            ``"sample"`` or ``"shrinkage_0.2"``. Carried in the spec so it is part
            of the frozen fingerprint; the allocator itself only reads the risk
            model it is handed.
        rebalance: rebalance cadence label, e.g. ``"none"`` or ``"monthly"``.
            Carried for the fingerprint; the allocator computes a single target.

    Guards RAISE ``ValueError`` (never bare ``assert``) so they survive
    ``python -O``: unknown scheme, ``max_weight`` outside ``(0, 1]``,
    ``max_gross_exposure`` outside ``(0, 1]``, negative ``max_turnover``, and
    non-string estimator/rebalance ids are all rejected.
    """

    weighting_scheme: str
    max_weight: float
    max_gross_exposure: float = 1.0
    max_turnover: float = 2.0
    covariance_estimator: str = "sample"
    rebalance: str = "none"

    def __post_init__(self) -> None:
        if self.weighting_scheme not in _VALID_SCHEMES:
            raise ValueError(
                f"PortfolioSpec.weighting_scheme must be one of {_VALID_SCHEMES}, "
                f"got {self.weighting_scheme!r}"
            )
        max_w = self.max_weight
        if not isinstance(max_w, (int, float)) or isinstance(max_w, bool):
            raise ValueError(
                "PortfolioSpec.max_weight must be a real number, "
                f"got {type(max_w).__name__}"
            )
        if not (0.0 < float(max_w) <= 1.0):
            raise ValueError(
                f"PortfolioSpec.max_weight must be in (0, 1], got {max_w}"
            )
        gross = self.max_gross_exposure
        if not isinstance(gross, (int, float)) or isinstance(gross, bool):
            raise ValueError(
                "PortfolioSpec.max_gross_exposure must be a real number, "
                f"got {type(gross).__name__}"
            )
        if not (0.0 < float(gross) <= 1.0):
            raise ValueError(
                "PortfolioSpec.max_gross_exposure must be in (0, 1], "
                f"got {gross}"
            )
        turn = self.max_turnover
        if not isinstance(turn, (int, float)) or isinstance(turn, bool):
            raise ValueError(
                "PortfolioSpec.max_turnover must be a real number, "
                f"got {type(turn).__name__}"
            )
        if float(turn) < 0.0:
            raise ValueError(
                f"PortfolioSpec.max_turnover must be >= 0, got {turn}"
            )
        if not isinstance(self.covariance_estimator, str) or not self.covariance_estimator:
            raise ValueError(
                "PortfolioSpec.covariance_estimator must be a non-empty string"
            )
        if not isinstance(self.rebalance, str) or not self.rebalance:
            raise ValueError(
                "PortfolioSpec.rebalance must be a non-empty string"
            )

    def _spec_payload(self) -> dict:
        """Build the plain-dict record that is both serialized and hashed.

        One builder for both ``spec_json`` and ``config_hash`` guarantees they
        always describe the exact same recipe. Numbers are coerced to plain
        ``float``/``str`` so the canonical JSON is stable and JSON-safe.
        """
        return {
            "weighting_scheme": self.weighting_scheme,
            "max_weight": float(self.max_weight),
            "max_gross_exposure": float(self.max_gross_exposure),
            "max_turnover": float(self.max_turnover),
            "covariance_estimator": self.covariance_estimator,
            "rebalance": self.rebalance,
        }

    def freeze(self) -> tuple[str, str]:
        """Freeze the recipe: canonical JSON plus its 12-hex fingerprint.

        Returns ``(spec_json, config_hash)`` where ``spec_json`` is sorted-key,
        separator-tight, UTF-8 JSON of the spec fields and ``config_hash`` is
        :func:`core.repro.config_hash` over that identical dict. Both are a PURE
        function of the spec fields -- recomputable with zero returns, risk
        models, or backtests in scope, and identical no matter what return data
        later flows through the allocator. Any change to any spec field changes
        the fingerprint. This is the freeze-before-results proof Stage 10 demands.
        """
        payload = self._spec_payload()
        spec_json = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return spec_json, config_hash(payload)


@dataclass(frozen=True)
class ConstraintReport:
    """Per-constraint honest pass/fail on the FINAL weights.

    Plain English: after the allocator has projected the weights onto the limits,
    this report says, limit by limit, what the actual observed number was and
    whether it is within the cap. ``satisfied`` is the AND of every check; it is
    computed from the numbers, never hard-coded. If a limit is impossible to meet
    (an empty feasible set), the relevant check reads NOT satisfied so the default
    posture stays NO-GO.

    Fields:
        checks: list of dicts, each ``{"name", "limit", "observed", "satisfied"}``.
            Always covers at least ``"long_only"`` (min weight >= 0),
            ``"concentration"`` (max single weight <= max_weight), and
            ``"gross_exposure"`` (sum of weights <= max_gross_exposure). Includes
            ``"turnover"`` (sum |w - prior| <= max_turnover) whenever a prior
            weight vector was supplied.
        satisfied: ``True`` only if EVERY check is satisfied.
    """

    checks: tuple[dict, ...]
    satisfied: bool

    def to_dict(self) -> dict:
        """Return a JSON-safe dict (numpy scalars cast to plain float/bool)."""
        return {
            "checks": [
                {
                    "name": str(c["name"]),
                    "limit": float(c["limit"]),
                    "observed": float(c["observed"]),
                    "satisfied": bool(c["satisfied"]),
                }
                for c in self.checks
            ],
            "satisfied": bool(self.satisfied),
        }


@dataclass(frozen=True)
class AllocationResult:
    """The final target weights plus the honest constraint verdict.

    Plain English: the answer the allocator hands back -- how much each strategy
    gets, which scheme produced it, the limit-by-limit report, whether all limits
    hold, how many solver iterations the iterative schemes took (``None`` for the
    closed-form ones), and a short human reason describing what happened.

    Fields:
        weights: strategy name -> target weight (all >= 0).
        scheme: the weighting scheme that produced the raw weights.
        constraint_report: the per-constraint :class:`ConstraintReport`.
        satisfied: mirrors ``constraint_report.satisfied``.
        iterations: iteration count for iterative schemes, else ``None``.
        reason: short plain-English note (e.g. "feasible" or which cap was hit).
    """

    weights: dict[str, float]
    scheme: str
    constraint_report: ConstraintReport
    satisfied: bool
    iterations: int | None
    reason: str

    def to_dict(self) -> dict:
        """Return a JSON-safe dict (numpy scalars cast to plain float/int)."""
        return {
            "weights": {str(k): float(v) for k, v in self.weights.items()},
            "scheme": str(self.scheme),
            "constraint_report": self.constraint_report.to_dict(),
            "satisfied": bool(self.satisfied),
            "iterations": (None if self.iterations is None else int(self.iterations)),
            "reason": str(self.reason),
        }


# --------------------------------------------------------------------------- #
# Raw weighting schemes (before any hard-constraint projection)
# --------------------------------------------------------------------------- #


def _equal_weights(n: int) -> np.ndarray:
    """Equal weight: every strategy gets 1/N. Sums to 1.0 by construction."""
    return np.full(n, 1.0 / n, dtype=float)


def _inverse_vol_weights(vols: np.ndarray) -> np.ndarray:
    """Inverse-volatility weight: each weight proportional to 1/vol, normalized.

    Quieter (lower-vol) strategies get more weight. Raises ``ValueError`` if any
    volatility is non-positive (cannot invert a zero/negative vol).
    """
    if np.any(vols <= 0.0):
        raise ValueError(
            "inverse_vol requires strictly positive volatilities; got "
            f"{vols.tolist()}"
        )
    inv = 1.0 / vols
    return inv / inv.sum()


def _risk_parity_weights(cov: np.ndarray) -> tuple[np.ndarray, int]:
    """Risk-parity weights via a documented iterative equal-risk-contribution solve.

    Plain English: we want each strategy to contribute roughly the same amount to
    the portfolio's total risk. There is no closed form here. We use the standard
    multiplicative fixed-point iteration: starting from inverse-vol weights, repeat
        w_i <- w_i * (target_RC / RC_i)
    where ``RC_i = w_i * (Sigma w)_i`` is strategy i's risk contribution and
    ``target_RC`` is the average contribution, renormalizing to sum 1 each pass.
    This converges toward the equal-risk-contribution portfolio for a positive
    semidefinite covariance. It is an APPROXIMATION that converges, not a
    closed-form optimum.

    Returns ``(weights, iterations)``. Raises ``ValueError`` on non-positive
    diagonal (a strategy with zero variance has no well-defined risk share).
    """
    n = cov.shape[0]
    diag = np.diag(cov)
    if np.any(diag <= 0.0):
        raise ValueError(
            "risk_parity requires strictly positive variances on the covariance "
            f"diagonal; got {diag.tolist()}"
        )
    vols = np.sqrt(diag)
    w = (1.0 / vols)
    w = w / w.sum()

    iterations = 0
    for iterations in range(1, _RP_MAX_ITERS + 1):
        marginal = cov @ w  # (Sigma w)_i
        rc = w * marginal  # risk contribution of each strategy
        total = rc.sum()
        if total <= 0.0:
            # Degenerate; bail to the current (already normalized) weights.
            break
        target = total / n
        # Multiplicative update toward equal contributions, then renormalize.
        new_w = w * (target / np.where(rc > 0.0, rc, total))
        new_w = np.clip(new_w, 0.0, None)
        s = new_w.sum()
        if s <= 0.0:
            break
        new_w = new_w / s
        if np.max(np.abs(new_w - w)) < _RP_TOL:
            w = new_w
            break
        w = new_w
    return w, iterations


def _min_variance_weights(cov: np.ndarray) -> tuple[np.ndarray, int]:
    """Long-only minimum-variance weights via a documented projected iteration.

    Plain English: the textbook (unconstrained) minimum-variance portfolio is
    proportional to ``Sigma^-1 * 1``, but that can hand back NEGATIVE weights --
    which would be shorts, and shorting is blocked platform-wide. So we do NOT
    claim the exact constrained optimum (we have no QP solver). Instead we run a
    documented projected-gradient iteration on the long-only simplex:

        repeat: take a small step downhill on portfolio variance
                (gradient is ``Sigma w``), then PROJECT back onto
                {w >= 0, sum w = 1} via a Euclidean simplex projection.

    The projection is what guarantees long-only: any negative coordinate is pushed
    to the feasible set, never emitted as a short. This converges to a long-only,
    low-variance portfolio; it is an APPROXIMATION, not the certified optimum.

    Returns ``(weights, iterations)``. Raises ``ValueError`` on a non-positive
    diagonal.
    """
    n = cov.shape[0]
    diag = np.diag(cov)
    if np.any(diag <= 0.0):
        raise ValueError(
            "min_variance requires strictly positive variances on the covariance "
            f"diagonal; got {diag.tolist()}"
        )
    # Step size: 1 / Lipschitz constant of the gradient (the largest eigenvalue of
    # 2*Sigma). Bounded by 2 * max row-sum (Gershgorin) so we stay stable without
    # an eigen-decomposition; a conservative bound keeps the iteration monotone.
    row_sum_max = float(np.max(np.sum(np.abs(cov), axis=1)))
    lipschitz = 2.0 * max(row_sum_max, _MV_TOL)
    step = 1.0 / lipschitz

    w = np.full(n, 1.0 / n, dtype=float)
    iterations = 0
    for iterations in range(1, _MV_MAX_ITERS + 1):
        grad = cov @ w  # gradient of (1/2) w' Sigma w
        w_new = _project_to_simplex(w - step * grad)
        if np.max(np.abs(w_new - w)) < _MV_TOL:
            w = w_new
            break
        w = w_new
    return w, iterations


def _project_to_simplex(v: np.ndarray, total: float = 1.0) -> np.ndarray:
    """Euclidean projection of ``v`` onto {w >= 0, sum w == total}.

    Standard sorted-threshold algorithm (Held/Wolfe/Crowder; Duchi et al.). This
    is the long-only safeguard: it returns the closest point with all coordinates
    >= 0 summing to ``total``, so a negative input coordinate becomes a clipped,
    non-negative weight -- never a short.
    """
    if total <= 0.0:
        return np.zeros_like(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - total
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        # Degenerate input; fall back to uniform on the simplex.
        return np.full_like(v, total / len(v))
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    return np.clip(v - theta, 0.0, None)


# --------------------------------------------------------------------------- #
# Hard-constraint projection and honest reporting
# --------------------------------------------------------------------------- #


def _project_concentration_and_gross(
    w: np.ndarray, max_weight: float, max_gross: float
) -> tuple[np.ndarray, bool]:
    """Project long-only weights to meet the concentration and gross caps.

    Plain English: scale the weights so they sum to the gross-exposure cap, then
    cap any name above the concentration limit and redistribute the spilled weight
    to the uncapped names -- repeating until nothing else spills. If the caps make
    the target gross unreachable (``max_weight * n < max_gross``), we cannot fill
    the book without violating the per-name cap, so we report INFEASIBLE: we keep
    every name at its cap (honest, non-violating weights that under-fill) and
    signal failure to the caller, who marks the gross check NOT satisfied.

    Returns ``(weights, feasible)``. ``weights`` always satisfy
    ``0 <= w_i <= max_weight``; ``feasible`` is False when the gross target could
    not be reached without breaching the per-name cap.
    """
    n = len(w)
    w = np.clip(w, 0.0, None)

    # If even maxing every name cannot reach the gross target, it is infeasible.
    if max_weight * n < max_gross - _TOL:
        return np.full(n, max_weight, dtype=float), False

    s = w.sum()
    if s <= 0.0:
        # No raw signal; spread the gross target uniformly (still cap-bounded).
        base = max_gross / n
        return np.full(n, min(base, max_weight), dtype=float), True

    # Scale to the gross target, then waterfill the concentration cap.
    w = w * (max_gross / s)
    capped = np.zeros(n, dtype=bool)
    for _ in range(n + 1):
        over = (w > max_weight + _TOL) & (~capped)
        if not np.any(over):
            break
        # Pin the over-cap names at the cap; redistribute the spill across the
        # names still below the cap, preserving their relative proportions.
        capped = capped | over
        w = np.where(capped, np.minimum(w, max_weight), w)
        fixed_mass = w[capped].sum()
        free_mass = max_gross - fixed_mass
        free = ~capped
        free_sum = w[free].sum()
        if free_sum <= 0.0 or free_mass <= 0.0:
            break
        w = np.where(free, w * (free_mass / free_sum), w)

    w = np.minimum(w, max_weight)
    return w, True


def _apply_turnover_cap(
    w: np.ndarray, prior: np.ndarray, max_turnover: float
) -> tuple[np.ndarray, bool]:
    """Blend toward the prior weights so the total move stays within the cap.

    Plain English: turnover is the sum of |new - old| weight changes. If the fresh
    target moves more than the cap allows, we walk PARTWAY back toward the prior
    weights -- the smallest pull-back that brings the move under the cap. Because
    turnover scales linearly along the straight line from prior to target, the
    needed blend factor is ``max_turnover / turnover`` (clipped to [0, 1]). The
    blended point stays long-only (a convex mix of two non-negative vectors).

    HONESTY CAVEAT: each blended weight lands between its prior and target value,
    so the blend respects the concentration and gross caps ONLY when the prior
    itself did. If the prior was already over-concentrated (held more than the
    per-name cap), pulling toward it can lift a name back above the cap. We do NOT
    silently re-clip and pretend turnover was met -- instead the caller rebuilds
    the constraint report on the FINAL blended weights, so a reintroduced
    concentration breach reads NOT satisfied. Reducing an over-concentrated book
    within a tight turnover budget can be genuinely infeasible, and the report
    says so rather than papering over it.

    Returns ``(weights, within_cap)`` where ``within_cap`` reports the post-blend
    turnover check.
    """
    turnover = float(np.sum(np.abs(w - prior)))
    if turnover <= max_turnover + _TOL:
        return w, True
    if turnover <= 0.0:
        return w, True
    alpha = max_turnover / turnover  # fraction of the move we keep
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = prior + alpha * (w - prior)
    new_turnover = float(np.sum(np.abs(blended - prior)))
    return blended, new_turnover <= max_turnover + _TOL


def _build_constraint_report(
    w: np.ndarray,
    spec: PortfolioSpec,
    prior: np.ndarray | None,
    gross_feasible: bool,
) -> ConstraintReport:
    """Compute the honest per-constraint report from the FINAL weights.

    Every observed value is read straight off ``w``; ``satisfied`` per check is a
    comparison against the cap with a tiny tolerance, and the overall flag is the
    AND of all checks. Nothing here is hard-coded True.

    The three cap checks (long_only, concentration, gross_exposure) are pure
    UPPER/LOWER bound tests on the final weights. A separate ``feasibility`` check
    captures the distinct NO-GO condition the gross UPPER bound cannot express:
    the concentration cap was so tight the book could not be FILLED to the
    requested gross target (``max_weight * n < max_gross``), so the weights
    legitimately under-invest. Under-investing satisfies the gross UPPER bound but
    is still a NO-GO, so we report ``feasibility`` NOT satisfied -- default posture
    is NO-GO, never silently labeled good.
    """
    min_w = float(np.min(w)) if len(w) else 0.0
    max_w = float(np.max(w)) if len(w) else 0.0
    gross = float(np.sum(w))

    checks: list[dict] = [
        {
            "name": "long_only",
            "limit": 0.0,
            "observed": min_w,
            "satisfied": bool(min_w >= -_TOL),
        },
        {
            "name": "concentration",
            "limit": float(spec.max_weight),
            "observed": max_w,
            "satisfied": bool(max_w <= spec.max_weight + _TOL),
        },
        {
            "name": "gross_exposure",
            "limit": float(spec.max_gross_exposure),
            "observed": gross,
            "satisfied": bool(gross <= spec.max_gross_exposure + _TOL),
        },
        {
            # Could the book be filled to the requested gross target without
            # breaching the per-name cap? observed = the gross actually reached;
            # limit = the target. NOT satisfied when the cap forces under-filling.
            "name": "feasibility",
            "limit": float(spec.max_gross_exposure),
            "observed": gross,
            "satisfied": bool(gross_feasible),
        },
    ]
    if prior is not None:
        turnover = float(np.sum(np.abs(w - prior)))
        checks.append(
            {
                "name": "turnover",
                "limit": float(spec.max_turnover),
                "observed": turnover,
                "satisfied": bool(turnover <= spec.max_turnover + _TOL),
            }
        )

    satisfied = all(c["satisfied"] for c in checks)
    return ConstraintReport(checks=tuple(checks), satisfied=satisfied)


def _prior_vector(
    prior_weights: dict[str, float] | None, strategies: tuple[str, ...]
) -> np.ndarray | None:
    """Turn a prior-weight dict into an aligned numpy vector (or None).

    Missing strategies default to a prior weight of 0.0 (the strategy was not held
    before). Raises ``ValueError`` on a negative prior weight (shorting is
    blocked) or on a prior key that names no strategy in the risk model.
    """
    if prior_weights is None:
        return None
    unknown = set(prior_weights) - set(strategies)
    if unknown:
        raise ValueError(
            "prior_weights names strategies not in the risk model: "
            f"{sorted(unknown)}"
        )
    vec = np.array(
        [float(prior_weights.get(name, 0.0)) for name in strategies], dtype=float
    )
    if np.any(vec < 0.0):
        raise ValueError(
            "prior_weights must be long-only (>= 0); got "
            f"{prior_weights!r}"
        )
    return vec


def allocate(
    risk_model,
    spec: PortfolioSpec,
    *,
    prior_weights: dict[str, float] | None = None,
) -> AllocationResult:
    """Compute target weights for a scheme, then enforce the hard limits.

    Plain English: read the per-strategy volatilities and covariance from the risk
    model, compute RAW weights per ``spec.weighting_scheme``, then PROJECT them
    onto the platform's hard limits in this order:

      1. long-only (every raw scheme already returns w >= 0; we clip defensively);
      2. scale to the gross-exposure cap and waterfill the concentration cap so no
         single name exceeds ``max_weight`` while the book sums to the gross cap;
      3. if a prior weight vector was given and the move exceeds the turnover cap,
         blend partway back toward the prior to bring the move under the cap.

    Then build the honest :class:`ConstraintReport` from the FINAL weights. The
    report's ``satisfied`` flag is computed, never hard-coded; an infeasible spec
    (the concentration cap cannot reach the gross target) is reported NOT
    satisfied rather than papered over.

    ``risk_model`` is duck-typed against the pinned ``RiskModel`` surface: it must
    expose ``.strategies`` (tuple of names in column order), ``.volatilities``
    (per-strategy annualized vols, list or array), and ``.cov_matrix()``
    (annualized covariance as a numpy array). Raises ``ValueError`` if the risk
    model has no strategies or if a scheme's preconditions are not met.
    """
    strategies = tuple(risk_model.strategies)
    n = len(strategies)
    if n < 1:
        raise ValueError("risk_model must carry at least one strategy")

    vols = np.asarray(risk_model.volatilities, dtype=float)
    cov = np.asarray(risk_model.cov_matrix(), dtype=float)
    if vols.shape[0] != n or cov.shape != (n, n):
        raise ValueError(
            "risk_model shape mismatch: "
            f"{n} strategies, vols shape {vols.shape}, cov shape {cov.shape}"
        )
    if not np.all(np.isfinite(vols)) or not np.all(np.isfinite(cov)):
        raise ValueError("risk_model contains non-finite volatilities or covariance")

    # --- raw weights per the chosen scheme -------------------------------- #
    iterations: int | None = None
    scheme = spec.weighting_scheme
    if scheme == "equal":
        raw = _equal_weights(n)
    elif scheme == "inverse_vol":
        raw = _inverse_vol_weights(vols)
    elif scheme == "risk_parity":
        raw, iterations = _risk_parity_weights(cov)
    elif scheme == "min_variance":
        raw, iterations = _min_variance_weights(cov)
    else:  # pragma: no cover - guarded by PortfolioSpec.__post_init__
        raise ValueError(f"unknown weighting_scheme {scheme!r}")

    # --- project onto the hard constraints -------------------------------- #
    reasons: list[str] = []
    w, gross_feasible = _project_concentration_and_gross(
        raw, float(spec.max_weight), float(spec.max_gross_exposure)
    )
    if not gross_feasible:
        reasons.append(
            "infeasible: concentration cap cannot reach the gross-exposure target"
        )

    prior = _prior_vector(prior_weights, strategies)
    if prior is not None:
        w, turnover_ok = _apply_turnover_cap(w, prior, float(spec.max_turnover))
        if not turnover_ok:
            reasons.append("turnover cap could not be met by blending toward prior")

    report = _build_constraint_report(w, spec, prior, gross_feasible)
    if report.satisfied:
        reasons.append("feasible")
    else:
        # Name the constraints the FINAL weights actually violate, drawn straight
        # from the load-bearing report, so the human-readable reason can never
        # misattribute the cause (e.g. blaming gross-infeasibility when the real
        # breach is the turnover blend lifting a name back over the concentration
        # cap). The diagnostic messages above add context; this is the ground truth.
        violated = [c["name"] for c in report.checks if not c["satisfied"]]
        if violated:
            reasons.append("violated: " + ", ".join(violated))
        elif not reasons:  # pragma: no cover - report unsatisfied implies a violation
            reasons.append("constraints not satisfied")

    weights = {name: float(val) for name, val in zip(strategies, w)}
    return AllocationResult(
        weights=weights,
        scheme=scheme,
        constraint_report=report,
        satisfied=report.satisfied,
        iterations=iterations,
        reason="; ".join(reasons),
    )
