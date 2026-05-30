"""Tests for the portfolio allocator (portfolio.allocator).

Plain English: these tests prove three things. First, the four weighting schemes
behave as advertised -- equal hands every strategy 1/N, inverse-vol gives the
quieter strategy more, risk-parity makes each strategy contribute roughly the same
risk, and the long-only minimum-variance approximation never emits a short and
respects the per-name cap. Second, the HARD limits are actually hard: after the
allocator projects the weights, the most-in-one-name cap, the total-exposure cap,
and the turnover-versus-prior cap all hold (or the report honestly says they do
not), and an impossible spec is reported NOT satisfied rather than papered over.
Third, the construction recipe freezes to a fingerprint that depends ONLY on the
recipe fields -- identical recipe, identical hash, no matter the return data; any
field change moves the hash -- which is the freeze-before-results integrity proof.

The risk-model sibling (portfolio.risk_model) may land mid-session, so a tiny
in-test stand-in supplies the duck-typed surface the allocator reads
(``.strategies`` / ``.volatilities`` / ``.cov_matrix()``); one test additionally
proves the allocator runs against the REAL RiskModel when present
(``pytest.importorskip``).

Offline, deterministic, bare-root imports. Run via:
    cd <repo> && PYTHONPATH=src python3 -m pytest -q
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from portfolio.allocator import (
    AllocationResult,
    ConstraintReport,
    PortfolioSpec,
    allocate,
)

_TOL = 1e-8


# --------------------------------------------------------------------------- #
# A tiny duck-typed risk-model stand-in matching the pinned RiskModel surface
# --------------------------------------------------------------------------- #


class FakeRiskModel:
    """Minimal stand-in exposing the surface the allocator reads.

    Provides ``.strategies`` (names in column order), ``.volatilities`` (annualized
    per-strategy vols), and ``.cov_matrix()`` (annualized covariance). This lets the
    allocator be tested independently of whether the real risk-model sibling has
    landed yet. The covariance is built from given vols and a correlation matrix so
    it is symmetric and positive semidefinite by construction.
    """

    def __init__(self, strategies, vols, corr=None):
        self.strategies = tuple(strategies)
        self.volatilities = list(float(v) for v in vols)
        n = len(self.volatilities)
        if corr is None:
            corr = np.eye(n)
        corr = np.asarray(corr, dtype=float)
        d = np.diag(self.volatilities)
        self._cov = d @ corr @ d

    def cov_matrix(self):
        return self._cov

    def corr_matrix(self):
        v = np.asarray(self.volatilities, dtype=float)
        d = np.diag(1.0 / v)
        return d @ self._cov @ d


def _uncorrelated(strategies, vols):
    """Helper: a risk model with the given vols and zero cross-correlation."""
    return FakeRiskModel(strategies, vols, corr=np.eye(len(vols)))


# --------------------------------------------------------------------------- #
# PortfolioSpec guards (must RAISE, survive python -O)
# --------------------------------------------------------------------------- #


def test_spec_rejects_unknown_scheme():
    with pytest.raises(ValueError):
        PortfolioSpec(weighting_scheme="momentum_blend", max_weight=0.5)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_spec_rejects_max_weight_out_of_range(bad):
    with pytest.raises(ValueError):
        PortfolioSpec(weighting_scheme="equal", max_weight=bad)


@pytest.mark.parametrize("bad", [0.0, -0.5, 1.01])
def test_spec_rejects_gross_out_of_range(bad):
    with pytest.raises(ValueError):
        PortfolioSpec(weighting_scheme="equal", max_weight=0.5, max_gross_exposure=bad)


def test_spec_rejects_negative_turnover():
    with pytest.raises(ValueError):
        PortfolioSpec(weighting_scheme="equal", max_weight=0.5, max_turnover=-0.01)


def test_spec_guard_is_a_raise_not_an_assert():
    # Under ``python -O`` bare asserts vanish; a real ValueError survives. The
    # message names the offending field, proving it is not a generic
    # AssertionError. This is the discipline-guard contract.
    with pytest.raises(ValueError) as exc:
        PortfolioSpec(weighting_scheme="equal", max_weight=2.0)
    assert "max_weight" in str(exc.value)


def test_spec_guards_survive_python_O():
    # Run a fresh interpreter under -O (which strips asserts) and confirm every
    # guard still raises ValueError. A guard that vanished under -O is a FAIL.
    code = (
        "from portfolio.allocator import PortfolioSpec\n"
        "for kw in ("
        "  dict(weighting_scheme='nope', max_weight=0.5),"
        "  dict(weighting_scheme='equal', max_weight=0.0),"
        "  dict(weighting_scheme='equal', max_weight=0.5, max_gross_exposure=2.0),"
        "  dict(weighting_scheme='equal', max_weight=0.5, max_turnover=-1.0),"
        "):\n"
        "    try:\n"
        "        PortfolioSpec(**kw)\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise SystemExit('guard did not raise under -O: ' + repr(kw))\n"
        "print('ok')\n"
    )
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-O", "-c", code],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        env={"PYTHONPATH": str(repo_root / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


# --------------------------------------------------------------------------- #
# freeze(): pure function of the spec, sensitive to every field
# --------------------------------------------------------------------------- #


def test_freeze_is_pure_same_spec_same_hash_and_json():
    a = PortfolioSpec(weighting_scheme="equal", max_weight=0.4)
    b = PortfolioSpec(weighting_scheme="equal", max_weight=0.4)
    assert a.freeze() == b.freeze()


def test_freeze_hash_is_twelve_hex_chars():
    _, h = PortfolioSpec(weighting_scheme="equal", max_weight=0.4).freeze()
    assert len(h) == 12
    int(h, 16)  # raises if not hex


def test_freeze_json_is_canonical_sorted_tight():
    spec_json, _ = PortfolioSpec(weighting_scheme="equal", max_weight=0.4).freeze()
    # Re-canonicalize the parsed payload and confirm it is byte-identical: sorted
    # keys, no spaces. Proves the serialization is the canonical form.
    reparsed = json.loads(spec_json)
    recanon = json.dumps(
        reparsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert spec_json == recanon
    assert ", " not in spec_json and ": " not in spec_json


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(weighting_scheme="inverse_vol", max_weight=0.4),
        dict(weighting_scheme="equal", max_weight=0.5),
        dict(weighting_scheme="equal", max_weight=0.4, max_gross_exposure=0.8),
        dict(weighting_scheme="equal", max_weight=0.4, max_turnover=1.0),
        dict(weighting_scheme="equal", max_weight=0.4, covariance_estimator="shrinkage_0.2"),
        dict(weighting_scheme="equal", max_weight=0.4, rebalance="monthly"),
    ],
)
def test_freeze_is_sensitive_to_every_spec_field(kwargs):
    base = PortfolioSpec(weighting_scheme="equal", max_weight=0.4)
    _, base_hash = base.freeze()
    _, changed_hash = PortfolioSpec(**kwargs).freeze()
    assert changed_hash != base_hash


def test_freeze_is_computable_with_zero_returns_in_scope():
    # The fingerprint must not depend on any return data or risk model. Build it
    # with nothing but the spec, then build it again and confirm it is identical
    # whether or not a (fake) risk model exists. Pure function of the spec alone.
    spec = PortfolioSpec(weighting_scheme="risk_parity", max_weight=0.6)
    _, h1 = spec.freeze()
    # Even after running a full allocation against returns, the hash is unchanged.
    rm = _uncorrelated(["A", "B"], [0.1, 0.3])
    allocate(rm, spec)
    _, h2 = spec.freeze()
    assert h1 == h2


# --------------------------------------------------------------------------- #
# Weighting schemes
# --------------------------------------------------------------------------- #


def test_equal_weights_are_one_over_n():
    rm = _uncorrelated(["A", "B", "C", "D"], [0.1, 0.2, 0.3, 0.4])
    spec = PortfolioSpec(weighting_scheme="equal", max_weight=1.0)
    res = allocate(rm, spec)
    for w in res.weights.values():
        assert abs(w - 0.25) < _TOL
    assert abs(sum(res.weights.values()) - 1.0) < _TOL


def test_inverse_vol_gives_low_vol_strategy_more_weight():
    rm = _uncorrelated(["calm", "wild"], [0.05, 0.40])
    spec = PortfolioSpec(weighting_scheme="inverse_vol", max_weight=1.0)
    res = allocate(rm, spec)
    assert res.weights["calm"] > res.weights["wild"]
    # Inverse-vol: weight ratio equals the inverse vol ratio (0.40 / 0.05 = 8).
    ratio = res.weights["calm"] / res.weights["wild"]
    assert abs(ratio - 8.0) < 1e-6


def test_risk_parity_equalizes_risk_contributions():
    # Three strategies, different vols, mild positive correlation. Risk parity
    # should make each strategy's risk contribution (w_i * (Sigma w)_i) roughly
    # equal -- that is the definition of the scheme.
    corr = np.array(
        [
            [1.0, 0.2, 0.1],
            [0.2, 1.0, 0.3],
            [0.1, 0.3, 1.0],
        ]
    )
    rm = FakeRiskModel(["A", "B", "C"], [0.10, 0.20, 0.35], corr=corr)
    spec = PortfolioSpec(weighting_scheme="risk_parity", max_weight=1.0)
    res = allocate(rm, spec)
    w = np.array([res.weights[k] for k in ("A", "B", "C")])
    cov = rm.cov_matrix()
    rc = w * (cov @ w)  # per-strategy risk contributions
    # All risk contributions within 2% of their mean -> "roughly equal".
    assert np.max(np.abs(rc - rc.mean())) / rc.mean() < 0.02
    assert res.iterations is not None and res.iterations >= 1


def test_min_variance_is_long_only_and_respects_cap():
    # Two strongly positively correlated assets with different vols: the textbook
    # unconstrained min-variance solution wants to SHORT the high-vol asset. The
    # long-only projection must keep every weight >= 0 (no short emitted).
    corr = np.array([[1.0, 0.95], [0.95, 1.0]])
    rm = FakeRiskModel(["lowvol", "highvol"], [0.10, 0.30], corr=corr)
    spec = PortfolioSpec(weighting_scheme="min_variance", max_weight=0.8)
    res = allocate(rm, spec)
    for w in res.weights.values():
        assert w >= -_TOL
    assert max(res.weights.values()) <= 0.8 + _TOL
    # The low-vol leg should still dominate a sensible min-variance solution.
    assert res.weights["lowvol"] > res.weights["highvol"]


def test_min_variance_negative_raw_weight_is_projected_to_nonnegative():
    # Construct a covariance whose unconstrained Sigma^-1 1 has a negative entry,
    # then confirm the allocator's projected solution emits no short.
    corr = np.array([[1.0, 0.9], [0.9, 1.0]])
    rm = FakeRiskModel(["x", "y"], [0.05, 0.50], corr=corr)
    cov = rm.cov_matrix()
    raw = np.linalg.solve(cov, np.ones(2))  # proportional to Sigma^-1 1
    raw = raw / raw.sum()
    assert np.min(raw) < 0.0  # the unconstrained optimum really does short
    spec = PortfolioSpec(weighting_scheme="min_variance", max_weight=1.0)
    res = allocate(rm, spec)
    assert min(res.weights.values()) >= -_TOL


# --------------------------------------------------------------------------- #
# Hard constraints: concentration, gross exposure, turnover, long-only
# --------------------------------------------------------------------------- #


def test_concentration_cap_binds():
    # Inverse-vol wants ~89% in the calm strategy; a 0.5 cap must pull it down to
    # at most 0.5, and the report's concentration check reflects the capped value.
    rm = _uncorrelated(["calm", "wild"], [0.05, 0.40])
    spec = PortfolioSpec(weighting_scheme="inverse_vol", max_weight=0.5)
    res = allocate(rm, spec)
    assert max(res.weights.values()) <= 0.5 + _TOL
    conc = next(c for c in res.constraint_report.checks if c["name"] == "concentration")
    assert conc["limit"] == 0.5
    assert conc["observed"] <= 0.5 + _TOL
    assert conc["satisfied"] is True
    assert res.satisfied is True


def test_gross_exposure_cap_binds():
    rm = _uncorrelated(["A", "B", "C"], [0.1, 0.2, 0.3])
    spec = PortfolioSpec(weighting_scheme="equal", max_weight=1.0, max_gross_exposure=0.6)
    res = allocate(rm, spec)
    gross = sum(res.weights.values())
    assert gross <= 0.6 + _TOL
    ge = next(c for c in res.constraint_report.checks if c["name"] == "gross_exposure")
    assert ge["limit"] == 0.6
    assert abs(ge["observed"] - gross) < _TOL
    assert ge["satisfied"] is True


def test_turnover_cap_binds_versus_prior():
    # Prior is all-in on A; target is equal-weight. The raw move is large; a tight
    # turnover cap must blend the result back toward the prior so the total move
    # stays within the cap, and the turnover check must reflect that.
    rm = _uncorrelated(["A", "B", "C", "D"], [0.1, 0.2, 0.3, 0.4])
    prior = {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}
    spec = PortfolioSpec(
        weighting_scheme="equal", max_weight=1.0, max_turnover=0.4
    )
    res = allocate(rm, spec, prior_weights=prior)
    w = np.array([res.weights[k] for k in ("A", "B", "C", "D")])
    p = np.array([prior[k] for k in ("A", "B", "C", "D")])
    turnover = float(np.sum(np.abs(w - p)))
    assert turnover <= 0.4 + _TOL
    tcheck = next(c for c in res.constraint_report.checks if c["name"] == "turnover")
    assert tcheck["limit"] == 0.4
    assert abs(tcheck["observed"] - turnover) < _TOL
    assert tcheck["satisfied"] is True
    assert res.satisfied is True


def test_turnover_check_absent_without_prior():
    rm = _uncorrelated(["A", "B"], [0.1, 0.2])
    spec = PortfolioSpec(weighting_scheme="equal", max_weight=1.0)
    res = allocate(rm, spec)
    names = {c["name"] for c in res.constraint_report.checks}
    assert "turnover" not in names
    assert {"long_only", "concentration", "gross_exposure"} <= names


def test_long_only_check_present_and_satisfied():
    rm = _uncorrelated(["A", "B", "C"], [0.1, 0.2, 0.3])
    spec = PortfolioSpec(weighting_scheme="min_variance", max_weight=1.0)
    res = allocate(rm, spec)
    lo = next(c for c in res.constraint_report.checks if c["name"] == "long_only")
    assert lo["observed"] >= -_TOL
    assert lo["satisfied"] is True
    assert min(res.weights.values()) >= -_TOL


def test_all_hard_constraints_hold_after_projection():
    # A stress combination: tight concentration + reduced gross + turnover cap with
    # a CAP-RESPECTING prior (every prior weight <= the 0.3 cap). After projection
    # EVERY hard limit must hold numerically -- including the turnover blend, which
    # cannot reintroduce a cap breach because the prior itself honored the cap.
    rm = _uncorrelated(["A", "B", "C", "D", "E"], [0.05, 0.1, 0.15, 0.2, 0.25])
    prior = {"A": 0.3, "B": 0.3, "C": 0.2, "D": 0.1, "E": 0.0}
    spec = PortfolioSpec(
        weighting_scheme="inverse_vol",
        max_weight=0.3,
        max_gross_exposure=0.9,
        max_turnover=0.6,
    )
    res = allocate(rm, spec, prior_weights=prior)
    w = np.array([res.weights[k] for k in ("A", "B", "C", "D", "E")])
    p = np.array([prior[k] for k in ("A", "B", "C", "D", "E")])
    assert np.min(w) >= -_TOL
    assert np.max(w) <= 0.3 + _TOL
    assert np.sum(w) <= 0.9 + _TOL
    assert float(np.sum(np.abs(w - p))) <= 0.6 + _TOL


# --------------------------------------------------------------------------- #
# Infeasible spec -> reported NOT satisfied (default NO-GO), never papered over
# --------------------------------------------------------------------------- #


def test_infeasible_concentration_cap_reported_not_satisfied():
    # Five strategies, max_weight 0.1 -> even maxing all five reaches only gross
    # 0.5, which cannot FILL the default gross target of 1.0. We never emit
    # cap-breaching weights, so concentration and the gross UPPER bound both pass;
    # but under-filling is still a NO-GO, so the dedicated feasibility check MUST
    # read NOT satisfied and the overall result MUST be NOT satisfied.
    rm = _uncorrelated(["A", "B", "C", "D", "E"], [0.1, 0.2, 0.3, 0.4, 0.5])
    spec = PortfolioSpec(
        weighting_scheme="equal", max_weight=0.1, max_gross_exposure=1.0
    )
    res = allocate(rm, spec)
    # Concentration itself is respected (each name pinned at its cap)...
    assert max(res.weights.values()) <= 0.1 + _TOL
    # ...and the gross UPPER bound is trivially met by under-investing (0.5 <= 1.0).
    ge = next(c for c in res.constraint_report.checks if c["name"] == "gross_exposure")
    assert ge["satisfied"] is True
    # ...but the book could not be FILLED to the target: feasibility fails, NO-GO.
    feas = next(c for c in res.constraint_report.checks if c["name"] == "feasibility")
    assert feas["satisfied"] is False
    assert abs(feas["observed"] - 0.5) < 1e-6
    assert res.satisfied is False
    assert "infeasible" in res.reason


def test_turnover_blend_toward_overconcentrated_prior_is_reported_honestly():
    # Prior is over-concentrated (0.7 in A) versus a 0.3 cap, and the turnover
    # budget is tiny. Pulling toward the prior to meet turnover lifts A back above
    # the 0.3 cap. We must NOT silently re-clip and claim turnover was met; the
    # constraint report on the FINAL weights must surface the breach honestly --
    # either turnover or concentration reads NOT satisfied, and the overall verdict
    # is NOT satisfied. Never a violating book labeled good.
    rm = _uncorrelated(["A", "B", "C"], [0.1, 0.2, 0.3])
    prior = {"A": 0.7, "B": 0.2, "C": 0.1}
    spec = PortfolioSpec(
        weighting_scheme="equal", max_weight=0.3, max_turnover=0.05
    )
    res = allocate(rm, spec, prior_weights=prior)
    assert res.satisfied is False
    conc = next(c for c in res.constraint_report.checks if c["name"] == "concentration")
    turn = next(c for c in res.constraint_report.checks if c["name"] == "turnover")
    # At least one of the two genuinely-conflicting limits is honestly flagged.
    assert not (conc["satisfied"] and turn["satisfied"])
    # The human-readable reason must NAME the constraint(s) that actually failed,
    # not misattribute the cause: every not-satisfied check appears in the reason.
    violated = [c["name"] for c in res.constraint_report.checks if not c["satisfied"]]
    assert violated  # the report genuinely flags a breach
    for name in violated:
        assert name in res.reason, (
            f"reason {res.reason!r} omits the violated constraint {name!r}"
        )


def test_feasible_concentration_cap_at_exact_boundary():
    # max_weight * n == gross target exactly (0.2 * 5 == 1.0) is feasible: every
    # name sits at the cap, gross hits 1.0, all checks satisfied.
    rm = _uncorrelated(["A", "B", "C", "D", "E"], [0.2, 0.2, 0.2, 0.2, 0.2])
    spec = PortfolioSpec(
        weighting_scheme="equal", max_weight=0.2, max_gross_exposure=1.0
    )
    res = allocate(rm, spec)
    assert max(res.weights.values()) <= 0.2 + _TOL
    assert abs(sum(res.weights.values()) - 1.0) < 1e-6
    assert res.satisfied is True


# --------------------------------------------------------------------------- #
# Result objects: JSON-safe to_dict, determinism, structure
# --------------------------------------------------------------------------- #


def test_to_dict_is_json_safe():
    rm = _uncorrelated(["A", "B", "C"], [0.1, 0.2, 0.3])
    spec = PortfolioSpec(weighting_scheme="risk_parity", max_weight=0.6)
    res = allocate(rm, spec, prior_weights={"A": 0.34, "B": 0.33, "C": 0.33})
    d = res.to_dict()
    # Round-trips through JSON without error -> no numpy scalars leaked.
    encoded = json.dumps(d)
    decoded = json.loads(encoded)
    assert isinstance(decoded["weights"], dict)
    assert isinstance(decoded["satisfied"], bool)
    assert isinstance(decoded["constraint_report"]["satisfied"], bool)
    for c in decoded["constraint_report"]["checks"]:
        assert isinstance(c["observed"], float)
        assert isinstance(c["satisfied"], bool)
    # iterations is an int for an iterative scheme.
    assert isinstance(decoded["iterations"], int)


def test_constraint_report_to_dict_shape():
    rm = _uncorrelated(["A", "B"], [0.1, 0.2])
    spec = PortfolioSpec(weighting_scheme="equal", max_weight=1.0)
    res = allocate(rm, spec)
    cr = res.constraint_report
    assert isinstance(cr, ConstraintReport)
    d = cr.to_dict()
    assert set(d) == {"checks", "satisfied"}
    for c in d["checks"]:
        assert set(c) == {"name", "limit", "observed", "satisfied"}


def test_iterations_none_for_closed_form_schemes():
    rm = _uncorrelated(["A", "B"], [0.1, 0.2])
    for scheme in ("equal", "inverse_vol"):
        res = allocate(rm, PortfolioSpec(weighting_scheme=scheme, max_weight=1.0))
        assert res.iterations is None


def test_allocation_is_deterministic():
    # Identical inputs -> identical outputs, byte-for-byte in the serialized form.
    rm = _uncorrelated(["A", "B", "C"], [0.12, 0.22, 0.31])
    spec = PortfolioSpec(weighting_scheme="risk_parity", max_weight=0.6)
    r1 = allocate(rm, spec, prior_weights={"A": 0.4, "B": 0.4, "C": 0.2})
    r2 = allocate(rm, spec, prior_weights={"A": 0.4, "B": 0.4, "C": 0.2})
    assert json.dumps(r1.to_dict()) == json.dumps(r2.to_dict())


def test_result_satisfied_mirrors_report():
    rm = _uncorrelated(["A", "B"], [0.1, 0.2])
    spec = PortfolioSpec(weighting_scheme="equal", max_weight=1.0)
    res = allocate(rm, spec)
    assert res.satisfied == res.constraint_report.satisfied


def test_prior_weights_reject_short_and_unknown():
    rm = _uncorrelated(["A", "B"], [0.1, 0.2])
    spec = PortfolioSpec(weighting_scheme="equal", max_weight=1.0)
    with pytest.raises(ValueError):
        allocate(rm, spec, prior_weights={"A": -0.1, "B": 0.5})
    with pytest.raises(ValueError):
        allocate(rm, spec, prior_weights={"A": 0.5, "Z": 0.5})


# --------------------------------------------------------------------------- #
# Compatibility with the REAL risk-model sibling (skips until it lands)
# --------------------------------------------------------------------------- #


def test_allocate_runs_against_real_risk_model():
    rmmod = pytest.importorskip("portfolio.risk_model")

    from data.downloader import SyntheticAdapter

    # Build two net-of-cost-style return streams from deterministic synthetic data
    # (no engine needed here; we only exercise the risk-model -> allocator path).
    frame = SyntheticAdapter(seed=11).fetch(["AAA", "BBB"], "2022-01-01", "2023-12-31")
    close = frame.pivot_table(index=frame.index, columns="symbol", values="close")
    rets = close.pct_change().dropna()
    rets.columns = ["stratA", "stratB"]

    rm = rmmod.estimate_risk_model(rets)
    spec = PortfolioSpec(weighting_scheme="inverse_vol", max_weight=0.8)
    res = allocate(rm, spec)
    assert set(res.weights) == {"stratA", "stratB"}
    assert min(res.weights.values()) >= -_TOL
    assert max(res.weights.values()) <= 0.8 + _TOL
    assert isinstance(res, AllocationResult)
