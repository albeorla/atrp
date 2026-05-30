"""Reproducibility + reality-check audit: trust nothing you cannot re-derive.

Plain English: this module is the platform's "show your work" check. Two promises
must hold before a strategy's GO/NO-GO verdict is believable, and this module
proves both from the logs alone:

  1. A reviewer can RE-DERIVE the verdict from the recorded evidence. The verdict
     written next to a decision must be a pure function of the evidence stored
     WITH that decision: re-applying the documented decision rule to the logged
     numbers must reproduce the recorded GO/NO-GO. If the recorded verdict does
     not follow from its own evidence (someone tampered with the numbers, or the
     rule was applied wrong), this catches it. If the evidence is missing any
     field the rule needs, the verdict is NOT re-derivable and the audit FAILS --
     we never assume a missing number.

  2. Re-running an experiment from the SAME seed and SAME data snapshot reproduces
     the result within a DOCUMENTED tolerance. The charter standard (section 3) is
     explicit: bit-for-bit reproduction is NOT required; DECISION-reproducibility
     is. A reviewer must reach the same verdict even if floats differ in the last
     few digits. So we compare two metric bundles within an explicit relative +
     absolute tolerance that is meant ONLY to absorb float jitter. A genuine
     divergence -- a metric that moved materially, a None-where-a-number-was, or a
     key present in one run but not the other -- FAILS reproduction and is never
     swallowed.

THE SAME-SNAPSHOT PROOF: the data_hash is the fingerprint of the exact data an
experiment ran on. If a re-run's data_hash differs from the logged one, the two
runs did NOT see the same inputs, so it is not a reproduction at all -- the audit
fails regardless of how close the metrics happen to look. Close numbers on
different data are a coincidence, not evidence.

THE DECISION RULE (documented, re-applied verbatim by ``rederive_decision_verdict``):
A decision is GO if and only if all three of these hold in the recorded evidence:
    evidence["verdict"] == "POSITIVE_AFTER_DEFLATION"
    evidence["dsr"] is not None
    evidence["dsr"] >= evidence["threshold"]
Otherwise the verdict is NO_GO. This mirrors the canonical significance decision
(``validation.significance.log_significance_decision``), whose evidence_json is an
``EffectiveSignificanceResult.to_dict()`` carrying exactly {verdict, dsr,
threshold, ...} and which sets the decision verdict to GO only when the deflated
Sharpe verdict is POSITIVE_AFTER_DEFLATION. The extra dsr/threshold check here is
strictly conservative: it re-confirms from the raw numbers that the deflated
Sharpe actually cleared its bar, so a hand-edited "verdict": "POSITIVE..." string
sitting on top of a failing dsr is still caught.

TOLERANCE CONTRACT (documented, applied by ``reproduce_within_tolerance``):
Two numbers ``a`` and ``b`` agree iff ``abs(a - b) <= max(abs_tol, rel_tol *
max(|a|, |b|))`` (defaults ``rel_tol = 1e-6``, ``abs_tol = 1e-9``). ``None`` agrees
ONLY with ``None``; a None-vs-number pair is a mismatch (a metric becoming
uncomputable, or vice versa, is a real divergence). A key present in only one
bundle is a mismatch (the runs reported different things). Non-finite values agree
only with the identical non-finite value: ``+inf`` matches ``+inf``, ``-inf``
matches ``-inf``, and -- documented choice -- ``nan`` is treated as matching
``nan`` so a metric that is honestly "not a number" in both runs reproduces rather
than spuriously failing (the IEEE ``nan != nan`` rule would otherwise flag a
faithful reproduction as a mismatch).

The audit records its outcome as exactly ONE ``kind=reality_check`` trial through
the fail-closed registered-experiment guard, so the reality check itself cannot
run off the books.

Honesty posture is default-FAIL: anything that cannot be honestly re-derived or
reproduced fails the audit; we never paper over a gap. Guards RAISE
``ValueError`` (never a bare ``assert``, which ``python -O`` strips and the suite
is gated under ``-O``). Result objects are frozen dataclasses with JSON-safe
``to_dict``. Stdlib + the registry guard; ASCII-only docstrings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from registry.schema import TrialKind

if TYPE_CHECKING:
    from registry.schema import Decision
    from registry.trial_registry import TrialRegistry

__all__ = [
    "GO_VERDICT",
    "NOGO_VERDICT",
    "RederivationResult",
    "ReproResult",
    "AuditResult",
    "rederive_decision_verdict",
    "reproduce_within_tolerance",
    "audit_reproducibility",
]

# The two verdict strings the platform records on a decision. A re-derivation
# resolves to exactly one of these (or None when the evidence is incomplete).
GO_VERDICT = "GO"
NOGO_VERDICT = "NO_GO"

# The deflated-Sharpe verdict that the documented decision rule treats as a pass.
# Imported by value rather than from deflated_sharpe so this module stays usable
# even if that sibling is briefly absent; the canonical string is fixed.
_POSITIVE_AFTER_DEFLATION = "POSITIVE_AFTER_DEFLATION"

# The evidence fields the decision rule needs to re-derive a verdict. Missing any
# of these means the verdict is NOT re-derivable (default-fail, never assume).
_REQUIRED_EVIDENCE_FIELDS: tuple[str, ...] = ("verdict", "dsr", "threshold")

# A short human description of the rule, recorded on every re-derivation so a
# reviewer sees exactly what was applied.
_RULE_TEXT = (
    "GO iff evidence['verdict'] == 'POSITIVE_AFTER_DEFLATION' AND "
    "evidence['dsr'] is not None AND evidence['dsr'] >= evidence['threshold']; "
    "otherwise NO_GO."
)


@dataclass(frozen=True)
class RederivationResult:
    """The result of re-deriving a decision's verdict from its evidence alone.

    Plain English: did the GO/NO-GO recorded next to a decision actually follow
    from the numbers stored with it? This carries the verdict that was recorded,
    the verdict the documented rule produces when re-applied to the evidence
    (``None`` when the evidence is too incomplete to decide), whether the two
    match, whether the evidence carried everything the rule needs, the names of
    any missing fields, the rule text, and a one-line plain-English reason.

    Fields:
        recorded_verdict: the verdict written on the decision row.
        rederived_verdict: GO/NO_GO recomputed from the evidence, or ``None`` if
            the evidence is incomplete (not re-derivable).
        matched: True iff ``rederived_verdict == recorded_verdict`` (and the
            evidence was complete enough to re-derive at all).
        evidence_complete: True iff the evidence carried every field the rule
            needs (``verdict``, ``dsr``, ``threshold``).
        missing_fields: names of required evidence fields that were absent.
        rule: a short human description of the decision rule re-applied.
        reason: plain-English explanation of the outcome.
    """

    recorded_verdict: str
    rederived_verdict: Optional[str]
    matched: bool
    evidence_complete: bool
    missing_fields: list[str]
    rule: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-strings/bools/list dict (``json.dumps`` round-trips it)."""
        return {
            "recorded_verdict": str(self.recorded_verdict),
            "rederived_verdict": (
                None if self.rederived_verdict is None else str(self.rederived_verdict)
            ),
            "matched": bool(self.matched),
            "evidence_complete": bool(self.evidence_complete),
            "missing_fields": [str(f) for f in self.missing_fields],
            "rule": str(self.rule),
            "reason": str(self.reason),
        }


@dataclass(frozen=True)
class ReproResult:
    """The result of comparing two metric bundles within a documented tolerance.

    Plain English: did the re-run's numbers land close enough to the logged ones
    to count as the same result? This carries whether the bundles reproduced, the
    tolerances used, a per-key diff record (only for keys that were compared as
    numbers), and the names of every key that mismatched.

    Fields:
        reproduced: True iff every compared key agreed and no key was
            missing-on-one-side or None-vs-number.
        rel_tol: the relative tolerance used.
        abs_tol: the absolute tolerance used.
        diffs: list of per-key records, each
            ``{key, logged, recomputed, abs_diff (float|None), within_tol (bool)}``.
            ``abs_diff`` is ``None`` when an absolute difference is not meaningful
            (a non-finite value, or a None-vs-number pair).
        mismatched_keys: names of keys that did not reproduce.
    """

    reproduced: bool
    rel_tol: float
    abs_tol: float
    diffs: list[dict[str, Any]]
    mismatched_keys: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict. Non-finite floats render as their str form.

        ``json.dumps`` emits ``Infinity``/``NaN`` (non-standard JSON) for raw
        float inf/nan, which some strict parsers reject. To keep the persisted
        evidence portable we render any non-finite logged/recomputed value as a
        string (e.g. ``"inf"``, ``"nan"``); finite values stay as floats.
        """
        return {
            "reproduced": bool(self.reproduced),
            "rel_tol": float(self.rel_tol),
            "abs_tol": float(self.abs_tol),
            "diffs": [
                {
                    "key": str(d["key"]),
                    "logged": _json_safe_number(d["logged"]),
                    "recomputed": _json_safe_number(d["recomputed"]),
                    "abs_diff": (None if d["abs_diff"] is None else float(d["abs_diff"])),
                    "within_tol": bool(d["within_tol"]),
                }
                for d in self.diffs
            ],
            "mismatched_keys": [str(k) for k in self.mismatched_keys],
        }


@dataclass(frozen=True)
class AuditResult:
    """The full outcome of one reproducibility + reality-check audit.

    Plain English: the verdict of the whole audit -- did the experiment reproduce
    on the same data, and did its decision verdict follow from its own evidence?
    ``passed`` is the headline: the same snapshot was used (data_hash matched), the
    metrics reproduced within tolerance, and -- if a decision was supplied -- its
    recorded verdict re-derived from its evidence.

    Fields:
        passed: data_hash_match AND reproduced AND (no decision OR verdict matched).
        reproduced: whether the metric bundles reproduced within tolerance.
        data_hash_match: whether the re-run used the same data snapshot.
        verdict_rederivation: the ``RederivationResult.to_dict()`` when a decision
            was supplied, else ``None``.
        rel_tol: the relative tolerance used.
        abs_tol: the absolute tolerance used.
        mismatched_keys: metric keys that did not reproduce.
        reality_check_trial_id: the id of the logged reality_check trial, or
            ``None`` if the audit ran unregistered (opt-out).
    """

    passed: bool
    reproduced: bool
    data_hash_match: bool
    verdict_rederivation: Optional[dict[str, Any]]
    rel_tol: float
    abs_tol: float
    mismatched_keys: list[str]
    reality_check_trial_id: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict (``json.dumps`` round-trips it)."""
        return {
            "passed": bool(self.passed),
            "reproduced": bool(self.reproduced),
            "data_hash_match": bool(self.data_hash_match),
            "verdict_rederivation": (
                None
                if self.verdict_rederivation is None
                else dict(self.verdict_rederivation)
            ),
            "rel_tol": float(self.rel_tol),
            "abs_tol": float(self.abs_tol),
            "mismatched_keys": [str(k) for k in self.mismatched_keys],
            "reality_check_trial_id": (
                None
                if self.reality_check_trial_id is None
                else str(self.reality_check_trial_id)
            ),
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _json_safe_number(value: Any) -> Any:
    """Render a value JSON-safely: non-finite floats become their str form.

    ``json.dumps`` would otherwise emit non-standard ``Infinity``/``NaN`` tokens
    for raw inf/nan. Finite numbers and non-numbers pass through unchanged.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not math.isfinite(float(value)):
        return str(value)
    return value


def _is_number(value: Any) -> bool:
    """True if ``value`` is a real numeric scalar (int/float, but NOT a bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numbers_agree(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    """True iff two numbers agree within the documented tolerance.

    Finite case: ``abs(a - b) <= max(abs_tol, rel_tol * max(|a|, |b|))``.
    Non-finite case: agreement requires the IDENTICAL non-finite value -- ``+inf``
    with ``+inf``, ``-inf`` with ``-inf``, and (documented choice) ``nan`` with
    ``nan``. A finite value never agrees with a non-finite one.
    """
    a = float(a)
    b = float(b)
    a_finite = math.isfinite(a)
    b_finite = math.isfinite(b)
    if a_finite and b_finite:
        return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))
    # At least one is non-finite. Both must be the same flavor of non-finite.
    if a_finite != b_finite:
        return False
    if math.isnan(a) or math.isnan(b):
        # nan matches nan (documented); nan vs +/-inf does not.
        return math.isnan(a) and math.isnan(b)
    # Both +/-inf: must share sign.
    return a == b


# ---------------------------------------------------------------------------
# 1) Verdict re-derivation (verdict is a pure function of logged evidence)
# ---------------------------------------------------------------------------


def rederive_decision_verdict(
    recorded_verdict: str, evidence_json: Optional[dict]
) -> RederivationResult:
    """Re-apply the documented decision rule to the evidence ALONE and compare.

    Plain English: take only the evidence stored with a decision and re-compute
    what the verdict SHOULD be, then check it against the verdict that was actually
    recorded. This is the heart of "a reviewer can reconstruct the GO/NO-GO from
    the records alone." The rule is a pure function of the evidence -- it never
    looks at the recorded verdict to decide the re-derived one.

    The rule (see module docstring): GO iff
    ``evidence['verdict'] == 'POSITIVE_AFTER_DEFLATION'`` AND
    ``evidence['dsr'] is not None`` AND ``evidence['dsr'] >= evidence['threshold']``;
    otherwise NO_GO.

    Default-fail honesty: if ``evidence_json`` is ``None`` or is missing any of the
    required fields (``verdict``, ``dsr``, ``threshold``), the verdict is NOT
    re-derivable. We do NOT assume a missing number -- the result has
    ``evidence_complete = False``, ``rederived_verdict = None``, and
    ``matched = False`` (an audit over this decision fails). A present-but-``None``
    ``dsr`` is the honest "not computable" case: the field IS present, so the
    evidence is complete, and the rule resolves to NO_GO (a None dsr cannot clear
    any threshold). ``threshold`` and ``dsr`` must be real numbers when present;
    a non-numeric value there is treated as a missing (unusable) field.

    Args:
        recorded_verdict: the verdict written on the decision row (GO/NO_GO/...).
        evidence_json: the decision's stored evidence (an
            ``EffectiveSignificanceResult.to_dict()`` shape), or ``None``.

    Returns:
        A ``RederivationResult`` carrying the recorded verdict, the re-derived
        verdict (or ``None``), whether they matched, whether the evidence was
        complete, the missing field names, the rule text, and a reason.
    """
    recorded = str(recorded_verdict)

    if evidence_json is None:
        return RederivationResult(
            recorded_verdict=recorded,
            rederived_verdict=None,
            matched=False,
            evidence_complete=False,
            missing_fields=list(_REQUIRED_EVIDENCE_FIELDS),
            rule=_RULE_TEXT,
            reason=(
                "Evidence is absent (evidence_json is None), so the verdict cannot "
                "be re-derived. Default posture is FAIL: a verdict with no evidence "
                "is not reconstructable."
            ),
        )

    # Determine which required fields are present and usable. ``verdict`` must be
    # present (any value); ``dsr`` must be present (None allowed -- the honest
    # not-computable case); ``threshold`` must be present AND a real number (the
    # bar must be a number for the comparison to mean anything).
    missing: list[str] = []
    if "verdict" not in evidence_json:
        missing.append("verdict")
    if "dsr" not in evidence_json:
        missing.append("dsr")
    if "threshold" not in evidence_json:
        missing.append("threshold")
    else:
        threshold = evidence_json["threshold"]
        if not _is_number(threshold) or not math.isfinite(float(threshold)):
            # Present but unusable as a numeric bar -> treat as missing.
            missing.append("threshold")

    # A present dsr that is neither None nor a usable number is also unusable.
    if "dsr" in evidence_json:
        dsr = evidence_json["dsr"]
        if dsr is not None and not _is_number(dsr):
            if "dsr" not in missing:
                missing.append("dsr")

    if missing:
        return RederivationResult(
            recorded_verdict=recorded,
            rederived_verdict=None,
            matched=False,
            evidence_complete=False,
            missing_fields=missing,
            rule=_RULE_TEXT,
            reason=(
                "Evidence is missing or unusable for field(s) "
                f"{missing}; the verdict is not re-derivable. Default posture is "
                "FAIL: we never assume a missing number."
            ),
        )

    # All required fields present and usable: re-apply the rule.
    ev_verdict = evidence_json["verdict"]
    dsr = evidence_json["dsr"]
    threshold = float(evidence_json["threshold"])

    if dsr is None:
        rederived = NOGO_VERDICT
        reason = (
            "Deflated Sharpe is None (not honestly computable), so it cannot clear "
            "any threshold; the rule re-derives NO_GO."
        )
    elif ev_verdict == _POSITIVE_AFTER_DEFLATION and float(dsr) >= threshold:
        rederived = GO_VERDICT
        reason = (
            f"Evidence verdict is {_POSITIVE_AFTER_DEFLATION} and dsr "
            f"{float(dsr):.6f} >= threshold {threshold:.6f}; the rule re-derives GO."
        )
    else:
        rederived = NOGO_VERDICT
        reason = (
            f"Evidence verdict is {ev_verdict!r} and/or dsr {float(dsr):.6f} < "
            f"threshold {threshold:.6f}; the rule re-derives NO_GO."
        )

    matched = rederived == recorded
    if not matched:
        reason = (
            f"Recorded verdict {recorded!r} does NOT match the verdict re-derived "
            f"from the evidence ({rederived!r}). {reason} The recorded verdict is "
            "not a pure function of its own evidence -- audit FAILS."
        )

    return RederivationResult(
        recorded_verdict=recorded,
        rederived_verdict=rederived,
        matched=matched,
        evidence_complete=True,
        missing_fields=[],
        rule=_RULE_TEXT,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 2) Reproduce within tolerance (decision-reproducibility, not bit-for-bit)
# ---------------------------------------------------------------------------


def reproduce_within_tolerance(
    logged_metrics: dict,
    recomputed_metrics: dict,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> ReproResult:
    """Compare two metric bundles key by key within a documented tolerance.

    Plain English: did the re-run land close enough to the original to count as
    the same result? We walk the UNION of keys across both bundles. For each key:

      - two numbers agree iff ``abs(a - b) <= max(abs_tol, rel_tol*max(|a|,|b|))``;
      - ``None`` agrees ONLY with ``None`` (a None-vs-number pair is a real
        divergence -- a metric became uncomputable, or vice versa -- and mismatches);
      - a key present in only ONE bundle mismatches (the runs reported different
        things);
      - non-finite values agree only with the identical non-finite value
        (``inf`` with ``inf``, ``-inf`` with ``-inf``, and ``nan`` treated as
        matching ``nan`` -- documented in the module docstring).

    The tolerance exists ONLY to absorb float jitter from a re-run; it must never
    swallow a material difference. ``reproduced`` is True iff there are no
    mismatched keys.

    Args:
        logged_metrics: the originally-logged metric bundle.
        recomputed_metrics: the freshly re-computed metric bundle.
        rel_tol: relative tolerance (default 1e-6).
        abs_tol: absolute tolerance (default 1e-9).

    Returns:
        A ``ReproResult`` carrying the reproduced flag, the tolerances, a per-key
        diff list (numeric comparisons only), and the mismatched key names.

    Raises:
        ValueError: if either argument is not a dict, or a tolerance is negative
            or non-finite (a tolerance must be a sane non-negative number).
    """
    if not isinstance(logged_metrics, dict) or not isinstance(recomputed_metrics, dict):
        raise ValueError(
            "logged_metrics and recomputed_metrics must both be dicts; got "
            f"{type(logged_metrics).__name__} and {type(recomputed_metrics).__name__}."
        )
    for name, tol in (("rel_tol", rel_tol), ("abs_tol", abs_tol)):
        if not _is_number(tol) or not math.isfinite(float(tol)) or float(tol) < 0.0:
            raise ValueError(f"{name} must be a finite number >= 0, got {tol!r}.")
    rel_tol = float(rel_tol)
    abs_tol = float(abs_tol)

    diffs: list[dict[str, Any]] = []
    mismatched: list[str] = []

    # Stable, deterministic key order over the union of both bundles.
    all_keys = sorted(set(logged_metrics) | set(recomputed_metrics))

    for key in all_keys:
        present_a = key in logged_metrics
        present_b = key in recomputed_metrics
        a = logged_metrics.get(key)
        b = recomputed_metrics.get(key)

        # A key present in only one bundle is a mismatch (different reports).
        if not (present_a and present_b):
            mismatched.append(key)
            diffs.append(
                {
                    "key": key,
                    "logged": a if present_a else None,
                    "recomputed": b if present_b else None,
                    "abs_diff": None,
                    "within_tol": False,
                }
            )
            continue

        # Both None -> agree.
        if a is None and b is None:
            diffs.append(
                {
                    "key": key,
                    "logged": None,
                    "recomputed": None,
                    "abs_diff": None,
                    "within_tol": True,
                }
            )
            continue

        # None-vs-number (or None-vs-anything) -> mismatch.
        if a is None or b is None:
            mismatched.append(key)
            diffs.append(
                {
                    "key": key,
                    "logged": a,
                    "recomputed": b,
                    "abs_diff": None,
                    "within_tol": False,
                }
            )
            continue

        # Both numeric -> tolerance comparison.
        if _is_number(a) and _is_number(b):
            agree = _numbers_agree(a, b, rel_tol, abs_tol)
            both_finite = math.isfinite(float(a)) and math.isfinite(float(b))
            abs_diff = abs(float(a) - float(b)) if both_finite else None
            diffs.append(
                {
                    "key": key,
                    "logged": float(a),
                    "recomputed": float(b),
                    "abs_diff": abs_diff,
                    "within_tol": agree,
                }
            )
            if not agree:
                mismatched.append(key)
            continue

        # Non-numeric, non-None values (e.g. strings): require exact equality.
        agree = a == b
        diffs.append(
            {
                "key": key,
                "logged": a,
                "recomputed": b,
                "abs_diff": None,
                "within_tol": agree,
            }
        )
        if not agree:
            mismatched.append(key)

    return ReproResult(
        reproduced=len(mismatched) == 0,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        diffs=diffs,
        mismatched_keys=mismatched,
    )


# ---------------------------------------------------------------------------
# 3) The full audit (logs exactly one reality_check trial, fail-closed)
# ---------------------------------------------------------------------------


def audit_reproducibility(
    registry: "TrialRegistry",
    *,
    original_metrics: dict,
    recomputed_metrics: dict,
    original_data_hash: str,
    recomputed_data_hash: str,
    decision: Optional["Decision"] = None,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
    experiment_id: str,
    prereg_id: Optional[str] = None,
    run_metadata: Any = None,
    allow_unregistered: bool = False,
    gate: str = "research",
) -> AuditResult:
    """Audit that an experiment reproduces and its verdict re-derives; log it.

    Plain English: this ties the two honesty checks together and records the
    outcome as a reality_check trial. It (1) confirms the re-run used the SAME data
    snapshot by comparing data hashes, (2) compares the original vs recomputed
    metric bundles within the documented tolerance, and (3) -- if a decision was
    supplied -- re-derives that decision's verdict from its own evidence. The audit
    PASSES only when the same snapshot was used AND the metrics reproduced AND (if a
    decision was given) the recorded verdict re-derived from its evidence.

    THE SAME-SNAPSHOT PROOF: a differing data_hash fails the audit even if the
    metrics look close, because close numbers on different data are not a
    reproduction.

    The audit's outcome is written as exactly ONE ``kind=reality_check`` trial via
    the fail-closed registered-experiment guard, so the reality check cannot run
    off the books. Registration follows the same contract as every other trial:

      - registry + ``prereg_id`` + ``run_metadata`` all supplied -> the trial is
        logged (full args -> exactly one trial);
      - some but not all of those supplied -> ``RegistryError`` (a partial,
        misconfigured registration is never silently downgraded);
      - none supplied and ``allow_unregistered`` False -> ``UnregisteredExperimentError``
        (the guard refuses an off-the-books run);
      - all supplied AND ``allow_unregistered`` True -> ``ValueError`` (asking to
        both register and skip registration is incoherent).

    Under the explicit ``allow_unregistered=True`` opt-out (and no registry args)
    the audit still computes its verdict but logs nothing;
    ``reality_check_trial_id`` is ``None``. That path is for throwaway mechanics
    only and is never admissible evidence.

    Args:
        registry: the ``TrialRegistry`` to log the reality_check trial into (also
            required to look up the pre-registration when registering).
        original_metrics: the metric bundle as originally logged.
        recomputed_metrics: the metric bundle from the re-run.
        original_data_hash: the data fingerprint the original run pinned.
        recomputed_data_hash: the data fingerprint the re-run pinned.
        decision: the ``Decision`` whose verdict is re-derived from its evidence,
            or ``None`` to skip verdict re-derivation. Passed directly so this
            module does not depend on ``registry.get_decision``.
        rel_tol: relative tolerance for metric reproduction (default 1e-6).
        abs_tol: absolute tolerance for metric reproduction (default 1e-9).
        experiment_id: the experiment this audit belongs to (recorded for context).
        prereg_id: the OPEN pre-registration to consume when registering.
        run_metadata: the provenance fingerprint for the logged trial.
        allow_unregistered: explicit, loud opt-out from registration (never
            admissible evidence). Default False.
        gate: recorded for context in the audit outcome (default "research").

    Returns:
        An ``AuditResult`` carrying the pass flag, the reproduced and
        data_hash_match flags, the verdict re-derivation (when a decision was
        supplied), the tolerances, the mismatched keys, and the logged trial id.

    Raises:
        ValueError: from ``reproduce_within_tolerance`` (bad tolerances / non-dict
            metrics), or from the guard if full registry args are combined with
            ``allow_unregistered=True``.
        RegistryError: partial registration (some but not all registry args).
        UnregisteredExperimentError: no registry args and no opt-out.
    """
    # (1) Same-snapshot proof: the re-run must have pinned the SAME data hash.
    data_hash_match = str(original_data_hash) == str(recomputed_data_hash)

    # (2) Decision-reproducibility of the metric bundles within tolerance.
    repro = reproduce_within_tolerance(
        original_metrics, recomputed_metrics, rel_tol=rel_tol, abs_tol=abs_tol
    )

    # (3) Verdict re-derivation from the decision's own evidence, if supplied.
    rederivation: Optional[RederivationResult] = None
    if decision is not None:
        rederivation = rederive_decision_verdict(
            decision.verdict, decision.evidence_json
        )

    verdict_matched = True if rederivation is None else rederivation.matched
    passed = bool(data_hash_match and repro.reproduced and verdict_matched)

    # The audit outcome carried on the logged trial's result_json.
    outcome: dict[str, Any] = {
        "audit": "reproducibility_reality_check",
        "experiment_id": str(experiment_id),
        "gate": str(gate),
        "passed": passed,
        "data_hash_match": bool(data_hash_match),
        "original_data_hash": str(original_data_hash),
        "recomputed_data_hash": str(recomputed_data_hash),
        "reproduced": bool(repro.reproduced),
        "mismatched_keys": list(repro.mismatched_keys),
        "repro": repro.to_dict(),
        "verdict_rederivation": (
            None if rederivation is None else rederivation.to_dict()
        ),
    }

    # --- Fail-closed registration routing (mirror the engine's contract). -----
    reg_args = {
        "registry": registry,
        "prereg_id": prereg_id,
        "run_metadata": run_metadata,
    }
    # ``registry`` is always passed (it is the logging target), so registration is
    # decided by whether prereg_id + run_metadata are present alongside it.
    present = [name for name in ("prereg_id", "run_metadata") if reg_args[name] is not None]
    full = registry is not None and len(present) == 2
    any_optional = len(present) > 0

    reality_check_trial_id: Optional[str] = None

    if full:
        if allow_unregistered:
            raise ValueError(
                "audit_reproducibility was given full registry arguments AND "
                "allow_unregistered=True; these are contradictory -- an audit "
                "cannot both be registered and skip registration. Pass the registry "
                "args to register, OR allow_unregistered=True for a throwaway run, "
                "never both."
            )
        from registry.guard import registered_experiment

        with registered_experiment(
            registry, prereg_id, run_metadata, kind=TrialKind.REALITY_CHECK
        ) as trial_ctx:
            trial_ctx.record_result(outcome)
        reality_check_trial_id = trial_ctx.trial_id
    elif any_optional:
        # Partial registration: never silently downgrade.
        from registry.schema import RegistryError

        missing = [
            name for name in ("prereg_id", "run_metadata") if reg_args[name] is None
        ]
        raise RegistryError(
            "audit_reproducibility was given a PARTIAL registration: "
            f"{', '.join(present)} supplied but {', '.join(missing)} missing. "
            "A registered audit requires registry, prereg_id and run_metadata; the "
            "audit refuses to silently downgrade a partial registration."
        )
    elif allow_unregistered:
        # Throwaway path: compute the verdict but log nothing.
        reality_check_trial_id = None
    else:
        from registry.schema import UnregisteredExperimentError

        raise UnregisteredExperimentError(
            "audit_reproducibility refused: a reality check may not run off the "
            "books. Pass registry + a matching OPEN prereg_id + run_metadata to log "
            "it as a reality_check trial, OR set allow_unregistered=True ONLY for a "
            "throwaway run that is never admissible evidence."
        )

    return AuditResult(
        passed=passed,
        reproduced=repro.reproduced,
        data_hash_match=data_hash_match,
        verdict_rederivation=(None if rederivation is None else rederivation.to_dict()),
        rel_tol=repro.rel_tol,
        abs_tol=repro.abs_tol,
        mismatched_keys=list(repro.mismatched_keys),
        reality_check_trial_id=reality_check_trial_id,
    )
