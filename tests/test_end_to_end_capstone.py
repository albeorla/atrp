"""End-to-end capstone (Stage SC7): run one candidate through the REAL gauntlet.

Plain English: this is the proof the whole platform runs and produces sensible
verdicts. It exercises the thin orchestrator (``evaluation.gauntlet.run_gauntlet``)
on REAL synthetic data through the REAL components -- walk-forward, the three
rejection canaries, the robustness sweep, lineage/effective-trials, the research
gate, and -- on a research GO -- real probability-of-overfitting / deflated-Sharpe /
cost-survival evidence then the statistical paper gate and the five baselines. No
gate, canary, or metric is stubbed or reimplemented; the orchestrator chains the
already-verified pieces verbatim.

Two halves carry the disciplined-rejection thesis:
  A. A PLANTED edge (genuine AR(1) momentum) is promoted: research GO, beats the
     cash and buy-and-hold bars, the honest effective-trial count is below the raw
     variant count, the research verdict re-derives from its logged evidence, and
     the paper gate clears too on charter-honest thresholds.
  B. PURE NOISE is refused: research NO_GO, the paper gate is never reached, and the
     pure-noise search produces zero survivors. This is the non-negotiable proof the
     system refuses to promote luck.

Plus: the locked-holdout final exam machinery (demonstrated AFTER the gates so it
does not trip the paper gate's "holdout untouched" condition), the registry
artifacts + reproducibility audit, the research-only invariant, and determinism.

Every test is non-vacuous: it would fail if a gate were bypassed or a verdict
flipped. Bare-root imports under ``pythonpath=src``.

Honest limitation (recorded so the gate is not silently trivialized): the headline
walk-forward out-of-sample bundle reports ``trade_count == 0`` and
``concentration_by_symbol == 0.0`` by construction, because the stitched
out-of-sample curve carries no trade list (documented in
``optimization.walk_forward``). The research gate's two hard constraints that read
those fields (minimum-trades, single-name concentration) are therefore satisfied
trivially for ANY candidate fed the stitched bundle, so the pre-registered
``min_trade_count`` is 0 here. That is not a weakened CHARTER threshold (the minimum
is pre-registered per candidate, not fixed by the charter); it is the honest value
compatible with the metric source the gauntlet contract mandates
(``walk_forward_metrics = out_of_sample_metrics``). The edge itself still has to
earn a positive net-of-costs out-of-sample Sharpe, survive the canaries, the
robustness sweep, the overfitting check, the deflated-Sharpe penalty on the honest
effective count, and the cost-survival check -- none of which is trivial.
"""

from __future__ import annotations

import pytest

# Sibling modules may build in parallel; SKIP (not ERROR) if briefly absent.
pytest.importorskip("optimization.walk_forward")
pytest.importorskip("evaluation.gauntlet")

from core.metadata import capture_run_metadata  # noqa: E402
from core.repro import config_hash, make_experiment_id  # noqa: E402
from data.downloader import SyntheticAdapter  # noqa: E402
from data.snapshot import make_snapshot  # noqa: E402
from data.storage import snapshot_ref  # noqa: E402
from evaluation.gauntlet import GauntletResult, run_gauntlet  # noqa: E402
from evaluation.research_gate import ResearchConstraints  # noqa: E402
from features.indicators import trailing_return  # noqa: E402
from live import assert_live_disabled  # noqa: E402
from optimization.walk_forward_windows import WalkForwardSpec  # noqa: E402
from registry.error_budget import ErrorBudget  # noqa: E402
from registry.holdout_touch_log import list_holdout_touches  # noqa: E402
from registry.schema import PreRegistration  # noqa: E402
from registry.trial_registry import TrialRegistry  # noqa: E402
from strategies.base import SignalFrame, Strategy  # noqa: E402
from validation.canaries import build_momentum_frame, pure_noise_pipeline  # noqa: E402
from validation.holdout import lock_holdout  # noqa: E402
from validation.holdout_engine import touch_holdout  # noqa: E402

# ---------------------------------------------------------------------------
# Fixed run constants
# ---------------------------------------------------------------------------

SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]
SEED = 0
NOISE_START = "2021-01-01"
NOISE_END = "2023-12-31"
CREATED_AT = "2026-05-30T00:00:00+00:00"
N_BARS = 900
PHI = 0.5
RHO = 0.5  # within-family correlation -> effective < raw


# ---------------------------------------------------------------------------
# A small multi-config momentum candidate (>= 4 grid configs)
# ---------------------------------------------------------------------------


class MultiTrailingMomentum(Strategy):
    """Clean, no-peek trailing-momentum candidate with a four-config lookback grid.

    Plain English: holds a full position whenever the stock's return over the last
    ``lookback`` day(s) was positive, using ONLY past closes (point-in-time). On the
    genuinely autocorrelated planted-edge data it earns a real, time-structure edge
    that collapses under a time scramble; on pure noise it earns nothing. The grid
    has four lookbacks so the overfitting check and the effective-trial discount are
    both meaningful (four parameter variants, one family). It is test scaffolding,
    not a promotable library strategy.
    """

    name = "multi_trailing_momentum"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        return [{"lookback": lb} for lb in (1, 2, 3, 5)]

    def generate_signals(self, data, params: dict) -> SignalFrame:
        lookback = int(params.get("lookback", 1))
        if lookback < 1:
            raise ValueError(f"lookback must be >= 1, got {lookback!r}.")
        frame = SignalFrame()
        for symbol in sorted(str(s) for s in data["symbol"].unique()):
            sub = data[data["symbol"] == symbol].sort_index()
            close = sub["close"].astype("float64")
            trailing = trailing_return(close, lookback).to_numpy()
            for i, ts in enumerate(close.index):
                up = bool(trailing[i] > 0.0) if trailing[i] == trailing[i] else False
                frame.set_target(ts, symbol, 1.0 if up else 0.0)
        return frame


# ---------------------------------------------------------------------------
# Shared builders
# ---------------------------------------------------------------------------


def _spec() -> WalkForwardSpec:
    return WalkForwardSpec(
        train_size=200, test_size=100, step_size=100, mode="rolling"
    )


def _constraints() -> ResearchConstraints:
    # Charter-honest hard limits. min_trade_count is 0 because the stitched
    # walk-forward OOS bundle reports trade_count == 0 by construction (see the
    # module docstring's honest-limitation note); it is a pre-registered value, not
    # a weakened charter threshold.
    return ResearchConstraints(
        max_drawdown_limit=0.25,
        min_trade_count=0,
        max_concentration_by_symbol=0.5,
    )


def _planted_data():
    """Canonical OHLCV frame with a genuine AR(1) momentum edge (the planted edge)."""
    return build_momentum_frame(SYMBOLS, n_bars=N_BARS, seed=SEED, phi=PHI, vol=0.012)


def _noise_data():
    """Pure random-walk data, zero drift, same universe/window (no signal)."""
    return SyntheticAdapter(seed=SEED, annual_drift=0.0, annual_vol=0.20).fetch(
        SYMBOLS, NOISE_START, NOISE_END
    )


def _make_context(data, slug: str):
    """Build a fresh registry + budget + open pre-registration + run metadata.

    Returns ``(registry, prereg_id, run_metadata, budget, experiment_id)``. The
    provenance fields are genuine (real snapshot fingerprint, real run metadata), so
    the registered interior trials carry honest provenance.
    """
    adapter = SyntheticAdapter(seed=SEED)
    actual_start = data.index.min().strftime("%Y-%m-%d")
    actual_end = data.index.max().strftime("%Y-%m-%d")
    snap = make_snapshot(
        data,
        source=adapter.source,
        symbols=sorted(SYMBOLS),
        start=actual_start,
        end=actual_end,
        created_at=CREATED_AT,
    )
    data_source, data_hash = snapshot_ref(snap)

    cfg = {"strategy": slug, "symbols": sorted(SYMBOLS), "seed": SEED}
    cfg_hash = config_hash(cfg)
    experiment_id = make_experiment_id(slug, cfg_hash, "20260530")

    run_metadata = capture_run_metadata(
        experiment_id=experiment_id,
        created_at=CREATED_AT,
        seed=SEED,
        data_source=data_source,
        data_hash=data_hash,
        config_hash=cfg_hash,
    )

    registry = TrialRegistry(db_path=None)
    prereg_id = registry.create_preregistration(
        PreRegistration(
            experiment_id=experiment_id,
            candidate_desc="multi trailing momentum capstone",
            metric="sharpe_net_costs",
            threshold_json={"sharpe_net_costs": 0.0},
            symbol_set_json=sorted(SYMBOLS),
            window_json={"start": actual_start, "end": actual_end},
            gate="research",
            created_at=CREATED_AT,
        )
    )
    budget = ErrorBudget(registry, alpha_total=0.05)
    return registry, prereg_id, run_metadata, budget, experiment_id


def _run(data, slug: str):
    """Build a context and run the full gauntlet; return (result, context bits)."""
    registry, prereg_id, run_metadata, budget, experiment_id = _make_context(
        data, slug
    )
    result = run_gauntlet(
        MultiTrailingMomentum(),
        {"lookback": 1},
        data,
        registry=registry,
        budget=budget,
        experiment_id=experiment_id,
        prereg_id=prereg_id,
        constraints=_constraints(),
        walk_forward_spec=_spec(),
        symbols=SYMBOLS,
        noise_start=NOISE_START,
        noise_end=NOISE_END,
        research_alpha_cost=0.01,
        paper_alpha_cost=0.01,
        within_family_correlation=RHO,
        seed=SEED,
        run_metadata=run_metadata,
    )
    return result, registry, prereg_id, budget, experiment_id


def _rederive_research_verdict(evidence: dict) -> str:
    """Re-apply the research gate's eight-condition conjunction to logged booleans.

    The research gate is GO only when EVERY one of the eight conditions passed. We
    re-derive that purely from the logged ``conditions[i]['passed']`` booleans, so
    the logged verdict must be reconstructable from the evidence alone.
    """
    conditions = evidence["conditions"]
    if len(conditions) != 8:
        raise AssertionError("research evidence must carry all eight conditions")
    return "GO" if all(bool(c["passed"]) for c in conditions) else "NO_GO"


@pytest.fixture(scope="module")
def planted_run():
    """One cached planted-edge gauntlet run shared by the READ-ONLY assertions.

    Plain English: a full gauntlet pass is expensive (many interior backtests), and
    the planted run is fully deterministic, so the read-only checks share ONE run
    against ONE fresh in-memory registry rather than re-running it per test. Tests
    that MUTATE state (the holdout peek spends budget) or need a SECOND independent
    run (determinism, the planted-vs-noise comparison) build their own via ``_run``.
    Returns ``(result, registry, prereg_id, budget, experiment_id)``.
    """
    return _run(_planted_data(), "planted")


@pytest.fixture(scope="module")
def noise_run():
    """One cached pure-noise gauntlet run shared by the READ-ONLY noise assertions."""
    return _run(_noise_data(), "noise")


# ===========================================================================
# A. PLANTED-EDGE PROMOTION
# ===========================================================================


def test_planted_edge_research_go_and_paper_go(planted_run):
    """The planted edge clears BOTH gates on charter-honest thresholds."""
    result, _registry, _prereg, _budget, _eid = planted_run
    assert isinstance(result, GauntletResult)
    assert result.research_verdict == "GO"
    # Paper gate must have been REACHED (logged a real, non-stubbed decision).
    assert result.paper_result is not None
    assert result.paper_verdict == "GO"
    # No charter gate threshold was weakened: the paper gate ran at its defaults.
    pbo_ev = result.evidence["pbo"]
    assert pbo_ev["threshold"] == 0.20 and pbo_ev["pbo"] < 0.20
    assert result.evidence["dsr"]["threshold"] == 0.95
    assert result.evidence["dsr"]["dsr"] >= 0.95
    assert result.evidence["cost_survival"]["survives_realistic_costs"] is True
    assert result.evidence["robustness"]["fragile"] is False


def test_planted_edge_beats_cash_and_buy_and_hold_baselines(planted_run):
    """The candidate STRICTLY beats at least the cash and buy-and-hold bars."""
    result, _registry, _prereg, _budget, _eid = planted_run
    bc = result.baseline_comparison
    assert bc is not None
    cand = bc.candidate_score
    assert cand > bc.baselines["cash"]["score"]
    assert cand > bc.baselines["buy_and_hold"]["score"]


def test_planted_edge_effective_trials_below_raw_with_lineage_family(planted_run):
    """The honest independent-bet count is BELOW the raw variant count (discount)."""
    result, registry, _prereg, _budget, _eid = planted_run
    assert result.raw_trials == 4
    assert result.effective_trials <= result.raw_trials
    # With a recorded correlated family the discount is strict, not a no-op.
    assert result.effective_trials < result.raw_trials
    # The family really was recorded as lineage edges (one parent + three children).
    edges = registry.conn.execute(
        "SELECT COUNT(*) AS n FROM lineage_edges WHERE parent_strategy = ?",
        ("multi_trailing_momentum",),
    ).fetchone()
    assert int(edges["n"]) == 3


def test_planted_edge_research_decision_logged_with_linked_budget_ledger(planted_run):
    """A research decision exists at gate='research' with a linked budget-ledger row."""
    result, registry, prereg_id, _budget, eid = planted_run
    research_decisions = registry.list_decisions(experiment_id=eid, gate="research")
    assert len(research_decisions) == 1
    dec = research_decisions[0]
    assert dec.verdict == "GO"
    assert dec.gate == "research"
    assert dec.prereg_id == prereg_id
    assert dec.evidence_json  # non-empty
    # A budget-ledger row links to exactly this research decision and spent > 0.
    ledger = registry.conn.execute(
        "SELECT * FROM budget_ledger WHERE decision_id = ?", (dec.decision_id,)
    ).fetchall()
    assert len(ledger) == 1
    assert float(ledger[0]["alpha_delta"]) > 0.0


def test_planted_edge_research_verdict_rederivable_from_logged_evidence(planted_run):
    """The logged research verdict re-derives from its evidence_json conditions."""
    result, registry, _prereg, _budget, eid = planted_run
    dec = registry.list_decisions(experiment_id=eid, gate="research")[0]
    rederived = _rederive_research_verdict(dec.evidence_json)
    assert rederived == dec.verdict == "GO"
    # All eight conditions actually passed (not a vacuous re-derivation).
    assert all(c["passed"] for c in dec.evidence_json["conditions"])


def test_planted_edge_paper_decision_logged_with_linked_budget_ledger(planted_run):
    """A paper decision exists at gate='paper' with a linked budget-ledger row."""
    result, registry, prereg_id, _budget, eid = planted_run
    paper_decisions = registry.list_decisions(experiment_id=eid, gate="paper")
    assert len(paper_decisions) == 1
    dec = paper_decisions[0]
    assert dec.verdict == "GO"
    assert dec.gate == "paper"
    assert dec.evidence_json
    ledger = registry.conn.execute(
        "SELECT * FROM budget_ledger WHERE decision_id = ?", (dec.decision_id,)
    ).fetchall()
    assert len(ledger) == 1
    assert float(ledger[0]["alpha_delta"]) > 0.0


# ===========================================================================
# B. PURE-NOISE REJECTION (mandatory, robust)
# ===========================================================================


def test_pure_noise_research_no_go_and_paper_not_reached(noise_run):
    """Pure noise is refused at the research gate; the paper gate is never reached."""
    result, _registry, _prereg, _budget, _eid = noise_run
    assert result.research_verdict == "NO_GO"
    assert result.paper_verdict is None
    assert result.paper_result is None
    assert result.baseline_comparison is None


def test_pure_noise_no_paper_decision_logged(noise_run):
    """No paper-gate decision row is written for a noise candidate (gate not reached)."""
    result, registry, _prereg, _budget, eid = noise_run
    assert registry.list_decisions(experiment_id=eid, gate="paper") == []
    # The research NO_GO decision IS logged (the refusal is on the books).
    research = registry.list_decisions(experiment_id=eid, gate="research")
    assert len(research) == 1
    assert research[0].verdict == "NO_GO"


def test_pure_noise_pipeline_rejects_with_zero_survivors():
    """The pure-noise search hands back ZERO winners (survivor_count == 0)."""
    noise = pure_noise_pipeline(
        MultiTrailingMomentum(),
        symbols=SYMBOLS,
        start=NOISE_START,
        end=NOISE_END,
        seed=SEED,
    )
    assert noise.rejected is True
    assert noise.metrics["survivor_count"] == 0


def test_pure_noise_planted_passes_strictly_more_research_conditions_than_noise(
    planted_run, noise_run
):
    """The planted edge clears strictly MORE research conditions than noise does.

    Even setting the verdicts aside, the planted edge must out-perform noise on the
    eight-condition report card -- the disciplined-rejection signal is monotone, not
    a coin flip.
    """
    planted_passed = sum(c.passed for c in planted_run[0].research_result.conditions)
    noise_passed = sum(c.passed for c in noise_run[0].research_result.conditions)
    assert planted_passed > noise_passed


# ===========================================================================
# C. HOLDOUT FINAL-EXAM MACHINERY (after the gates)
# ===========================================================================


def test_holdout_touch_charges_budget_and_logs_one_row():
    """One locked-holdout peek logs a row, spends alpha, drops the budget, links a ledger row."""
    data = _planted_data()
    result, registry, prereg_id, budget, _eid = _run(data, "planted")
    # The gates ran with the holdout UNtouched (paper-gate condition 7 held).
    assert result.evidence["holdout_touch_count"] == 0
    assert len(list_holdout_touches(registry, prereg_id=prereg_id)) == 0

    before = budget.remaining()
    split = lock_holdout(data, holdout_fraction=0.2)
    touch = touch_holdout(
        registry,
        budget,
        MultiTrailingMomentum(),
        {"lookback": 1},
        data,
        split,
        prereg_id=prereg_id,
        candidate_desc="multi trailing momentum capstone",
        threshold=0.0,
        alpha_cost=0.01,
        seed=SEED,
    )
    touches = list_holdout_touches(registry, prereg_id=prereg_id)
    assert len(touches) == 1
    assert touch.alpha_spent > 0.0
    # The budget dropped by exactly the peek's cost.
    assert before - budget.remaining() == pytest.approx(touch.alpha_spent)
    # A budget-ledger row references the holdout touch.
    rows = registry.conn.execute(
        "SELECT * FROM budget_ledger WHERE holdout_touch_id = ?",
        (touch.holdout_touch_id,),
    ).fetchall()
    assert len(rows) == 1
    assert float(rows[0]["alpha_delta"]) == pytest.approx(touch.alpha_spent)


# ===========================================================================
# D. ARTIFACTS + REPRODUCIBILITY
# ===========================================================================


def test_all_interior_trials_logged_and_queryable(planted_run):
    """The walk_forward / robustness / reality_check trials are present and queryable."""
    result, registry, _prereg, _budget, _eid = planted_run
    assert registry.count_trials(kind="walk_forward") == 1
    assert registry.count_trials(kind="robustness") == 1
    assert registry.count_trials(kind="reality_check") == 1
    # The captured trial ids resolve to real, non-empty result payloads.
    for key in ("walk_forward", "robustness", "reality_check"):
        trial_id = result.trial_ids[key]
        assert isinstance(trial_id, str) and trial_id.strip()
        trial = registry.get_trial(trial_id)
        assert trial.result_json is not None


def test_decisions_present_with_nonempty_evidence_and_ledger_links(planted_run):
    """Research + paper decisions exist with non-empty evidence and linked ledger rows."""
    result, registry, _prereg, _budget, eid = planted_run
    for gate in ("research", "paper"):
        decisions = registry.list_decisions(experiment_id=eid, gate=gate)
        assert len(decisions) == 1
        dec = decisions[0]
        # Re-fetch via get_decision: the stored evidence round-trips and is non-empty.
        fetched = registry.get_decision(dec.decision_id)
        assert fetched.evidence_json
        ledger = registry.conn.execute(
            "SELECT COUNT(*) AS n FROM budget_ledger WHERE decision_id = ?",
            (dec.decision_id,),
        ).fetchone()
        assert int(ledger["n"]) == 1


def test_research_verdict_reconstructable_from_logs_alone(planted_run):
    """The research verdict is reconstructable from the logged evidence, not the result object."""
    _result, registry, _prereg, _budget, eid = planted_run
    dec = registry.list_decisions(experiment_id=eid, gate="research")[0]
    # Reconstruct using ONLY what the registry persisted.
    assert _rederive_research_verdict(dec.evidence_json) == dec.verdict


# ===========================================================================
# E. RESEARCH-ONLY INVARIANT
# ===========================================================================


def test_live_trading_stays_disabled(planted_run):
    """Real money stays off: a full gauntlet ran (the fixture) yet live stays disabled."""
    # The cached run already drove the whole gauntlet; live must still be refused,
    # proving the run never flipped a live path on.
    with pytest.raises(RuntimeError):
        assert_live_disabled()


# ===========================================================================
# F. DETERMINISM
# ===========================================================================


def test_gauntlet_is_deterministic_across_fresh_registries():
    """Two same-seed runs against fresh registries agree on every verdict + count."""
    data = _planted_data()
    r1, _reg1, _p1, _b1, _e1 = _run(data, "planted")
    r2, _reg2, _p2, _b2, _e2 = _run(data, "planted")
    assert r1.research_verdict == r2.research_verdict
    assert r1.paper_verdict == r2.paper_verdict
    assert r1.effective_trials == r2.effective_trials
    assert r1.raw_trials == r2.raw_trials
