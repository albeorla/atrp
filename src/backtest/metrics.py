"""Performance metrics computed from an equity curve and a trade list.

Plain English: once the engine has replayed a strategy and produced the running
account value over time plus the list of trades it made, this module turns those
two things into the headline numbers a reviewer judges the strategy by: how good
the risk-adjusted return was (Sharpe), how deep the worst loss got (max
drawdown), how much trading churned (turnover), how lopsided the trading was
toward a single name (concentration), how many trades happened, the ratio of
money won to money lost (profit factor), and how often the strategy actually held
a position (exposure).

The single most important honesty rule lives here. The platform's PRIMARY
ranking number is the deflated Sharpe ratio NET OF REALISTIC COSTS - a Sharpe
that has been knocked down to account for how many strategies/parameter sets were
tried, because trying enough things guarantees something looks good by luck. That
deflation needs the registry's effective-trial count, which is only known at the
DECISION layer (not here, where one backtest has no idea how many sibling trials
were run). So ``dsr_adjusted_sharpe`` is deliberately returned as ``None`` here and
documented as NOT COMPUTED AT THIS LAYER. The actual deflated Sharpe is computed in
``validation.significance`` (Stage 9): it takes this bundle's ``sharpe_net_costs``,
de-annualizes it, and feeds it to ``validation.deflated_sharpe`` with the
correlation-aware effective-trial count from ``registry.effective_trials``. We do
NOT fabricate a deflated Sharpe number here, because a made-up "the strategy
survived multiple-testing" claim is exactly the overclaim this whole platform
exists to catch. The raw, net-of-costs Sharpe we DO compute (``sharpe_net_costs``)
is an INPUT to that deflation, never a substitute for it.

The other metrics (max drawdown, turnover, concentration, trade count, profit
factor, exposure) are HARD-CONSTRAINT REPORTS, not score addends - the promotion
gates check them as pass/fail thresholds, they are never summed into a score
(charter section 7).

Guards RAISE ``ValueError`` (never bare ``assert``, which ``python -O`` strips).

Stage 4: numpy/pandas are used. No look-ahead is possible here - every metric is
a backward-looking summary of an already-realized equity curve and trade list.
There is no full-sample normalization that feeds back into a decision; these are
end-of-run report numbers.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_PERIODS_PER_YEAR",
    "PROFIT_FACTOR_NO_LOSS",
    "METRIC_KEYS",
    "compute_metrics",
]

# Annualization factor for daily bars. Sharpe is annualized by multiplying the
# per-period Sharpe by sqrt(periods_per_year); 252 trading days is the daily
# convention. Callers with non-daily bars pass a matching periods_per_year.
DEFAULT_PERIODS_PER_YEAR = 252

# Convention for profit_factor when there are winning trades but ZERO losing
# ones: there is no finite ratio (division by zero), so we report +inf. This is
# honest - "no losses observed" is exactly +inf gross-profit / gross-loss - and
# the promotion gate treats it as "needs more evidence" rather than a free pass.
PROFIT_FACTOR_NO_LOSS = math.inf

# The metric bundle keys this module emits (the shared Stage 4 contract).
METRIC_KEYS = (
    "sharpe_net_costs",
    "max_drawdown",
    "turnover",
    "concentration_by_symbol",
    "trade_count",
    "profit_factor",
    "exposure",
    "dsr_adjusted_sharpe",
)


def _as_equity_series(equity_curve) -> pd.Series:
    """Coerce the equity curve into a float64 pandas Series, validating shape.

    Plain English: the equity curve must be a real, ordered run of account
    values. We accept a pandas Series (its index is the timestamps) and refuse
    anything that is not 1-D, so a malformed curve fails loudly here instead of
    producing a silently-wrong metric.

    Raises:
        ValueError: if ``equity_curve`` is not a pandas Series or is not 1-D.
    """
    if not isinstance(equity_curve, pd.Series):
        raise ValueError(
            "equity_curve must be a pandas Series indexed by timestamp, got "
            f"{type(equity_curve).__name__}."
        )
    if equity_curve.ndim != 1:
        raise ValueError(
            f"equity_curve must be 1-D, got ndim={equity_curve.ndim}."
        )
    return equity_curve.astype("float64")


def sharpe_net_costs(
    equity_curve, *, periods_per_year: int = DEFAULT_PERIODS_PER_YEAR
) -> float:
    """Annualized Sharpe ratio of the equity-curve returns.

    Plain English: how much return the strategy earned per unit of bounciness,
    scaled up to an annual figure. We take the period-over-period percent change
    of the account value (these returns are ALREADY net of trading costs because
    the engine subtracted each trade's cost as it built the curve), compute their
    mean and standard deviation, divide, and annualize.

    Annualization: ``mean / std * sqrt(periods_per_year)`` using the SAMPLE
    standard deviation (``ddof = 1``), matching the realized-volatility
    convention used elsewhere in the platform. For daily bars
    ``periods_per_year = 252``, so the factor is ``sqrt(252)``.

    Zero-variance convention (documented choice): if there are fewer than two
    returns, or every return is identical (std == 0), the Sharpe ratio is
    undefined (0/0 or x/0). We return ``0.0`` rather than NaN or +inf. Rationale:
    a flat or near-constant equity curve carries no risk-adjusted EDGE evidence,
    and the platform's default verdict is NO-GO, so the honest, conservative
    report is "no demonstrated risk-adjusted return" = 0.0, not an infinite
    Sharpe that would flatter a do-nothing strategy. This choice is asserted in
    the tests.

    Raises:
        ValueError: if ``periods_per_year`` is not a positive integer, or the
            equity curve is malformed (see ``_as_equity_series``).
    """
    if not isinstance(periods_per_year, (int, np.integer)) or periods_per_year < 1:
        raise ValueError(
            f"periods_per_year must be an integer >= 1, got {periods_per_year!r}."
        )
    s = _as_equity_series(equity_curve)
    returns = s.pct_change().dropna()
    if len(returns) < 2:
        return 0.0
    std = returns.std(ddof=1)
    if not np.isfinite(std) or std == 0.0:
        return 0.0
    mean = returns.mean()
    return float(mean / std * math.sqrt(periods_per_year))


def max_drawdown(equity_curve) -> float:
    """Worst peak-to-trough decline of the equity curve, as a fraction.

    Plain English: from any high-water mark in the account value, what was the
    deepest drop before recovering? This is the single most painful loss the
    strategy would have put a holder through.

    Sign convention (documented choice): returned as a NON-POSITIVE fraction.
    A 25% peak-to-trough fall returns ``-0.25``; a curve that only ever rises
    returns ``0.0``. We keep the sign so the number reads as a loss and so a
    promotion gate can compare it directly against a negative threshold
    (e.g. reject if ``max_drawdown < -0.30``). Callers wanting the magnitude take
    ``abs(...)``.

    Edge cases: an empty curve or a single point returns ``0.0`` (no drawdown is
    observable). Non-positive running peaks would make the fraction meaningless,
    so the computation guards against a non-finite division by treating it as
    ``0.0`` for that step.
    """
    s = _as_equity_series(equity_curve)
    if len(s) < 2:
        return 0.0
    running_peak = s.cummax()
    # drawdown_t = equity_t / peak_t - 1, which is <= 0. Where the running peak is
    # not strictly positive the ratio is undefined; treat those steps as 0 drop.
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = s / running_peak - 1.0
    drawdown = drawdown.where(running_peak > 0.0, 0.0)
    drawdown = drawdown.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    worst = float(drawdown.min())
    # Clamp tiny positive float noise (peak==equity at the high) to exactly 0.0.
    return min(worst, 0.0)


def _normalize_trades(trades) -> pd.DataFrame:
    """Coerce the trade list into a uniform DataFrame for metric computation.

    Plain English: the engine may hand us trades either as a list of ``Trade``
    objects or as a DataFrame; either way we turn it into one tidy table with the
    columns the metrics need. ``Trade`` carries ``fill_price``; a DataFrame uses
    the shared-contract column name ``price`` - we accept either and standardize
    on an internal ``price`` column.

    Returns a DataFrame with columns ``timestamp, symbol, quantity, price, cost,
    side`` (possibly empty). Raises on a clearly malformed trade container.

    Raises:
        ValueError: if a DataFrame is missing a required column, or an element of
            a list is not a Trade-shaped object.
    """
    required = ("timestamp", "symbol", "quantity", "cost", "side")
    empty = pd.DataFrame(
        columns=["timestamp", "symbol", "quantity", "price", "cost", "side"]
    )

    if isinstance(trades, pd.DataFrame):
        if len(trades) == 0:
            return empty
        # Accept either 'price' (DataFrame contract) or 'fill_price' (Trade field).
        price_col = (
            "price"
            if "price" in trades.columns
            else ("fill_price" if "fill_price" in trades.columns else None)
        )
        missing = [c for c in required if c not in trades.columns]
        if price_col is None:
            missing.append("price")
        if missing:
            raise ValueError(
                f"trades DataFrame is missing required columns: {sorted(set(missing))}. "
                "Required: timestamp, symbol, quantity, price (or fill_price), cost, side."
            )
        out = pd.DataFrame(
            {
                "timestamp": trades["timestamp"].to_numpy(),
                "symbol": trades["symbol"].to_numpy(),
                "quantity": trades["quantity"].astype("float64").to_numpy(),
                "price": trades[price_col].astype("float64").to_numpy(),
                "cost": trades["cost"].astype("float64").to_numpy(),
                "side": trades["side"].to_numpy(),
            }
        )
        # Preserve an explicit realized-P&L column when the engine attached one;
        # profit_factor prefers it over the cash-flow fallback.
        if "pnl" in trades.columns:
            out["pnl"] = trades["pnl"].astype("float64").to_numpy()
        return out

    # Otherwise: an iterable of Trade-shaped objects.
    rows = list(trades)
    if not rows:
        return empty
    records = []
    for t in rows:
        missing = [
            attr
            for attr in ("timestamp", "symbol", "quantity", "fill_price", "cost", "side")
            if not hasattr(t, attr)
        ]
        if missing:
            raise ValueError(
                f"trade element {t!r} is missing required attributes: {missing}. "
                "Expected a Trade(timestamp, symbol, quantity, fill_price, cost, side)."
            )
        record = {
            "timestamp": t.timestamp,
            "symbol": t.symbol,
            "quantity": float(t.quantity),
            "price": float(t.fill_price),
            "cost": float(t.cost),
            "side": t.side,
        }
        # Carry an explicit realized P&L if the engine attached one to the Trade
        # (Trade has no pnl field by default; the engine may set it as an extra
        # attribute). profit_factor prefers it over the cash-flow fallback.
        if hasattr(t, "pnl"):
            record["pnl"] = float(t.pnl)
        records.append(record)
    df = pd.DataFrame.from_records(records)
    # If only SOME trades carried a pnl, a partial column would silently mix
    # explicit P&L with NaN; that is a contract violation, so refuse it.
    if "pnl" in df.columns and df["pnl"].isna().any():
        raise ValueError(
            "some trades carry an explicit pnl and others do not; provide pnl on "
            "all trades or none (mixing fabricates a P&L signal)."
        )
    return df


def _traded_notional(trades_df: pd.DataFrame) -> pd.Series:
    """Per-trade traded notional = abs(quantity) * price (cash value moved)."""
    return trades_df["quantity"].abs() * trades_df["price"]


def turnover(equity_curve, trades) -> float:
    """Total traded notional divided by average account value.

    Plain English: how much trading the strategy did relative to its size. We add
    up the cash value of every trade (shares times price, ignoring direction) and
    divide by the average account value over the run. A turnover of 2.0 means the
    strategy churned through roughly twice its capital in trades over the period.

    Definition (documented): ``sum(abs(quantity) * price) / mean(equity_curve)``.
    Returns ``0.0`` when there were no trades. Raises if the average equity is not
    strictly positive (a non-positive denominator would fabricate a meaningless
    ratio - the engine should never produce a zero/negative average account
    value, so this fails loudly).

    Raises:
        ValueError: if the average equity over the curve is <= 0.
    """
    s = _as_equity_series(equity_curve)
    trades_df = _normalize_trades(trades)
    if len(trades_df) == 0:
        return 0.0
    avg_equity = float(s.mean())
    if not np.isfinite(avg_equity) or avg_equity <= 0.0:
        raise ValueError(
            f"average equity must be > 0 to compute turnover, got {avg_equity!r}."
        )
    total_notional = float(_traded_notional(trades_df).sum())
    return total_notional / avg_equity


def concentration_by_symbol(trades) -> float:
    """Largest share of total traded notional going to any single symbol (0..1).

    Plain English: did the strategy spread its trading across names, or pour most
    of it into one? We total the cash traded per symbol, then report the biggest
    single symbol's slice of the whole. ``1.0`` means every trade was in one
    symbol; ``0.5`` means the busiest symbol accounted for half the trading.

    Definition (documented): ``max_over_symbol(sum abs(quantity)*price) /
    total(sum abs(quantity)*price)``. Returns ``0.0`` when there were no trades
    (no concentration is observable). If the total traded notional is zero
    (e.g. trades all at price 0, which the engine should never emit), returns
    ``0.0`` rather than dividing by zero.
    """
    trades_df = _normalize_trades(trades)
    if len(trades_df) == 0:
        return 0.0
    notional = _traded_notional(trades_df)
    total = float(notional.sum())
    if total <= 0.0:
        return 0.0
    per_symbol = notional.groupby(trades_df["symbol"]).sum()
    return float(per_symbol.max() / total)


def trade_count(trades) -> int:
    """Number of fills in the run (each Trade / DataFrame row is one fill)."""
    return int(len(_normalize_trades(trades)))


def profit_factor(trades) -> float:
    """Gross profit divided by gross loss across trades.

    Plain English: for every dollar the strategy lost on its losing trades, how
    many dollars did it make on its winning trades? Above 1.0 is net profitable;
    below 1.0 is net losing.

    Definition (documented): we treat each fill's CASH cost as the realized P&L
    contribution we have on hand at the metrics layer - winning trades reduce
    cost / losing trades... NOTE on scope below. Concretely, this estimator uses
    the only per-trade P&L signal available without re-simulating positions: a
    trade's net cash effect. To keep it unambiguous and testable, profit_factor
    is computed from a per-trade ``pnl`` value: positive pnl is gross profit,
    negative pnl is gross loss. The engine attaches realized per-trade P&L; in
    this layer we read it from a ``pnl`` column/attribute when present, and
    otherwise fall back to the signed cash flow of the fill
    (``-quantity * price - cost``: buying spends cash, selling raises it, costs
    always subtract). Gross profit = sum of positive pnl; gross loss = abs(sum of
    negative pnl).

    No-loss convention (documented choice): if there are winning trades but ZERO
    losing ones, the ratio is +inf (``PROFIT_FACTOR_NO_LOSS``). We do NOT cap it
    to a flattering finite number - "no losses observed yet" is genuinely an
    infinite ratio, and the promotion gate must treat an unbounded profit factor
    as thin evidence (too few trades to have lost yet), never as a strength. If
    there are no trades at all, returns ``0.0`` (no profit demonstrated).

    Raises:
        ValueError: nothing beyond what ``_normalize_trades`` raises; malformed
            trades fail there.
    """
    trades_df = _normalize_trades(trades)
    if len(trades_df) == 0:
        return 0.0
    pnl = _per_trade_pnl(trades_df)
    gross_profit = float(pnl[pnl > 0.0].sum())
    gross_loss = float(-pnl[pnl < 0.0].sum())  # positive magnitude of losses
    if gross_loss == 0.0:
        # No losing trades. If there is profit, that is an infinite ratio.
        return PROFIT_FACTOR_NO_LOSS if gross_profit > 0.0 else 0.0
    return gross_profit / gross_loss


def _per_trade_pnl(trades_df: pd.DataFrame) -> pd.Series:
    """Per-trade P&L signal used by profit_factor.

    Prefers an explicit ``pnl`` column when the engine attached realized P&L;
    otherwise falls back to the fill's signed cash flow minus its cost:
    ``-quantity * price - cost`` (a buy spends cash -> negative; a sell raises
    cash -> positive; the cash cost of trading always subtracts). This fallback
    is a transparent proxy, documented in ``profit_factor``.
    """
    if "pnl" in trades_df.columns:
        return trades_df["pnl"].astype("float64")
    cash_flow = -(trades_df["quantity"] * trades_df["price"])
    return (cash_flow - trades_df["cost"]).astype("float64")


def exposure(equity_curve, trades) -> float:
    """Fraction of bars on which the strategy held a non-zero position (0..1).

    Plain English: how much of the time was the strategy actually in the market
    versus sitting in cash? ``1.0`` means it held a position on every bar; ``0.0``
    means it never held anything.

    Definition (documented): we reconstruct the share position over time from the
    signed trade quantities (cumulative sum of ``quantity`` applied at each fill's
    timestamp, forward-filled across bars), then report the fraction of equity
    curve bars where that net position is non-zero. The position is built ONLY
    from trades at or before each bar (cumulative + forward fill), so it never
    peeks ahead.

    Edge cases: no trades -> ``0.0`` exposure (never in the market). An empty
    equity curve -> ``0.0``. If trades carry timestamps outside the equity index,
    they are aligned by reindexing onto the equity index (a trade strictly before
    the first bar still contributes to the running position via forward fill).
    """
    s = _as_equity_series(equity_curve)
    if len(s) == 0:
        return 0.0
    trades_df = _normalize_trades(trades)
    if len(trades_df) == 0:
        return 0.0

    # Net signed quantity per timestamp (a bar may have several fills).
    per_ts = (
        trades_df.groupby("timestamp")["quantity"].sum().astype("float64")
    )
    # Build the running position over the union of equity bars and trade times,
    # then look at it on the equity bars only. Cumulative + forward fill = the
    # position implied by all trades AT OR BEFORE each bar (point-in-time).
    union_index = s.index.union(pd.Index(per_ts.index))
    deltas = per_ts.reindex(union_index).fillna(0.0)
    position = deltas.cumsum()
    position_on_bars = position.reindex(union_index).ffill().reindex(s.index).fillna(0.0)
    nonzero = (position_on_bars.abs() > 0.0).sum()
    return float(nonzero) / float(len(s))


def compute_metrics(
    equity_curve, trades, *, periods_per_year: int = DEFAULT_PERIODS_PER_YEAR
) -> dict[str, float | None]:
    """Compute the full Stage 4 metric bundle from an equity curve + trade list.

    Plain English: this is the one call the engine makes to turn a finished
    backtest into the headline numbers. It returns a dict with exactly the
    shared-contract keys (``METRIC_KEYS``).

    Honesty (the load-bearing point): ``dsr_adjusted_sharpe`` is set to ``None``.
    The primary ranking metric the platform uses everywhere is the DEFLATED
    Sharpe ratio net of realistic costs - a Sharpe knocked down for how many
    strategies were tried. That deflation needs the registry's effective-trial
    count, which is only known at the decision layer, so it is computed in
    ``validation.significance`` (Stage 9), not here. This bundle keeps the field
    ``None`` because one backtest cannot know how many sibling trials were run; we
    refuse to put a number there, because a fabricated "survived multiple testing"
    figure is precisely the overclaim this platform exists to reject. The raw
    net-of-costs Sharpe we report (``sharpe_net_costs``) is an INPUT to that deflation,
    not a replacement for it.

    The remaining metrics (max drawdown, turnover, concentration, trade count,
    profit factor, exposure) are HARD-CONSTRAINT REPORTS the promotion gates
    check as pass/fail thresholds; they are never summed into a composite score
    (charter section 7).

    Args:
        equity_curve: ``pandas.Series`` of account value indexed by timestamp,
            already net of trading costs.
        trades: ``list[Trade]`` or a DataFrame with the shared-contract columns.
        periods_per_year: annualization factor for the Sharpe ratio (252 = daily).

    Returns:
        dict[str, float | None] keyed by ``METRIC_KEYS``.
    """
    return {
        "sharpe_net_costs": sharpe_net_costs(
            equity_curve, periods_per_year=periods_per_year
        ),
        "max_drawdown": max_drawdown(equity_curve),
        "turnover": turnover(equity_curve, trades),
        "concentration_by_symbol": concentration_by_symbol(trades),
        "trade_count": trade_count(trades),
        "profit_factor": profit_factor(trades),
        "exposure": exposure(equity_curve, trades),
        # NOT YET COMPUTED. Deflated Sharpe (the primary ranking metric, net of
        # realistic costs) is deflated by the effective trial count in Stage 9.
        # We refuse to fabricate it; None is the honest report.
        "dsr_adjusted_sharpe": None,
    }
