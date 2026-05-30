"""Mandatory disciplined comparators: the cash floor and passive buy-and-hold.

Plain English: these are two deliberately dumb "strategies" the platform keeps
around so every real candidate has something honest to be measured against. One
does literally nothing (holds cash, never trades). The other just buys and holds
everything passively. Neither is a recommendation and neither is claimed to make
money - they are the floor and the passive benchmark that charter section 10
requires a candidate to BEAT, net of realistic costs, before anyone may claim it
is worth promoting. The platform's default verdict is NO-GO; these comparators
exist to make "the candidate added nothing over doing nothing / over just buying"
a measurable, fail-closed fact rather than a hopeful assumption.

Contract these honor (charter 6.1, mirroring ``strategies.library``):
  - Long-only: every target weight is 0.0 or 1.0, never negative. They do not
    enable shorting, so both pass ``SignalFrame.assert_long_only()``.
  - Point-in-time / no look-ahead: the target for a given (timestamp, symbol)
    depends only on the existence of that cell, never on any later bar. Same data
    in -> same SignalFrame out.
  - Deterministic: nothing here reads the wall clock, the filesystem, or the
    network.

Altitude note: like ``strategies.library`` this is a strategy module that runs on
real market frames, so pandas at module top level is fine here.
"""

from __future__ import annotations

import pandas as pd

from strategies.base import SignalFrame, Strategy

__all__ = [
    "CashBaseline",
    "BuyAndHoldBaseline",
]


def _iter_symbol_timestamps(data: pd.DataFrame):
    """Yield ``(symbol, timestamps)`` for each symbol in a canonical frame.

    Plain English: split the long-format price table into one timestamp list per
    symbol, sorted oldest-first, so a baseline can emit one target per
    ``(timestamp, symbol)`` cell without ever mixing two symbols together.

    Raises:
        ValueError: if the required ``symbol`` column is absent, so a malformed
            frame fails loudly rather than producing empty (silent) signals.
    """
    if "symbol" not in data.columns:
        raise ValueError(
            "generate_signals requires a canonical OHLCV frame with a 'symbol' "
            f"column; got columns {list(data.columns)}."
        )
    for symbol, group in data.groupby("symbol", sort=True):
        # Keep this symbol's rows in timestamp order; the value is identical for
        # every bar, but ordering keeps the emitted frame deterministic.
        timestamps = group.sort_index().index
        yield str(symbol), timestamps


class CashBaseline(Strategy):
    """The do-nothing floor: hold cash, never take a position, never trade.

    Plain English: this "strategy" always wants to hold nothing. It emits a target
    of 0.0 for every (timestamp, symbol) in the frame, so a backtest of it makes
    zero trades and ends flat at the initial capital. It is the floor a candidate
    must clear: if a candidate cannot beat doing literally nothing (net of costs),
    it has demonstrated no edge at all.

    Long-only by construction: every target is exactly 0.0, never negative.
    """

    name = "cash"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        """One empty parameter set: there is nothing to tune about holding cash."""
        return [{}]

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        """Emit target 0.0 for every (timestamp, symbol) - hold cash everywhere.

        Point-in-time and deterministic: the target never depends on price, so it
        cannot peek ahead, and the same frame always yields the same SignalFrame.
        """
        frame = SignalFrame()
        for symbol, timestamps in _iter_symbol_timestamps(data):
            for ts in timestamps:
                frame.set_target(ts, symbol, 0.0)
        return frame


class BuyAndHoldBaseline(Strategy):
    """Passive full exposure: buy everything and hold it, all the time.

    Plain English: this "strategy" always wants to be fully invested. It emits a
    target of 1.0 for every (timestamp, symbol) in the frame, so a backtest buys in
    once liquidity is estimable and then holds. It is the passive benchmark a
    candidate must beat: an active strategy that cannot out-earn simply buying and
    holding (net of costs) is not worth its complexity.

    Long-only by construction: every target is exactly 1.0, never negative.
    """

    name = "buy_and_hold"
    long_only = True
    short_enabled = False

    def parameter_grid(self) -> list[dict]:
        """One empty parameter set: there is nothing to tune about buy-and-hold."""
        return [{}]

    def generate_signals(self, data: pd.DataFrame, params: dict) -> SignalFrame:
        """Emit target 1.0 for every (timestamp, symbol) - full passive exposure.

        Point-in-time and deterministic: the target never depends on price, so it
        cannot peek ahead, and the same frame always yields the same SignalFrame.
        """
        frame = SignalFrame()
        for symbol, timestamps in _iter_symbol_timestamps(data):
            for ts in timestamps:
                frame.set_target(ts, symbol, 1.0)
        return frame
