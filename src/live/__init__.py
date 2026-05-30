"""Live trading adapters. RESEARCH-ONLY BUILD: live trading is DISABLED.

Paper trading is the ceiling for this platform. Real-money / live order
submission is intentionally not enabled. Flipping this requires a documented
promotion protocol and explicit human approval (see docs/architecture.md).
"""

LIVE_TRADING_ENABLED = False


def assert_live_disabled() -> None:
    """Fail closed if any code path attempts live trading in this build."""
    if not LIVE_TRADING_ENABLED:
        raise RuntimeError(
            "Live trading is disabled in this research-only build. "
            "Paper trading is the ceiling. See docs/architecture.md."
        )
