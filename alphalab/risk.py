"""Risk checks: plain code, never the LLM. One function, used at preview, at order time, and at fill time.

Returns None if the order is allowed, otherwise a human-readable reason (which is logged).
"""
from dataclasses import dataclass

from alphalab.config import RiskSettings


@dataclass
class OrderRequest:
    side: str                       # "BUY" or "SELL"
    symbol: str
    kind: str = "market"            # market | limit | stop | close
    spend_usdt: float = 0.0         # buys: USDT to spend including fee
    qty: float = 0.0                # sells: coins to sell
    stop_loss_pct: float | None = None


@dataclass
class RiskContext:
    cash: float
    qty: dict[str, float]           # coins held
    bids: dict[str, float]          # current bids, for valuing holdings
    value: float                    # liquidation value now
    day_start_value: float          # value at 00:00 UTC (or session start if later)
    stop_exempt: bool = False       # hold baselines only
    cap_exempt: bool = False        # Hold BTC only (it must be able to hold 100% BTC)
    participant_status: str = "running"
    session_paused: bool = False


EXITS = ("stop", "close")           # protective exits that work even while paused


def check_order(o: OrderRequest, ctx: RiskContext, limits: RiskSettings) -> str | None:
    if o.kind not in EXITS:
        if ctx.session_paused:
            return "all trading is paused"
        if ctx.participant_status != "running":
            return f"participant is {ctx.participant_status}"

    if o.side == "SELL":
        held = ctx.qty.get(o.symbol, 0.0)
        if o.qty <= 0:
            return "sell quantity must be positive"
        if o.qty > held * (1 + 1e-9):
            return f"cannot sell {o.qty} {o.symbol}: only {held} held (long-only, no short selling)"
        return None  # exits are always allowed

    if o.side != "BUY":
        return f"unknown side {o.side!r}"
    if o.spend_usdt <= 0:
        return "buy amount must be positive"
    loss_limit = ctx.day_start_value * (1 - limits.max_daily_loss_pct / 100)
    if ctx.value <= loss_limit:
        down = (1 - ctx.value / ctx.day_start_value) * 100
        return (f"daily loss limit: value {ctx.value:.2f} is {down:.2f}% below today's start "
                f"{ctx.day_start_value:.2f} (limit {limits.max_daily_loss_pct:g}%); "
                f"no new buys until 00:00 UTC (exits still allowed)")
    if not ctx.stop_exempt:
        if o.stop_loss_pct is None:
            return "a stop-loss is required on every buy"
        if not limits.stop_loss_min_pct <= o.stop_loss_pct <= limits.stop_loss_max_pct:
            return f"stop-loss {o.stop_loss_pct}% outside allowed {limits.stop_loss_min_pct}-{limits.stop_loss_max_pct}%"
    if o.spend_usdt > ctx.cash * (1 + 1e-9):
        return f"not enough cash: need {o.spend_usdt:.2f}, have {ctx.cash:.2f} (no leverage)"
    if not ctx.cap_exempt:
        after = ctx.qty.get(o.symbol, 0.0) * ctx.bids.get(o.symbol, 0.0) + o.spend_usdt
        cap = ctx.value * limits.max_position_pct / 100
        if after > cap * (1 + 1e-9):
            return f"{o.symbol} would be {after:.2f} USDT, over the {limits.max_position_pct}% per-coin limit ({cap:.2f})"
    return None
