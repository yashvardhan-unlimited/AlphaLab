"""How a paper order turns into a fill. Pure functions: no database, no network, easy to test.

Rules (the same for agents, baselines and Human):
- An order can only fill on a quote received strictly AFTER the order was created
  (agent: when its decision finished; Human: when you clicked).
- Buy at the ASK, sell at the BID, each made worse by `slippage_bps`.
- Fee = notional x taker fee rate, charged in USDT on both buys and sells.
  (ponytail: Binance takes the buy fee in the coin received; charging USDT instead has the same cost.)
- Quantities are rounded DOWN to the coin's quantity step; buys must reach the minimum order value.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Costs:
    fee_rate: float          # e.g. 0.001 = 0.100%
    slippage_bps: float      # e.g. 2 = 0.02%


@dataclass(frozen=True)
class FillCalc:
    price: float             # after slippage
    qty: float
    notional: float          # price x qty
    fee: float
    slippage_cost: float     # how much worse than the quoted bid/ask, in USDT

    @property
    def cash_change_buy(self) -> float:
        return -(self.notional + self.fee)

    @property
    def cash_change_sell(self) -> float:
        return self.notional - self.fee


def round_down(x: float, step: float) -> float:
    """Round a quantity down to the exchange's step (tiny tolerance for float noise like 0.29999999)."""
    n = math.floor(x / step + 1e-9)
    decimals = max(0, -math.floor(math.log10(step))) if step < 1 else 0
    return round(n * step, decimals + 2)


def buy_calc(ask: float, spend_usdt: float, costs: Costs, step: float, min_notional: float) -> FillCalc | str:
    """Spend at most `spend_usdt` INCLUDING the fee. Returns the fill, or the reason it is impossible."""
    price = ask * (1 + costs.slippage_bps / 10_000)
    qty = round_down(spend_usdt / (price * (1 + costs.fee_rate)), step)
    notional = qty * price
    if qty <= 0 or notional < min_notional:
        return f"order value {notional:.2f} USDT is below the exchange minimum {min_notional} USDT"
    return FillCalc(price, qty, notional, notional * costs.fee_rate, qty * (price - ask))


def sell_calc(bid: float, qty: float, costs: Costs, step: float) -> FillCalc | str:
    """Sell `qty` (exits are always allowed, so no minimum order value here)."""
    price = bid * (1 - costs.slippage_bps / 10_000)
    qty = round_down(qty, step)
    if qty <= 0:
        return "nothing to sell"
    notional = qty * price
    return FillCalc(price, qty, notional, notional * costs.fee_rate, qty * (bid - price))


def liquidation_value(cash: float, qty: dict[str, float], bids: dict[str, float], fee_rate: float) -> float:
    """What the portfolio is worth if sold now: cash + holdings at the bid minus the fee.
    Used for equity curves, risk limits and the session-end value."""
    return cash + holdings_value(qty, bids, fee_rate)


def holdings_value(qty: dict[str, float], bids: dict[str, float], fee_rate: float) -> float:
    return sum(q * bids[s] * (1 - fee_rate) for s, q in qty.items() if q > 0)
