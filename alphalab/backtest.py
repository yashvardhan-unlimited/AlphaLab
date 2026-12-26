"""Test the rule agents on past prices, with the SAME agent code, risk checks, fees and slippage as live trading.

Differences from live, all on the careful side or stated in the report:
- a decision uses finished 5-minute bars; its order fills at the OPEN of the next bar
- old bid/ask prices were not recorded, so the spread is assumed (HALF_SPREAD_BPS each way)
- a stop-loss fills at the stop price, or at the bar's open if the price jumped past it
- today's popular coins were chosen today, so past results look better than they would have been

Run:  .venv\\Scripts\\python -m alphalab.backtest --days 60
"""
import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

from alphalab import quant, store
from alphalab.agents import Agent, HoldBTC, EqualWeightHold, MeanReversion, View
from alphalab.config import ROOT, CryptoConfig, load_config
from alphalab.execution import Costs, buy_calc, liquidation_value, sell_calc
from alphalab.features import add_features, slow_features
from alphalab.ledger import Portfolio
from alphalab.risk import OrderRequest, RiskContext, check_order
from alphalab.strategies import members, strategy_agents

HALF_SPREAD_BPS = 1.5
STEP, MIN_ORDER = 1e-6, 5.0


def load(conn, symbols: list[str]) -> dict[str, dict]:
    """Per coin: plain numpy arrays on one shared 5-minute clock (missing bars are NaN = not tradable)."""
    bars = {s: store.load_bars(conn, s, "5m") for s in symbols}
    clock = pd.date_range(min(b.index[0] for b in bars.values() if len(b)),
                          max(b.index[-1] for b in bars.values() if len(b)), freq="5min")
    data = {}
    for s, b in bars.items():
        slow = slow_features(b).reindex(clock)
        fast = add_features(b, "5m")[["zscore_20"]].reindex(clock)
        b = b.reindex(clock)
        data[s] = {"open": b["open"].to_numpy(), "low": b["low"].to_numpy(), "close": b["close"].to_numpy(),
                   "last": b["close"].ffill().to_numpy(), "slow": slow.to_numpy(), "z": fast["zscore_20"].to_numpy(),
                   "names": list(slow.columns)}
    return {"clock": clock, "coins": data, "hourly": hourly(symbols, clock[0])}


def hourly(symbols: list[str], first) -> dict | None:
    """The numbers of the Quant agents, from scripts/get_history.py --interval 1h (None = not downloaded)."""
    if not (ROOT / "data/history_1h.db").exists():
        return None
    conn = store.connect("data/history_1h.db")
    close = pd.DataFrame({s: store.load_bars(conn, s, "1h", start=first - timedelta(days=200))["close"] for s in symbols}).asfreq("1h")
    return {"known_at": close.index + timedelta(hours=1), "model": quant.model(close.to_numpy(float)), "symbols": symbols}


def snapshot(data: dict, i: int) -> dict:
    coins = {}
    for s, d in data["coins"].items():
        ok = d["close"][i] == d["close"][i]
        slow = dict(zip(d["names"], (None if v != v else float(v) for v in d["slow"][i])))
        coins[s] = {"tradable": bool(ok), "bid": float(d["last"][i]), "ask": float(d["last"][i]), "slow": slow,
                    "features": {"zscore_20": None if d["z"][i] != d["z"][i] else float(d["z"][i])}}
    return {"coins": coins}


def quant_state(data: dict, i: int) -> dict | None:
    """The newest hour that was over at the end of 5-minute bar i."""
    h = data.get("hourly")
    t = h["known_at"].searchsorted(data["clock"][i] + timedelta(minutes=5), side="right") - 1 if h else -1
    return quant.state(h["model"], t, h["symbols"]) if t >= 0 else None


def desks(books: dict, bids: dict, fee: float) -> dict:
    """What the Fund manager sees: each strategy's return and positions (in % of its portfolio)."""
    out = {}
    for m in members():
        if m.name in books:
            p = books[m.name]
            value = liquidation_value(p.cash, p.qty, bids, fee)
            out[m.name] = {"return_pct": (value / p.starting_cash - 1) * 100,
                           "weights": {s: 100 * q * bids[s] / value for s, q in p.qty.items() if q > 0}}
    return out


def simulate(cfg: CryptoConfig, data: dict, agents: list[Agent], start: int, end: int) -> tuple[pd.DataFrame, dict]:
    """Returns the value of every agent once an hour, and its portfolio (with fees and number of trades)."""
    costs = Costs(cfg.fees.taker_rate, cfg.slippage_bps + HALF_SPREAD_BPS)
    coins, clock = data["coins"], data["clock"]
    books = {a.name: Portfolio(10_000.0, 10_000.0) for a in agents}
    stops = {a.name: {} for a in agents}
    day_start, today, waiting, curve = {}, None, [], []

    def sell(name, s, price, qty):
        fill = sell_calc(price, qty, costs, STEP)
        if not isinstance(fill, str):
            books[name].apply("SELL", s, fill.qty, fill.notional, fill.fee)
        if books[name].qty.get(s, 0) <= 2 * STEP:
            books[name].qty.pop(s, None)
            stops[name].pop(s, None)

    for i in range(start, end):
        # 1. orders decided at the end of the previous bar fill at this bar's open (sales first, to free cash)
        opens = {s: (d["open"][i] if d["open"][i] == d["open"][i] else d["last"][i - 1]) for s, d in coins.items()}
        for a, pr, value in sorted(waiting, key=lambda w: w[1].action == "BUY"):
            book, s, price = books[a.name], pr.symbol, coins[pr.symbol]["open"][i]
            if price != price:
                continue
            if pr.action == "SELL":
                sell(a.name, s, price, book.qty.get(s, 0) * pr.size_pct / 100)
                continue
            spend = min(value * pr.size_pct / 100, book.cash)
            ctx = RiskContext(book.cash, book.qty, opens, liquidation_value(book.cash, book.qty, opens, costs.fee_rate),
                              day_start.get(a.name, 10_000.0), a.stop_exempt, a.cap_exempt)
            if check_order(OrderRequest("BUY", s, spend_usdt=spend, stop_loss_pct=pr.stop_loss_pct), ctx, cfg.risk):
                continue
            fill = buy_calc(price, spend, costs, STEP, MIN_ORDER)
            if not isinstance(fill, str):
                book.apply("BUY", s, fill.qty, fill.notional, fill.fee)
                if not a.stop_exempt:
                    stops[a.name][s] = fill.price * (1 - pr.stop_loss_pct / 100)
        waiting = []
        # 2. stop-losses during this bar
        for name, own in stops.items():
            for s, stop in list(own.items()):
                if coins[s]["low"][i] <= stop:
                    sell(name, s, min(stop, coins[s]["open"][i]), books[name].qty[s])
        # 3. values, and new decisions at the end of this bar
        bids = {s: d["last"][i] for s, d in coins.items()}
        if clock[i].date() != today:
            today = clock[i].date()
            day_start = {n: liquidation_value(b.cash, b.qty, bids, costs.fee_rate) for n, b in books.items()}
        due = [a for a in agents if (i - start) % getattr(a, "every", 1) == 0]
        if due:
            snap = snapshot(data, i)
            snap["desks"] = desks(books, bids, costs.fee_rate) if any(a.name == "Fund manager" for a in due) else {}
            snap["quant"] = quant_state(data, i) if any(a.name == "Quant" for a in due) else None
            for a in due:
                b = books[a.name]
                view = View(b.cash, dict(b.qty), liquidation_value(b.cash, b.qty, bids, costs.fee_rate))
                waiting += [(a, pr, view.value) for pr in a.decide(snap, view, str(clock[i])).proposals]
        if (i - start) % 12 == 0 or i == end - 1:
            curve.append([clock[i]] + [liquidation_value(b.cash, b.qty, bids, costs.fee_rate) for b in books.values()])
    return pd.DataFrame(curve, columns=["t", *books]).set_index("t"), books


def summary(curve: pd.DataFrame, books: dict) -> pd.DataFrame:
    days = (curve.index[-1] - curve.index[0]).total_seconds() / 86400
    hourly = curve.pct_change().dropna()
    eight = (curve / curve.shift(8) - 1).iloc[8::8] * 100            # what a typical 8-hour test looks like
    return pd.DataFrame({
        "return_pct": (curve.iloc[-1] / 10_000 - 1) * 100,
        "max_drawdown_pct": (curve / curve.cummax() - 1).min() * 100,
        "sharpe": hourly.mean() / hourly.std() * np.sqrt(24 * 365),
        "trades_per_day": pd.Series({n: b.trades for n, b in books.items()}) / days,
        "fees_pct": pd.Series({n: b.fees for n, b in books.items()}) / 100,
        "good_8h_pct": (eight > 0).mean() * 100, "typical_8h_move": eight.std()}).round(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest the rule agents on data/history.db")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--skip", type=int, default=0, help="end this many days before the newest bar")
    args = ap.parse_args()
    cfg = load_config().crypto
    data = load(store.connect("data/history.db"), cfg.symbols)
    end = len(data["clock"]) - args.skip * 288
    start = max(2500, end - args.days * 288)
    agents = [HoldBTC(), EqualWeightHold(cfg.symbols), MeanReversion(cfg), *strategy_agents()]
    curve, books = simulate(cfg, data, agents, start, end)
    print(f"{data['clock'][start]:%Y-%m-%d} to {data['clock'][end - 1]:%Y-%m-%d}, {len(cfg.symbols)} coins")
    print(summary(curve, books).sort_values("return_pct", ascending=False).to_string())


if __name__ == "__main__":
    main()
