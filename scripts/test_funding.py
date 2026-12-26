"""Would collecting funding payments have made money after costs?

The trade: buy a coin and bet on its fall with a perpetual future of the same size. Price moves cancel out, and while the
funding rate is positive, the other side pays us. Half the money buys coins, the other half is the deposit for the futures.

The periods are the same as in test_quant.py: ideas are compared on design, must also work on check, and the exam is looked at once.
Not in the numbers, because prices can't show it: an exchange failing with our money on it.
Prices first:  .venv\\Scripts\\python scripts\\get_history.py --interval 1h --days 2200     and     scripts\\get_funding.py
Run:           .venv\\Scripts\\python scripts\\test_funding.py design      (or check, exam)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from alphalab import store
from alphalab.config import load_config
from scripts.test_quant import COST as SPOT_COST
from scripts.test_quant import PERIODS, measures

FUTURE_COST = 0.0008                # each way: 0.05% fee, 0.02% slippage, 0.01% half spread
INVESTED = 0.5                      # share of the money in coins; the rest is the deposit for the futures
TOO_MUCH = 0.7                      # after a big rise the deposit gets thin: cut back at once
WEEK = 168


def load():
    symbols = load_config().crypto.symbols
    spot_db, future_db = store.connect("data/history_1h.db"), store.connect("data/funding.db")
    frame = lambda conn: pd.DataFrame({s: store.load_bars(conn, s, "1h")["close"] for s in symbols}).asfreq("1h")
    spot, future = frame(spot_db), frame(future_db)
    index = spot.index.intersection(future.index)
    rates = pd.read_sql_query("SELECT * FROM funding", future_db)
    # Paid at 08:00 to whoever holds the position then: that is the end of the bar that starts at 07:00.
    rates["bar"] = pd.to_datetime(rates["ts"], unit="ms", utc=True).dt.round("h") - pd.Timedelta(hours=1)
    paid = rates.pivot_table(index="bar", columns="symbol", values="rate", aggfunc="sum").reindex(index=index, columns=symbols)
    return spot.reindex(index), future.reindex(index), paid


def always(names, symbols):
    return lambda yearly, held: np.array([s.removesuffix("USDT") in names for s in symbols]) & np.isfinite(yearly)


def rule(enter, leave):
    """Hold a coin while its funding of the last 7 days, as a yearly rate, is good. Two borders, so we don't pay for flipping."""
    return lambda yearly, held: np.nan_to_num(yearly, nan=-9.0) > np.where(held, leave, enter)


def run(spot, future, paid, yearly, a, b, choose, most_per_coin=0.125, costs=1.0):
    s, f = spot.ffill().to_numpy(), future.ffill().to_numpy()
    pay, known = np.nan_to_num(paid.to_numpy()), (spot.notna() & future.notna()).to_numpy()
    qty, wealth, out = np.zeros(s.shape[1]), 1.0, []
    got = dict.fromkeys(("funding", "gap", "costs"), 0.0)
    invested, thinnest, trades = 0.0, 9.0, 0

    def trade(t, new):
        nonlocal qty, wealth, trades
        change = np.abs(new - qty)
        cost = costs * np.nansum(change * (s[t] * SPOT_COST + f[t] * FUTURE_COST))
        got["costs"] -= cost
        trades += int((change > 0).sum())
        qty, wealth = new, wealth - cost

    for t in range(a, b):
        before = wealth
        size = np.nan_to_num(qty * s[t]) / wealth
        if t % 24 == 0:                                                        # once a day
            hold = choose(np.where(known[t], yearly[t], np.nan), qty > 0)
            target = hold * min(most_per_coin, INVESTED / max(hold.sum(), 1))
            move = (hold != (qty > 0)) | (np.abs(size - target) > 0.25 * target + 1e-12)   # leave small differences alone
            trade(t, np.where(move, np.nan_to_num(target * wealth / s[t]), qty))
        elif size.sum() > TOO_MUCH:
            trade(t, qty * INVESTED / size.sum())
        gap = np.nansum(qty * ((s[t + 1] - s[t]) - (f[t + 1] - f[t])))        # the coin's gain minus the future's loss
        funding = np.nansum(qty * f[t + 1] * pay[t + 1])
        wealth += gap + funding
        got["gap"], got["funding"] = got["gap"] + gap, got["funding"] + funding
        value = np.nansum(qty * f[t + 1])
        invested += value / wealth
        if value > 0:
            thinnest = min(thinnest, (wealth - np.nansum(qty * s[t + 1])) / value)   # deposit / futures; about 0.02 means forced closing
        out.append(wealth / before - 1)
    years = (b - a) / 8760
    return {**measures(np.array(out)), **{k + "_pct": v / years * 100 for k, v in got.items()},
            "invested_pct": invested / (b - a) * 100, "thinnest_deposit": thinnest, "trades_per_year": trades / years}, np.array(out)


def main():
    period = sys.argv[1] if len(sys.argv) > 1 else "design"
    spot, future, paid = load()
    yearly = (paid.fillna(0).rolling(WEEK).sum() * 8760 / WEEK).where(future.notna().rolling(WEEK).sum() > WEEK * 0.9).to_numpy()
    a, b = (spot.index.searchsorted(pd.Timestamp(t, tz="UTC")) for t in PERIODS[period])
    b = min(b, len(spot) - 1)
    names = [s.removesuffix("USDT") for s in spot.columns]
    ideas = {"always BTC and ETH": (always(["BTC", "ETH"], spot.columns), 0.25), "always all coins": (always(names, spot.columns), 0.125)}
    ideas |= {f"rule {i:.0%} / {o:.0%}": (rule(i, o), 0.125) for i, o in ((0.08, 0.0), (0.10, 0.05), (0.15, 0.0), (0.15, 0.05), (0.25, 0.10))}
    table, by_year = {}, {}
    for name, (choose, most) in ideas.items():
        table[name], r = run(spot, future, paid, yearly, a, b, choose, most)
        by_year[name] = pd.Series(r, spot.index[a + 1:b + 1]).groupby(lambda x: x.year).apply(lambda x: ((1 + x).prod() - 1) * 100)
    print(f"\n{period}: {PERIODS[period][0]} to {spot.index[b]:%Y-%m-%d}\n{pd.DataFrame(table).T.round(2).to_string()}")
    print(f"\nresult per calendar year, %\n{pd.DataFrame(by_year).T.round(1).to_string()}")


if __name__ == "__main__":
    main()
