"""Which mathematical idea earns its place? Ideas are judged on years of hourly prices after costs.

The periods were fixed before anything was tested:
  design  2021-02 to 2023-12     ideas are compared here
  check   2024-01 to 2025-06     an idea must also help here
  exam    2025-07 to 2026-12     looked at once, at the very end, with the finished agent
Careful: the coins were chosen in 2026, so every result of the past is flattered, also that of the yardsticks.
Prices first:  .venv\\Scripts\\python scripts\\get_history.py --interval 1h --days 2200
Run:           .venv\\Scripts\\python scripts\\test_quant.py design      (or check, exam, worth)
"""
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from alphalab import quant as q
from alphalab import store
from alphalab.config import load_config
from scripts import quant_ideas as ideas

COST = 0.00135                      # each way: 0.1% fee, 0.02% slippage, 0.015% half spread
PERIODS = {"design": ("2021-02-01", "2024-01-01"), "check": ("2024-01-01", "2025-07-01"), "exam": ("2025-07-01", "2026-12-26")}
TRIALS, SPREAD = 20, 0.3            # versions tried on design and check, first drafts included, and how much their Sharpe ratios differ


def load():
    cfg, conn = load_config().crypto, store.connect("data/history_1h.db")
    bars = {s: store.load_bars(conn, s, "1h") for s in cfg.symbols}
    return {c: pd.DataFrame({s.removesuffix("USDT"): b[c] for s, b in bars.items()}).asfreq("1h") for c in ("high", "low", "close")}


def run(close: np.ndarray, times: range, decide) -> tuple[np.ndarray, float, float]:
    """decide(t, weights now) -> new weights at the close of hour t. Returns hourly returns, turnover per year, average invested."""
    w, out, turnover, invested = np.zeros(close.shape[1]), [], 0.0, 0.0
    step = np.nan_to_num(close[1:] / close[:-1] - 1)
    for t in times:
        new = decide(t, w)
        cost = 0.0
        if new is not None:
            traded = np.abs(new - w).sum()
            turnover, cost, w = turnover + traded, traded * COST, new
        gain = w @ step[t]
        invested += w.sum()
        out.append((1 - cost) * (1 + gain) - 1)
        w = w * (1 + step[t]) / (1 + gain)
    return np.array(out), turnover / (len(out) / q.HOURS_PER_YEAR), invested / len(out)


def measures(r: np.ndarray) -> dict:
    curve = np.concatenate([[1.0], np.cumprod(1 + r)])
    return {"per_year_pct": (curve[-1] ** (q.HOURS_PER_YEAR / len(r)) - 1) * 100, "sharpe": r.mean() / r.std() * np.sqrt(q.HOURS_PER_YEAR),
            "worst_drop_pct": (curve / np.maximum.accumulate(curve) - 1).min() * 100}


def deflated_sharpe(r: np.ndarray, trials: int, spread: float) -> tuple[float, float]:
    """Bailey & Lopez de Prado: (probability that the true Sharpe ratio is above 0, the same after allowing for the luck of picking
    the best of `trials` versions whose yearly Sharpe ratios differ by `spread`)."""
    d = np.prod(1 + r[:len(r) // 24 * 24].reshape(-1, 24), axis=1) - 1            # daily returns
    s, n, z = d.mean() / d.std(), len(d), (d - d.mean()) / d.std()
    error = np.sqrt((1 - (z ** 3).mean() * s + ((z ** 4).mean() - 1) / 4 * s * s) / (n - 1))
    normal = NormalDist()
    lucky = spread / np.sqrt(365) * (0.4228 * normal.inv_cdf(1 - 1 / trials) + 0.5772 * normal.inv_cdf(1 - 1 / (trials * np.e)))
    return normal.cdf(s / error), normal.cdf((s - lucky) / error)


def strategies(d: dict, m: dict, rejected: bool) -> dict:
    close, high, low = (d[k].to_numpy() for k in ("close", "high", "low"))
    x, ready, vol, cov = np.log(close), m["ready"], m["vol"], m["cov"]
    n, btc = ready.sum(axis=1), list(d["close"].columns).index("BTC")

    def every4(phase, make):
        return lambda t, w: make(t, w) if t % 4 == phase else None

    def sized(forecast=m["forecast"], band=q.BAND, sizes=q.target_weights, new_vol=None):
        def make(t, w):
            ok, out = ready[t], np.zeros(len(w))
            if ok.any():
                c = cov[t][np.ix_(ok, ok)]
                if new_vol is not None:
                    k = np.nan_to_num(new_vol[t][ok] / np.sqrt(np.diag(c)), nan=1.0)
                    c = c * np.outer(k, k)
                out[ok] = sizes(forecast[t][ok], c)
            return q.rebalance(w, out, band)
        return lambda phase: every4(phase, make)

    def hold(weights):
        return lambda phase: lambda t, w: weights(t) if w.sum() == 0 else None

    avg200 = pd.DataFrame(close).rolling(200).mean().to_numpy()
    hi48 = pd.DataFrame(high).shift(1).rolling(48).max().to_numpy()
    lo24 = pd.DataFrame(low).shift(1).rolling(24).min().to_numpy()

    def patient(t, w):                                                       # the agent "Patient rules" on hourly prices
        out = w.copy()
        out[(close[t] < lo24[t]) | (close[t, btc] < avg200[t, btc])] = 0
        if close[t, btc] > avg200[t, btc]:
            strong = np.nan_to_num((x[t] - x[t - 168]) / vol[t], nan=-9.0)
            for i in np.argsort(-strong):
                size = min(q.CAP, 0.0075 / np.clip(1.5 * vol[t, i] * np.sqrt(24), 0.02, 0.15)) if ready[t, i] else 0
                if size and out[i] == 0 and close[t, i] > hi48[t, i] and close[t, i] > avg200[t, i] and (out > 0).sum() < 6 and out.sum() + size <= 1:
                    out[i] = size
        return out

    out = {"Hold BTC": hold(lambda t: np.eye(len(vol[t]))[btc]), "Equal-weight hold": hold(lambda t: ready[t] / n[t]),
           "Patient rules": lambda phase: every4(phase, patient), "QUANT": sized()}
    if rejected:
        market = np.nan_to_num((np.where(ready, np.nan_to_num(m["returns"]), 0)).sum(axis=1) / np.maximum(n, 1))
        out |= {"only one speed": sized(np.tanh(q.trend_scores(x, vol, q.SPEEDS[2:3]))[0]),
                "no band": sized(band=0.0), "band 1%": sized(band=0.01), "band 4%": sized(band=0.04),
                "+ hidden Markov": sized(m["forecast"] * ideas.calm_probability(market)[:, None]),
                "+ HAR volatility": sized(new_vol=ideas.har_volatility(m["returns"])),
                "+ Markowitz": sized(sizes=ideas.markowitz)}
    return out


def worth(m: dict, index) -> None:
    """How many standard deviations of the next 24 hours is one unit of trend score worth? (design and check only)"""
    a, b = index.searchsorted(pd.Timestamp("2021-02-01", tz="UTC")), index.searchsorted(pd.Timestamp("2025-07-01", tz="UTC"))
    rounds = []
    for t in range(a, b - q.HORIZON, q.HORIZON):
        ok = np.flatnonzero(m["ready"][t] & np.isfinite(m["returns"][t + 1:t + q.HORIZON + 1]).all(axis=0))
        c = m["cov"][t][np.ix_(ok, ok)]
        sd = np.sqrt(np.diag(c))
        rounds.append((m["forecast"][t][ok], m["returns"][t + 1:t + q.HORIZON + 1, ok].sum(axis=0) / sd / np.sqrt(q.HORIZON), c / np.outer(sd, sd)))
    print(f"one unit of trend score is worth {q.skill(rounds, prior=10)[0]:.3f} +- {q.skill(rounds, prior=10)[1]:.3f} "
          f"standard deviations over 24 hours ({len(rounds)} days)")


def main():
    period = sys.argv[1] if len(sys.argv) > 1 else "design"
    d = load()
    index, close = d["close"].index, d["close"].to_numpy()
    m = q.model(close)
    if period == "worth":
        return worth(m, index)
    a, b = (index.searchsorted(pd.Timestamp(t, tz="UTC")) for t in PERIODS[period])
    table = {}
    for name, maker in strategies(d, m, rejected=period != "exam").items():
        runs = []
        for phase in (0, 1, 2, 3):                                          # four starting hours: how much is lucky timing?
            r, turn, inv = run(close, range(a, min(b, len(close) - 1)), maker(phase))
            runs.append({**measures(r), "turnover": turn, "invested_pct": inv * 100, "p_real": deflated_sharpe(r, TRIALS, SPREAD)[0],
                         "p_deflated": deflated_sharpe(r, TRIALS, SPREAD)[1]})
        runs = pd.DataFrame(runs)
        table[name] = {**runs.mean(), "sharpe_low": runs["sharpe"].min(), "sharpe_high": runs["sharpe"].max()}
    print(f"\n{period}: {PERIODS[period][0]} to {PERIODS[period][1]}\n{pd.DataFrame(table).T.round(2).to_string()}")


if __name__ == "__main__":
    main()
