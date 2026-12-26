"""The mathematics behind Quant and AI Quant. Pure functions, used the same way in tests on the past and live.

1. TREND SCORE. x = log price. For a fast and a slow exponential average, z = (fast - slow) / its standard deviation if x were
   a random walk. That deviation has an exact formula, so z is about N(0, 1) when there is NO trend: nothing needs tuning.
2. MANY SPEEDS, EQUAL WEIGHTS. The average score of four speeds, instead of picking the one that looked best.
3. SIZE BY RISK. Position = trend score / volatility, scaled with the covariance of all coins, so that the whole portfolio would
   have a chosen volatility if every coin were in a full uptrend. Weak trends give small positions; no uptrend gives cash.
4. COSTS. No-trade band (Davis & Norman; Garleanu & Pedersen): with costs, the best answer to a small difference is to do
   nothing, and to a large one to go only to the edge of the band.
5. TRUST (AI Quant). How much is a forecaster's opinion worth? Bayesian regression of what happened on what it said, starting
   from "worth nothing". This is the Black-Litterman idea: a view counts as much as its proven precision.

Tried and rejected because they did not help on both test periods (scripts/quant_ideas.py): Markowitz optimiser, hidden Markov
regimes, HAR volatility. The comparison: scripts/test_quant.py
"""
import numpy as np
import pandas as pd

HOURS_PER_YEAR = 24 * 365
SPEEDS = ((24, 72), (48, 144), (96, 288), (192, 576))      # hours of the fast and slow averages: from 1/3 to 8/24 days
VOL_SPAN, COV_SPAN = 24 * 20, 24 * 40                       # memory of the volatility and of the covariance, in hours
WARM_UP = 24 * 30                                           # a new coin needs a month of prices
TARGET_VOL, CAP, BAND = 0.80, 0.22, 0.02                    # 80% a year if everything trends up; 22% per coin; 2% band
SMALLEST = 0.003                                            # a trade below 0.3% of the portfolio is not worth an order
HORIZON = 24                                                # AI views are about the next 24 hours
TREND_WORTH = 0.028         # one unit of trend score moved the next 24 hours by 0.028 standard deviations (2021 to mid 2025)


def ema(x: np.ndarray, span: float) -> np.ndarray:
    """Exponential average along time. A coin starts when its first price arrives; a missing price changes nothing."""
    return pd.DataFrame(x).ewm(span=span, adjust=False, ignore_na=True).mean().to_numpy()


def random_walk_std(fast: float, slow: float) -> float:
    """Standard deviation of ema(fast) - ema(slow) of a random walk with steps of size 1.
    An average with decay q gives a step that happened j hours ago the weight 1 - q^(j+1); sum the squared differences."""
    q, r = 1 - 2 / (fast + 1), 1 - 2 / (slow + 1)
    return float(np.sqrt(q * q / (1 - q * q) - 2 * q * r / (1 - q * r) + r * r / (1 - r * r)))


def trend_scores(log_price: np.ndarray, vol: np.ndarray, speeds=SPEEDS) -> np.ndarray:
    """One z-score per speed: shape (speeds, time, coins)."""
    return np.array([(ema(log_price, f) - ema(log_price, s)) / (vol * random_walk_std(f, s)) for f, s in speeds])


def covariance(returns: np.ndarray) -> np.ndarray:
    """Exponentially weighted covariance per hour: shape (time, coins, coins). Each pair starts when both coins exist."""
    t, n = returns.shape
    pairs = (returns[:, :, None] * returns[:, None, :]).reshape(t, n * n)
    return pd.DataFrame(pairs).ewm(span=COV_SPAN).mean().to_numpy().reshape(t, n, n)


def model(close: np.ndarray) -> dict:
    """Everything the agents need, for every hour. Row t uses only prices up to and including hour t."""
    x = np.log(close)
    r = np.vstack([np.full(x.shape[1], np.nan), np.diff(x, axis=0)])
    vol = np.sqrt(ema(r ** 2, VOL_SPAN))
    return {"returns": r, "vol": vol, "cov": covariance(r), "ready": np.cumsum(~np.isnan(close), axis=0) > WARM_UP,
            "forecast": np.tanh(trend_scores(x, vol)).mean(axis=0)}      # each speed squeezed into -1..1, then averaged


def state(m: dict, t: int, symbols: list[str]) -> dict | None:
    """The model at hour t in a form that fits in a snapshot (JSON). None = no coin has enough history."""
    ok = np.flatnonzero(m["ready"][t])
    if not len(ok):
        return None
    c = m["cov"][t][np.ix_(ok, ok)]
    sd = np.sqrt(np.diag(c))
    return {"symbols": [symbols[i] for i in ok], "forecast": [round(float(f), 4) for f in m["forecast"][t][ok]],
            "vol_hour": [float(f"{s:.4g}") for s in sd], "corr": [[round(float(v), 3) for v in row] for row in c / np.outer(sd, sd)]}


def target_weights(forecast: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Long only. forecast: -1..1, cov: per hour. Returns the share of the portfolio per coin."""
    unit = 1 / np.sqrt(np.diag(cov))
    full = TARGET_VOL / np.sqrt(HOURS_PER_YEAR) / np.sqrt(unit @ cov @ unit)       # size when every trend is fully up
    w = np.minimum(np.clip(forecast, 0, None) * unit * full, CAP)
    return w / max(1.0, w.sum())


def rebalance(now: np.ndarray, target: np.ndarray, band: float = BAND) -> np.ndarray:
    """New weights: unchanged inside the band, otherwise to its edge. Closing a position is always complete."""
    gap = target - now
    new = np.where(np.abs(gap) <= band + SMALLEST * (band > 0), now, target - np.sign(gap) * band)
    return np.where((target <= 0) & (now > 0), 0.0, np.clip(new, 0, None))


def shrunk(corr: np.ndarray, shrink: float = 0.5) -> np.ndarray:
    """Pull every correlation half way towards their average (Ledoit & Wolf's idea): needed before inverting a noisy matrix."""
    n = len(corr)
    if n < 2:
        return corr
    out = (1 - shrink) * corr + shrink * (corr.sum() - n) / (n * (n - 1))
    np.fill_diagonal(out, 1.0)
    return out


def scored(said: dict, views: dict[str, float], said_at: pd.Timestamp, close: pd.DataFrame) -> tuple | None:
    """Compare opinions with what really happened in the 24 hours after them. said: the state() the forecaster saw; close: one
    column per coin, indexed by the END of the hour. Only what the trend score did not already say counts.
    None = the 24 hours are not over yet, or prices are missing."""
    start = said_at.ceil("h")
    end = start + pd.Timedelta(hours=HORIZON)
    if start not in close.index or end not in close.index:
        return None
    move = np.log(close.loc[end] / close.loc[start]).reindex(said["symbols"]).to_numpy()
    happened = move / (np.array(said["vol_hour"]) * np.sqrt(HORIZON)) - TREND_WORTH * np.array(said["forecast"])
    ok = np.isfinite(happened)
    v = np.array([views.get(s, 0.0) for s in said["symbols"]])
    return (v[ok], happened[ok], np.array(said["corr"])[np.ix_(ok, ok)]) if ok.any() else None


def skill(rounds: list[tuple[np.ndarray, np.ndarray, np.ndarray]], prior: float = TREND_WORTH, overlap: float = 1.0) -> tuple[float, float]:
    """What is one unit of opinion worth, in standard deviations of a coin's 24-hour move? Returns (estimate, its uncertainty).

    rounds: (opinions, what happened, correlation of the coins). Model: happened = b * opinion + noise, with the noise correlated
    across coins, and b ~ N(0, prior^2) before any evidence. Without the correlation, 15 coins that fall together would look like
    15 independent proofs. overlap: share of each round that is new information (24-hour windows every 4 hours: 1/6)."""
    evidence, precision = 0.0, 1 / prior ** 2
    for v, y, corr in rounds:
        a = np.linalg.solve(shrunk(corr), v)
        evidence, precision = evidence + overlap * (a @ y), precision + overlap * (a @ v)
    return float(evidence / precision), float(precision ** -0.5)
