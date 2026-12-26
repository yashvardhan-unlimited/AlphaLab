"""Famous ideas that did NOT earn a place in the Quant agent. Kept so that the comparison in test_quant.py can be repeated."""
import numpy as np
import pandas as pd

from alphalab import quant as q


def markowitz(forecast, cov, steps=60):
    """Mean-variance optimiser: maximise expected return - risk, long only, at most CAP per coin (projected gradient steps)."""
    sd = np.sqrt(np.diag(cov))
    cov = q.shrunk(cov / np.outer(sd, sd)) * np.outer(sd, sd)
    free = np.linalg.solve(cov, sd)                                        # the best portfolio if every trend is fully up
    want = sd * forecast * q.TARGET_VOL / np.sqrt(q.HOURS_PER_YEAR) / np.sqrt(free @ cov @ free)
    w, step = np.zeros(len(sd)), 1 / np.linalg.eigvalsh(cov)[-1]
    for _ in range(steps):
        w = np.clip(w + step * (want - cov @ w), 0, q.CAP)
        w /= max(1.0, w.sum())
    return w


def har_volatility(r):
    """HAR (Corsi): tomorrow's log variance = a + b * last day + c * last week + d * last month, one regression for all coins,
    fitted again every 30 days on the past only. Returns volatility per hour."""
    sq = pd.DataFrame(r ** 2)
    day, week, month = (np.log(sq.rolling(n).sum().to_numpy() / (n / 24) + 1e-9) for n in (24, 168, 720))
    x = np.stack([np.ones_like(day), day, week, month], axis=-1)
    tomorrow = np.vstack([day[24:], np.full((24, day.shape[1]), np.nan)])
    out = np.full(day.shape, np.nan)
    for t in range(2160, len(r), 720):
        known = slice(0, t - 24, 24)                                       # its "tomorrow" was over before t
        a, b = x[known].reshape(-1, 4), tomorrow[known].reshape(-1)
        ok = np.isfinite(a).all(axis=1) & np.isfinite(b)
        beta, left, *_ = np.linalg.lstsq(a[ok], b[ok], rcond=None)
        out[t:t + 720] = x[t:t + 720] @ beta + left[0] / ok.sum() / 2      # + half the variance: mean of a lognormal
    return np.sqrt(np.exp(out) / 24)


def calm_probability(market):
    """Hidden Markov model with a calm and a wild state on 4-hour market returns. Fitted again every 30 days on the last two
    years (Baum-Welch); in between only the forward filter runs, so nothing looks ahead. Returns P(calm) per hour."""
    x = market[:len(market) // 4 * 4].reshape(-1, 4).sum(axis=1)
    stay, mean, sd = np.array([[.97, .03], [.05, .95]]), np.zeros(2), np.array([.012, .035])
    first, out = int(np.argmax(x != 0)), np.full(len(x), 0.5)

    def density(z):
        return np.exp(-((np.asarray(z)[..., None] - mean) / sd) ** 2 / 2) / sd + 1e-12

    for start in range(first + 360, len(x), 180):
        z = x[max(first, start - 4380):start]
        for _ in range(8 if start == first + 360 else 3):
            d, n = density(z), len(z)
            fwd, back, scale = np.zeros((n, 2)), np.ones((n, 2)), np.zeros(n)
            for t in range(n):
                fwd[t] = (fwd[t - 1] @ stay if t else np.full(2, .5)) * d[t]
                scale[t] = fwd[t].sum()
                fwd[t] /= scale[t]
            for t in range(n - 2, -1, -1):
                back[t] = stay @ (d[t + 1] * back[t + 1]) / scale[t + 1]
            g = fwd * back
            g /= g.sum(axis=1, keepdims=True)
            moves = stay * np.einsum("ti,tj->ij", fwd[:-1], d[1:] * back[1:] / scale[1:, None])
            stay = moves / moves.sum(axis=1, keepdims=True)
            mean = (g * z[:, None]).sum(axis=0) / g.sum(axis=0)
            sd = np.sqrt((g * (z[:, None] - mean) ** 2).sum(axis=0) / g.sum(axis=0))
        p, calm = fwd[-1], int(np.argmin(sd))
        for t in range(start, min(len(x), start + 180)):
            p = (p @ stay) * density(x[t])
            p /= p.sum()
            out[t] = p[calm]
    hourly = np.concatenate([np.full(3, .5), np.repeat(out, 4)])           # a 4-hour return is known at the end of its 4th hour
    return np.pad(hourly, (0, max(0, len(market) - len(hourly))), mode="edge")[:len(market)]
