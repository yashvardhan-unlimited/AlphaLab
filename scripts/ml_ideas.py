"""Machine learning on charts: which method finds something that Quant's trend score does not already know?

Every method sees the same facts about a coin at the end of an hour and predicts its next 24 hours, in units of the coin's own
normal move. WALK FORWARD: it learns only from the past, trades the next six months, then learns again with those months added.

  ridge         a weighted sum of all facts (linear regression, held back so it can't overreact)
  look-alikes   finds the 150 most similar charts of the past two days and asks what happened next (nearest neighbours)
  forest        many decision trees, each on a random part of the data; their average counts
  boosting      small decision trees, each one repairs the mistakes of those before it
  neural net    two hidden layers, average of three nets
  all together  the average of the methods above

Prices first:  see scripts/test_quant.py and scripts/test_funding.py
Run:           .venv\\Scripts\\python scripts\\ml_ideas.py learn       once, about 2 minutes: saves all predictions
               .venv\\Scripts\\python scripts\\ml_ideas.py design      (or check, exam)
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from alphalab import charts, store
from alphalab import quant as q
from alphalab.config import load_config
from scripts.test_quant import PERIODS, TRIALS, deflated_sharpe, measures, run

HORIZON = int(os.environ.get("HORIZON", 24))           # hours ahead; 72 was tried too
REFITS = [f"{y}-{m}-01" for y in range(2021, 2027) for m in ("01", "07")][1:]          # the first one: July 2021
FILE = Path("data/ml_predictions.npz" if HORIZON == 24 else f"data/ml_predictions_{HORIZON}.npz")
FACTS = Path(FILE.as_posix().replace("predictions", "facts"))
BINS = 32


# ---------- the facts ----------

def load():
    symbols, conn, futures = load_config().crypto.symbols, store.connect("data/history_1h.db"), store.connect("data/funding.db")
    bars = {s: store.load_bars(conn, s, "1h").drop(columns="fetched_at") for s in symbols}
    d = {c: pd.DataFrame({s: b[c] for s, b in bars.items()}).asfreq("1h") for c in ("open", "high", "low", "close", "volume")}
    index = d["close"].index
    d["future"] = pd.DataFrame({s: store.load_bars(futures, s, "1h")["close"] for s in symbols}).reindex(index)
    r = pd.read_sql_query("SELECT * FROM funding", futures)
    r["bar"] = pd.to_datetime(r["ts"], unit="ms", utc=True).dt.round("h") - pd.Timedelta(hours=1)       # known at the end of this bar
    d["funding"] = r.pivot_table(index="bar", columns="symbol", values="rate", aggfunc="sum").reindex(index=index, columns=symbols)
    return d


def facts(d: dict, m: dict) -> tuple[np.ndarray, list[str]]:
    """Shape (hours, coins, facts). Row t uses only what was known at the end of hour t."""
    close, high, low, vol = d["close"], d["high"], d["low"], m["vol"]
    x, r = np.log(close), pd.DataFrame(m["returns"], close.index, close.columns)
    f = {}
    for speed, z in zip(q.SPEEDS, q.trend_scores(x.to_numpy(), vol)):
        f[f"trend {speed[0]}h"] = z
    moves = {h: (x - x.shift(h)) / (vol * np.sqrt(h)) for h in (1, 4, 24, 72, 168, 720)}
    f |= {f"move {h}h": v for h, v in moves.items()}
    for h in (48, 168, 720):
        f[f"below {h}h high"] = (x - np.log(high).rolling(h).max()) / (vol * np.sqrt(h))
        f[f"above {h}h low"] = (x - np.log(low).rolling(h).min()) / (vol * np.sqrt(h))
    f["volatility rising"] = np.log(r.rolling(24).std() / vol)
    f["volume rising"] = np.log(d["volume"].rolling(24).mean() / d["volume"].rolling(720).mean())
    f["trending or swinging"] = np.log((x - x.shift(24)).rolling(720).var() / (24 * r.rolling(720).var()))        # variance ratio
    f["skew"] = r.rolling(168).skew()
    up, down = r.clip(lower=0).rolling(14).mean(), -r.clip(upper=0).rolling(14).mean()
    f["rsi"] = up / (up + down) - 0.5
    f["buyers in the candle"] = ((close - low) / (high - low)).rolling(24).mean() - 0.5
    f["funding 7d"] = d["funding"].fillna(0).rolling(168).sum() * 100
    f["future above coin"] = ((d["future"] / close - 1) * 1000).rolling(24).mean()
    # the coins as a network: each coin is linked to the others by its correlation
    sd = np.sqrt(np.einsum("tii->ti", m["cov"]))
    corr = np.nan_to_num(m["cov"] / (sd[:, :, None] * sd[:, None, :]))
    np.einsum("tii->ti", corr)[:] = 0
    links = np.maximum(corr.sum(axis=2), 1e-9)
    for h in (4, 24):
        own = np.nan_to_num(moves[h].to_numpy())
        f[f"behind its neighbours {h}h"] = np.einsum("tij,tj->ti", corr, own) / links - own
    f["central in the network"] = links / np.maximum(links.mean(axis=1, keepdims=True), 1e-9) - 1
    one = lambda v: np.repeat(np.asarray(v, float)[:, None], close.shape[1], axis=1)                         # the same for every coin
    f["how linked the market is"] = one(links.mean(axis=1) / close.shape[1])
    for h in (24, 168):
        f[f"rank of move {h}h"] = moves[h].rank(axis=1, pct=True) - 0.5
        f[f"BTC move {h}h"] = one(moves[h]["BTCUSDT"])
        f[f"market move {h}h"] = one(moves[h].mean(axis=1))
    f["hour of day"], f["hour of day 2"] = one(np.sin(close.index.hour * np.pi / 12)), one(np.cos(close.index.hour * np.pi / 12))
    f["weekend"] = one(close.index.day_of_week >= 5)
    shapes = {s: charts.patterns(pd.DataFrame({c: d[c][s] for c in ("open", "high", "low", "close", "volume")})) for s in close}
    for name in charts.MEANING:
        f[name] = pd.DataFrame({s: p[name] for s, p in shapes.items()}).rolling(3).max()                      # seen in the last 3 hours
    return np.stack([np.asarray(v, dtype=np.float32) for v in f.values()], axis=2), list(f)


def shapes_of_charts(x: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """The last two days of every chart as 16 points, moved to start at the same height and scaled by the coin's volatility."""
    back = np.stack([np.vstack([np.full((3 * k, x.shape[1]), np.nan), x[:len(x) - 3 * k]]) for k in range(1, 17)], axis=2)
    return ((x[:, :, None] - back) / (vol[:, :, None] * np.sqrt(24))).astype(np.float32)


def raw_graph(d: dict, m: dict) -> np.ndarray:
    """The candles themselves, for scripts/deep_ideas.py: move, height, place of the close, volume, and the move of BTC."""
    close, vol = d["close"], m["vol"]
    span = d["high"] - d["low"]
    layers = [m["returns"] / vol, np.log(d["high"] / d["low"]) / vol - 1, (close - d["low"]) / span - 0.5,
              np.log(d["volume"] / d["volume"].rolling(168).mean()), np.repeat((m["returns"] / vol)[:, [close.columns.get_loc("BTCUSDT")]], close.shape[1], axis=1)]
    return np.clip(np.nan_to_num(np.stack([np.asarray(v, dtype=np.float32) for v in layers], axis=2), posinf=0, neginf=0), -5, 5)


# ---------- the methods: each one learns from (a, y) and returns a function ----------

def ridge(a, y, shape, rng):
    w = np.linalg.solve(a.T @ a + 0.1 * len(a) * np.eye(a.shape[1]), a.T @ (y - y.mean()))
    return lambda b, s: b @ w + y.mean()


def look_alikes(a, y, shape, rng, k=150):
    known, y = shape[::2], y[::2]
    size = (known ** 2).sum(axis=1)

    def predict(b, s):
        out = np.empty(len(s))
        for i in range(0, len(s), 500):
            far = size - 2 * s[i:i + 500] @ known.T
            out[i:i + 500] = y[np.argpartition(far, k, axis=1)[:, :k]].mean(axis=1)
        return out
    return predict


def grow(binned, y, depth, tries, smallest, rng):
    """One decision tree as arrays: which fact, which border, and the average answer per leaf."""
    node, tree = np.zeros(len(y), dtype=np.int64), []
    for level in range(depth):
        n = 2 ** level
        best, fact, border = np.full(n, 1e-12), np.zeros(n, int), np.full(n, BINS)
        for j in rng.choice(binned.shape[1], tries, replace=False):
            key = node * BINS + binned[:, j]
            count = np.cumsum(np.bincount(key, minlength=n * BINS).reshape(n, BINS), axis=1)
            total = np.cumsum(np.bincount(key, y, minlength=n * BINS).reshape(n, BINS), axis=1)
            c, t = count[:, -1:], total[:, -1:]
            gain = total ** 2 / np.maximum(count, 1) + (t - total) ** 2 / np.maximum(c - count, 1) - t ** 2 / np.maximum(c, 1)
            gain = np.where((count >= smallest) & (c - count >= smallest), gain, 0)
            b = gain.argmax(axis=1)
            better = gain[np.arange(n), b] > best
            best, fact, border = np.where(better, gain[np.arange(n), b], best), np.where(better, j, fact), np.where(better, b, border)
        tree.append((fact, border))
        node = node * 2 + (binned[np.arange(len(y)), fact[node]] > border[node])
    count = np.bincount(node, minlength=2 ** depth)
    return tree, np.bincount(node, y, minlength=2 ** depth) / (count + smallest), node          # small leaves are held back


def walk(tree, leaf, binned):
    node = np.zeros(len(binned), dtype=np.int64)
    for fact, border in tree:
        node = node * 2 + (binned[np.arange(len(binned)), fact[node]] > border[node])
    return leaf[node]


def binning(a):
    edges = np.quantile(a, np.linspace(0, 1, BINS + 1)[1:-1], axis=0)
    return lambda b: np.stack([np.searchsorted(edges[:, j], b[:, j]) for j in range(b.shape[1])], axis=1)


def forest(a, y, shape, rng, trees=120):
    put = binning(a)
    binned, made = put(a), []
    for _ in range(trees):
        some = rng.choice(len(y), len(y) // 3)
        made.append(grow(binned[some], y[some], 6, 15, 300, rng)[:2])
    return lambda b, s: np.mean([walk(t, leaf, z) for z in [put(b)] for t, leaf in made], axis=0)


def boosting(a, y, shape, rng, trees=150, step=0.05):
    put = binning(a)
    binned, made, rest = put(a), [], y - y.mean()
    for _ in range(trees):
        some = rng.random(len(y)) < 0.5
        tree, leaf, _ = grow(binned[some], rest[some], 3, 15, 1000, rng)
        rest = rest - step * walk(tree, leaf, binned)
        made.append((tree, leaf))
    return lambda b, s: y.mean() + step * np.sum([walk(t, leaf, z) for z in [put(b)] for t, leaf in made], axis=0)


def neural_net(a, y, shape, rng, width=32, rounds=6, nets=3):
    made = []
    for _ in range(nets):
        sizes = [a.shape[1], width, width, 1]
        w = [rng.normal(0, 1 / np.sqrt(n), (n, k)) for n, k in zip(sizes, sizes[1:])] + [np.zeros(k) for k in sizes[1:]]
        w[2] *= 0.1
        m, v, t = [0 * p for p in w], [0 * p for p in w], 0
        for _ in range(rounds):
            for i in np.array_split(rng.permutation(len(y)), len(y) // 512):
                h1 = np.tanh(a[i] @ w[0] + w[3])
                h2 = np.tanh(h1 @ w[1] + w[4])
                e = (h2 @ w[2] + w[5] - y[i, None]) / len(i)                     # how wrong, then back through the layers
                e2 = e @ w[2].T * (1 - h2 ** 2)
                e1 = e2 @ w[1].T * (1 - h1 ** 2)
                g = [a[i].T @ e1, h1.T @ e2, h2.T @ e, e1.sum(0), e2.sum(0), e.sum(0)]
                t += 1
                for k in range(6):                                               # Adam
                    m[k], v[k] = 0.9 * m[k] + 0.1 * g[k], 0.999 * v[k] + 0.001 * g[k] ** 2
                    w[k] = w[k] * (1 - 1e-4 * (k < 3)) - 1e-3 * m[k] / (1 - 0.9 ** t) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        made.append(w)
    return lambda b, s: np.mean([(np.tanh(np.tanh(b @ w[0] + w[3]) @ w[1] + w[4]) @ w[2] + w[5])[:, 0] for w in made], axis=0)


METHODS = {"ridge": ridge, "look-alikes": look_alikes, "forest": forest, "boosting": boosting, "neural net": neural_net}


def one_fit(job):
    """Learn from everything before `start`, predict until `stop`."""
    name, start, stop = job
    z = np.load(FACTS)
    a, shape, y, ready, known = z["a"], z["shape"], z["y"], z["ready"], z["known"]
    t = np.arange(len(a))
    learn = ready & known & ((t < start - HORIZON) & (t % 8 == 0))[:, None]           # the last answers must be known before `start`
    now = ready & ((t >= start) & (t < stop))[:, None]
    mean, sd = a[learn].mean(axis=0), a[learn].std(axis=0) + 1e-9
    clean = lambda v: np.clip((v - mean) / sd, -4, 4)
    model = METHODS[name](clean(a[learn]), y[learn].astype(float), shape[learn], np.random.default_rng(7))
    return name, now, model(clean(a[now]), shape[now]), model(clean(a[learn][::7]), shape[learn][::7]).std()


def learn():
    d = load()
    m = q.model(d["close"].to_numpy())
    a, names = facts(d, m)
    x = np.log(d["close"].to_numpy())
    ahead = np.vstack([x[HORIZON:] - x[:-HORIZON], np.full((HORIZON, x.shape[1]), np.nan)])
    y = np.clip(ahead / (m["vol"] * np.sqrt(HORIZON)), -4, 4)
    starts = [int(d["close"].index.searchsorted(pd.Timestamp(t, tz="UTC"))) for t in REFITS] + [len(x)]
    np.savez(FACTS, a=np.nan_to_num(a, nan=0, posinf=0, neginf=0), shape=np.nan_to_num(shapes_of_charts(x, m["vol"])),
             y=np.nan_to_num(y).astype(np.float32), ready=m["ready"] & np.isfinite(m["vol"]) & np.isfinite(x), known=np.isfinite(y), starts=starts, graph=raw_graph(d, m))
    out = {n: np.full(x.shape, np.nan) for n in METHODS}
    jobs = [(n, s, e) for s, e in reversed(list(zip(starts, starts[1:]))) for n in METHODS]
    with ProcessPoolExecutor(6) as pool:
        for name, now, p, sd in pool.map(one_fit, jobs):
            out[name][now] = p / sd                                                   # in units of how much this method usually says
    out["all together"] = np.mean(list(out.values()), axis=0)
    np.savez(FILE, **out)
    print(f"{len(names)} facts, {len(jobs)} fits, saved to {FILE}")


# ---------- the verdict ----------

def main():
    period = sys.argv[1]
    if period == "learn":
        return learn()
    d, z = load(), np.load(FILE)
    index, close = d["close"].index, d["close"].to_numpy()
    m = q.model(close)
    first = max(PERIODS[period][0], REFITS[0])
    a, b = index.searchsorted(pd.Timestamp(first, tz="UTC")), min(index.searchsorted(pd.Timestamp(PERIODS[period][1], tz="UTC")), len(close) - 1)
    x, trend = np.log(close), m["forecast"]
    ahead = np.vstack([x[HORIZON:] - x[:-HORIZON], np.full((HORIZON, x.shape[1]), np.nan)]) / (m["vol"] * np.sqrt(HORIZON))

    def trusted(p):
        """The trend score plus the method's opinion times the influence it has EARNED: every day its old predictions are compared
        with what really happened (quant.skill). Starts at zero, never uses a prediction before its 24 hours are over."""
        rounds, weight, out = [], 0.0, trend.copy()
        for t in range(index.searchsorted(pd.Timestamp(REFITS[0], tz="UTC")), b):
            if t % 24 == 0:
                s = t - HORIZON
                ok = np.isfinite(p[s]) & np.isfinite(ahead[s])
                if ok.sum() > 1:
                    c = m["cov"][s][np.ix_(ok, ok)]
                    sd = np.sqrt(np.diag(c))
                    rounds.append((np.tanh(p[s][ok]), ahead[s][ok] - q.TREND_WORTH * trend[s][ok], c / np.outer(sd, sd)))
                if t % 168 == 0:
                    weight = max(0.0, q.skill(rounds, overlap=24 / HORIZON)[0]) / q.TREND_WORTH
                    weights[t] = weight
            out[t] = np.clip(trend[t] + weight * np.nan_to_num(np.tanh(p[t])), -1, 1)
        return out

    def trade(score):
        runs = []
        for phase in range(4):
            def decide(t, w):
                ok = m["ready"][t] & np.isfinite(score[t])
                if t % 4 != phase or not ok.any():
                    return None
                out = np.zeros(len(w))
                out[ok] = q.target_weights(score[t][ok], m["cov"][t][np.ix_(ok, ok)])
                return q.rebalance(w, out)
            r, turn, inv = run(close, range(a, b), decide)
            runs.append({**measures(r), "turnover": turn, "invested_pct": inv * 100, "p_deflated": deflated_sharpe(r, TRIALS + 11, 0.3)[1]})
        return pd.DataFrame(runs).mean()

    table, hits, earned = {"QUANT": trade(trend)}, {}, {}
    for name in ["trend score"] + list(z):
        p = trend if name == "trend score" else z[name]
        days = range(a, b - HORIZON, HORIZON)
        c = [np.corrcoef(p[t][ok], ahead[t][ok])[0, 1] for t in days if (ok := np.isfinite(p[t]) & np.isfinite(ahead[t])).sum() > 5]
        ok = np.isfinite(p[a:b]) & np.isfinite(ahead[a:b])
        hits[name] = {"which coin": np.mean(c), "+-": np.std(c) / np.sqrt(len(c)), "which way": np.corrcoef(p[a:b][ok], ahead[a:b][ok])[0, 1]}
        if name != "trend score":
            table[name] = trade(np.tanh(p))
            table[f"QUANT + {name}"] = trade((trend + np.tanh(p)) / 2)
            weights = {}
            table[f"QUANT + trusted {name}"] = trade(trusted(p))
            earned[name] = pd.Series(weights).rename(lambda t: f"{index[t].year}{'a' if index[t].month < 7 else 'b'}").groupby(level=0).mean()
    print(f"\n{period}: {index[a]:%Y-%m-%d} to {index[b]:%Y-%m-%d}\n\ncorrelation of the prediction with the next {HORIZON} hours (0 = worthless)")
    print(pd.DataFrame(hits).T.round(3).to_string())
    print(f"\ninfluence earned, as a share of the trend score, per half year\n{pd.DataFrame(earned).T.round(2).to_string()}")
    print(f"\ntrading after costs\n{pd.DataFrame(table).T.round(2).to_string()}")


if __name__ == "__main__":
    main()
