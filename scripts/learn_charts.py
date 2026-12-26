"""Measure what really happened after each chart pattern, and save it as lessons for the AI agents.

Look for patterns that work in BOTH halves of the history; one half alone is easily luck.
Run (after get_history.py):  .venv\\Scripts\\python scripts\\learn_charts.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from alphalab import store
from alphalab.charts import LESSONS_FILE, hourly, patterns
from alphalab.config import load_config

COST = 0.25
cfg = load_config().crypto
conn = store.connect(sys.argv[1] if len(sys.argv) > 1 else "data/history.db")
seen = []
for s in cfg.symbols:
    h = hourly(store.load_bars(conn, s, "5m"))
    p = patterns(h)
    for hours in (4, 24):
        later = (h["close"].shift(-hours) / h["close"] - 1) * 100
        p[f"extra_{hours}"] = later - later.mean()             # compared with this coin's normal
    p["volatility"] = h["close"].pct_change(24).std() * 100
    seen.append(p.iloc[200:-24])
everything = pd.concat(seen)
middle = everything.index.min() + (everything.index.max() - everything.index.min()) / 2
out = {}
for name in [c for c in everything.columns if not c.startswith(("extra", "vol"))]:
    hit = everything[everything[name].astype(bool)]
    a, b = hit.loc[hit.index < middle, "extra_24"].mean(), hit.loc[hit.index >= middle, "extra_24"].mean()
    mean = hit["extra_24"].mean()
    same = a * b > 0
    verdict = ("Too few to judge." if len(hit) < 60 else
               f"Held in both halves of the test ({a:+.2f}% and {b:+.2f}%): useful hint." if same and min(abs(a), abs(b)) > COST else
               f"Same direction in both halves but smaller than the cost ({a:+.2f}% and {b:+.2f}%): weak." if same else
               f"Contradicted itself ({a:+.2f}% then {b:+.2f}%): do not rely on it.")
    out[name] = {"times": len(hit), "extra_4h_pct": round(hit["extra_4"].mean(), 3), "extra_24h_pct": round(mean, 3),
                 "rose_24h_pct": round((hit["extra_24"] > 0).mean() * 100, 1), "verdict": verdict}
LESSONS_FILE.write_text(json.dumps({"coins": len(cfg.symbols), "from": f"{everything.index.min():%Y-%m-%d}",
                                    "to": f"{everything.index.max():%Y-%m-%d}", "patterns": out}, indent=1), encoding="utf-8")
print(pd.DataFrame(out).T.to_string())
