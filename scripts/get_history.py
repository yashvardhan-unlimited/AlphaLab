"""Download months of public 5-minute bars into data/history.db, used only by the backtest.

Run:  .venv\\Scripts\\python scripts\\get_history.py --days 180
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from alphalab import store
from alphalab.binance import BinanceProvider
from alphalab.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--days", type=int, default=180)
args = ap.parse_args()
cfg = load_config().crypto
conn, now = store.connect("data/history.db"), store.utc_now()
provider = BinanceProvider(cfg.rest_url)


def fetch(symbol):
    start = store.last_bar_start(store.connect("data/history.db"), symbol, "5m") or now - timedelta(days=args.days)
    return symbol, provider.fetch_bars(symbol, "5m", start, now - timedelta(minutes=5))   # finished bars only


with ThreadPoolExecutor(3) as pool:                       # gentle: well below the public request limit
    for symbol, bars in pool.map(fetch, cfg.symbols):
        print(symbol, store.save_bars(conn, symbol, "5m", bars, now, "binance"), flush=True)
