"""Download public price bars from Binance, used only for testing on the past.

Run:  .venv\\Scripts\\python scripts\\get_history.py --days 180                  5-minute bars into data/history.db
      .venv\\Scripts\\python scripts\\get_history.py --interval 1h --days 2200    years of hourly bars into data/history_1h.db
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
ap.add_argument("--interval", choices=["5m", "1h"], default="5m")
args = ap.parse_args()
DB, STEP = ("data/history.db", timedelta(minutes=5)) if args.interval == "5m" else ("data/history_1h.db", timedelta(hours=1))
cfg = load_config().crypto
conn, now = store.connect(DB), store.utc_now()
provider = BinanceProvider(cfg.rest_url)


def fetch(symbol):
    start = store.last_bar_start(store.connect(DB), symbol, args.interval) or now - timedelta(days=args.days)
    return symbol, provider.fetch_bars(symbol, args.interval, start, now - STEP)   # finished bars only


with ThreadPoolExecutor(5) as pool:                       # gentle: well below the public request limit
    for symbol, bars in pool.map(fetch, cfg.symbols):
        print(symbol, store.save_bars(conn, symbol, args.interval, bars, now, "binance"), flush=True)
