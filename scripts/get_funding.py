"""Download public futures prices (hourly) and funding rates from Binance, used only for testing on the past.

A "perpetual future" follows a coin's price without owning the coin. Every 4 or 8 hours one side pays the other: when the
funding rate is positive, those who bet on a rise pay those who bet on a fall.
Public data only: no key, no account, and this address is only ever read.

Run:  .venv\\Scripts\\python scripts\\get_funding.py       about 4 minutes the first time, into data/funding.db
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from alphalab import store
from alphalab.binance import BinanceProvider, to_ms
from alphalab.config import load_config

DB = "data/funding.db"
START = datetime(2020, 12, 27, tzinfo=timezone.utc)


class Futures(BinanceProvider):
    def _get(self, path, **params):
        time.sleep(0.15)                                      # gentle: well below the public request limit
        return super()._get(path.replace("/api/v3/", "/fapi/v1/"), **params)


def connect():
    conn = store.connect(DB)
    conn.execute("CREATE TABLE IF NOT EXISTS funding (symbol TEXT, ts INTEGER, rate REAL, PRIMARY KEY (symbol, ts))")   # ts: ms, UTC
    return conn


def fetch(symbol):
    conn, now = connect(), store.utc_now()
    last = conn.execute("SELECT MAX(ts) FROM funding WHERE symbol=?", (symbol,)).fetchone()[0]
    start, rates = last + 1 if last else to_ms(START), []
    while page := provider._get("/fapi/v1/fundingRate", symbol=symbol, startTime=start, limit=1000):
        rates += [(symbol, r["fundingTime"], float(r["fundingRate"])) for r in page]
        start = page[-1]["fundingTime"] + 1
        if len(page) < 1000:
            break
    bars = provider.fetch_bars(symbol, "1h", store.last_bar_start(conn, symbol, "1h") or START, now - timedelta(hours=1))
    return symbol, rates, bars, now


if __name__ == "__main__":
    provider, conn = Futures("https://fapi.binance.com"), connect()
    with ThreadPoolExecutor(3) as pool:
        for symbol, rates, bars, now in pool.map(fetch, load_config().crypto.symbols):
            with conn:
                conn.executemany("INSERT OR IGNORE INTO funding VALUES (?,?,?)", rates)
            print(symbol, len(rates), "funding rates,", store.save_bars(conn, symbol, "1h", bars, now, "binance futures"), flush=True)
