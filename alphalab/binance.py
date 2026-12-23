"""Binance PUBLIC market data over REST, plus parsers for its WebSocket messages.

No API key, no account: we only call public endpoints on Binance's market-data-only server
(data-api.binance.vision), which cannot place orders. Uses only the standard library for HTTP.
"""
import http.client
import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from alphalab.calendars import MINUTES, UTC
from alphalab.providers import BAR_COLUMNS, DataProvider


@dataclass(frozen=True)
class Quote:
    """Best bid/ask. received_at is OUR clock: Binance's bookTicker message has no timestamp."""
    symbol: str
    bid: float
    bid_qty: float
    ask: float
    ask_qty: float
    update_id: int
    received_at: datetime


def ms_to_utc(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, UTC)


def to_ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


def parse_book_ticker(d: dict, received_at: datetime) -> Quote:
    # {"u":105925102364,"s":"BTCUSDT","b":"46986.29","B":"0.74","a":"46986.30","A":"2.01"}
    return Quote(d["s"], float(d["b"]), float(d["B"]), float(d["a"]), float(d["A"]), int(d["u"]), received_at)


def _bars_frame(rows: list[tuple]) -> pd.DataFrame:
    idx = pd.DatetimeIndex([ms_to_utc(r[0]) for r in rows], name="ts")
    return pd.DataFrame([r[1:] for r in rows], columns=BAR_COLUMNS, index=idx, dtype=float)


def parse_rest_klines(rows: list[list]) -> pd.DataFrame:
    # [openTime, open, high, low, close, volume, closeTime, quoteVolume, trades, ...]; prices are strings
    return _bars_frame([(r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in rows])


def parse_ws_kline(d: dict) -> tuple[str, str, bool, pd.DataFrame]:
    """Returns (symbol, interval, is_closed, one-row frame). Only closed bars are final."""
    k = d["k"]
    frame = _bars_frame([(k["t"], float(k["o"]), float(k["h"]), float(k["l"]), float(k["c"]), float(k["v"]))])
    return k["s"], k["i"], bool(k["x"]), frame


class BinanceProvider(DataProvider):
    name = "binance"

    def __init__(self, rest_url: str, timeout: float = 10):
        self.rest_url = rest_url.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, **params):
        url = f"{self.rest_url}{path}" + (f"?{urllib.parse.urlencode(params)}" if params else "")
        req = urllib.request.Request(url, headers={"User-Agent": "alphalab-paper-trading"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def server_time(self) -> datetime:
        return ms_to_utc(self._get("/api/v3/time")["serverTime"])

    def clock_offset_ms(self, samples: int = 5) -> float:
        """How far our PC clock is from Binance's (positive = our clock is ahead).

        Assumes the server read its clock in the middle of the round trip. A fresh HTTPS
        connection spends ~0.5 s on the TLS handshake BEFORE the request, which skews that, so we
        warm up one connection, take several samples on it, and keep the fastest round trip."""
        host = urllib.parse.urlparse(self.rest_url).netloc
        conn = http.client.HTTPSConnection(host, timeout=self.timeout)
        try:
            best = None
            for i in range(samples + 1):
                t0 = time.time()
                conn.request("GET", "/api/v3/time", headers={"User-Agent": "alphalab-paper-trading"})
                server = json.loads(conn.getresponse().read())["serverTime"] / 1000
                t1 = time.time()
                if i == 0:
                    continue  # warm-up request includes the handshake
                if best is None or t1 - t0 < best[0]:
                    best = (t1 - t0, ((t0 + t1) / 2 - server) * 1000)
            return best[1]
        finally:
            conn.close()

    def symbol_rules(self, symbols: list[str]) -> dict[str, dict]:
        """Smallest price step, smallest quantity step, minimum order value (USDT) per coin."""
        info = self._get("/api/v3/exchangeInfo", symbols=json.dumps(symbols, separators=(",", ":")))
        rules = {}
        for s in info["symbols"]:
            f = {x["filterType"]: x for x in s["filters"]}
            notional = f.get("NOTIONAL") or f.get("MIN_NOTIONAL") or {}
            rules[s["symbol"]] = {"tick_size": float(f["PRICE_FILTER"]["tickSize"]),
                                  "step_size": float(f["LOT_SIZE"]["stepSize"]),
                                  "min_notional": float(notional.get("minNotional", 0))}
        return rules

    def fetch_bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame:
        """All bars with start time in [start, end], paging 1000 at a time.
        The last one may still be open; quality.clean_bars drops unfinished bars."""
        step = timedelta(minutes=MINUTES[interval])
        frames, s = [], start
        while s <= end:
            rows = self._get("/api/v3/klines", symbol=symbol, interval=interval,
                             startTime=to_ms(s), endTime=to_ms(end), limit=1000)
            if not rows:
                break
            frames.append(parse_rest_klines(rows))
            if len(rows) < 1000:
                break
            s = ms_to_utc(rows[-1][0]) + step
        if not frames:
            return pd.DataFrame(columns=BAR_COLUMNS, index=pd.DatetimeIndex([], tz=UTC, name="ts"))
        return pd.concat(frames)

    def fetch_actions(self, symbol: str) -> pd.DataFrame:
        return pd.DataFrame(columns=["ex_date", "kind", "value"])  # crypto has no splits or dividends
