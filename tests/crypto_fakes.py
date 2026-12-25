"""Fake exchange data for crypto tests ONLY (never written to the real database)."""
import json
from datetime import datetime

from alphalab.binance import parse_rest_klines
from alphalab.calendars import UTC
from alphalab.config import load_config

CFG = load_config().crypto
CFG.symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]   # five are enough for tests
CFG.llm.enabled = False                                                  # tests never call a real model


def utc(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


def ms(s: str) -> int:
    return int(utc(s).timestamp() * 1000)


def rest_row(start: str, price: float = 100.0) -> list:
    """One kline row exactly as Binance's REST API returns it (numbers as strings)."""
    return [ms(start), str(price), str(price + 1), str(price - 1), str(price + 0.5), "12.5",
            ms(start) + 59_999, "1250.0", 42, "6.0", "600.0", "0"]


def ws_kline(start: str, closed: bool, symbol="BTCUSDT", interval="1m") -> str:
    k = {"t": ms(start), "T": ms(start) + 59_999, "s": symbol, "i": interval, "o": "100", "c": "101",
         "h": "102", "l": "99", "v": "3.5", "x": closed}
    return json.dumps({"stream": f"{symbol.lower()}@kline_{interval}",
                       "data": {"e": "kline", "E": ms(start), "s": symbol, "k": k}})


def ws_quote(symbol="BTCUSDT", bid="100.0", ask="100.1", uid=1) -> str:
    return json.dumps({"stream": f"{symbol.lower()}@bookTicker",
                       "data": {"u": uid, "s": symbol, "b": bid, "B": "1.5", "a": ask, "A": "2.0"}})


class FakeExchange:
    """Stands in for BinanceProvider. `bars` maps (symbol, interval) -> DataFrame it can serve."""
    name = "fake"

    def __init__(self, bars=None, offset_ms=5.0):
        self.bars, self.offset_ms, self.calls = bars or {}, offset_ms, []

    def fetch_bars(self, symbol, interval, start, end):
        self.calls.append((symbol, interval, start, end))
        df = self.bars.get((symbol, interval), parse_rest_klines([]))
        return df[(df.index >= start) & (df.index <= end)]

    def clock_offset_ms(self):
        return self.offset_ms

    def symbol_rules(self, symbols):
        return {s: {"tick_size": 0.01, "step_size": 0.00001, "min_notional": 5.0} for s in symbols}
