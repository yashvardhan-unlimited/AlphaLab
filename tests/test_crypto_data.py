"""Crypto data layer tests. No network: a fake exchange and a fake WebSocket stand in."""
import json
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from alphalab import binance, store
from alphalab.binance import BinanceProvider, Quote, parse_book_ticker, parse_rest_klines, parse_ws_kline
from alphalab.calendars import UTC, CryptoCalendar
from alphalab.collect import Collector, QuoteSampler
from alphalab.config import load_config

CFG = load_config().crypto
CAL = CryptoCalendar()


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


@pytest.fixture
def conn():
    return store.connect(":memory:")


def one_coin_cfg(**kw):
    return CFG.model_copy(update={"symbols": ["BTCUSDT"], "intervals": ["1m"], **kw})


# ---------- parsing Binance messages ----------

def test_parse_book_ticker():
    t = utc("2026-12-23 13:38:11.250")
    q = parse_book_ticker(json.loads(ws_quote(bid="46986.29", ask="46986.30", uid=77))["data"], t)
    assert (q.symbol, q.bid, q.ask, q.bid_qty, q.ask_qty, q.update_id, q.received_at) == \
           ("BTCUSDT", 46986.29, 46986.30, 1.5, 2.0, 77, t)


def test_parse_rest_klines_uses_open_time_in_utc():
    df = parse_rest_klines([rest_row("2026-12-23 13:37"), rest_row("2026-12-23 13:38", 200)])
    assert list(df.index) == [utc("2026-12-23 13:37"), utc("2026-12-23 13:38")]
    assert df.iloc[1].to_dict() == {"open": 200, "high": 201, "low": 199, "close": 200.5, "volume": 12.5}


def test_parse_ws_kline_reports_closed_flag():
    sym, iv, closed, bar = parse_ws_kline(json.loads(ws_kline("2026-12-23 13:38", closed=True))["data"])
    assert (sym, iv, closed) == ("BTCUSDT", "1m", True) and bar.index[0] == utc("2026-12-23 13:38")


def test_fetch_bars_pages_through_1000_bar_limit(monkeypatch):
    p = BinanceProvider("https://example.invalid")
    first = [rest_row((utc("2026-12-01") + timedelta(minutes=i)).isoformat()[:16]) for i in range(1000)]
    second = [rest_row("2026-12-01 16:40"), rest_row("2026-12-01 16:41")]
    asked = []

    def fake_get(path, **params):
        asked.append(params["startTime"])
        return first if len(asked) == 1 else second
    monkeypatch.setattr(p, "_get", fake_get)
    df = p.fetch_bars("BTCUSDT", "1m", utc("2026-12-01"), utc("2026-12-02"))
    assert len(df) == 1002
    assert asked == [ms("2026-12-01 00:00"), ms("2026-12-01 16:40")]  # 2nd page starts after bar 1000


def test_symbol_rules_parsing(monkeypatch):
    p = BinanceProvider("https://example.invalid")
    info = {"symbols": [{"symbol": "BTCUSDT", "filters": [
        {"filterType": "PRICE_FILTER", "tickSize": "0.01000000"},
        {"filterType": "LOT_SIZE", "stepSize": "0.00001000"},
        {"filterType": "NOTIONAL", "minNotional": "5.00000000"}]}]}
    monkeypatch.setattr(p, "_get", lambda path, **kw: info)
    assert p.symbol_rules(["BTCUSDT"]) == {"BTCUSDT": {"tick_size": 0.01, "step_size": 0.00001, "min_notional": 5.0}}


def test_clock_offset_uses_middle_of_round_trip(monkeypatch):
    # (our send time, our receive time, server's clock reading) per request
    script = [(0.0, 0.6, 0),                    # warm-up incl. TLS handshake: ignored
              (1000.0, 1000.3, 1_000_000),      # slow (300 ms): offset +150 ms, less trustworthy
              (2000.0, 2000.1, 2_000_000)]      # fast (100 ms): offset +50 ms  <- kept
    times = iter(t for s, r, _ in script for t in (s, r))
    servers = iter(srv for _, _, srv in script)

    class FakeConn:
        def __init__(self, host, timeout): pass
        def request(self, *a, **k): pass
        def getresponse(self):
            body = json.dumps({"serverTime": next(servers)}).encode()
            return type("R", (), {"read": lambda self: body})()
        def close(self): pass

    monkeypatch.setattr(binance.time, "time", lambda: next(times))
    monkeypatch.setattr(binance.http.client, "HTTPSConnection", FakeConn)
    p = BinanceProvider("https://example.invalid")
    assert p.clock_offset_ms(samples=2) == pytest.approx(50.0)  # our clock is 50 ms ahead


# ---------- 24/7 calendar ----------

def test_crypto_calendar():
    d = date(2026, 12, 23)
    assert len(CAL.expected_bar_starts(d, "1m")) == 1440 and len(CAL.expected_bar_starts(d, "5m")) == 288
    assert CAL.expected_bar_starts(d, "5m")[0] == utc("2026-12-23 00:00")
    assert CAL.bar_end(utc("2026-12-23 23:55"), "5m") == utc("2026-12-24 00:00")
    assert CAL.is_open(utc("2026-12-26 03:00"))                # Saturday: open


# ---------- quotes ----------

def q(symbol, t, uid):
    return Quote(symbol, 100, 1, 100.1, 1, uid, utc(t))


def test_sampler_keeps_last_quote_per_coin_per_second():
    s = QuoteSampler()
    assert s.add(q("BTCUSDT", "2026-12-23 10:00:00.100", 1)) == []
    assert s.add(q("BTCUSDT", "2026-12-23 10:00:00.900", 2)) == []
    assert s.add(q("ETHUSDT", "2026-12-23 10:00:00.950", 3)) == []
    out = s.add(q("BTCUSDT", "2026-12-23 10:00:01.050", 4))   # new second -> previous second is written
    assert sorted(x.update_id for x in out) == [2, 3]
    assert [x.update_id for x in s.flush()] == [4]


def test_handle_quote_updates_latest_and_stores_sampled(conn):
    c = Collector(one_coin_cfg(), conn, FakeExchange(), connect=lambda *a, **k: None)
    c.handle(ws_quote(uid=1), utc("2026-12-23 10:00:00.1"))
    c.handle(ws_quote(uid=2, bid="100.5", ask="100.6"), utc("2026-12-23 10:00:01.1"))
    assert c.latest["BTCUSDT"].bid == 100.5
    assert conn.execute("SELECT update_id, received_at FROM quotes").fetchall() == \
           [(1, "2026-12-23T10:00:00.100+00:00")]


# ---------- bars ----------

def test_only_closed_ws_bars_are_stored_with_receive_time(conn):
    c = Collector(one_coin_cfg(), conn, FakeExchange(), connect=lambda *a, **k: None)
    c.handle(ws_kline("2026-12-23 10:00", closed=False), utc("2026-12-23 10:00:30"))
    assert conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 0
    c.handle(ws_kline("2026-12-23 10:00", closed=True), utc("2026-12-23 10:01:00.400"))
    assert conn.execute("SELECT ts, fetched_at FROM bars").fetchall() == \
           [("2026-12-23T10:00:00+00:00", "2026-12-23T10:01:00.400+00:00")]


def test_no_look_ahead_with_millisecond_receive_times(conn):
    c = Collector(one_coin_cfg(), conn, FakeExchange(), connect=lambda *a, **k: None)
    c.handle(ws_kline("2026-12-23 10:00", closed=True), utc("2026-12-23 10:01:00.400"))
    seen = lambda t: len(store.bars_available_at(conn, CAL, "BTCUSDT", "1m", utc(t)))
    assert seen("2026-12-23 10:01:00.200") == 0   # bar ended, but had not reached us yet
    assert seen("2026-12-23 10:01:00.500") == 1


def test_backfill_drops_the_still_open_bar_and_resumes_from_last(conn):
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    rows = [rest_row((now - timedelta(minutes=m)).isoformat()[:16]) for m in (3, 2, 1, 0)]  # last is open
    ex = FakeExchange({("BTCUSDT", "1m"): parse_rest_klines(rows)})
    c = Collector(one_coin_cfg(), conn, ex, connect=lambda *a, **k: None)
    assert c.backfill() == 3
    c.backfill()
    assert ex.calls[-1][2] == now - timedelta(minutes=1)    # second backfill starts at the last stored bar


def test_gap_repair_fetches_missing_and_logs_unavailable(conn):
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    starts = [now - timedelta(minutes=m) for m in range(10, 0, -1)]          # 10 closed bars
    all_bars = parse_rest_klines([rest_row(t.isoformat()[:16]) for t in starts])
    store.save_bars(conn, "BTCUSDT", "1m", all_bars.drop([starts[3], starts[5]]), now, "test")  # 2 gaps
    exchange_has = all_bars.drop([starts[5]])                                # exchange lacks one of them
    c = Collector(one_coin_cfg(), conn, FakeExchange({("BTCUSDT", "1m"): exchange_has}),
                  connect=lambda *a, **k: None)
    assert c.repair_gaps(lookback=timedelta(minutes=10)) == 1
    issues = conn.execute("SELECT detail FROM data_issues WHERE kind='missing'").fetchall()
    assert issues == [(f"{starts[5].isoformat()} not available from exchange",)]


# ---------- reconnect ----------

class StopTest(BaseException):
    """Ends the endless collector loop inside tests."""


class FakeSocket:
    def __init__(self, messages):
        self.messages = list(messages)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def recv(self, timeout=None):
        if self.messages:
            item = self.messages.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        raise ConnectionResetError("server closed the connection")


def test_reconnects_with_growing_wait_and_backfills_after_each_connect(conn):
    attempts = []

    def fake_connect(url, open_timeout):
        attempts.append(url)
        if len(attempts) == 1:
            return FakeSocket([ws_quote(uid=1)])                 # works, then drops
        if len(attempts) in (2, 3):
            raise OSError("network down")                        # two failed reconnects
        return FakeSocket([ws_quote(uid=2), StopTest()])         # back up; then end the test

    slept = []
    ex = FakeExchange()
    c = Collector(one_coin_cfg(), conn, ex, connect=fake_connect, sleep=slept.append)
    with pytest.raises(StopTest):
        c.run()
    assert slept == [1.0, 2.0, 4.0]                               # 1s, then 2s, then 4s
    assert len(ex.calls) == 3                                     # startup + after each successful connect
    assert c.reconnects == 3 and c.latest["BTCUSDT"].update_id == 2
    kinds = [k for (k,) in conn.execute("SELECT kind FROM health ORDER BY id")]
    assert kinds.count("ws_connected") == 2 and kinds.count("ws_disconnected") == 3
    assert "btcusdt@bookTicker" in attempts[0] and "btcusdt@kline_1m" in attempts[0]


# ---------- freshness gate ----------

def test_trading_blocked_when_data_or_clock_is_not_trustworthy(conn):
    c = Collector(one_coin_cfg(), conn, FakeExchange(), connect=lambda *a, **k: None)
    now = utc("2026-12-23 10:00:20")
    assert c.trading_blocker("BTCUSDT", now) == "stream disconnected"
    c.connected = True
    assert "clock" in c.trading_blocker("BTCUSDT", now)
    c.clock_offset_ms = 1500.0
    assert "clock" in c.trading_blocker("BTCUSDT", now)          # PC clock more than 1 s off
    c.clock_offset_ms = 40.0
    assert c.trading_blocker("BTCUSDT", now) == "no quote yet"
    c.handle(ws_quote(), utc("2026-12-23 10:00:09"))             # 11 s old at `now`
    assert c.trading_blocker("BTCUSDT", now) == "quote is 11.0s old"
    c.handle(ws_quote(uid=2), utc("2026-12-23 10:00:15"))        # 5 s old
    assert c.trading_blocker("BTCUSDT", now) is None
