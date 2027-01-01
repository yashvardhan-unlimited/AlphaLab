"""Live crypto data collector.

One WebSocket carries best bid/ask plus 1-min and 5-min bars for every coin.
If it drops, we wait (1s, 2s, 4s ... up to 60s), reconnect, and backfill missed bars over REST.

Run:  .venv\\Scripts\\python -m alphalab.collect               runs until Ctrl+C
      .venv\\Scripts\\python -m alphalab.collect --seconds 60  short live check
      .venv\\Scripts\\python -m alphalab.collect --report      what is stored
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

from alphalab import quality, store
from alphalab.binance import BinanceProvider, Quote, parse_book_ticker, parse_ws_kline
from alphalab.calendars import MINUTES, CryptoCalendar, fmt_ist
from alphalab.config import CryptoConfig, load_config
from alphalab.store import utc_now

CAL = CryptoCalendar()


class QuoteSampler:
    """Keeps only the LAST quote of each coin per second (to keep the database small).
    add() returns the quotes to save once a new second has started."""

    def __init__(self):
        self.pending: dict[str, Quote] = {}
        self.second: int | None = None

    def add(self, q: Quote) -> list[Quote]:
        sec = int(q.received_at.timestamp())
        out = []
        if self.second is not None and sec > self.second:
            out = list(self.pending.values())
            self.pending = {}
        self.second = sec if self.second is None else max(self.second, sec)
        self.pending[q.symbol] = q
        return out

    def flush(self) -> list[Quote]:
        out, self.pending = list(self.pending.values()), {}
        return out


class Collector:
    def __init__(self, cfg: CryptoConfig, conn, provider, connect=None, sleep=time.sleep):
        if connect is None:
            from websockets.sync.client import connect  # built-in ping/pong keep-alive
        self.cfg, self.conn, self.provider = cfg, conn, provider
        self.connect, self.sleep = connect, sleep
        self.latest: dict[str, Quote] = {}
        self.sampler = QuoteSampler()
        self.connected = False
        self.clock_offset_ms: float | None = None
        self.msgs = self.bars_saved = self.reconnects = 0
        self._last = {"status": 0.0, "gaps": time.monotonic(), "clock": time.monotonic()}

    def stream_url(self) -> str:
        names = []
        for s in self.cfg.symbols:
            names.append(f"{s.lower()}@bookTicker")
            names += [f"{s.lower()}@kline_{i}" for i in self.cfg.intervals]
        return f"{self.cfg.ws_url.rstrip('/')}/stream?streams={'/'.join(names)}"

    # ---------- freshness: may we trade on this coin right now? ----------

    def trading_blocker(self, symbol: str, now: datetime, max_age: float | None = None) -> str | None:
        """None if the coin's data is fit to trade on, otherwise the reason it is not."""
        if not self.connected:
            return "stream disconnected"
        if self.clock_offset_ms is None or abs(self.clock_offset_ms) > self.cfg.max_clock_offset_ms:
            return f"PC clock offset {self.clock_offset_ms} ms (unknown or too large)"
        q = self.latest.get(symbol)
        if q is None:
            return "no quote yet"
        age = (now - q.received_at).total_seconds()
        if age > (max_age or self.cfg.quote_max_age_seconds):
            return f"quote is {age:.1f}s old"
        return None

    # ---------- REST: history and gaps ----------

    def _fetch_and_save(self, jobs: list[tuple]) -> int:
        """Each job is (symbol, interval, start, end). Eight downloads at a time: meanwhile nobody reads the live prices,
        and the exchange closes a connection that is not read for long. Saving stays in this thread."""
        def fetch(job):
            try:
                return self.provider.fetch_bars(*job)
            except Exception as e:
                return e
        with ThreadPoolExecutor(8) as pool:
            return sum(self._save(*job, got) for job, got in zip(jobs, pool.map(fetch, jobs)))

    def _save(self, symbol: str, interval: str, start: datetime, now: datetime, df) -> int:
        if isinstance(df, Exception):
            store.log_issue(self.conn, symbol, interval, "fetch_error", f"{start.isoformat()}: {df!r}")
            store.log_health(self.conn, "rest_error", detail=f"{symbol} {interval}: {df!r}")
            return 0
        df, issues = quality.clean_bars(CAL, df, interval, now)
        for kind, detail in issues:
            store.log_issue(self.conn, symbol, interval, kind, detail)
        n = store.save_bars(self.conn, symbol, interval, df, utc_now(), self.provider.name)["inserted"]
        self.bars_saved += n
        return n

    def backfill(self) -> int:
        """Fetch everything since the last stored bar (or backfill_days on first start).
        Starts AT the last stored bar, so it is fetched again: a free consistency check."""
        now, jobs = utc_now(), []
        for symbol in self.cfg.symbols:
            for interval in self.cfg.intervals:
                last = store.last_bar_start(self.conn, symbol, interval)
                start = last or now - timedelta(days=self.cfg.hourly_days if interval == "1h" else self.cfg.backfill_days)
                jobs.append((symbol, interval, start, now))
        total = self._fetch_and_save(jobs)
        store.log_health(self.conn, "backfill", total)
        return total

    def repair_gaps(self, lookback: timedelta = timedelta(days=1)) -> int:
        """Find missing bars in the last day, try to fetch them, and log any that stay missing."""
        now, jobs = utc_now(), []
        grace = timedelta(seconds=30)  # a just-closed bar may still be on its way over the WebSocket
        for symbol in self.cfg.symbols:
            for interval in self.cfg.intervals:
                gone = self._missing(symbol, interval, now - lookback, now - grace)
                if not gone:
                    continue
                step = timedelta(minutes=MINUTES[interval])
                # one request covers up to 1000 bars, so fetch the whole span from first to last gap
                jobs.append((symbol, interval, gone[0], gone[-1] + step))
        repaired = self._fetch_and_save(jobs)
        for symbol, interval, *_ in jobs:
            for t in self._missing(symbol, interval, now - lookback, now - grace):
                store.log_issue(self.conn, symbol, interval, "missing", f"{t.isoformat()} not available from exchange")
        store.log_health(self.conn, "gap_check", repaired)
        return repaired

    def _missing(self, symbol: str, interval: str, start: datetime, end: datetime) -> list[datetime]:
        have = store.load_bars(self.conn, symbol, interval, start=start).index
        gaps = quality.missing_bars(CAL, have, interval, quality.days_between(start.date(), end.date()))
        return sorted(t for ts in gaps.values() for t in ts
                      if t >= start and CAL.bar_end(t, interval) <= end)

    def check_clock(self) -> None:
        try:
            self.clock_offset_ms = self.provider.clock_offset_ms()
            store.log_health(self.conn, "clock_offset_ms", self.clock_offset_ms)
        except Exception as e:
            self.clock_offset_ms = None
            store.log_health(self.conn, "rest_error", detail=f"clock check: {e!r}")

    # ---------- WebSocket messages ----------

    def handle(self, raw: str, received_at: datetime) -> None:
        self.msgs += 1
        data = json.loads(raw).get("data", {})
        if data.get("e") == "kline":
            symbol, interval, closed, bar = parse_ws_kline(data)
            if closed:  # only finished bars are stored; the open one keeps changing
                self.bars_saved += store.save_bars(self.conn, symbol, interval, bar, received_at,
                                                   self.provider.name)["inserted"]
        elif {"u", "s", "b", "a"} <= data.keys():
            q = parse_book_ticker(data, received_at)
            self.latest[q.symbol] = q
            done = self.sampler.add(q)
            if done:
                store.save_quotes(self.conn, done)
            self.on_quote(q)

    def on_quote(self, q: Quote) -> None:
        """Hook for the trading engine (fills and stop-losses happen on live quotes)."""

    def periodic(self, now: datetime) -> None:
        mono = time.monotonic()
        if mono - self._last["gaps"] >= self.cfg.gap_check_minutes * 60:
            self._last["gaps"] = mono
            self.repair_gaps()
        if mono - self._last["clock"] >= self.cfg.clock_check_minutes * 60:
            self._last["clock"] = mono
            self.check_clock()
        if mono - self._last["status"] >= 60:
            self._last["status"] = mono
            print(self.status_line(now), flush=True)
            store.log_health(self.conn, "heartbeat", self.msgs, self.status_line(now))

    def status_line(self, now: datetime) -> str:
        ages = []
        for s in self.cfg.symbols:
            q = self.latest.get(s)
            age = f"{(now - q.received_at).total_seconds():.1f}s" if q else "-"
            ages.append(f"{s.removesuffix('USDT')} {age}" + ("" if self.trading_blocker(s, now) is None else " STALE"))
        clock = f"{self.clock_offset_ms:+.0f}ms" if self.clock_offset_ms is not None else "?"
        return (f"{fmt_ist(now)} | WS {'up' if self.connected else 'DOWN'} | msgs {self.msgs} | "
                f"bars +{self.bars_saved} | reconnects {self.reconnects} | clock {clock} | quote age: " + ", ".join(ages))

    # ---------- main loop ----------

    def run(self, seconds: float | None = None) -> None:
        store.check_universe(self.conn, self.cfg.experiment, self.cfg.symbols)
        store.save_symbol_rules(self.conn, self.provider.symbol_rules(self.cfg.symbols), utc_now())
        self.check_clock()
        print(f"Backfilling up to {self.cfg.backfill_days} days ...", flush=True)
        print(f"  {self.backfill()} bars added", flush=True)
        stop_at = time.monotonic() + seconds if seconds else None
        backoff = 1.0
        try:
            while stop_at is None or time.monotonic() < stop_at:
                try:
                    with self.connect(self.stream_url(), open_timeout=10) as ws:
                        self.connected, backoff = True, 1.0
                        store.log_health(self.conn, "ws_connected")
                        self.backfill()  # catch up on bars that closed while we were disconnected
                        while stop_at is None or time.monotonic() < stop_at:
                            try:
                                raw = ws.recv(timeout=1)
                            except TimeoutError:
                                raw = None
                            now = utc_now()
                            if raw is not None:
                                self.handle(raw, now)
                            self.periodic(now)
                except Exception as e:  # network error, server closed (Binance closes every 24h), ...
                    self.connected = False
                    self.reconnects += 1
                    store.log_health(self.conn, "ws_disconnected", backoff, repr(e))
                    print(f"{fmt_ist(utc_now())} | WebSocket lost ({e!r}); reconnecting in {backoff:.0f}s", flush=True)
                    self.sleep(backoff)
                    backoff = min(backoff * 2, 60)
        finally:
            self.connected = False
            store.save_quotes(self.conn, self.sampler.flush())


def report(cfg: CryptoConfig, conn) -> None:
    now = utc_now()
    print(f"=== Crypto data report, {fmt_ist(now)} ===")
    for symbol in cfg.symbols:
        for interval in cfg.intervals:
            df = store.load_bars(conn, symbol, interval)
            if df.empty:
                print(f"{symbol:<8} {interval:>3}: no bars")
                continue
            gaps = quality.missing_bars(CAL, df.index, interval, quality.days_between(df.index[0].date(), now.date()))
            n_gap = sum(1 for ts in gaps.values() for t in ts
                        if df.index[0] <= t and CAL.bar_end(t, interval) <= now - timedelta(seconds=30))
            print(f"{symbol:<8} {interval:>3}: {len(df):>6} bars, {fmt_ist(df.index[0])} .. {fmt_ist(df.index[-1])}, "
                  f"missing {n_gap}")
    for symbol, n, last in conn.execute("SELECT symbol, COUNT(*), MAX(received_at) FROM quotes GROUP BY symbol"):
        print(f"quotes {symbol:<8}: {n:>7} stored, newest {fmt_ist(datetime.fromisoformat(last))}")
    rules = conn.execute("SELECT symbol, tick_size, step_size, min_notional FROM symbol_rules").fetchall()
    print("trading rules (tick, qty step, min order USDT):", rules)
    clock = conn.execute("SELECT value, ts FROM health WHERE kind='clock_offset_ms' ORDER BY id DESC LIMIT 1").fetchone()
    print("last clock offset:", f"{clock[0]:+.0f} ms at {fmt_ist(datetime.fromisoformat(clock[1]))}" if clock else "none")
    print("health events:", dict(conn.execute("SELECT kind, COUNT(*) FROM health GROUP BY kind").fetchall()))
    print("data issues:", dict(conn.execute("SELECT kind, COUNT(*) FROM data_issues GROUP BY kind").fetchall()) or "none")


def main() -> None:
    ap = argparse.ArgumentParser(description="AlphaLab live crypto data collector (public data, paper trading only)")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds")
    ap.add_argument("--report", action="store_true", help="only print what is stored")
    args = ap.parse_args()
    cfg = load_config().crypto
    conn = store.connect(cfg.db_path)
    if args.report:
        report(cfg, conn)
        return
    try:
        Collector(cfg, conn, BinanceProvider(cfg.rest_url)).run(args.seconds)
    except KeyboardInterrupt:
        print("Stopped.")
    report(cfg, conn)


if __name__ == "__main__":
    main()
