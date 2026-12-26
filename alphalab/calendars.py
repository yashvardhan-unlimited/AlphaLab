"""When can a market trade, and when does a bar end? One small class per market.

store.py and quality.py only talk to these three methods, so they work for both markets:
  is_open(t), bar_end(start, interval), expected_bar_starts(day, interval)
`tz` is the timezone that defines a "day" (crypto: UTC, so daily limits reset at 00:00 UTC).
"""
from datetime import date, datetime, timedelta, timezone

from alphalab import market_time
from alphalab.config import NSEConfig
from alphalab.market_time import IST

UTC = timezone.utc
MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}


def fmt_ist(t: datetime) -> str:
    """Show any time in IST for humans."""
    return t.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST")


class CryptoCalendar:
    """24/7 market. Bars run back to back with no gaps, days start at 00:00 UTC."""

    tz = UTC

    def is_open(self, t: datetime) -> bool:
        return True

    def in_session(self, t: datetime, interval: str) -> bool:
        return True

    def bar_end(self, start: datetime, interval: str) -> datetime:
        return start + (timedelta(days=1) if interval == "1d" else timedelta(minutes=MINUTES[interval]))

    def expected_bar_starts(self, d: date, interval: str) -> list[datetime]:
        first = datetime(d.year, d.month, d.day, tzinfo=UTC)
        step = timedelta(days=1) if interval == "1d" else timedelta(minutes=MINUTES[interval])
        return [first + i * step for i in range(int(timedelta(days=1) / step))]


class NSECalendar:
    """Paused market. Wraps market_time.py (sessions 09:15-15:30 IST, weekends, NSE holidays)."""

    tz = IST

    def __init__(self, cfg: NSEConfig):
        self.cfg = cfg

    def is_open(self, t: datetime) -> bool:
        return market_time.is_market_open(self.cfg, t)

    def in_session(self, t: datetime, interval: str) -> bool:
        t = t.astimezone(IST)
        try:
            trading = market_time.is_trading_day(self.cfg, t.date())
        except market_time.HolidayListMissing:  # old years in daily history: we only know weekends
            trading = t.weekday() < 5
        if not trading:
            return False
        return interval == "1d" or (market_time.session_open(self.cfg, t.date()) <= t
                                    < market_time.session_close(self.cfg, t.date()))

    def bar_end(self, start: datetime, interval: str) -> datetime:
        return market_time.bar_end(self.cfg, start.astimezone(IST), interval)

    def expected_bar_starts(self, d: date, interval: str) -> list[datetime]:
        return market_time.expected_bar_starts(self.cfg, d, interval)
