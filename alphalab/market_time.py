"""Market clock: IST time, trading days, session hours, and which bars should exist.

Bar convention used everywhere: a bar is labelled by its START time.
  1m bar 10:01 covers 10:01:00-10:02:00, 15m bar 10:00 covers 10:00-10:15,
  daily bar is labelled 09:15 and ends at the close (15:30).
A bar can only be used once it has ENDED (see bar_end).
"""
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from alphalab.config import NSEConfig as Config

IST = ZoneInfo("Asia/Kolkata")
INTRADAY_MINUTES = {"1m": 1, "15m": 15}


class HolidayListMissing(Exception):
    pass


def now_ist() -> datetime:
    return datetime.now(IST)


def is_trading_day(cfg: Config, d: date) -> bool:
    """Weekday and not an NSE holiday. Raises if config has no holiday list for that year."""
    if d.weekday() >= 5:
        return False
    year = cfg.holidays.get(d.year)
    if year is None:
        raise HolidayListMissing(f"No NSE holiday list for {d.year} in config.yaml")
    return d not in year.dates


def require_confirmed_holidays(cfg: Config, years: list[int]) -> None:
    """The live loop calls this at startup and refuses to run if a year is missing or unconfirmed."""
    for y in years:
        if y not in cfg.holidays:
            raise HolidayListMissing(f"No NSE holiday list for {y} in config.yaml")
        if not cfg.holidays[y].confirmed_by_user:
            raise HolidayListMissing(f"Holiday list for {y} not confirmed (set confirmed_by_user: true)")


def session_open(cfg: Config, d: date) -> datetime:
    return datetime.combine(d, cfg.market.open, IST)


def session_close(cfg: Config, d: date) -> datetime:
    return datetime.combine(d, cfg.market.close, IST)


def is_market_open(cfg: Config, t: datetime) -> bool:
    t = t.astimezone(IST)
    return is_trading_day(cfg, t.date()) and session_open(cfg, t.date()) <= t < session_close(cfg, t.date())


def bar_end(cfg: Config, start: datetime, interval: str) -> datetime:
    if interval == "1d":
        return session_close(cfg, start.date())
    return start + timedelta(minutes=INTRADAY_MINUTES[interval])


def expected_bar_starts(cfg: Config, d: date, interval: str) -> list[datetime]:
    """All bar start times that should exist on day d (empty on non-trading days)."""
    if not is_trading_day(cfg, d):
        return []
    if interval == "1d":
        return [session_open(cfg, d)]
    step = timedelta(minutes=INTRADAY_MINUTES[interval])
    t, close, out = session_open(cfg, d), session_close(cfg, d), []
    while t < close:
        out.append(t)
        t += step
    return out
