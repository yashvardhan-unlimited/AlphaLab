from datetime import date

import pytest

from alphalab import market_time as mt
from tests.fakes import CFG, ist


def test_weekends_and_holidays_are_closed():
    assert mt.is_trading_day(CFG, date(2026, 12, 24))       # Thursday
    assert not mt.is_trading_day(CFG, date(2026, 12, 25))   # Christmas
    assert not mt.is_trading_day(CFG, date(2026, 12, 26))   # Saturday
    assert not mt.is_trading_day(CFG, date(2026, 1, 15))    # added by amendment circular
    assert not mt.is_trading_day(CFG, date(2027, 10, 29))   # Diwali: Muhurat session skipped
    assert mt.is_trading_day(CFG, date(2027, 1, 25))


def test_missing_holiday_year_refuses():
    with pytest.raises(mt.HolidayListMissing):
        mt.is_trading_day(CFG, date(2028, 1, 3))
    with pytest.raises(mt.HolidayListMissing):
        mt.require_confirmed_holidays(CFG, [2028])


def test_unconfirmed_holiday_year_refuses_live_start():
    cfg = CFG.model_copy(deep=True)
    cfg.holidays[2027].confirmed_by_user = False
    with pytest.raises(mt.HolidayListMissing, match="not confirmed"):
        mt.require_confirmed_holidays(cfg, [2027])
    cfg.holidays[2027].confirmed_by_user = True
    mt.require_confirmed_holidays(cfg, [2027])


def test_market_hours_edges():
    assert not mt.is_market_open(CFG, ist("2026-12-24 09:14:59"))
    assert mt.is_market_open(CFG, ist("2026-12-24 09:15:00"))
    assert mt.is_market_open(CFG, ist("2026-12-24 15:29:59"))
    assert not mt.is_market_open(CFG, ist("2026-12-24 15:30:00"))
    assert not mt.is_market_open(CFG, ist("2026-12-25 11:00:00"))


def test_expected_bars_per_day():
    d = date(2026, 12, 24)
    b15 = mt.expected_bar_starts(CFG, d, "15m")
    assert len(b15) == 25 and b15[0] == ist("2026-12-24 09:15") and b15[-1] == ist("2026-12-24 15:15")
    b1 = mt.expected_bar_starts(CFG, d, "1m")
    assert len(b1) == 375 and b1[-1] == ist("2026-12-24 15:29")
    assert mt.expected_bar_starts(CFG, date(2026, 12, 25), "15m") == []


def test_bar_end_is_start_plus_interval():
    assert mt.bar_end(CFG, ist("2026-12-24 10:00"), "15m") == ist("2026-12-24 10:15")
    assert mt.bar_end(CFG, ist("2026-12-24 10:01"), "1m") == ist("2026-12-24 10:02")
    assert mt.bar_end(CFG, ist("2026-12-24 09:15"), "1d") == ist("2026-12-24 15:30")
