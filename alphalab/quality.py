"""Data-quality checks. Each returns problems as (kind, detail) so the caller can log them."""
from datetime import date, datetime, timedelta

import pandas as pd

from alphalab.config import Config
from alphalab.market_time import (HolidayListMissing, bar_end, expected_bar_starts, is_market_open,
                                  is_trading_day, session_close, session_open)
from alphalab.providers import PRICES


def _in_session(cfg: Config, t: datetime, interval: str) -> bool:
    try:
        trading = is_trading_day(cfg, t.date())
    except HolidayListMissing:  # old years in daily history: we only know weekends
        trading = t.weekday() < 5
    if not trading:
        return False
    if interval == "1d":
        return True
    return session_open(cfg, t.date()) <= t < session_close(cfg, t.date())


def clean_bars(cfg: Config, df: pd.DataFrame, interval: str, now: datetime) -> tuple[pd.DataFrame, list]:
    """Drop bars we must not store, and say why:
    duplicates, bars outside the regular session (weekends, holidays, Muhurat, pre-open),
    impossible candles, and bars that are not finished yet."""
    issues = []
    dup = df.index.duplicated(keep="last")
    if dup.any():
        issues.append(("duplicate", f"{dup.sum()} duplicate bars: {[t.isoformat() for t in df.index[dup]][:5]}"))
        df = df[~dup]
    df = df.sort_index()

    outside = [not _in_session(cfg, t, interval) for t in df.index]
    if any(outside):
        bad = df.index[outside]
        issues.append(("outside_session", f"{len(bad)} bars outside regular session: "
                                          f"{sorted({t.date().isoformat() for t in bad})[:10]}"))
        df = df[[not o for o in outside]]

    p = df[PRICES]
    broken = (p.isna().any(axis=1) | (p <= 0).any(axis=1) | (df["volume"] < 0) | df["volume"].isna()
              | (df["high"] < p.max(axis=1) - 1e-9) | (df["low"] > p.min(axis=1) + 1e-9))
    if broken.any():
        issues.append(("bad_candle", f"{broken.sum()} impossible bars: {[t.isoformat() for t in df.index[broken]][:5]}"))
        df = df[~broken]

    # Yahoo puts flat, zero-volume "filler" daily bars on some holidays (e.g. 2014-04-24, 2026-01-15).
    # Real days always have high > low (also for the index, whose volume is always 0 on Yahoo).
    if interval == "1d":
        filler = (df["volume"] == 0) & (df["high"] == df["low"])
        if filler.any():
            issues.append(("filler", f"{filler.sum()} flat zero-volume days: "
                                     f"{[t.date().isoformat() for t in df.index[filler]][:10]}"))
            df = df[~filler]

    # Unfinished bars: either the bar has not ended, or the market is open and this is the
    # newest bar (with delayed data, Yahoo's newest bar can still be filling in).
    done = pd.Series([bar_end(cfg, t, interval) <= now for t in df.index], index=df.index, dtype=bool)
    if is_market_open(cfg, now) and len(df):
        done.iloc[-1] = False
    return df[done.to_numpy()], issues


def missing_bars(cfg: Config, have: pd.DatetimeIndex, interval: str, days: list[date]) -> dict[date, list]:
    """For each day, which expected bar starts are not in `have`."""
    have_set = set(have)
    out = {}
    for d in days:
        gone = [t for t in expected_bar_starts(cfg, d, interval) if t not in have_set]
        if gone:
            out[d] = gone
    return out


def calendar_days(cfg: Config, first: date, last: date) -> list[date]:
    """Days in [first, last] that fall in years we have a holiday list for."""
    n = (last - first).days + 1
    return [d for d in (first + timedelta(i) for i in range(max(n, 0))) if d.year in cfg.holidays]


def stale_symbols(cfg: Config, newest_end: dict[str, datetime | None], now: datetime) -> list[str]:
    """Symbols whose newest bar is too old to trade on. Only meaningful while the market is open."""
    if not is_market_open(cfg, now):
        return []
    limit = now - timedelta(minutes=cfg.data.stale_after_minutes)
    return sorted(s for s, t in newest_end.items() if t is None or t < limit)


def split_jump_problems(daily_raw: pd.DataFrame, splits: list[tuple[date, float]]) -> list[str]:
    """Sanity check that split handling is right: in AS-TRADED prices, the price should drop by
    about the split ratio on the ex-date. If not, the data was adjusted twice or not at all."""
    problems = []
    days = daily_raw.index.date
    for ex_date, ratio in splits:
        before, after = daily_raw[days < ex_date], daily_raw[days >= ex_date]
        if before.empty or after.empty:
            continue
        implied = before["close"].iloc[-1] / after["open"].iloc[0]
        if abs(implied / ratio - 1) > 0.25:
            problems.append(f"split {ex_date} ratio {ratio}: price fell by {implied:.2f}x, expected about {ratio}x")
    return problems
