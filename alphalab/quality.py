"""Data-quality checks. Each returns problems as (kind, detail) so the caller can log them.
`cal` is a calendar from calendars.py, so the same checks work for crypto (24/7) and NSE."""
from datetime import date, datetime, timedelta

import pandas as pd

from alphalab.providers import PRICES


def clean_bars(cal, df: pd.DataFrame, interval: str, now: datetime,
               newest_may_be_partial: bool = False) -> tuple[pd.DataFrame, list]:
    """Drop bars we must not store, and say why: duplicates, bars outside the regular session
    (NSE only), impossible candles, filler days, and bars that are not finished yet.

    newest_may_be_partial: True for a DELAYED feed while the market is open (Yahoo/NSE): the newest
    bar it sends may still be filling in even though its end time has passed. Binance is real-time,
    so for crypto the end-time check alone is enough.
    """
    issues = []
    dup = df.index.duplicated(keep="last")
    if dup.any():
        issues.append(("duplicate", f"{dup.sum()} duplicate bars: {[t.isoformat() for t in df.index[dup]][:5]}"))
        df = df[~dup]
    df = df.sort_index()

    outside = [not cal.in_session(t, interval) for t in df.index]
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
    # Real days always have high > low (also for the NSE index, whose volume is always 0 on Yahoo).
    if interval == "1d":
        filler = (df["volume"] == 0) & (df["high"] == df["low"])
        if filler.any():
            issues.append(("filler", f"{filler.sum()} flat zero-volume days: "
                                     f"{[t.date().isoformat() for t in df.index[filler]][:10]}"))
            df = df[~filler]

    done = pd.Series([cal.bar_end(t, interval) <= now for t in df.index], index=df.index, dtype=bool)
    if newest_may_be_partial and len(df):
        done.iloc[-1] = False
    return df[done.to_numpy()], issues


def missing_bars(cal, have: pd.DatetimeIndex, interval: str, days: list[date]) -> dict[date, list]:
    """For each day, which expected bar starts are not in `have`."""
    have_set = set(have)
    out = {}
    for d in days:
        gone = [t for t in cal.expected_bar_starts(d, interval) if t not in have_set]
        if gone:
            out[d] = gone
    return out


def days_between(first: date, last: date) -> list[date]:
    return [first + timedelta(i) for i in range(max((last - first).days + 1, 0))]


def stale_symbols(newest: dict[str, datetime | None], now: datetime, max_age: timedelta,
                  market_open: bool = True) -> list[str]:
    """Symbols whose newest data is too old to trade on. Only meaningful while the market is open."""
    if not market_open:
        return []
    return sorted(s for s, t in newest.items() if t is None or now - t > max_age)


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
