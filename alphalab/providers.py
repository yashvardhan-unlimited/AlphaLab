"""Where market data comes from.

DataProvider is the contract; YFinanceProvider is the first implementation.
A broker data API later = one more class with the same two methods.

Contract for fetch_bars: a DataFrame indexed by bar START time (tz Asia/Kolkata),
columns open/high/low/close/volume, prices AS TRADED (not split-adjusted).
Contract for fetch_actions: rows (ex_date, kind 'split'|'dividend', value) with
split value = new shares per old share (1:1 bonus = 2.0), dividend = rupees per share as paid.
"""
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta

import pandas as pd

from alphalab.config import NSEConfig as Config
from alphalab.market_time import IST

PRICES = ["open", "high", "low", "close"]
BAR_COLUMNS = PRICES + ["volume"]


class DataProvider(ABC):
    name = "base"

    @abstractmethod
    def fetch_bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame: ...

    @abstractmethod
    def fetch_actions(self, symbol: str) -> pd.DataFrame: ...


def undo_split_adjustment(df: pd.DataFrame, splits: list[tuple[date, float]], fetch_date: date) -> pd.DataFrame:
    """Yahoo rewrites old prices after every split/bonus. Turn them back into prices as traded.

    A split Yahoo already knew about (ex_date <= fetch_date) was applied to every bar before ex_date,
    so we multiply those prices back up (and divide volume back down).
    """
    df = df.copy()
    days = df.index.date
    for ex_date, ratio in splits:
        if ex_date > fetch_date:
            continue
        before = days < ex_date
        df.loc[before, PRICES] *= ratio
        df.loc[before, "volume"] /= ratio
    return df


def raw_dividend(amount: float, div_date: date, splits: list[tuple[date, float]], fetch_date: date) -> float:
    """Yahoo also shrinks old dividends after a split; undo that to get rupees per share actually paid."""
    for ex_date, ratio in splits:
        if div_date < ex_date <= fetch_date:
            amount *= ratio
    return amount


class YFinanceProvider(DataProvider):
    """Free, unofficial Yahoo data. Limits: 1m only for the last ~30 days (max 8 days per request),
    15m only for the last 60 days, daily for decades. NSE quotes on Yahoo are delayed."""

    name = "yfinance"
    LOOKBACK_DAYS = {"1m": 29, "15m": 59}
    CHUNK_DAYS = {"1m": 7}

    def __init__(self, cfg: Config):
        import yfinance  # imported here so tests never need the network library

        self.yf = yfinance
        self.cfg = cfg
        self._actions: dict[str, pd.DataFrame] = {}

    def ticker(self, symbol: str) -> str:
        return self.cfg.yfinance.index_ticker if symbol == self.cfg.index else symbol + self.cfg.yfinance.suffix

    def earliest_start(self, interval: str, now: datetime) -> datetime | None:
        days = self.LOOKBACK_DAYS.get(interval)
        return now - timedelta(days=days) if days else None

    def fetch_actions(self, symbol: str) -> pd.DataFrame:
        if symbol not in self._actions:
            raw = self.yf.Ticker(self.ticker(symbol)).actions
            today = datetime.now(IST).date()
            rows = []
            if raw is not None and not raw.empty:
                # Yahoo omits a column entirely when a stock never had that kind of action
                none = pd.Series(dtype=float)
                splits = [(ts.date(), float(r)) for ts, r in raw.get("Stock Splits", none).items() if r]
                rows += [(d, "split", r) for d, r in splits]
                for ts, amt in raw.get("Dividends", none).items():
                    if amt:
                        rows.append((ts.date(), "dividend", raw_dividend(float(amt), ts.date(), splits, today)))
            self._actions[symbol] = pd.DataFrame(rows, columns=["ex_date", "kind", "value"])
        return self._actions[symbol]

    def _splits(self, symbol: str) -> list[tuple[date, float]]:
        a = self.fetch_actions(symbol)
        return list(a.loc[a.kind == "split", ["ex_date", "value"]].itertuples(index=False, name=None))

    def fetch_bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame:
        earliest = self.earliest_start(interval, end)
        if earliest and start < earliest:
            start = earliest
        # Yahoo quirk (seen 2026-12-23): a request starting mid-session returns its first bar with
        # truncated volume. Always start requests at midnight so the first bar is a full 09:15 bar.
        start = start.astimezone(IST).replace(hour=0, minute=0, second=0, microsecond=0)
        if earliest and start < earliest:
            start += timedelta(days=1)
        t = self.yf.Ticker(self.ticker(symbol))
        chunk = timedelta(days=self.CHUNK_DAYS.get(interval, 100_000))
        frames, s = [], start
        while s < end:
            e = min(s + chunk, end)
            frames.append(t.history(start=s, end=e, interval=interval, auto_adjust=False, actions=False))
            s = e
        frames = [f for f in frames if f is not None and not f.empty]
        if not frames:
            return pd.DataFrame(columns=BAR_COLUMNS, index=pd.DatetimeIndex([], tz=IST, name="ts"))
        df = pd.concat(frames).rename(columns=str.lower)[BAR_COLUMNS].astype(float)
        idx = df.index.tz_convert(IST)
        if interval == "1d":  # Yahoo labels days at midnight; we label them at the open
            o = self.cfg.market.open
            idx = idx.normalize() + pd.Timedelta(hours=o.hour, minutes=o.minute)
        df.index = idx.rename("ts")
        df = undo_split_adjustment(df, self._splits(symbol), datetime.now(IST).date())
        df[PRICES] = df[PRICES].round(4)      # Yahoo sends float noise; NSE ticks are 0.01-0.05
        df["volume"] = df["volume"].round()
        return df
