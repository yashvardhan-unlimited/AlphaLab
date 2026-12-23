"""Indicators computed in Python, never by the LLM.

Every value at bar t uses only bars up to and including t (tested in tests/test_features.py),
so features never peek into the future.
"""
import numpy as np
import pandas as pd


def _wilder(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing, the standard average used by RSI and ATR."""
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def add_features(bars: pd.DataFrame, interval: str) -> pd.DataFrame:
    """bars: split-adjusted bars of ONE symbol (from store.bars_available_at)."""
    df = bars[["open", "high", "low", "close", "volume"]].copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    intraday = interval != "1d"

    # ponytail: rolling windows run across overnight gaps; fine for these indicators.
    df["ret_1"] = c.pct_change()
    df["vol_20"] = df["ret_1"].rolling(20).std()

    prev_c = c.shift(1)
    true_range = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["atr_14"] = _wilder(true_range, 14)

    delta = c.diff()
    rs = _wilder(delta.clip(lower=0), 14) / _wilder(-delta.clip(upper=0), 14)
    df["rsi_14"] = 100 - 100 / (1 + rs)  # only gains -> rs = inf -> RSI 100

    mean20, std20 = c.rolling(20).mean(), c.rolling(20).std()
    df["zscore_20"] = (c - mean20) / std20

    if intraday:
        day = pd.Series(df.index.date, index=df.index)
        prev_day_close = day.map(c.groupby(day).last().shift(1))
        df["ret_day"] = c / prev_day_close - 1
        # VWAP restarts every day; NIFTY index has no volume on Yahoo -> NaN.
        pv = ((h + l + c) / 3 * v).groupby(day).cumsum()
        df["vwap_dev"] = c / (pv / v.groupby(day).cumsum()) - 1
        # Relative volume: this bar vs the same time slot on the previous 10 days
        # (Indian volume is always high at the open and close, so compare like with like).
        slot = pd.Series(df.index.time, index=df.index)
        usual = v.groupby(slot).transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
        df["rel_volume"] = v / usual
    else:
        df["rel_volume"] = v / v.shift(1).rolling(20, min_periods=10).mean()

    return df.replace([np.inf, -np.inf], np.nan)  # e.g. 0/0 volume on the index
