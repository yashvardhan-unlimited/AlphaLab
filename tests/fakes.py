"""Made-up bars for tests ONLY. Never written to the real database."""
from datetime import date, datetime

import numpy as np
import pandas as pd

from alphalab.calendars import NSECalendar
from alphalab.config import load_config
from alphalab.market_time import IST, expected_bar_starts

CFG = load_config().nse
CAL = NSECalendar(CFG)


def ist(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=IST)


def make_bars(days: list[date], interval: str = "15m", seed: int = 0, start_price: float = 100.0) -> pd.DataFrame:
    """Random-walk OHLCV on the given trading days, following our bar conventions."""
    idx = pd.DatetimeIndex([t for d in days for t in expected_bar_starts(CFG, d, interval)], name="ts")
    rng = np.random.default_rng(seed)
    close = start_price * np.exp(np.cumsum(rng.normal(0, 0.003, len(idx))))
    open_ = np.r_[start_price, close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, len(idx)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, len(idx)))
    vol = rng.integers(1_000, 10_000, len(idx)).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


DEC_2026 = [date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 21, 22, 23, 24)]
