"""Load config.yaml and check it with pydantic, so a typo fails loudly at startup."""
from datetime import date, time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown keys (typos) are errors


# ---------- crypto (active market) ----------

class CryptoConfig(Strict):
    experiment: str
    symbols: list[str]
    db_path: str
    rest_url: str
    ws_url: str
    intervals: list[str]
    backfill_days: int
    quote_max_age_seconds: float
    max_clock_offset_ms: float
    clock_check_minutes: int
    gap_check_minutes: int


# ---------- NSE (paused, kept working) ----------

class DataSettings(Strict):
    db_path: str
    daily_history_start: date
    stale_after_minutes: int


class YFinanceSettings(Strict):
    suffix: str
    index_ticker: str


class MarketHours(Strict):
    open: time
    close: time


class HolidayYear(Strict):
    sources: list[str]
    confirmed_by_user: bool
    dates: dict[date, str]


class NSEConfig(Strict):
    experiment: str
    stocks: list[str]
    index: str
    data: DataSettings
    yfinance: YFinanceSettings
    market: MarketHours
    holidays: dict[int, HolidayYear]

    @property
    def all_symbols(self) -> list[str]:
        return self.stocks + [self.index]


class Config(Strict):
    crypto: CryptoConfig
    nse: NSEConfig


ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "config.yaml") -> Config:
    with open(path, encoding="utf-8") as f:
        return Config(**yaml.safe_load(f))
