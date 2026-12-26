"""Load config.yaml and check it with pydantic, so a typo fails loudly at startup."""
import os
from datetime import date, time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown keys (typos) are errors


# ---------- crypto (active market) ----------

class FeeSettings(Strict):
    taker_rate: float
    source: str
    checked_on: date
    confirmed_by_user: bool


class RiskSettings(Strict):
    max_position_pct: float
    max_daily_loss_pct: float
    stop_loss_min_pct: float
    stop_loss_max_pct: float


class SessionSettings(Strict):
    starting_cash: float
    decision_minutes: int


class MeanReversionSettings(Strict):
    entry_z: float
    exit_z: float
    size_pct: float
    stop_loss_pct: float


class RandomSettings(Strict):
    version_label: str
    count: int
    base_seed: int
    trade_prob: float
    size_pct_min: float
    size_pct_max: float
    stop_loss_pct: float


class BaselineSettings(Strict):
    mean_reversion: MeanReversionSettings
    random: RandomSettings


class LLMSettings(Strict):
    enabled: bool
    base_url: str
    model: str
    timeout_seconds: float
    context_tokens: int
    seed: int


class NewsSettings(Strict):
    every_minutes: int
    feeds: dict[str, str]


class CryptoConfig(Strict):
    experiment: str
    symbols: list[str]
    db_path: str
    rest_url: str
    ws_url: str
    intervals: list[str]
    backfill_days: int
    hourly_days: int
    quote_max_age_seconds: float
    max_clock_offset_ms: float
    clock_check_minutes: int
    gap_check_minutes: int
    fees: FeeSettings
    slippage_bps: float
    risk: RiskSettings
    llm: LLMSettings
    news: NewsSettings
    session: SessionSettings
    baselines: BaselineSettings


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
        cfg = Config(**yaml.safe_load(f))
    # test runs set ALPHALAB_DB so they never touch the real database
    cfg.crypto.db_path = os.environ.get("ALPHALAB_DB", cfg.crypto.db_path)
    return cfg
