"""SQLite storage for bars, corporate actions and data-quality issues.

Prices are stored AS TRADED. Split/bonus adjustment happens when reading
(bars_available_at), using only splits known at the decision time.
"""
import json
import sqlite3
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from alphalab.config import ROOT, Config
from alphalab.market_time import IST, bar_end
from alphalab.providers import BAR_COLUMNS, PRICES

SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    symbol TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL,   -- bar start, ISO with +05:30
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL, volume REAL NOT NULL,
    fetched_at TEXT NOT NULL,                                         -- when WE received it
    source TEXT NOT NULL,
    PRIMARY KEY (symbol, interval, ts)
);
CREATE TABLE IF NOT EXISTS corporate_actions (
    symbol TEXT NOT NULL, ex_date TEXT NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('split', 'dividend')),
    value REAL NOT NULL, fetched_at TEXT NOT NULL, source TEXT NOT NULL,
    PRIMARY KEY (symbol, ex_date, kind)
);
CREATE TABLE IF NOT EXISTS data_issues (
    id INTEGER PRIMARY KEY, detected_at TEXT NOT NULL,
    symbol TEXT NOT NULL, interval TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL,
    UNIQUE (symbol, interval, kind, detail)
);
CREATE TABLE IF NOT EXISTS experiments (
    name TEXT PRIMARY KEY, universe TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    if not path.is_absolute() and str(db_path) != ":memory:":
        path = ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def check_universe(conn: sqlite3.Connection, cfg: Config) -> None:
    """Freeze the stock list per experiment: same name + different list = refuse."""
    universe = json.dumps(cfg.all_symbols)
    row = conn.execute("SELECT universe FROM experiments WHERE name = ?", (cfg.experiment,)).fetchone()
    if row is None:
        with conn:
            conn.execute("INSERT INTO experiments VALUES (?, ?, ?)", (cfg.experiment, universe, _now()))
    elif row[0] != universe:
        raise RuntimeError(f"Stock list changed during experiment '{cfg.experiment}'. "
                           "Revert config.yaml or use a new experiment name.")


def log_issue(conn, symbol: str, interval: str, kind: str, detail: str) -> bool:
    """Record a data problem permanently. The same issue is only stored once. Returns True if new."""
    with conn:
        cur = conn.execute("INSERT OR IGNORE INTO data_issues (detected_at, symbol, interval, kind, detail) "
                           "VALUES (?, ?, ?, ?, ?)", (_now(), symbol, interval, kind, detail))
    return cur.rowcount == 1


def save_bars(conn, symbol: str, interval: str, df: pd.DataFrame, fetched_at: str, source: str) -> dict:
    """Insert new bars. If the provider later sends different values for a stored bar,
    update it, move its fetched_at forward, and log a 'revised' issue."""
    counts = {"inserted": 0, "revised": 0, "unchanged": 0}
    if df.empty:
        return counts
    df = df.copy()
    df[PRICES] = df[PRICES].round(4)
    df["volume"] = df["volume"].round()
    keys = [t.isoformat() for t in df.index]
    existing = {r[0]: r[1:] for r in conn.execute(
        "SELECT ts, open, high, low, close, volume FROM bars WHERE symbol=? AND interval=? AND ts BETWEEN ? AND ?",
        (symbol, interval, min(keys), max(keys)))}
    new_rows, changed = [], []
    for ts, row in zip(keys, df[BAR_COLUMNS].itertuples(index=False, name=None)):
        old = existing.get(ts)
        if old is None:
            new_rows.append((symbol, interval, ts, *row, fetched_at, source))
        elif any(abs(a - b) > 1e-6 for a, b in zip(old, row)):
            changed.append((*row, fetched_at, source, symbol, interval, ts))
            log_issue(conn, symbol, interval, "revised", f"{ts}: {old} -> {row}")
        else:
            counts["unchanged"] += 1
    with conn:
        conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?,?)", new_rows)
        conn.executemany("UPDATE bars SET open=?, high=?, low=?, close=?, volume=?, fetched_at=?, source=? "
                         "WHERE symbol=? AND interval=? AND ts=?", changed)
    counts["inserted"], counts["revised"] = len(new_rows), len(changed)
    return counts


def save_actions(conn, symbol: str, actions: pd.DataFrame, fetched_at: str, source: str) -> None:
    rows = [(symbol, d.isoformat(), k, float(v), fetched_at, source)
            for d, k, v in actions[["ex_date", "kind", "value"]].itertuples(index=False, name=None)]
    with conn:
        conn.executemany("INSERT INTO corporate_actions VALUES (?,?,?,?,?,?) ON CONFLICT DO UPDATE SET "
                         "value=excluded.value, fetched_at=excluded.fetched_at, source=excluded.source", rows)


def load_bars(conn, symbol: str, interval: str, start: datetime | None = None,
              end: datetime | None = None) -> pd.DataFrame:
    """Raw stored bars (as traded), with fetched_at, indexed by bar start."""
    sql = "SELECT ts, open, high, low, close, volume, fetched_at FROM bars WHERE symbol=? AND interval=?"
    args: list = [symbol, interval]
    # ISO strings with the same +05:30 offset sort in time order, so text comparison is safe.
    if start is not None:
        sql, args = sql + " AND ts >= ?", args + [start.astimezone(IST).isoformat()]
    if end is not None:
        sql, args = sql + " AND ts <= ?", args + [end.astimezone(IST).isoformat()]
    df = pd.read_sql_query(sql + " ORDER BY ts", conn, params=args)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"), utc=True)).tz_convert(IST).rename("ts")
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True).dt.tz_convert(IST)
    return df


def load_splits(conn, symbol: str) -> list[tuple[date, float]]:
    rows = conn.execute("SELECT ex_date, value FROM corporate_actions WHERE symbol=? AND kind='split' "
                        "ORDER BY ex_date", (symbol,))
    return [(date.fromisoformat(d), v) for d, v in rows]


def adjust_for_splits(df: pd.DataFrame, splits: list[tuple[date, float]], as_of: date) -> pd.DataFrame:
    """Make prices comparable across a split: divide older prices by the split ratio.
    Only splits with ex_date <= as_of are used (later splits were not known yet)."""
    df = df.copy()
    days = df.index.date
    for ex_date, ratio in splits:
        if ex_date > as_of:
            continue
        before = days < ex_date
        df.loc[before, PRICES] /= ratio
        df.loc[before, "volume"] *= ratio
    return df


def bars_available_at(conn, cfg: Config, symbol: str, interval: str, as_of: datetime,
                      lookback: int | None = None, respect_fetch_time: bool = True) -> pd.DataFrame:
    """THE no-look-ahead gate. Every decision reads data through here.

    A bar is usable at `as_of` only if it has ENDED by then and (live) we had RECEIVED it by then.
    Backtests pass respect_fetch_time=False because history was downloaded later.
    Returns split-adjusted bars.
    """
    df = load_bars(conn, symbol, interval, end=as_of)
    if df.empty:
        return df
    ends = pd.DatetimeIndex([bar_end(cfg, t, interval) for t in df.index])
    ok = ends <= as_of
    if respect_fetch_time:
        ok &= (df["fetched_at"] <= as_of).to_numpy()
    df = adjust_for_splits(df[ok], load_splits(conn, symbol), as_of.date())
    return df.tail(lookback) if lookback else df
