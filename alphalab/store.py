"""SQLite storage: bars, quotes, corporate actions, coin trading rules, data issues, health log.

All timestamps are stored as UTC ISO text, e.g. 2026-12-23T13:38:00+00:00 (same offset everywhere,
so text order = time order). Receive times keep milliseconds: rounding them could make a bar look
like it arrived before a decision when it really arrived just after.
Stock prices are stored AS TRADED; split adjustment happens when reading (crypto has no splits).
"""
import json
import sqlite3
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from alphalab.calendars import UTC
from alphalab.config import ROOT
from alphalab.providers import BAR_COLUMNS, PRICES

SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    symbol TEXT NOT NULL, interval TEXT NOT NULL, ts TEXT NOT NULL,   -- bar START, UTC
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL, volume REAL NOT NULL,
    fetched_at TEXT NOT NULL,                                         -- when WE received it, UTC
    source TEXT NOT NULL,
    PRIMARY KEY (symbol, interval, ts)
);
CREATE TABLE IF NOT EXISTS quotes (                                   -- last bid/ask per coin per second
    symbol TEXT NOT NULL, received_at TEXT NOT NULL,                  -- our clock, UTC, milliseconds
    bid REAL NOT NULL, bid_qty REAL NOT NULL, ask REAL NOT NULL, ask_qty REAL NOT NULL,
    update_id INTEGER NOT NULL,                                       -- exchange's order-book update id
    PRIMARY KEY (symbol, update_id)
);
CREATE TABLE IF NOT EXISTS symbol_rules (                             -- exchange trading rules per coin
    symbol TEXT PRIMARY KEY, tick_size REAL NOT NULL, step_size REAL NOT NULL,
    min_notional REAL NOT NULL, fetched_at TEXT NOT NULL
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
CREATE TABLE IF NOT EXISTS health (                                   -- system events for the dashboard
    id INTEGER PRIMARY KEY, ts TEXT NOT NULL, kind TEXT NOT NULL, value REAL, detail TEXT
);
CREATE TABLE IF NOT EXISTS experiments (
    name TEXT PRIMARY KEY, universe TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso(t: datetime) -> str:
    return t.astimezone(UTC).isoformat(timespec="milliseconds")


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    if str(db_path) != ":memory:":
        path = path if path.is_absolute() else ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")  # lets the dashboard read while the collector writes
    conn.executescript(SCHEMA)
    return conn


def check_universe(conn, experiment: str, symbols: list[str]) -> None:
    """Freeze the symbol list per experiment: same name + different list = refuse."""
    universe = json.dumps(symbols)
    row = conn.execute("SELECT universe FROM experiments WHERE name = ?", (experiment,)).fetchone()
    if row is None:
        with conn:
            conn.execute("INSERT INTO experiments VALUES (?, ?, ?)", (experiment, universe, iso(utc_now())))
    elif row[0] != universe:
        raise RuntimeError(f"Symbol list changed during experiment '{experiment}'. "
                           "Revert config.yaml or use a new experiment name.")


def log_issue(conn, symbol: str, interval: str, kind: str, detail: str) -> bool:
    """Record a data problem permanently. The same issue is only stored once. Returns True if new."""
    with conn:
        cur = conn.execute("INSERT OR IGNORE INTO data_issues (detected_at, symbol, interval, kind, detail) "
                           "VALUES (?, ?, ?, ?, ?)", (iso(utc_now()), symbol, interval, kind, detail))
    return cur.rowcount == 1


def log_health(conn, kind: str, value: float | None = None, detail: str = "") -> None:
    with conn:
        conn.execute("INSERT INTO health (ts, kind, value, detail) VALUES (?, ?, ?, ?)",
                     (iso(utc_now()), kind, value, detail))


def save_bars(conn, symbol: str, interval: str, df: pd.DataFrame, fetched_at: datetime, source: str) -> dict:
    """Insert new bars. If the provider later sends different values for a stored bar,
    update it, move its fetched_at forward, and log a 'revised' issue."""
    counts = {"inserted": 0, "revised": 0, "unchanged": 0}
    if df.empty:
        return counts
    df = df.copy()
    df[PRICES] = df[PRICES].round(8)
    df["volume"] = df["volume"].round(8)
    keys = [iso(t).replace(".000", "") for t in df.index]   # bar starts are whole minutes
    got = iso(fetched_at)
    existing = {r[0]: r[1:] for r in conn.execute(
        "SELECT ts, open, high, low, close, volume FROM bars WHERE symbol=? AND interval=? AND ts BETWEEN ? AND ?",
        (symbol, interval, min(keys), max(keys)))}
    new_rows, changed = [], []
    for ts, row in zip(keys, df[BAR_COLUMNS].itertuples(index=False, name=None)):
        old = existing.get(ts)
        if old is None:
            new_rows.append((symbol, interval, ts, *row, got, source))
        elif any(abs(a - b) > 1e-9 * max(1.0, abs(b)) for a, b in zip(old, row)):
            changed.append((*row, got, source, symbol, interval, ts))
            log_issue(conn, symbol, interval, "revised", f"{ts}: {old} -> {row}")
        else:
            counts["unchanged"] += 1
    with conn:
        conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?,?)", new_rows)
        conn.executemany("UPDATE bars SET open=?, high=?, low=?, close=?, volume=?, fetched_at=?, source=? "
                         "WHERE symbol=? AND interval=? AND ts=?", changed)
    counts["inserted"], counts["revised"] = len(new_rows), len(changed)
    return counts


def save_quotes(conn, quotes: list) -> None:
    """quotes: objects with symbol, received_at, bid, bid_qty, ask, ask_qty, update_id."""
    with conn:
        conn.executemany("INSERT OR IGNORE INTO quotes VALUES (?,?,?,?,?,?,?)",
                         [(q.symbol, iso(q.received_at), q.bid, q.bid_qty, q.ask, q.ask_qty, q.update_id)
                          for q in quotes])


def save_symbol_rules(conn, rules: dict[str, dict], fetched_at: datetime) -> None:
    with conn:
        conn.executemany("INSERT OR REPLACE INTO symbol_rules VALUES (?,?,?,?,?)",
                         [(s, r["tick_size"], r["step_size"], r["min_notional"], iso(fetched_at))
                          for s, r in rules.items()])


def save_actions(conn, symbol: str, actions: pd.DataFrame, fetched_at: datetime, source: str) -> None:
    rows = [(symbol, d.isoformat(), k, float(v), iso(fetched_at), source)
            for d, k, v in actions[["ex_date", "kind", "value"]].itertuples(index=False, name=None)]
    with conn:
        conn.executemany("INSERT INTO corporate_actions VALUES (?,?,?,?,?,?) ON CONFLICT DO UPDATE SET "
                         "value=excluded.value, fetched_at=excluded.fetched_at, source=excluded.source", rows)


def last_bar_start(conn, symbol: str, interval: str) -> datetime | None:
    ts = conn.execute("SELECT MAX(ts) FROM bars WHERE symbol=? AND interval=?", (symbol, interval)).fetchone()[0]
    return datetime.fromisoformat(ts) if ts else None


def load_bars(conn, symbol: str, interval: str, start: datetime | None = None,
              end: datetime | None = None, tz=UTC) -> pd.DataFrame:
    """Stored bars (stocks: as traded), with fetched_at, indexed by bar start in timezone `tz`."""
    sql = "SELECT ts, open, high, low, close, volume, fetched_at FROM bars WHERE symbol=? AND interval=?"
    args: list = [symbol, interval]
    if start is not None:
        sql, args = sql + " AND ts >= ?", args + [iso(start).replace(".000", "")]
    if end is not None:
        sql, args = sql + " AND ts <= ?", args + [iso(end)]
    df = pd.read_sql_query(sql + " ORDER BY ts", conn, params=args)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"), utc=True)).tz_convert(tz).rename("ts")
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True, format="ISO8601").dt.tz_convert(tz)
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


def bars_available_at(conn, cal, symbol: str, interval: str, as_of: datetime,
                      lookback: int | None = None, respect_fetch_time: bool = True,
                      start: datetime | None = None) -> pd.DataFrame:
    """THE no-look-ahead gate. Every decision reads data through here.

    A bar is usable at `as_of` only if it has ENDED by then and (live) we had RECEIVED it by then.
    Backtests pass respect_fetch_time=False because history was downloaded later.
    `cal` is a calendar from calendars.py. Returns bars indexed in cal.tz, split-adjusted.
    """
    df = load_bars(conn, symbol, interval, start=start, end=as_of, tz=cal.tz)
    if df.empty:
        return df
    ends = pd.DatetimeIndex([cal.bar_end(t, interval) for t in df.index])
    ok = ends <= as_of
    if respect_fetch_time:
        ok &= (df["fetched_at"] <= as_of).to_numpy()
    df = adjust_for_splits(df[ok], load_splits(conn, symbol), as_of.astimezone(cal.tz).date())
    return df.tail(lookback) if lookback else df
