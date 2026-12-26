"""Permanent record of everything the engine does, and portfolio state rebuilt from it.

Cash and holdings are never stored as running totals: they are recomputed from the starting money
and the fills table. So a restart can never lose or double-count money, and
"value = cash + holdings" holds by construction.
"""
import hashlib
import json
import sqlite3
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from alphalab.calendars import UTC
from alphalab.config import ROOT
from alphalab.news import SCHEMA as NEWS_SCHEMA
from alphalab.store import iso, utc_now

SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_versions (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL,
    settings TEXT NOT NULL, settings_hash TEXT NOT NULL, git_commit TEXT, created_at TEXT NOT NULL,
    UNIQUE (name, settings_hash), UNIQUE (name, version)
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, started_at TEXT NOT NULL,
    planned_end TEXT,                              -- NULL = until stopped
    ended_at TEXT, status TEXT NOT NULL CHECK (status IN ('running', 'ended')),
    paused INTEGER NOT NULL DEFAULT 0,             -- "Pause all trading"
    decision_minutes INTEGER NOT NULL,
    settings TEXT NOT NULL,                        -- frozen copy of fees, slippage, limits, symbols
    uses_fake_llm INTEGER NOT NULL DEFAULT 0       -- never shown on the real leaderboard
);
CREATE TABLE IF NOT EXISTS participants (
    session_id INTEGER NOT NULL, name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('human', 'agent', 'baseline', 'random')),
    version_id INTEGER, starting_cash REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'paused', 'stopped')),
    stop_exempt INTEGER NOT NULL DEFAULT 0, cap_exempt INTEGER NOT NULL DEFAULT 0, seed INTEGER,
    PRIMARY KEY (session_id, name)
);
CREATE TABLE IF NOT EXISTS snapshots (               -- the frozen market view of one decision cycle
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, cycle_at TEXT NOT NULL, taken_at TEXT NOT NULL,
    content TEXT NOT NULL, UNIQUE (session_id, cycle_at)
);
CREATE TABLE IF NOT EXISTS decisions (               -- every decision, including HOLD
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, participant TEXT NOT NULL, version_id INTEGER,
    cycle_at TEXT NOT NULL, snapshot_id INTEGER NOT NULL, started_at TEXT NOT NULL, finished_at TEXT NOT NULL,
    proposals TEXT NOT NULL, reason TEXT, UNIQUE (session_id, participant, cycle_at)
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, participant TEXT NOT NULL,
    decision_id INTEGER, command_id INTEGER,
    created_at TEXT NOT NULL,                      -- decision finished / Human clicked
    symbol TEXT NOT NULL, side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    kind TEXT NOT NULL CHECK (kind IN ('market', 'limit', 'stop', 'close')),
    spend_usdt REAL, qty REAL, limit_price REAL, stop_loss_pct REAL,
    reason TEXT NOT NULL, assisted INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('pending', 'filled', 'cancelled', 'rejected')),
    status_reason TEXT, updated_at TEXT NOT NULL,
    UNIQUE (decision_id, symbol), UNIQUE (command_id)
);
CREATE TABLE IF NOT EXISTS fills (
    order_id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, participant TEXT NOT NULL,
    symbol TEXT NOT NULL, side TEXT NOT NULL, filled_at TEXT NOT NULL,
    quote_received_at TEXT NOT NULL, quote_bid REAL NOT NULL, quote_ask REAL NOT NULL,
    quote_update_id INTEGER NOT NULL,              -- the exact quote used, kept forever
    price REAL NOT NULL, qty REAL NOT NULL, notional REAL NOT NULL, fee REAL NOT NULL,
    slippage_cost REAL NOT NULL, fill_method TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stops (
    session_id INTEGER NOT NULL, participant TEXT NOT NULL, symbol TEXT NOT NULL,
    stop_price REAL NOT NULL, set_by_order INTEGER NOT NULL, PRIMARY KEY (session_id, participant, symbol)
);
CREATE TABLE IF NOT EXISTS equity (
    session_id INTEGER NOT NULL, participant TEXT NOT NULL, ts TEXT NOT NULL,
    cash REAL NOT NULL, holdings REAL NOT NULL, value REAL NOT NULL,
    PRIMARY KEY (session_id, participant, ts)
);
CREATE TABLE IF NOT EXISTS commands (                -- control panel -> engine; also the action log
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'done', 'failed')),
    result TEXT, processed_at TEXT
);
CREATE TABLE IF NOT EXISTS engine_status (           -- one row, rewritten every second for the control panel
    id INTEGER PRIMARY KEY CHECK (id = 1), ts TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('starting', 'running', 'stopped')), content TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS llm_calls (               -- every request to the language model, with its full answer
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, participant TEXT NOT NULL, cycle_at TEXT NOT NULL,
    role TEXT NOT NULL, model TEXT NOT NULL, started_at TEXT NOT NULL, ms INTEGER NOT NULL,
    prompt TEXT NOT NULL, answer TEXT NOT NULL, error TEXT, tokens_in INTEGER NOT NULL, tokens_out INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS llm_calls_by_participant ON llm_calls (session_id, participant);
CREATE INDEX IF NOT EXISTS fills_by_participant ON fills (session_id, participant);
CREATE INDEX IF NOT EXISTS orders_by_participant ON orders (session_id, participant);
CREATE INDEX IF NOT EXISTS new_commands ON commands (status) WHERE status = 'new';
"""


def init(conn) -> None:
    conn.executescript(SCHEMA + NEWS_SCHEMA)


def engine_lock(db_path: str):
    """Only one engine may trade on a database. Returns the held lock, or None if another engine has it.
    It is an exclusive lock on a tiny side file, which the operating system releases even after a crash."""
    path = Path(db_path)
    lock = sqlite3.connect(f"{path if path.is_absolute() else ROOT / path}.lock", timeout=0, isolation_level=None)
    try:
        lock.execute("BEGIN EXCLUSIVE")
        return lock
    except sqlite3.OperationalError:
        lock.close()
        return None


def close_unfinished_session(conn) -> None:
    """End a running session at its last recorded values (used when its rules can no longer be continued)."""
    with conn:
        for (sid,) in conn.execute("SELECT id FROM sessions WHERE status='running'").fetchall():
            conn.execute("UPDATE orders SET status='cancelled', status_reason='money was reset' "
                         "WHERE session_id=? AND status='pending'", (sid,))
            conn.execute("UPDATE sessions SET status='ended', ended_at=COALESCE((SELECT MAX(ts) FROM equity "
                         "WHERE session_id=?), started_at) WHERE id=?", (sid, sid))


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() or None
    except OSError:
        return None


def register_version(conn, name: str, settings: dict) -> int:
    """Same settings -> same version. Any change -> a NEW version. Old versions are never overwritten."""
    text = json.dumps(settings, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()
    row = conn.execute("SELECT id FROM agent_versions WHERE name=? AND settings_hash=?", (name, digest)).fetchone()
    if row:
        return row[0]
    n = conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM agent_versions WHERE name=?", (name,)).fetchone()[0]
    with conn:
        cur = conn.execute("INSERT INTO agent_versions (name, version, settings, settings_hash, git_commit, created_at) "
                           "VALUES (?,?,?,?,?,?)", (name, n, text, digest, git_commit(), iso(utc_now())))
    return cur.lastrowid


def add_command(conn, kind: str, payload: dict, created_at: datetime | None = None) -> int:
    """How the control panel (or the CLI) asks the engine to do something. Time = when you clicked."""
    with conn:
        cur = conn.execute("INSERT INTO commands (created_at, kind, payload) VALUES (?,?,?)",
                           (iso(created_at or utc_now()), kind, json.dumps(payload)))
    return cur.lastrowid


@dataclass
class Portfolio:
    starting_cash: float
    cash: float
    qty: dict[str, float] = field(default_factory=dict)
    fees: float = 0.0
    trades: int = 0

    def apply(self, side: str, symbol: str, qty: float, notional: float, fee: float) -> None:
        if side == "BUY":
            self.cash -= notional + fee
            self.qty[symbol] = self.qty.get(symbol, 0.0) + qty
        else:
            self.cash += notional - fee
            self.qty[symbol] = self.qty.get(symbol, 0.0) - qty
        if abs(self.qty[symbol]) < 1e-12:
            del self.qty[symbol]
        else:
            self.qty[symbol] = round(self.qty[symbol], 12)
        self.fees += fee
        self.trades += 1


def load_portfolio(conn, session_id: int, participant: str) -> Portfolio:
    start = conn.execute("SELECT starting_cash FROM participants WHERE session_id=? AND name=?",
                         (session_id, participant)).fetchone()[0]
    p = Portfolio(start, start)
    for side, symbol, qty, notional, fee in conn.execute(
            "SELECT side, symbol, qty, notional, fee FROM fills WHERE session_id=? AND participant=? "
            "ORDER BY filled_at, order_id", (session_id, participant)):
        p.apply(side, symbol, qty, notional, fee)
    return p


def save_engine_status(conn, state: str, now: datetime, content: dict) -> None:
    with conn:
        conn.execute("INSERT OR REPLACE INTO engine_status VALUES (1,?,?,?)", (iso(now), state, json.dumps(content)))


def load_engine_status(conn) -> dict | None:
    row = conn.execute("SELECT ts, state, content FROM engine_status WHERE id=1").fetchone()
    return {"ts": datetime.fromisoformat(row[0]), "state": row[1], **json.loads(row[2])} if row else None


def first_value_today(conn, session_id: int, participant: str, now: datetime) -> float | None:
    """Value at 00:00 UTC (the first equity record of the UTC day), or None if there is none yet."""
    midnight = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    row = conn.execute("SELECT value FROM equity WHERE session_id=? AND participant=? AND ts>=? ORDER BY ts LIMIT 1",
                       (session_id, participant, iso(midnight))).fetchone()
    return row[0] if row else None


def agents_revealed(conn, session_started_at: datetime, at: datetime) -> bool:
    """Has Human pressed "Reveal" in this session before `at`? Then Human's trades count as assisted."""
    return conn.execute("SELECT 1 FROM commands WHERE kind='ui_reveal_agents' AND created_at BETWEEN ? AND ? LIMIT 1",
                        (iso(session_started_at), iso(at))).fetchone() is not None


def session_summary(conn, session_id: int) -> list[dict]:
    """Final (or latest) value per participant from the equity table, ranked by % return."""
    rows = conn.execute("""
        SELECT p.name, p.kind, p.starting_cash, e.value, e.ts,
               (SELECT COUNT(*) FROM fills f WHERE f.session_id = p.session_id AND f.participant = p.name),
               (SELECT COALESCE(SUM(fee), 0) FROM fills f WHERE f.session_id = p.session_id AND f.participant = p.name)
        FROM participants p
        LEFT JOIN equity e ON e.session_id = p.session_id AND e.participant = p.name
             AND e.ts = (SELECT MAX(ts) FROM equity WHERE session_id = p.session_id AND participant = p.name)
        WHERE p.session_id = ?""", (session_id,)).fetchall()
    out = [{"name": n, "kind": k, "start": s, "value": v, "as_of": ts, "trades": t, "fees": f,
            "return_pct": (v / s - 1) * 100 if v is not None else None} for n, k, s, v, ts, t, f in rows]
    return sorted(out, key=lambda r: -(r["return_pct"] if r["return_pct"] is not None else -1e9))
