"""Local web server for the control panel (PAPER TRADING ONLY). The React app in web/ is its only client.

It reads the database and writes COMMANDS for the engine; it never changes a portfolio itself.
It also starts the engine, as a separate process, and starts it again if it crashes, and it keeps the connection to
the AI model open (tunnel.py). Closing the browser, or
stopping this server, has no effect on trading. To stop trading completely: python -m alphalab.engine --stop

Run:  .venv\\Scripts\\python -m alphalab.web        then open http://127.0.0.1:8600
"""
import argparse
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from contextlib import closing
from datetime import datetime, timedelta
from typing import Literal

import httpx
import pandas as pd
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from alphalab import ledger, news, stats, store
from alphalab.config import ROOT, load_config
from alphalab.engine import HUMAN, HumanOrder
from alphalab.execution import Costs, buy_calc, holdings_value, liquidation_value, sell_calc
from alphalab.features import add_features
from alphalab.risk import OrderRequest, RiskContext, check_order
from alphalab.store import iso, utc_now
from alphalab.tunnel import TunnelKeeper

PORT = 8600
DIST = ROOT / "web" / "dist"
INDICATORS = ["rsi_14", "zscore_20", "atr_14", "vwap_dev", "rel_volume"]

app = FastAPI(title="AlphaLab", docs_url=None, redoc_url=None, openapi_url=None)
# This machine only: other host names are refused, so a web page elsewhere cannot reach us through DNS tricks.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


class EngineKeeper:
    """Keeps one engine running next to this server."""

    def __init__(self):
        self.process, self.started_at = None, 0.0

    def start(self) -> bool:
        """Start an engine if none runs. Two at once are impossible: the engine itself takes a lock."""
        lock = ledger.engine_lock(cfg().db_path)
        if lock is None:
            return False
        lock.close()
        log = ROOT / "logs" / "engine.log"
        log.parent.mkdir(exist_ok=True)
        with open(log, "a", encoding="utf-8") as out:
            # its own hidden console: closing this window or pressing Ctrl+C here does not reach the engine
            self.process = subprocess.Popen([sys.executable, "-u", "-m", "alphalab.engine"], cwd=ROOT, stdout=out,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.started_at = time.monotonic()
        return True

    def problem(self) -> str | None:
        """Why the engine we started gave up, if it did (the last line of its log)."""
        if self.process is None or self.process.poll() in (None, 0):
            return None
        lines = (ROOT / "logs" / "engine.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return lines[-1] if lines else "unknown error"

    def watch(self) -> None:
        while True:
            time.sleep(10)
            try:
                with db() as conn:
                    s = ledger.load_engine_status(conn)
                # "stopped" is only written when somebody stopped it on purpose
                if s and s["state"] != "stopped" and time.monotonic() - self.started_at > 60:
                    self.start()
            except Exception as e:
                print(f"engine check failed: {e!r}", flush=True)


keeper = EngineKeeper()
tunnel = TunnelKeeper()
server: uvicorn.Server | None = None      # set by main()


@app.middleware("http")
async def only_our_page_may_send(request: Request, call_next):
    """Another website open in your browser could try to POST to this address. Browsers don't let it add
    this header without our permission, which we never give."""
    if request.method != "GET" and request.headers.get("x-alphalab") != "1":
        return JSONResponse({"detail": "refused"}, status_code=403)
    return await call_next(request)


# ---------- helpers ----------

_last_good_config = None


def cfg():
    """config.yaml, read again each time. If it can't be read (being edited, or meant for newer code), the last good one
    stays in use, so that the panel and its Stop button keep working."""
    global _last_good_config
    try:
        _last_good_config = load_config().crypto
    except (ValueError, yaml.YAMLError):          # pydantic's errors are ValueErrors
        if _last_good_config is None:
            raise
    return _last_good_config


def db():
    """One short-lived connection per request: use as `with db() as conn`."""
    conn = store.connect(cfg().db_path)
    ledger.init(conn)
    return closing(conn)


def rows(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON rows (missing numbers become null)."""
    return json.loads(df.reset_index(drop=True).to_json(orient="records", double_precision=10))


def engine_status(conn) -> dict:
    s = ledger.load_engine_status(conn) or {"ts": None, "state": "stopped", "quotes": {}, "blockers": {},
                                            "clock_offset_ms": None}
    s["age"] = (utc_now() - s["ts"]).total_seconds() if s["ts"] else None
    s["alive"] = s["state"] == "running" and s["age"] < 10     # it writes a status every second
    return s


def get_session(conn, sid: int | None = None) -> dict | None:
    """One session by number, or the running one, or else the most recent."""
    cur = conn.execute("SELECT * FROM sessions WHERE ? IS NULL OR id = ? "
                       "ORDER BY (status = 'running') DESC, id DESC LIMIT 1", (sid, sid))
    row = cur.fetchone()
    if row is None:
        if sid is not None:
            raise HTTPException(404, f"no session #{sid}")
        return None
    session = dict(zip([c[0] for c in cur.description], row))
    session["settings"] = json.loads(session["settings"])
    return session


def participants(conn, sid: int) -> dict[str, dict]:
    cur = conn.execute(
        "SELECT p.name, p.kind, p.status, p.stop_exempt, v.version, v.settings, v.git_commit FROM participants p "
        "LEFT JOIN agent_versions v ON v.id = p.version_id WHERE p.session_id = ? ORDER BY p.rowid", (sid,))
    names = [c[0] for c in cur.description]
    return {r[0]: dict(zip(names, r)) for r in cur}


def group_of(p: dict) -> str:
    """How the panel sorts participants: you and the yardsticks, rule agents, two kinds of AI agents, random agents."""
    if p["kind"] != "agent":
        return "random" if p["kind"] == "random" else "yardstick"
    if p["name"] in ("Agent 1", "Patient rules", "Patient Trader", "Quant", "AI Quant"):
        return "twins"                            # the same rules with and without AI belong in one chart
    settings = json.loads(p["settings"])
    return "rules" if "model" not in settings else "ai_plus" if {"chart_lessons", "news_feeds"} & set(settings) else "ai"


def llm_state(conn, sid: int) -> dict | None:
    """How the language model is doing in this session (None = no AI agents called it yet)."""
    n, bad, ms, last = conn.execute("SELECT COUNT(*), COUNT(error), AVG(ms), MAX(started_at) FROM llm_calls "
                                    "WHERE session_id=? AND prompt != ''", (sid,)).fetchone()
    if not n:
        return None
    model, error = conn.execute("SELECT model, error FROM llm_calls WHERE session_id=? AND prompt != '' ORDER BY id DESC LIMIT 1", (sid,)).fetchone()
    return {"calls": n, "failed": bad, "avg_ms": ms, "last_at": last, "model": model, "last_error": error}


def ai_rounds(conn, sid: int) -> dict:
    """Rounds in which AI agents asked the model, and rounds in which nobody got an answer (the AI was offline or busy)."""
    rounds, missed, last = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(answered = 0), 0), MAX(last) FROM (SELECT MAX(error IS NULL) AS answered, "
        "MAX(CASE WHEN error IS NULL THEN started_at END) AS last FROM llm_calls "
        "WHERE session_id=? AND prompt != '' AND participant != ? GROUP BY cycle_at)", (sid, news.NAME)).fetchone()
    return {"rounds": rounds, "missed": missed, "last_answer": last}


def agents_hidden(conn, session: dict) -> bool:
    """While Human is trading, the others' positions and decisions stay hidden until "Reveal" is pressed."""
    if session["status"] != "running" or HUMAN not in participants(conn, session["id"]):
        return False
    return not ledger.agents_revealed(conn, datetime.fromisoformat(session["started_at"]), utc_now())


def account(conn, session: dict, name: str, status: dict) -> dict:
    """Cash, holdings and value now (live bids while running, the final record once ended)."""
    p = ledger.load_portfolio(conn, session["id"], name)
    bids = {s: q["bid"] for s, q in status["quotes"].items()}
    live = session["status"] == "running" and status["alive"] and set(p.qty) <= set(bids)
    if live:
        cash, holdings = p.cash, holdings_value(p.qty, bids, session["settings"]["fees"]["taker_rate"])
    else:
        cash, holdings = conn.execute("SELECT cash, holdings FROM equity WHERE session_id=? AND participant=? "
                                      "ORDER BY ts DESC LIMIT 1", (session["id"], name)).fetchone()
    value = cash + holdings
    at = utc_now() if session["status"] == "running" else datetime.fromisoformat(session["ended_at"])
    today = ledger.first_value_today(conn, session["id"], name, at)
    stops = dict(conn.execute("SELECT symbol, stop_price FROM stops WHERE session_id=? AND participant=?",
                              (session["id"], name)))
    return {"start": p.starting_cash, "cash": cash, "holdings": holdings, "value": value,
            "pnl": value - p.starting_cash, "return_pct": (value / p.starting_cash - 1) * 100,
            "today": value - (today if today is not None else value), "fees": p.fees, "trades": p.trades, "live": live,
            "positions": [{"symbol": s, "qty": q, "bid": bids.get(s) if live else None,
                           "value": q * bids[s] if live else None, "stop": stops.get(s)} for s, q in p.qty.items()]}


_cache: dict[tuple, tuple] = {}


def cached(key: tuple, seconds: float, make):
    """Session tables are re-read by every open page; computing them once per few seconds is enough."""
    hit = _cache.get(key)
    if hit is None or time.monotonic() > hit[0]:
        began = time.monotonic()
        value = make()
        done = time.monotonic()
        # a very long session takes longer to compute, so it is also kept for longer
        hit = _cache[key] = (done + max(seconds, 10 * (done - began)), value)
    return hit[1]


def session_table(conn, sid: int, make) -> pd.DataFrame:
    """stats.leaderboard or stats.equity_returns, cached. The status is part of the key, so the final
    result of a session that just ended is never hidden behind an older one."""
    status = conn.execute("SELECT status FROM sessions WHERE id=?", (sid,)).fetchone()[0]
    return cached((cfg().db_path, make.__name__, sid, status), 8, lambda: make(conn, sid))


# ---------- reading ----------

@app.get("/api/setup")
def setup():
    c = cfg()
    return {"symbols": c.symbols, "human": HUMAN, "starting_cash": c.session.starting_cash,
            "risk": c.risk.model_dump(), "fee_rate": c.fees.taker_rate, "slippage_bps": c.slippage_bps,
            "min_closed_trades": stats.MIN_CLOSED_TRADES}


@app.get("/api/live")
def live():
    """Everything that changes every second: health, prices, session state, one account per participant."""
    with db() as conn:
        status, session = engine_status(conn), get_session(conn)
        out = {"now": iso(utc_now()), "session": None, "accounts": [], "hidden": False,
               "ai": {"online": tunnel.online, "message": tunnel.message}, "engine": {
            "alive": status["alive"], "state": status["state"], "problem": keeper.problem(), "age": status["age"],
            "clock_offset_ms": status["clock_offset_ms"], "blockers": status["blockers"], "quotes": status["quotes"]}}
        if session is None:
            return out
        hidden = agents_hidden(conn, session)
        for name, p in participants(conn, session["id"]).items():
            if p["kind"] == "random":
                continue
            a = account(conn, session, name, status)
            if hidden and name != HUMAN:
                a = {**a, "positions": None, "cash": None, "holdings": None}
            out["accounts"].append({"name": name, "kind": p["kind"], "group": group_of(p), "version": p["version"], "status": p["status"],
                                    "stop_exempt": bool(p["stop_exempt"]), **a})
        out["hidden"], out["llm"] = hidden, llm_state(conn, session["id"])
        out["ai"].update(cached((cfg().db_path, "ai_rounds", session["id"]), 10, lambda: ai_rounds(conn, session["id"])))
        out["session"] = {k: session[k] for k in ("id", "status", "paused", "started_at", "planned_end", "ended_at",
                                                  "decision_minutes")}
        return out


@app.get("/api/results/{sid}")
def results(sid: int):
    """Leaderboard and equity curves. The random agents are summarised as a 5-95% band and a median."""
    with db() as conn:
        session, table = get_session(conn, sid), session_table(conn, sid, stats.leaderboard)
        curve = session_table(conn, sid, stats.equity_returns)
        groups = {n: group_of(p) for n, p in participants(conn, sid).items()}
    table = table.assign(group=table["name"].map(groups))
    luck = table[table["kind"] == "random"]["return_pct"]
    named = table[table["kind"] != "random"]
    random_cols = [c for c in curve.columns if c.startswith("random-")]
    if len(curve) > 600:                                   # thin out long sessions, keep the newest point
        curve = pd.concat([curve.iloc[:: len(curve) // 500], curve.iloc[[-1]]]).loc[lambda d: ~d.index.duplicated()]
    points = curve[[n for n in named["name"] if n in curve.columns]].copy()
    if random_cols:
        points["low"] = curve[random_cols].quantile(0.05, axis=1)
        points["high"] = curve[random_cols].quantile(0.95, axis=1)
        points["median"] = curve[random_cols].median(axis=1)
    points.insert(0, "t", [int(t.timestamp() * 1000) for t in points.index])
    end = datetime.fromisoformat(session["ended_at"]) if session["ended_at"] else utc_now()
    return {"session": session, "board": rows(named), "curve": rows(points),
            "hours": (end - datetime.fromisoformat(session["started_at"])).total_seconds() / 3600,
            "random": {"count": len(luck), "median": luck.median(), "low": luck.quantile(.05), "high": luck.quantile(.95)}
            if len(luck) else None}


@app.get("/api/bars")
def bars(symbol: str, interval: Literal["1m", "5m"] = "1m"):
    """Finished bars with indicators. (Extra history is loaded so the indicators are complete.)"""
    if symbol not in cfg().symbols:
        raise HTTPException(404, "unknown coin")
    span = timedelta(hours=6) if interval == "1m" else timedelta(hours=30)
    start = utc_now() - span
    with db() as conn:
        df = store.load_bars(conn, symbol, interval, start=start - timedelta(days=11))
    if df.empty:
        return []
    df = add_features(df, interval)
    df = df[df.index >= start][["open", "high", "low", "close", "volume", *INDICATORS]].copy()
    df.insert(0, "time", [int(t.timestamp()) for t in df.index])
    return rows(df)


ORDER_LIST = ("SELECT o.id, o.created_at, o.side, o.symbol, o.kind, o.status, o.limit_price, o.spend_usdt, o.qty, "
              "f.price, f.qty AS filled_qty, f.notional, f.fee, o.reason, o.status_reason, o.assisted FROM orders o "
              "LEFT JOIN fills f ON f.order_id = o.id WHERE o.session_id=? AND o.participant=? ORDER BY o.id DESC")


@app.get("/api/my_orders")
def my_orders():
    with db() as conn:
        session = get_session(conn)
        return rows(pd.read_sql_query(ORDER_LIST, conn, params=(session["id"], HUMAN))) if session else []


@app.get("/api/agent/{name}")
def agent(name: str):
    """One participant of the current session. Decisions are left out entirely while they are hidden."""
    with db() as conn:
        session = get_session(conn)
        people = participants(conn, session["id"]) if session else {}
        if name not in people:
            raise HTTPException(404, f"{name} is not in this session")
        p, hidden = people[name], name != HUMAN and agents_hidden(conn, session)
        table = session_table(conn, session["id"], stats.leaderboard)
        out = {"name": name, "kind": p["kind"], "group": group_of(p), "version": p["version"], "status": p["status"], "hidden": hidden,
               "settings": json.loads(p["settings"] or "{}"), "git_commit": p["git_commit"],
               "stats": rows(table[table["name"] == name])[0], "account": None, "decisions": None, "fills": None, "llm_calls": None}
        a = account(conn, session, name, engine_status(conn))
        out["account"] = {**a, "positions": None, "cash": None, "holdings": None} if hidden else a
        if not hidden:
            out["decisions"] = rows(pd.read_sql_query(
                "SELECT d.id, d.cycle_at, d.finished_at, COALESCE(o.side, 'HOLD') AS side, o.symbol, o.status, "
                "COALESCE(o.reason, d.reason) AS reason, d.reason AS thinking, o.status_reason, f.price, f.qty, f.fee FROM decisions d "
                "LEFT JOIN orders o ON o.decision_id = d.id LEFT JOIN fills f ON f.order_id = o.id "
                "WHERE d.session_id=? AND d.participant=? ORDER BY d.id DESC, o.id LIMIT 1000",
                conn, params=(session["id"], name)))
            fills = stats.load_fills(conn, session["id"])
            fills = fills[fills["participant"] == name].iloc[::-1]
            out["llm_calls"] = rows(pd.read_sql_query(
                "SELECT cycle_at, role, ms, answer, error FROM llm_calls WHERE session_id=? AND participant=? "
                "ORDER BY id DESC LIMIT ?", conn, params=(session["id"], name, 60 if "team" in out["settings"] else 12)))
            out["fills"] = rows(fills[["filled_at", "side", "symbol", "kind", "qty", "price", "fee", "reason"]])
        return out


@app.get("/api/agents")
def agents():
    """Everyone in the current session except Human, random agents included."""
    with db() as conn:
        session = get_session(conn)
        people = participants(conn, session["id"]).values() if session else []
        return [{**{k: p[k] for k in ("name", "kind", "version", "status")}, "group": group_of(p)} for p in people if p["name"] != HUMAN]


@app.get("/api/sessions")
def sessions():
    with db() as conn:
        return rows(pd.read_sql_query(
            "SELECT s.id, s.started_at, s.ended_at, s.status, s.decision_minutes, "
            "(SELECT COUNT(*) FROM participants p WHERE p.session_id = s.id) AS participants "
            "FROM sessions s ORDER BY s.id DESC", conn))


def visible_fills(conn, sid: int) -> tuple[pd.DataFrame, bool]:
    fills, hidden = stats.load_fills(conn, sid), agents_hidden(conn, get_session(conn, sid))
    return (fills[fills["participant"] == HUMAN] if hidden else fills), hidden


@app.get("/api/report/{sid}")
def report(sid: int):
    with db() as conn:
        fills, hidden = visible_fills(conn, sid)
    named = fills[~fills["participant"].str.startswith("random-")]
    return {"hidden": hidden, "fills": len(fills), "best_worst": rows(stats.best_and_worst(stats.closed_trades(named)))}


def get_finished(conn) -> int:
    return conn.execute("SELECT COUNT(*) FROM sessions WHERE status='ended'").fetchone()[0]


@app.get("/api/across")
def across():
    with db() as conn:
        return rows(cached((cfg().db_path, "across", get_finished(conn)), 30, lambda: stats.across_sessions(conn)))


@app.get("/api/news")
def news_page():
    """The headlines the AI agents read, and what prices did afterwards."""
    with db() as conn:
        run = conn.execute("SELECT finished_at, new_items, problems, fear_greed, fear_greed_label FROM news_runs "
                           "ORDER BY id DESC LIMIT 1").fetchone()
        return {"last_run": dict(zip(("finished_at", "new_items", "problems", "fear_greed", "fear_greed_label"), run)) if run else None,
                "every_minutes": cfg().news.every_minutes, "min_cases": news.MIN_CASES, "effects": news.effects(conn),
                "items": rows(pd.read_sql_query(
                    "SELECT id, link, source, title, published_at, coins, category, mood, importance, before_1h, after_1h, after_4h "
                    "FROM news ORDER BY published_at DESC LIMIT 300", conn))}


@app.get("/api/log")
def action_log():
    with db() as conn:
        return rows(pd.read_sql_query("SELECT id, created_at, kind, payload, status, result FROM commands "
                                      "ORDER BY id DESC LIMIT 300", conn))


@app.get("/api/inr")
def inr():
    """ECB daily USD/INR rate. Shown with its date and the note that USDT is treated as USD."""
    def fetch():
        with urllib.request.urlopen("https://api.frankfurter.dev/v1/latest?base=USD&symbols=INR", timeout=5) as r:
            data = json.load(r)
        return {"rate": float(data["rates"]["INR"]), "date": data["date"]}
    try:
        return cached(("inr",), 6 * 3600, fetch)
    except Exception:
        raise HTTPException(503, "The INR rate is not available right now")


# ---------- your orders and buttons ----------

def order_from(payload: dict) -> HumanOrder:
    try:
        return HumanOrder(**payload)
    except ValueError as e:
        raise HTTPException(422, "; ".join(x["msg"].removeprefix("Value error, ") for x in e.errors()))


@app.post("/api/preview")
def preview(payload: dict):
    """Estimated cost and any risk problem, from the engine's own functions. The engine checks again."""
    o, c = order_from({**payload, "reason": "preview"}), cfg()
    with db() as conn:
        session, status = get_session(conn), engine_status(conn)
        people = participants(conn, session["id"]) if session else {}
        if not session or session["status"] != "running" or HUMAN not in people:
            return {"problem": "you are not in a running session", "estimate": None}
        p = ledger.load_portfolio(conn, session["id"], HUMAN)
        bids, q = {s: x["bid"] for s, x in status["quotes"].items()}, status["quotes"].get(o.symbol)
        rule = conn.execute("SELECT step_size, min_notional FROM symbol_rules WHERE symbol=?", (o.symbol,)).fetchone()
        if not status["alive"] or q is None or rule is None or not set(p.qty) <= set(bids):
            return {"problem": "no live price", "estimate": None}
        costs = Costs(c.fees.taker_rate, c.slippage_bps)
        slip, value = costs.slippage_bps / 10_000, liquidation_value(p.cash, p.qty, bids, costs.fee_rate)
        if o.side == "BUY":
            spend = o.amount_usdt or value * o.pct / 100
            req = OrderRequest("BUY", o.symbol, o.kind, spend, 0.0, o.stop_loss_pct)
            calc = buy_calc(o.limit_price / (1 + slip) if o.kind == "limit" else q["ask"], spend, costs, *rule)
        else:
            qty = o.qty or p.qty.get(o.symbol, 0.0) * o.pct / 100
            req = OrderRequest("SELL", o.symbol, o.kind, 0.0, qty)
            calc = sell_calc(o.limit_price / (1 - slip) if o.kind == "limit" else q["bid"], qty, costs, rule[0])
        today = ledger.first_value_today(conn, session["id"], HUMAN, utc_now())
        ctx = RiskContext(p.cash, dict(p.qty), bids, value, today if today is not None else value,
                          participant_status=people[HUMAN]["status"], session_paused=bool(session["paused"]))
        problem = check_order(req, ctx, c.risk) or status["blockers"].get(o.symbol)
    if isinstance(calc, str):
        return {"problem": problem or calc, "estimate": None}
    total = calc.notional + calc.fee if o.side == "BUY" else calc.notional - calc.fee
    return {"problem": problem, "estimate": {"price": calc.price, "qty": calc.qty, "fee": calc.fee,
                                             "slippage": calc.slippage_cost, "total": total}}


class Command(BaseModel):
    kind: Literal["reset", "pause_all", "resume_all", "pause", "resume", "close_and_stop",
                  "cancel_order", "human_order", "ui_reveal_agents"]
    payload: dict = {}


@app.post("/api/commands")
def send_command(cmd: Command):
    """Queue one action for the engine. The commands table is also the permanent log of what you clicked."""
    clicked = utc_now()
    if cmd.kind == "human_order":
        order_from(cmd.payload)
    with db() as conn:
        # Without an engine, an action would run much later, when you no longer expect it. Pausing is always safe.
        if cmd.kind not in ("pause_all", "ui_reveal_agents") and not engine_status(conn)["alive"]:
            raise HTTPException(409, "The engine is not running, so nothing was sent")
        return {"id": ledger.add_command(conn, cmd.kind, cmd.payload, clicked)}


@app.post("/api/engine/start")
def start_engine():
    return {"started": keeper.start()}


@app.post("/api/quit")
def quit_panel():
    """Used by --stop: trading and this server both end."""
    with db() as conn:
        if ledger.load_engine_status(conn):
            ledger.add_command(conn, "stop_engine", {})
    tunnel.close()
    if server:
        server.should_exit = True
    return {"ok": True}


@app.get("/api/commands/{cid}")
def command_result(cid: int):
    """What the engine did with it; for an order also whether it has filled yet."""
    with db() as conn:
        row = conn.execute("SELECT status, result FROM commands WHERE id=?", (cid,)).fetchone()
        if row is None:
            raise HTTPException(404, "no such action")
        o = conn.execute("SELECT o.id, o.side, o.symbol, o.status, o.status_reason, f.price, f.qty, f.fee FROM orders o "
                         "LEFT JOIN fills f ON f.order_id = o.id WHERE o.command_id=?", (cid,)).fetchone()
    order = dict(zip(("id", "side", "symbol", "status", "status_reason", "price", "qty", "fee"), o)) if o else None
    return {"status": row[0], "result": row[1], "order": order}


@app.post("/api/export/{sid}")
def export(sid: int):
    with db() as conn:
        fills, _ = visible_fills(conn, sid)
        ledger.add_command(conn, "ui_export_csv", {"session_id": sid})
    return Response(fills.to_csv(index=False), media_type="text/csv")


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True))


def main() -> None:
    ap = argparse.ArgumentParser(description="AlphaLab control panel (paper trading, this machine only)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser")
    ap.add_argument("--stop", action="store_true", help="stop the panel and the trading engine")
    args = ap.parse_args()
    if sys.stdout is None:                      # started by start.bat, without a window
        (ROOT / "logs").mkdir(exist_ok=True)
        sys.stdout = sys.stderr = open(ROOT / "logs" / "web.log", "a", encoding="utf-8", buffering=1)
    if args.stop:
        try:
            httpx.post(f"http://127.0.0.1:{PORT}/api/quit", headers={"X-AlphaLab": "1"}).raise_for_status()
            print("Stopping the panel and the trading engine.")
        except httpx.ConnectError:
            print("The panel is not running. To stop only the engine: python -m alphalab.engine --stop")
        return
    if not DIST.exists():
        raise SystemExit("The interface is not built yet. Run once:\n  cd web\n  npm install\n  npm run build")
    url = f"http://127.0.0.1:{PORT}"
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:      # started twice: just show the one that runs
            print(f"The panel is already open at {url}")
            if not args.no_browser:
                webbrowser.open(url)
            return
    print(f"AlphaLab control panel: {url}   (Ctrl+C closes the panel; trading continues in the engine)")
    print("The trading engine was started and keeps running after you close this." if keeper.start()
          else "The trading engine is already running.")
    print("To stop trading completely: python -m alphalab.engine --stop")
    threading.Thread(target=keeper.watch, daemon=True).start()
    threading.Thread(target=tunnel.watch, args=[lambda: cfg().llm], daemon=True).start()
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    global server
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    server.run()


if __name__ == "__main__":
    main()
