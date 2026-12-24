"""Things every page needs: database access, sending commands, the header, number formats and charts."""
import json
import urllib.request
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from alphalab import ledger, stats, store
from alphalab.calendars import fmt_ist
from alphalab.config import load_config
from alphalab.engine import HUMAN
from alphalab.execution import holdings_value
from alphalab.store import iso, utc_now

# Each participant keeps one colour on every page (colour-blind-checked palette). Agents A-D are reserved.
COLOURS = {HUMAN: "#257de0", "Hold BTC": "#f47230", "Equal-weight hold": "#00b894", "Mean reversion": "#f2a600",
           "Agent A": "#ee7fac", "Agent B": "#008a17", "Agent C": "#6a4ce2", "Agent D": "#ec4647"}
RANDOM_MEDIAN = "Random agents (median)"
GREY = "#666666"


# ---------- database ----------

def cfg():
    return load_config().crypto


def db():
    conn = store.connect(cfg().db_path)
    ledger.init(conn)
    return conn


def act(kind: str, payload: dict | None = None) -> int:
    """Send one command to the engine. The commands table is also the permanent log of what you clicked."""
    return ledger.add_command(db(), kind, payload or {})


def engine_status(conn) -> dict:
    """The engine's last status row plus `alive` (it writes one every second while running)."""
    s = ledger.load_engine_status(conn) or {"ts": None, "state": "stopped", "quotes": {}, "blockers": {},
                                            "clock_offset_ms": None}
    s["age"] = (utc_now() - s["ts"]).total_seconds() if s["ts"] else None
    s["alive"] = s["state"] == "running" and s["age"] < 10
    return s


def latest_session(conn) -> dict | None:
    """The running session, or else the most recent finished one."""
    cur = conn.execute("SELECT * FROM sessions ORDER BY (status = 'running') DESC, id DESC LIMIT 1")
    row = cur.fetchone()
    return dict(zip([c[0] for c in cur.description], row)) if row else None


def running_session(conn) -> dict | None:
    s = latest_session(conn)
    return s if s and s["status"] == "running" else None


def participants(conn, session_id: int) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT p.name, p.kind, p.status, p.starting_cash, p.stop_exempt, v.version, v.settings, v.git_commit "
        "FROM participants p LEFT JOIN agent_versions v ON v.id = p.version_id WHERE p.session_id = ? "
        "ORDER BY p.rowid", conn, params=(session_id,)).set_index("name")


def agents_hidden(conn, session: dict) -> bool:
    """While Human is trading, the others' positions and decisions stay hidden until "Reveal" is pressed."""
    if session["status"] != "running" or HUMAN not in participants(conn, session["id"]).index:
        return False
    return not ledger.agents_revealed(conn, datetime.fromisoformat(session["started_at"]), utc_now())


def account(conn, session: dict, name: str, status: dict) -> dict:
    """Cash, holdings and value now (live bids while running, final record once ended)."""
    p = ledger.load_portfolio(conn, session["id"], name)
    bids = {s: q["bid"] for s, q in status["quotes"].items()}
    live = session["status"] == "running" and status["alive"] and set(p.qty) <= set(bids)
    if live:
        cash, holdings = p.cash, holdings_value(p.qty, bids, json.loads(session["settings"])["fees"]["taker_rate"])
    else:
        cash, holdings = conn.execute("SELECT cash, holdings FROM equity WHERE session_id=? AND participant=? "
                                      "ORDER BY ts DESC LIMIT 1", (session["id"], name)).fetchone()
    value = cash + holdings
    ref = utc_now() if session["status"] == "running" else datetime.fromisoformat(session["ended_at"])
    today = ledger.first_value_today(conn, session["id"], name, ref)
    return {"start": p.starting_cash, "cash": cash, "holdings": holdings, "value": value, "qty": p.qty,
            "pnl": value - p.starting_cash, "return_pct": (value / p.starting_cash - 1) * 100,
            "today": value - (today if today is not None else value), "fees": p.fees, "trades": p.trades, "live": live}


@st.cache_data(ttl=10, show_spinner=False)
def leaderboard(db_path: str, session_id: int) -> pd.DataFrame:
    return stats.leaderboard(db(), session_id)


@st.cache_data(ttl=10, show_spinner=False)
def returns(db_path: str, session_id: int) -> pd.DataFrame:
    return stats.equity_returns(db(), session_id)


# ---------- text and numbers ----------

@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_inr() -> dict:
    """ECB reference rate. Raises if it cannot be fetched (errors are not cached, so it is tried again)."""
    with urllib.request.urlopen("https://api.frankfurter.dev/v1/latest?base=USD&symbols=INR", timeout=5) as r:
        data = json.load(r)
    return {"rate": float(data["rates"]["INR"]), "date": data["date"]}


def inr_rate() -> dict | None:
    if not st.session_state.get("show_inr"):
        return None
    try:
        return fetch_inr()
    except Exception:
        return None


def inr_note() -> None:
    if st.session_state.get("show_inr"):
        r = inr_rate()
        st.caption(f"1 USD = ₹{r['rate']:.2f} (ECB daily rate of {r['date']}); assumes USDT ≈ USD" if r
                   else "INR rate not available right now: amounts are in USDT only")


def money(x: float, sign: bool = False) -> str:
    text = f"{x:+,.2f}" if sign else f"{x:,.2f}"
    r = inr_rate()
    return text + (f" (₹{x * r['rate']:{'+' if sign else ''},.0f})" if r else "")


def ist(text: str | None) -> str:
    return fmt_ist(datetime.fromisoformat(text)) if text else "-"


def duration(d: timedelta) -> str:
    minutes = max(0, int(d.total_seconds() // 60))
    return f"{minutes // 60}h{minutes % 60:02d}m"


BOARD_COLUMNS = {
    "name": "Participant", "version": "Version", "return_pct": "Return after fees %", "pnl": "P/L (USDT)",
    "fees": "Fees", "max_drawdown_pct": "Max drawdown %", "trades": "Trades", "closed": "Closed trades",
    "win_rate_pct": "Win rate %", "vs_btc_pct": "vs Hold BTC", "vs_equal_pct": "vs Equal-weight",
    "beats_random_pct": "Beats % of random", "after_tax_pct": "≈ After Indian tax %", "note": "Stop-loss"}


def show_board(board: pd.DataFrame) -> None:
    named = board[board["kind"] != "random"].copy()
    named["note"] = named["stop_exempt"].map({1: "exempt", 0: ""})
    named.insert(0, "rank", range(1, len(named) + 1))
    st.dataframe(
        named[["rank", *BOARD_COLUMNS]].rename(columns={"rank": "#", **BOARD_COLUMNS}), hide_index=True, width="stretch",
        column_config={v: st.column_config.NumberColumn(format="%.2f") for k, v in BOARD_COLUMNS.items()
                       if k not in ("name", "version", "trades", "closed", "note")})
    st.caption("Ranked by % return after fees. Open positions are valued at the bid minus the fee. After-tax is a rough "
               "estimate: 30% of each profitable sale, losses not deducted, open positions ignored.")


def luck_warning(session: dict, board: pd.DataFrame) -> None:
    end = datetime.fromisoformat(session["ended_at"]) if session["ended_at"] else utc_now()
    hours = (end - datetime.fromisoformat(session["started_at"])).total_seconds() / 3600
    few = board[(board["kind"] != "random") & (board["closed"] < stats.MIN_CLOSED_TRADES)]
    if hours < 24 or len(few):
        st.warning(f"These results mostly show luck: {hours:.1f} hours of trading, and {len(few)} participant(s) have "
                   f"fewer than {stats.MIN_CLOSED_TRADES} closed trades.")


# ---------- charts ----------

def naive_ist(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_convert("Asia/Kolkata").tz_localize(None)   # the chart then prints IST on any computer


def show_equity(table: pd.DataFrame, names: list[str]) -> None:
    if len(table) < 2:
        st.info("The chart appears after two recorded minutes.")
    else:
        st.altair_chart(equity_chart(table, names), width="stretch")


def equity_chart(table: pd.DataFrame, names: list[str]) -> alt.Chart:
    """% return lines; the random agents are one shaded 5-95% band plus their median."""
    table = table.iloc[:: max(1, len(table) // 500)] if len(table) <= 500 else pd.concat(
        [table.iloc[:: len(table) // 500], table.iloc[[-1]]])   # long sessions: thin out, keep the last point
    table = table.set_axis(naive_ist(table.index).rename("time"), axis=0)
    random_cols = [c for c in table.columns if c.startswith("random-")]
    lines = table[[n for n in names if n in table.columns]].copy()
    x = alt.X("time:T", title="Time (IST)", axis=alt.Axis(format="%H:%M" if table.index[-1] - table.index[0]
                                                          < timedelta(days=1) else "%d %b %H:%M"))
    layers = []
    if random_cols:
        band = pd.DataFrame({"low": table[random_cols].quantile(0.05, axis=1),
                             "high": table[random_cols].quantile(0.95, axis=1)}).reset_index()
        layers.append(alt.Chart(band).mark_area(color=GREY, opacity=0.15).encode(x=x, y="low:Q", y2="high:Q"))
        lines[RANDOM_MEDIAN] = table[random_cols].median(axis=1)
    order = list(lines.columns)
    data = lines.reset_index().melt("time", var_name="who", value_name="ret").dropna()
    colour = alt.Color("who:N", title=None, sort=order, legend=alt.Legend(orient="top"), scale=alt.Scale(
        domain=order, range=[COLOURS.get(n, GREY) for n in order]))
    base = alt.Chart(data).encode(x=x, y=alt.Y("ret:Q", title="Return after fees (%)", scale=alt.Scale(zero=False)),
                                  color=colour)
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["time"], empty=False, clear="pointerout")
    points = base.mark_circle(size=60).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("who:N", title="Participant"), alt.Tooltip("time:T", title="Time (IST)", format="%d %b %H:%M"),
                 alt.Tooltip("ret:Q", title="Return %", format="+.3f")]).add_params(hover)
    return alt.layer(*layers, base.mark_line(strokeWidth=2), points).properties(height=340)


# ---------- header (every page) ----------

@st.fragment(run_every=2)
def header() -> None:
    conn = db()
    session, status = running_session(conn), engine_status(conn)
    left, middle, right = st.columns([3, 4, 2], vertical_alignment="center")
    left.markdown("**:orange-background[PAPER TRADING - virtual money]**")
    if session:
        started = datetime.fromisoformat(session["started_at"])
        planned = (f" / {duration(datetime.fromisoformat(session['planned_end']) - started)}" if session["planned_end"]
                   else " (until stopped)")
        middle.markdown(f"Session #{session['id']} **{'PAUSED' if session['paused'] else 'RUNNING'}** "
                        f"{duration(utc_now() - started)}{planned}")
        if session["paused"]:
            if right.button("Resume all trading", key="resume_all", width="stretch"):
                act("resume_all")
        elif right.button("Pause all trading", key="pause_all", type="primary", width="stretch",
                          help="No new trades and no fills of waiting orders. Stop-losses keep working."):
            act("pause_all")
    else:
        middle.markdown("No session running")
        right.button("Pause all trading", key="pause_all", disabled=True, width="stretch")
    if not status["alive"]:
        if status["state"] == "starting":
            st.info("The engine is starting and loading price history. This can take a few minutes the first time.")
        else:
            st.error("The engine is not responding, so nothing is being traded. If it isn't running, start it in a "
                     "terminal: `.venv\\Scripts\\python -m alphalab.engine`")
    last = conn.execute("SELECT id, kind, status, result, created_at FROM commands ORDER BY id DESC LIMIT 1").fetchone()
    if last and utc_now() - datetime.fromisoformat(last[4]) < timedelta(minutes=2):
        text = f"Your last action: {last[1]} - {'waiting for the engine' if last[2] == 'new' else last[3]}"
        (st.error if last[2] == "failed" else st.caption)(text)
