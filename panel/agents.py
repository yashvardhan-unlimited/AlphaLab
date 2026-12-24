"""Agents: one participant's portfolio, statistics, every decision with its reason, and controls."""
import json

import pandas as pd
import streamlit as st

from alphalab import stats
from alphalab.engine import HUMAN
from panel import common as c

st.title("Agents")
conn = c.db()
session = c.latest_session(conn)
if session is None:
    st.info("No sessions yet.")
    st.stop()
people = c.participants(conn, session["id"])
names = [n for n in people.index if n != HUMAN]
if not names:
    st.info("Only Human is in this session.")
    st.stop()
name = st.selectbox("Agent", names, key="agent", format_func=lambda n: f"{n} v{int(people.loc[n, 'version'])}")
running = session["status"] == "running"
st.caption(f"Session #{session['id']} ({session['status']})")


@st.dialog("Close all positions and stop?")
def confirm_close(who: str):
    st.write(f"This sells everything {who} holds at the current bid and stops it for the rest of the session. "
             "A stopped agent can't be resumed.")
    if st.button("Yes, close and stop", type="primary", key="confirm_close"):
        c.act("close_and_stop", {"participant": who})
        st.rerun()


@st.fragment(run_every=3)
def summary(who: str) -> None:
    conn = c.db()
    session = c.latest_session(conn)
    a, p = c.account(conn, session, who, c.engine_status(conn)), c.participants(conn, session["id"]).loc[who]
    r = c.leaderboard(c.cfg().db_path, session["id"]).set_index("name").loc[who]
    shown = lambda x: f"{x:+.2f}%" if pd.notna(x) else "-"
    for column, (label, text) in zip(st.columns(4), [
            ("Status", p["status"] if session["status"] == "running" else "finished"), ("Value", c.money(a["value"])),
            ("Profit/loss", c.money(a["pnl"], sign=True)), ("Fees", c.money(a["fees"]))]):
        column.metric(label, text, f"{a['return_pct']:+.2f}%" if label == "Profit/loss" else None)
    for column, (label, text) in zip(st.columns(4), [
            ("Closed trades", int(r["closed"])),
            ("Win rate", f"{r['win_rate_pct']:.0f}%" if pd.notna(r["win_rate_pct"]) else "-"),
            ("Average win", shown(r["avg_win_pct"])), ("Average loss", shown(r["avg_loss_pct"]))]):
        column.metric(label, text)
    if r["closed"] < stats.MIN_CLOSED_TRADES:
        st.caption(f"Fewer than {stats.MIN_CLOSED_TRADES} closed trades: too few to judge the win rate.")
    c.inr_note()


summary(name)

if running and people.loc[name, "status"] != "stopped":
    first, second, third = st.columns(3)
    if first.button("Pause", key="pause", width="stretch", disabled=people.loc[name, "status"] == "paused"):
        c.act("pause", {"participant": name})
    if second.button("Resume", key="resume", width="stretch"):
        c.act("resume", {"participant": name})
    if third.button("Close all positions and stop", key="close", width="stretch"):
        confirm_close(name)
    st.caption("A paused agent opens no new trades, but its stop-losses keep working.")


def details(who: str) -> None:
    conn = c.db()
    sid = session["id"]
    status = c.engine_status(conn)
    a = c.account(conn, session, who, status)
    st.subheader("Positions")
    if a["qty"]:
        stops = dict(conn.execute("SELECT symbol, stop_price FROM stops WHERE session_id=? AND participant=?", (sid, who)))
        st.dataframe(pd.DataFrame([{"Coin": s, "Quantity": q, "Stop-loss at": stops.get(s)} for s, q in a["qty"].items()]),
                     hide_index=True)
    else:
        st.write("None.")
    st.markdown(f"Cash {c.money(a['cash'])}, holdings {c.money(a['holdings'])}")

    st.subheader("Every decision")
    log = pd.read_sql_query(
        "SELECT d.cycle_at, d.finished_at, d.reason AS decision_reason, o.side, o.symbol, o.status, o.reason, "
        "o.status_reason, f.price, f.qty, f.fee FROM decisions d LEFT JOIN orders o ON o.decision_id = d.id "
        "LEFT JOIN fills f ON f.order_id = o.id WHERE d.session_id=? AND d.participant=? ORDER BY d.id DESC, o.id",
        conn, params=(sid, who))
    log["side"] = log["side"].fillna("HOLD")
    log["reason"] = log["reason"].fillna(log["decision_reason"])
    for column in ("cycle_at", "finished_at"):
        log[column] = log[column].map(c.ist)
    st.dataframe(log.drop(columns="decision_reason"), hide_index=True, width="stretch")
    st.subheader("All trades, including stop-losses")
    fills = stats.load_fills(conn, sid)
    fills = fills[fills["participant"] == who][["filled_at", "side", "symbol", "kind", "qty", "price", "fee", "reason"]]
    st.dataframe(fills.assign(filled_at=fills["filled_at"].map(c.ist)).iloc[::-1], hide_index=True, width="stretch")


if c.agents_hidden(conn, session):
    st.info("Positions and decisions are hidden while you trade, so they don't influence you.")
    if st.button("Reveal (marks your later trades this session as assisted)", key="reveal"):
        c.act("ui_reveal_agents", {"participant": name})
        st.rerun()
else:
    details(name)

st.subheader("Settings of this version")
st.json(json.loads(people.loc[name, "settings"]))
st.caption(f"Code version {people.loc[name, 'git_commit']}. To change settings: end the session, edit config.yaml and "
           "restart the engine. The next session then uses a new version, and old versions stay unchanged.")
