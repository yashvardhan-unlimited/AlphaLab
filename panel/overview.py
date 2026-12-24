"""Overview: health, live prices, one card per participant, equity chart, leaderboard."""
import pandas as pd
import streamlit as st

from panel import common as c


@st.dialog("End this session now?")
def confirm_stop():
    st.write("Waiting orders are cancelled and open positions are valued at the current bid minus the fee. "
             "A finished session cannot be continued.")
    if st.button("Yes, end the session", type="primary"):
        c.act("stop_session")
        st.rerun()


@st.fragment(run_every=2)
def live() -> None:
    conn, cfg = c.db(), c.cfg()
    status, session = c.engine_status(conn), c.latest_session(conn)

    problems = [f"{s.removesuffix('USDT')}: {b}" for s, b in status["blockers"].items() if b]
    ok = status["alive"] and not problems and status["quotes"]
    age = f"last update {status['age']:.0f}s ago" if status["age"] is not None else "never started"
    clock = f"{status['clock_offset_ms']:+.0f} ms" if status["clock_offset_ms"] is not None else "unknown"
    st.markdown(f"**Data:** {'live' if ok else 'NOT live, no trading'}  |  **Engine:** "
                f"{'running' if status['alive'] else status['state'] if status['state'] != 'running' else 'not responding'}"
                f" ({age})  |  **Clock vs exchange:** {clock}  |  **LLM:** not used yet")
    if problems and status["alive"]:
        st.warning("No trading on these coins: " + "; ".join(problems))

    for column, s in zip(st.columns(len(cfg.symbols)), cfg.symbols):
        q = status["quotes"].get(s)
        column.metric(s.removesuffix("USDT") + " (bid, USDT)", f"{q['bid']:,.10g}" if q else "-")
    c.inr_note()

    if session is None:
        st.info("No sessions yet. Start one on the New session page.")
        return
    running = session["status"] == "running"
    st.subheader(f"Session #{session['id']}" + ("" if running else f" (finished {c.ist(session['ended_at'])})"))
    people = c.participants(conn, session["id"])
    hidden = c.agents_hidden(conn, session)
    cards = [n for n in people.index if people.loc[n, "kind"] != "random"]
    for row in [cards[i:i + 4] for i in range(0, len(cards), 4)]:
        for column, name in zip(st.columns(4), row):
            p, a = people.loc[name], c.account(conn, session, name, status)
            with column.container(border=True):
                version = f" v{int(p['version'])}" if pd.notna(p["version"]) else ""
                st.metric(f"**{name}{version}** - {p['status'] if running else 'finished'}", c.money(a["value"]),
                          f"{a['return_pct']:+.2f}%")
                positions = "hidden" if hidden and name != c.HUMAN else str(len(a["qty"]))
                st.markdown(f"Start {c.money(a['start'])}  \nProfit/loss {c.money(a['pnl'], sign=True)}  \n"
                            f"Today {c.money(a['today'], sign=True)}  \nFees {c.money(a['fees'])}  \n"
                            f"Open positions: {positions}" + ("  \nStop-loss: exempt" if p["stop_exempt"] else ""))
                if running and not a["live"]:
                    st.caption("Last recorded value (no live prices)")
    st.caption("\"Today\" starts at 00:00 UTC (05:30 IST), when the daily loss limit resets.")


@st.fragment(run_every=15)
def results() -> None:
    conn = c.db()
    session = c.latest_session(conn)
    if session is None:
        return
    board, table = c.leaderboard(c.cfg().db_path, session["id"]), c.returns(c.cfg().db_path, session["id"])
    names = [n for n in c.participants(conn, session["id"]).query("kind != 'random'").index]
    st.subheader("Return since the start")
    c.show_equity(table, names)
    n = int((board["kind"] == "random").sum())
    if n:
        st.caption(f"Grey band: the middle 90% of {n} random agents (5th to 95th percentile). A line inside the band "
                   "is no better than luck.")
    st.subheader("Leaderboard")
    st.caption(f"Values recorded at {c.fmt_ist(table.index[-1])}")
    c.show_board(board)
    c.luck_warning(session, board)


live()
results()
if c.running_session(c.db()) and st.button("End session now"):
    confirm_stop()
