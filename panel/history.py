"""History: past sessions, the session report, comparisons, CSV export and the log of your actions."""
import json
from datetime import datetime

import pandas as pd
import streamlit as st

from alphalab import stats
from alphalab.engine import HUMAN
from alphalab.store import utc_now
from panel import common as c

st.title("History")
conn, db_path = c.db(), c.cfg().db_path
sessions = pd.read_sql_query(
    "SELECT s.id, s.started_at, s.ended_at, s.status, s.decision_minutes, s.settings, "
    "(SELECT COUNT(*) FROM participants p WHERE p.session_id = s.id) AS participants FROM sessions s ORDER BY s.id DESC", conn)
if sessions.empty:
    st.info("No sessions yet.")
else:
    def length(r) -> str:
        end = datetime.fromisoformat(r["ended_at"]) if pd.notna(r["ended_at"]) else utc_now()
        return c.duration(end - datetime.fromisoformat(r["started_at"]))

    table = pd.DataFrame({"Session": sessions["id"], "Started": sessions["started_at"].map(c.ist),
                          "Length": sessions.apply(length, axis=1), "Decides every (min)": sessions["decision_minutes"],
                          "Participants": sessions["participants"], "Status": sessions["status"]})
    st.dataframe(table, hide_index=True, width="stretch")

    # ---------- report of one session ----------
    st.header("Session report")
    sid = st.selectbox("Session", sessions["id"].tolist(), key="report_session")
    cur = conn.execute("SELECT * FROM sessions WHERE id=?", (sid,))
    session = dict(zip([d[0] for d in cur.description], cur.fetchone()))
    board, hidden = c.leaderboard(db_path, sid), c.agents_hidden(conn, session)
    c.luck_warning(session, board)
    c.show_board(board)
    names = board[board["kind"] != "random"]["name"].tolist()
    c.show_equity(c.returns(db_path, sid), names)
    if (board["kind"] == "random").any():
        luck = board[board["kind"] == "random"]["return_pct"]
        st.caption(f"Random agents: median {luck.median():+.2f}%, 5th to 95th percentile {luck.quantile(.05):+.2f}% to "
                   f"{luck.quantile(.95):+.2f}% (grey band)")

    fills = stats.load_fills(conn, sid)
    if hidden:
        st.info("Only your own trades are shown while you trade in this session.")
        fills = fills[fills["participant"] == HUMAN]
    st.subheader("Best and worst closed trades")
    bw = stats.best_and_worst(stats.closed_trades(fills[~fills["participant"].str.startswith("random-")]))
    if bw.empty:
        st.write("No closed trades.")
    else:
        for column in ("opened_at", "closed_at"):
            bw[column] = bw[column].map(c.ist)
        st.dataframe(bw, hide_index=True, width="stretch")
    st.download_button(f"Export trades to CSV ({len(fills)} rows)", fills.to_csv(index=False).encode("utf-8"),
                       f"alphalab_session_{sid}_trades.csv", "text/csv", key="export",
                       on_click=lambda: c.act("ui_export_csv", {"session_id": int(sid)}))
    with st.expander("Rules and settings of this session"):
        st.json(json.loads(session["settings"]))

    # ---------- comparisons ----------
    st.header("Compare")
    chosen = st.multiselect("Sessions", sessions["id"].tolist(), key="compare")
    if chosen:
        boards = pd.concat([c.leaderboard(db_path, s).assign(session=s) for s in chosen])
        boards = boards[boards["kind"] != "random"]
        st.dataframe(boards[["session", "name", "version", "return_pct", "vs_btc_pct", "max_drawdown_pct", "closed", "fees"]]
                     .sort_values(["name", "version", "session"]), hide_index=True, width="stretch")
    st.subheader("Finished sessions together, per version")
    st.dataframe(stats.across_sessions(conn), hide_index=True, width="stretch")
    st.caption("Versions are never mixed. The spread needs at least 2 sessions. Version 0 = Human (no versions).")

st.header("Log of your actions")
log = pd.read_sql_query("SELECT created_at, kind, payload, status, result FROM commands ORDER BY id DESC LIMIT 500", conn)
st.dataframe(log.assign(created_at=log["created_at"].map(c.ist)), hide_index=True, width="stretch")
