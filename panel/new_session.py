"""New session: choose who, how long, how much; review; start."""
import streamlit as st

from alphalab.engine import HUMAN, RANDOM_GROUP
from alphalab.agents import baseline_agents
from panel import common as c

conn, cfg = c.db(), c.cfg()
LENGTHS = {"1 hour": 60, "6 hours": 360, "24 hours": 1440, "Until I stop it": None}
default = float(cfg.session.starting_cash)

st.title("New session")
running, status = c.running_session(conn), c.engine_status(conn)
if running:
    st.info(f"Session #{running['id']} is still running. End it on the Overview page before starting a new one.")
    st.stop()

# LLM agents A-D are added here in the next build step; they will be able to have their own amount too.
own_amount = [HUMAN]
st.subheader("Who takes part")
who = [n for n in [HUMAN] + [a.name for a in baseline_agents(cfg)] if st.checkbox(n, value=True, key=f"who_{n}")]
if st.checkbox(f"{RANDOM_GROUP} ({cfg.baselines.random.count}, to show what luck alone gives)", value=True, key="who_random"):
    who.append(RANDOM_GROUP)

st.subheader("Time")
length = st.radio("Session length", list(LENGTHS), horizontal=True, key="length")
every = st.number_input("Agents decide every (minutes)", 1, 60, cfg.session.decision_minutes, key="every")

st.subheader("Starting money")
amounts = {}
for n in [n for n in own_amount if n in who]:
    amounts[n] = st.number_input(f"{n} (USDT)", 100.0, 10_000_000.0, default, step=500.0, key=f"cash_{n}")
st.caption(f"Baselines and random agents always start with {default:,.0f} USDT.")
differs = any(a != default for a in amounts.values())
if differs:
    st.warning("Starting amounts differ. Participants are ranked by % return only; USDT profits can't be compared.")


@st.dialog("Start this session?")
def confirm():
    st.markdown(f"- **Who:** {', '.join(who)}\n- **Length:** {length}\n- **Agents decide every:** {every} minutes\n"
                f"- **Money:** {', '.join(f'{n} {a:,.0f}' for n, a in amounts.items()) or 'default'}"
                f" (everyone else {default:,.0f} USDT)\n"
                f"- **Costs:** {cfg.fees.taker_rate:.3%} fee per trade, {cfg.slippage_bps:g} bps slippage\n"
                f"- **Limits:** {cfg.risk.max_position_pct:g}% per coin, no new buys after a "
                f"{cfg.risk.max_daily_loss_pct:g}% daily loss")
    st.write("Starting money is locked once the session begins: no deposits or withdrawals.")
    if st.button("Confirm and start", type="primary", key="confirm_start"):
        c.act("start_session", {"participants": who, "minutes": LENGTHS[length], "decision_minutes": int(every),
                                "starting_cash": amounts})
        st.switch_page("overview.py")


if not who:
    st.error("Choose at least one participant.")
if st.button("Review", type="primary", disabled=not who or not status["alive"], key="review"):
    confirm()
if not status["alive"]:
    st.caption("The engine has to be running before you can start a session.")
