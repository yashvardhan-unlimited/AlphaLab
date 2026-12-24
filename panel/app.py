"""AlphaLab control panel (PAPER TRADING ONLY). Shows the database and sends commands to the engine.

It never changes a portfolio itself: closing or refreshing the browser has no effect on trading.
Run:  .venv\\Scripts\\python -m streamlit run panel/app.py      then open http://127.0.0.1:8501
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so `alphalab` and `panel` can be imported
from panel import common

st.set_page_config(page_title="AlphaLab - paper trading", layout="wide")
page = st.navigation([
    st.Page("overview.py", title="Overview", default=True),
    st.Page("new_session.py", title="New session"),
    st.Page("trade.py", title="Trade"),
    st.Page("agents.py", title="Agents"),
    st.Page("history.py", title="History"),
])
st.sidebar.toggle("Also show INR", key="show_inr")
common.header()
page.run()
