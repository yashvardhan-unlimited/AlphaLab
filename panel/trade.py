"""Trade: Human's own orders. Same engine, fees and limits as the agents."""
from datetime import timedelta

import altair as alt
import pandas as pd
import streamlit as st

from alphalab import ledger, store
from alphalab.engine import HUMAN
from alphalab.execution import Costs, buy_calc, liquidation_value, sell_calc
from alphalab.features import add_features
from alphalab.risk import OrderRequest, RiskContext, check_order
from alphalab.store import utc_now
from panel import common as c

cfg = c.cfg()
INDICATORS = {"RSI (14)": "rsi_14", "Z-score (20)": "zscore_20", "ATR (14)": "atr_14",
              "Distance from VWAP": "vwap_dev", "Relative volume": "rel_volume"}


def candle_charts(symbol: str, interval: str, indicator: str) -> list[alt.Chart]:
    """Price, volume and indicator, one above the other. Equal axis widths keep their times lined up."""
    span = timedelta(hours=2) if interval == "1m" else timedelta(hours=10)
    warmup = timedelta(days=11)   # relative volume compares with the same time on the previous 10 days
    bars = store.load_bars(c.db(), symbol, interval, start=utc_now() - span - warmup)
    if bars.empty:
        return []
    df = add_features(bars, interval)
    df = df[df.index >= utc_now() - span]
    if df.empty:
        return []
    df = df.set_axis(c.naive_ist(df.index).rename("time"), axis=0).reset_index()
    df["move"] = (df["close"] >= df["open"]).map({True: "up", False: "down"})
    x = alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M"))
    side = alt.Axis(minExtent=60, maxExtent=60)
    colour = alt.Color("move:N", title=None, legend=alt.Legend(orient="top"),
                       scale=alt.Scale(domain=["up", "down"], range=["#257de0", "#f47230"]))
    tip = [alt.Tooltip("time:T", title="Bar start (IST)", format="%d %b %H:%M")] + [
        alt.Tooltip(f"{k}:Q", title=k, format=",.10~g") for k in ("open", "high", "low", "close", "volume")]
    base = alt.Chart(df).encode(x=x, color=colour, tooltip=tip)
    price = (base.mark_rule().encode(y=alt.Y("low:Q", title="Price (USDT)", axis=side, scale=alt.Scale(zero=False)), y2="high:Q")
             + base.mark_bar(size=4).encode(y="open:Q", y2="close:Q")).properties(height=260)
    volume = base.mark_bar(size=4).encode(y=alt.Y("volume:Q", title="Volume", axis=side),
                                             color=colour.legend(None)).properties(height=110)
    column = INDICATORS[indicator]
    line = alt.Chart(df).mark_line(strokeWidth=2, color=c.GREY).encode(
        x=x.title("Time (IST)"), y=alt.Y(f"{column}:Q", title=indicator, axis=side, scale=alt.Scale(zero=False)),
        tooltip=[tip[0], alt.Tooltip(f"{column}:Q", title=indicator, format=".4~g")]).properties(height=140)
    return [price, volume, line]


def preview(conn, session: dict, status: dict, o: dict) -> tuple[str | None, str]:
    """(problem or None, text). Uses the engine's own cost and risk functions; the engine checks again."""
    p, people = ledger.load_portfolio(conn, session["id"], HUMAN), c.participants(conn, session["id"])
    bids = {s: q["bid"] for s, q in status["quotes"].items()}
    q, costs = status["quotes"].get(o["symbol"]), Costs(cfg.fees.taker_rate, cfg.slippage_bps)
    if q is None or not set(p.qty) <= set(bids):
        return "no live price yet", ""
    value = liquidation_value(p.cash, p.qty, bids, costs.fee_rate)
    step, minimum = conn.execute("SELECT step_size, min_notional FROM symbol_rules WHERE symbol=?",
                                 (o["symbol"],)).fetchone()
    slip = costs.slippage_bps / 10_000
    if o["side"] == "BUY":
        spend = o.get("amount_usdt") or value * o["pct"] / 100
        req = OrderRequest("BUY", o["symbol"], o["kind"], spend, 0.0, o["stop_loss_pct"])
        ask = o["limit_price"] / (1 + slip) if o["kind"] == "limit" else q["ask"]
        calc = buy_calc(ask, spend, costs, step, minimum)
    else:
        qty = o.get("qty") or p.qty.get(o["symbol"], 0.0) * o["pct"] / 100
        req = OrderRequest("SELL", o["symbol"], o["kind"], 0.0, qty)
        calc = sell_calc(o["limit_price"] / (1 - slip) if o["kind"] == "limit" else q["bid"], qty, costs, step)
    today = ledger.first_value_today(conn, session["id"], HUMAN, utc_now())
    ctx = RiskContext(p.cash, dict(p.qty), bids, value, today if today is not None else value,
                      participant_status=people.loc[HUMAN, "status"], session_paused=bool(session["paused"]))
    problem = check_order(req, ctx, cfg.risk) or (calc if isinstance(calc, str) else None)
    if isinstance(calc, str):
        return problem, ""
    total = calc.notional + calc.fee if o["side"] == "BUY" else calc.notional - calc.fee
    return problem, (f"About **{calc.qty:.8g} {o['symbol'].removesuffix('USDT')}** at {calc.price:,.8g} (slippage included), "
                     f"fee {calc.fee:.2f}, {'total cost' if o['side'] == 'BUY' else 'you receive'} **{total:,.2f} USDT**")


@st.fragment(run_every=1)
def price_line(symbol: str) -> None:
    status = c.engine_status(c.db())
    q = status["quotes"].get(symbol)
    if q is None:
        st.warning("No price for this coin yet.")
        return
    fresh = status["alive"] and not status["blockers"].get(symbol)
    st.markdown(f"Bid **{q['bid']:,.10g}** / Ask **{q['ask']:,.10g}** - received {c.ist(q['received_at'])} - "
                + ("**live**" if fresh else ":red[**NOT live: orders will not fill**]"))


@st.fragment(run_every=2)
def preview_box(session_id: int, order: dict) -> None:
    conn = c.db()
    session, status = c.running_session(conn), c.engine_status(conn)
    if session is None or session["id"] != session_id:
        st.info("This session has ended.")
        return
    problem, text = preview(conn, session, status, order)
    if text:
        st.markdown(text)
    if problem:
        st.error(f"Would be refused: {problem}")
    else:
        st.success("Risk check OK")


@st.fragment(run_every=2)
def my_account(session_id: int) -> None:
    conn = c.db()
    session, status = c.latest_session(conn), c.engine_status(conn)
    if session["id"] != session_id:
        return
    a = c.account(conn, session, HUMAN, status)
    for column, (label, text) in zip(st.columns(4), [
            ("Cash", c.money(a["cash"])), ("Holdings", c.money(a["holdings"])), ("Total value", c.money(a["value"])),
            ("Profit/loss", c.money(a["pnl"], sign=True))]):
        column.metric(label, text, f"{a['return_pct']:+.2f}%" if label == "Profit/loss" else None)
    c.inr_note()
    stops = dict(conn.execute("SELECT symbol, stop_price FROM stops WHERE session_id=? AND participant=?", (session_id, HUMAN)))
    if a["qty"]:
        bids = {s: q["bid"] for s, q in status["quotes"].items()}
        st.dataframe(pd.DataFrame([{"Coin": s, "Quantity": q, "Bid": bids.get(s), "Value (USDT)": q * bids[s] if s in bids else None,
                                    "Stop-loss at": stops.get(s)} for s, q in a["qty"].items()]), hide_index=True)
    waiting = conn.execute("SELECT id, side, symbol, kind, limit_price, spend_usdt, qty FROM orders WHERE session_id=? "
                           "AND participant=? AND status='pending' ORDER BY id", (session_id, HUMAN)).fetchall()
    st.markdown("**Waiting orders**" if waiting else "No waiting orders.")
    for oid, side, symbol, kind, limit, spend, qty in waiting:
        left, right = st.columns([5, 1], vertical_alignment="center")
        size = f"{spend:,.2f} USDT" if spend else f"{qty:.8g}"
        left.write(f"#{oid} {side} {symbol} {size}, {kind}" + (f" at {limit:,.8g}" if limit else ""))
        if right.button("Cancel", key=f"cancel_{oid}"):
            c.act("cancel_order", {"order_id": oid})
    st.markdown("**My orders this session**")
    history = pd.read_sql_query(
        "SELECT o.id, o.created_at, o.side, o.symbol, o.kind, o.status, f.price, f.qty, f.notional, f.fee, o.reason, "
        "o.status_reason, o.assisted FROM orders o LEFT JOIN fills f ON f.order_id = o.id "
        "WHERE o.session_id=? AND o.participant=? ORDER BY o.id DESC", conn, params=(session_id, HUMAN))
    history["created_at"] = history["created_at"].map(c.ist)
    history["assisted"] = history["assisted"].map({1: "assisted", 0: ""})
    st.dataframe(history, hide_index=True, width="stretch")


def order_form(session: dict) -> None:
    st.subheader("New order")
    left, right = st.columns(2)
    side = left.radio("Side", ["BUY", "SELL"], horizontal=True, key="side")
    kind = left.radio("Type", ["market", "limit"], horizontal=True, key="kind")
    quote = c.engine_status(c.db())["quotes"].get(symbol)
    order = {"symbol": symbol, "side": side, "kind": kind, "stop_loss_pct": None, "limit_price": None}
    if kind == "limit":
        order["limit_price"] = left.number_input("Limit price (USDT)", min_value=0.0, format="%.6f", key=f"limit_{symbol}",
                                                 value=float(quote["bid"]) if quote else 0.0)
    ways = {"BUY": {"USDT, fee included": "amount_usdt", "% of my portfolio": "pct"},
            "SELL": {"% of what I hold": "pct", "Quantity": "qty"}}[side]
    way = right.radio("Size in", list(ways), horizontal=True, key=f"way_{side}")
    field = ways[way]
    order[field] = right.number_input(
        way, min_value=0.0, max_value=100.0 if field == "pct" else None, key=f"size_{side}_{field}",
        value={"amount_usdt": 500.0, "pct": 100.0 if side == "SELL" else 5.0, "qty": 0.0}[field],
        format="%.8f" if field == "qty" else "%.2f")
    if side == "BUY":
        order["stop_loss_pct"] = right.number_input("Stop-loss (% below the buy price, required)", cfg.risk.stop_loss_min_pct,
                                                    cfg.risk.stop_loss_max_pct, 3.0, step=0.5, key="stop")
        right.caption("A new buy of a coin you already hold replaces its old stop-loss.")
    reason = st.text_input("Reason (required)", key="reason", max_chars=300)
    complete = order[field] > 0 and (kind == "market" or order["limit_price"] > 0)
    if complete:
        preview_box(session["id"], order)
    else:
        st.info("Enter a size" + (" and a limit price." if kind == "limit" else "."))
    alive = c.engine_status(c.db())["alive"]
    if st.button("Place order", type="primary", key="place", disabled=not (complete and alive and len(reason.strip()) >= 3)):
        c.act("human_order", {**{k: v for k, v in order.items() if v is not None}, "reason": reason.strip()})
        st.toast("Order sent. The result appears under My orders.")
    st.caption("A market order fills at the first live price that arrives after your click.")


st.title("Trade")
symbol = st.selectbox("Coin", cfg.symbols, key="symbol")
price_line(symbol)
a, b = st.columns(2)
interval = a.radio("Bars", ["1m", "5m"], horizontal=True, key="interval")
indicator = b.selectbox("Indicator", list(INDICATORS), key="indicator")


@st.fragment(run_every=15)
def chart(symbol: str, interval: str, indicator: str) -> None:
    drawn = candle_charts(symbol, interval, indicator)
    if not drawn:
        st.info("No recent bars stored. They appear once the engine is running.")
    else:
        for part in drawn:
            st.altair_chart(part, width="stretch")
        st.caption("Finished bars only. Blue = closed up, orange = closed down.")


chart(symbol, interval, indicator)

connection = c.db()
current = c.latest_session(connection)
if current is None or HUMAN not in c.participants(connection, current["id"]).index:
    st.info("You are not in the current session. Start a session that includes Human to trade.")
else:
    if current["status"] == "running":
        order_form(current)
    else:
        st.info(f"Session #{current['id']} has finished. Start a new one to trade.")
    st.subheader("My account")
    my_account(current["id"])
