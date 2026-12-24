"""Results computed from the permanent trade log. Read-only: nothing here changes a portfolio.

A "closed trade" is one SELL (or stop-loss) matched to the earliest buys still open (first in, first out),
after the fees on both sides. Positions still open are in the return, but not in the win rate.
"""
from collections import defaultdict, deque
from datetime import datetime

import pandas as pd

HOLD_BTC, EQUAL_WEIGHT = "Hold BTC", "Equal-weight hold"
TAX_RATE = 0.30            # rough Indian crypto tax: 30% of each profitable sale, losses not deducted
MIN_CLOSED_TRADES = 30     # below this, win rates are mostly noise

TRADE_COLUMNS = ["participant", "symbol", "opened_at", "closed_at", "exit", "qty", "cost", "proceeds", "pnl",
                 "pnl_pct", "buy_reason", "sell_reason"]


def load_fills(conn, session_id: int) -> pd.DataFrame:
    """Every trade of a session with its reason and the exact quote used (also the CSV export)."""
    return pd.read_sql_query(
        "SELECT f.session_id, f.participant, v.version, f.filled_at, o.created_at AS ordered_at, f.symbol, f.side, "
        "o.kind, f.qty, f.price, f.notional, f.fee, f.slippage_cost, f.quote_bid, f.quote_ask, f.quote_received_at, "
        "f.fill_method, o.assisted, o.reason, f.order_id "
        "FROM fills f JOIN orders o ON o.id = f.order_id "
        "JOIN participants p ON p.session_id = f.session_id AND p.name = f.participant "
        "LEFT JOIN agent_versions v ON v.id = p.version_id "
        "WHERE f.session_id = ? ORDER BY f.filled_at, f.order_id", conn, params=(session_id,))


def closed_trades(fills: pd.DataFrame) -> pd.DataFrame:
    lots = defaultdict(deque)   # (participant, coin) -> open buys: [qty left, cost per coin incl. fee, time, reason]
    out = []
    for f in fills.itertuples():
        key = (f.participant, f.symbol)
        if f.side == "BUY":
            lots[key].append([f.qty, (f.notional + f.fee) / f.qty, f.filled_at, f.reason])
            continue
        left, cost, opened, why = f.qty, 0.0, None, None
        while left > 1e-12 and lots[key]:
            lot = lots[key][0]
            if opened is None:
                opened, why = lot[2], lot[3]
            used = min(left, lot[0])
            cost += used * lot[1]
            left -= used
            lot[0] -= used
            if lot[0] <= 1e-12:
                lots[key].popleft()
        proceeds = f.notional - f.fee
        out.append([f.participant, f.symbol, opened, f.filled_at, f.kind, f.qty, cost, proceeds, proceeds - cost,
                    (proceeds / cost - 1) * 100, why, f.reason])
    return pd.DataFrame(out, columns=TRADE_COLUMNS)


def equity_returns(conn, session_id: int) -> pd.DataFrame:
    """% return after fees: one row per recorded minute, one column per participant."""
    eq = pd.read_sql_query(
        "SELECT e.ts, e.participant, (e.value / p.starting_cash - 1) * 100 AS ret FROM equity e "
        "JOIN participants p ON p.session_id = e.session_id AND p.name = e.participant WHERE e.session_id = ?",
        conn, params=(session_id,))
    table = eq.pivot(index="ts", columns="participant", values="ret")
    table.index = pd.to_datetime(table.index, utc=True, format="ISO8601")
    return table


def max_drawdown(returns_pct: pd.Series) -> float:
    """Worst fall from a previous high, in % (0 or negative)."""
    value = 1 + returns_pct.dropna() / 100
    return float((value / value.cummax().clip(lower=1.0) - 1).min() * 100) if len(value) else 0.0


def leaderboard(conn, session_id: int) -> pd.DataFrame:
    """One row per participant, ranked by % return after fees. Everyone is valued at the same moment."""
    people = pd.read_sql_query(
        "SELECT p.name, p.kind, v.version, p.starting_cash AS start, p.status, p.stop_exempt, "
        "(SELECT value FROM equity e WHERE e.session_id = p.session_id AND e.participant = p.name "
        " ORDER BY ts DESC LIMIT 1) AS value "
        "FROM participants p LEFT JOIN agent_versions v ON v.id = p.version_id WHERE p.session_id = ?",
        conn, params=(session_id,)).set_index("name")
    fills, returns = load_fills(conn, session_id), equity_returns(conn, session_id)
    trades = closed_trades(fills)
    people["pnl"] = people["value"] - people["start"]
    people["return_pct"] = (people["value"] / people["start"] - 1) * 100
    people["fees"] = fills.groupby("participant")["fee"].sum()
    people["trades"] = fills.groupby("participant").size()
    people["max_drawdown_pct"] = returns.apply(max_drawdown)
    groups = trades.groupby("participant")
    people["closed"] = groups.size()
    people[["fees", "trades", "closed"]] = people[["fees", "trades", "closed"]].fillna(0)
    people = people.astype({"trades": int, "closed": int})
    people["win_rate_pct"] = groups["pnl"].apply(lambda s: (s > 0).mean() * 100)
    people["avg_win_pct"] = trades[trades["pnl"] > 0].groupby("participant")["pnl_pct"].mean()
    people["avg_loss_pct"] = trades[trades["pnl"] <= 0].groupby("participant")["pnl_pct"].mean()
    tax = trades[trades["pnl"] > 0].groupby("participant")["pnl"].sum() * TAX_RATE
    after_tax = people["value"] - tax.reindex(people.index).fillna(0)
    people["after_tax_pct"] = (after_tax / people["start"] - 1) * 100
    for column, name in (("vs_btc_pct", HOLD_BTC), ("vs_equal_pct", EQUAL_WEIGHT)):
        people[column] = people["return_pct"] - people["return_pct"].get(name, float("nan"))
    luck = people.loc[people["kind"] == "random", "return_pct"]
    people["beats_random_pct"] = people["return_pct"].map(lambda r: (luck < r).mean() * 100) if len(luck) else float("nan")
    return people.sort_values("return_pct", ascending=False).reset_index()


def across_sessions(conn) -> pd.DataFrame:
    """One row per participant AND version over all finished sessions. Versions are never mixed."""
    rows = []
    for sid, start, end in conn.execute("SELECT id, started_at, ended_at FROM sessions "
                                        "WHERE status='ended' AND uses_fake_llm=0").fetchall():
        board = leaderboard(conn, sid)
        board = board[board["kind"] != "random"]
        hours = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 3600
        rows.append(board.assign(hours=hours))
    if not rows:
        return pd.DataFrame()
    everything = pd.concat(rows)
    everything["version"] = everything["version"].fillna(0).astype(int)   # Human has no version
    return everything.groupby(["name", "version"]).agg(
        sessions=("return_pct", "size"), hours=("hours", "sum"), closed=("closed", "sum"),
        avg_return_pct=("return_pct", "mean"), std_return_pct=("return_pct", "std"),
        worst_drawdown_pct=("max_drawdown_pct", "min"), avg_vs_btc_pct=("vs_btc_pct", "mean")).reset_index()


def best_and_worst(trades: pd.DataFrame) -> pd.DataFrame:
    """Each participant's best and worst closed trade with the reasons, for the session report."""
    if trades.empty:
        return trades
    by = trades.groupby("participant")["pnl_pct"]
    best, worst = trades.loc[by.idxmax()].assign(which="best"), trades.loc[by.idxmin()].assign(which="worst")
    both = pd.concat([best, worst]).drop_duplicates(subset=TRADE_COLUMNS)   # only one trade: show it once
    return both.sort_values(["participant", "which"])[["participant", "which"] + TRADE_COLUMNS[1:]]
