"""Statistics must agree with the trade log and with the portfolios."""
import pandas as pd
import pytest

from alphalab import ledger, stats
from alphalab.engine import HUMAN
from tests.crypto_fakes import CFG, utc
from tests.test_engine import Rig


def fill(side, qty, notional, fee, t, who="X"):
    return dict(participant=who, symbol="BTCUSDT", side=side, kind="market", qty=qty, notional=notional, fee=fee,
                filled_at=t, reason=f"{side} at {t}")


def test_closed_trades_match_oldest_buy_first_and_include_both_fees():
    t = stats.closed_trades(pd.DataFrame([fill("BUY", 1, 100, 1, "t1"), fill("BUY", 1, 200, 2, "t2"),
                                          fill("SELL", 1.5, 300, 3, "t3"), fill("SELL", 0.5, 50, 0.5, "t4")]))
    assert t["cost"].tolist() == pytest.approx([101 + 101, 101])       # 1 @101 + half of 202; then the other half
    assert t["pnl"].tolist() == pytest.approx([297 - 202, 49.5 - 101])
    assert t["opened_at"].tolist() == ["t1", "t2"]


def test_drawdown_counts_falls_below_the_starting_value():
    assert stats.max_drawdown(pd.Series([-1.0, 0.0])) == pytest.approx(-1.0)
    assert stats.max_drawdown(pd.Series([0.0, 10.0, -1.0])) == pytest.approx((0.99 / 1.10 - 1) * 100)


@pytest.fixture
def played():
    """One finished session: Human wins on ETH, loses on SOL, and everyone else trades by their rules."""
    rig = Rig()
    rig.start([HUMAN, "Hold BTC", "Equal-weight hold", "Random agents"], starting_cash={HUMAN: 5000.0})
    rig.quote_all("2026-12-24 10:00:00.300")
    rig.human("2026-12-24 10:01:00", symbol="ETHUSDT", side="BUY", amount_usdt=1000.0, stop_loss_pct=5.0)
    rig.human("2026-12-24 10:01:00", symbol="SOLUSDT", side="BUY", amount_usdt=500.0, stop_loss_pct=20.0)
    rig.quote_all("2026-12-24 10:01:00.300")
    rig.quote("ETHUSDT", 54.99, 55.0, "2026-12-24 10:20:00")
    rig.quote("SOLUSDT", 17.99, 18.0, "2026-12-24 10:20:00")
    for s in ("ETHUSDT", "SOLUSDT"):
        rig.human("2026-12-24 10:20:01", symbol=s, side="SELL", pct=100.0)
    rig.quote("ETHUSDT", 54.99, 55.0, "2026-12-24 10:20:01.200")
    rig.quote("SOLUSDT", 17.99, 18.0, "2026-12-24 10:20:01.200")
    rig.quote_all("2026-12-24 10:59:59.900")
    rig.tick("2026-12-24 11:00:00")
    return rig


def test_leaderboard_agrees_with_trade_log_and_portfolios(played):
    board = stats.leaderboard(played.conn, 1).set_index("name")
    fills = stats.load_fills(played.conn, 1)
    assert len(board) == 3 + CFG.baselines.random.count
    for name, r in board.iterrows():
        p = ledger.load_portfolio(played.conn, 1, name)
        cash, holdings, value = played.conn.execute(
            "SELECT cash, holdings, value FROM equity WHERE participant=? ORDER BY ts DESC LIMIT 1", (name,)).fetchone()
        assert value == pytest.approx(cash + holdings) and cash == pytest.approx(p.cash)
        assert r["value"] == value and r["pnl"] == pytest.approx(value - p.starting_cash)    # income = value - start
        assert r["fees"] == pytest.approx(p.fees) == pytest.approx(fills[fills.participant == name]["fee"].sum())
        assert r["trades"] == p.trades
    h = board.loc[HUMAN]
    assert (h["closed"], h["win_rate_pct"]) == (2, 50.0)
    trades = stats.closed_trades(fills)
    mine = trades[trades.participant == HUMAN]
    assert mine["pnl"].sum() == pytest.approx(h["pnl"])                 # everything sold: closed trades = all profit
    tax = 0.30 * mine[mine.pnl > 0]["pnl"].sum()                         # the SOL loss gives no reduction
    assert h["after_tax_pct"] == pytest.approx((h["pnl"] - tax) / 5000 * 100)
    assert h["return_pct"] == pytest.approx(h["pnl"] / 5000 * 100)       # ranking uses %, not USDT
    assert board["return_pct"].is_monotonic_decreasing
    assert board.loc["Hold BTC", "vs_btc_pct"] == 0
    luck = board[board.kind == "random"]["return_pct"]
    assert h["beats_random_pct"] == pytest.approx((luck < h["return_pct"]).mean() * 100)


def test_report_and_cross_session_table(played):
    bw = stats.best_and_worst(stats.closed_trades(stats.load_fills(played.conn, 1)))
    mine = bw[bw.participant == HUMAN].set_index("which")
    assert (mine.loc["best", "symbol"], mine.loc["worst", "symbol"]) == ("ETHUSDT", "SOLUSDT")
    table = stats.across_sessions(played.conn).set_index("name")
    assert set(table.index) == {HUMAN, "Hold BTC", "Equal-weight hold"}
    assert table.loc[HUMAN, "sessions"] == 1 and table.loc[HUMAN, "hours"] == pytest.approx(1.0)


def test_versions_are_never_mixed_across_sessions(played):
    played.e.cfg.baselines.mean_reversion.entry_z = -2.0
    for start, end, z in (("12:00", "12:30", -2.0), ("13:00", "13:30", -1.0)):
        played.e.cfg.baselines.mean_reversion.entry_z = z
        played.quote_all(f"2026-12-24 {start}:00")
        played.command("start_session", {"participants": ["Mean reversion"], "minutes": 30}, f"2026-12-24 {start}:01")
        played.quote_all(f"2026-12-24 {end}:01")
        played.tick(f"2026-12-24 {end}:02")
    table = stats.across_sessions(played.conn)
    assert table[table.name == "Mean reversion"][["version", "sessions"]].values.tolist() == [[1, 1], [2, 1]]


def test_session_with_no_trades_does_not_break_the_tables():
    rig = Rig()
    rig.start([HUMAN])
    board = stats.leaderboard(rig.conn, 1)
    assert board.loc[0, "return_pct"] == 0 and board.loc[0, "trades"] == 0
    assert stats.best_and_worst(stats.closed_trades(stats.load_fills(rig.conn, 1))).empty
