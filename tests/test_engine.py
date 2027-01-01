"""Engine tests: whole sessions against a fake exchange and a fake clock. No network."""
import threading
import time
from datetime import timedelta

import pytest

from alphalab import ledger, store
from alphalab.agents import Agent, Decision, Proposal
from alphalab.engine import HUMAN, Engine
from alphalab.execution import Costs, buy_calc
from alphalab.llm import LLMError
from tests.crypto_fakes import CFG, FakeExchange, utc, ws_quote

PRICES = {"BTCUSDT": 100.0, "ETHUSDT": 50.0, "SOLUSDT": 20.0, "BNBUSDT": 10.0, "XRPUSDT": 2.0}
COSTS = Costs(CFG.fees.taker_rate, CFG.slippage_bps)
STEP = 0.00001


class Clock:
    def __init__(self, t):
        self.t = utc(t)

    def __call__(self):
        return self.t


class Rig:
    """A test bench: one in-memory database, one engine, a controllable clock and quote feed."""

    def __init__(self, confirmed=True):
        self.conn = store.connect(":memory:")
        self.cfg = CFG.model_copy(deep=True)
        self.cfg.fees.confirmed_by_user = confirmed
        store.save_symbol_rules(self.conn, {s: {"tick_size": 0.0001, "step_size": STEP, "min_notional": 5.0}
                                            for s in self.cfg.symbols}, utc("2026-12-24 09:00"))
        self.clock = Clock("2026-12-24 10:00:00")
        self.uid = 0
        self.e = self.new_engine()

    def new_engine(self) -> Engine:
        e = Engine(self.cfg, self.conn, FakeExchange(), connect=lambda *a, **k: None, clock=self.clock)
        e.connected, e.clock_offset_ms = True, 0.0
        return e

    def quote(self, symbol, bid, ask, t):
        self.uid += 1
        self.e.handle(ws_quote(symbol, str(bid), str(ask), self.uid), utc(t))

    def quote_all(self, t, move=1.0):
        for s, p in PRICES.items():
            self.quote(s, round(p * move - 0.01, 4), round(p * move, 4), t)

    def tick(self, t):
        self.clock.t = utc(t)
        self.e.tick(self.clock.t)

    def command(self, kind, payload, t, tick_at=None):
        cid = ledger.add_command(self.conn, kind, payload, created_at=utc(t))
        self.tick(tick_at or t)
        return self.conn.execute("SELECT status, result FROM commands WHERE id=?", (cid,)).fetchone()

    def start(self, participants, minutes=60, **kw):
        self.quote_all("2026-12-24 09:59:59.500")
        return self.command("start_session", {"participants": participants, "minutes": minutes, **kw},
                            "2026-12-24 10:00:00")

    def human(self, t, tick_at=None, **order):
        return self.command("human_order", {"reason": "test order", **order}, t, tick_at)

    def fills(self, who):
        cur = self.conn.execute("SELECT f.*, o.kind FROM fills f JOIN orders o ON o.id = f.order_id "
                                "WHERE f.participant=? ORDER BY f.filled_at", (who,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def orders(self, who):
        return self.conn.execute("SELECT kind, side, status, status_reason FROM orders WHERE participant=? ORDER BY id",
                                 (who,)).fetchall()


@pytest.fixture
def rig():
    return Rig()


def test_session_refuses_to_start_until_fee_is_confirmed():
    r = Rig(confirmed=False)
    status, result = r.start([HUMAN])
    assert status == "failed" and "fee rate not confirmed" in result


def test_hold_btc_fills_at_first_quote_after_decision_and_books_add_up(rig):
    assert rig.start([HUMAN, "Hold BTC"])[0] == "done"
    rig.quote("BTCUSDT", 99.99, 100.0, "2026-12-24 10:00:00")          # same instant as the decision: not used
    assert rig.fills("Hold BTC") == []
    rig.quote("BTCUSDT", 99.99, 100.0, "2026-12-24 10:00:00.250")      # first quote AFTER -> fill
    [f] = rig.fills("Hold BTC")
    expect = buy_calc(100.0, 10_000.0, COSTS, STEP, 5.0)
    assert (f["price"], f["qty"], f["fee"]) == pytest.approx((expect.price, expect.qty, expect.fee))
    assert (f["quote_ask"], f["quote_bid"], f["quote_received_at"]) == (100.0, 99.99, "2026-12-24T10:00:00.250+00:00")
    assert "first quote received after order time" in f["fill_method"]

    # value = cash + holdings, and profit = value - starting money
    rig.quote_all("2026-12-24 10:00:59.900")
    rig.tick("2026-12-24 10:01:00")
    cash, holdings, value = rig.conn.execute(
        "SELECT cash, holdings, value FROM equity WHERE participant='Hold BTC' ORDER BY ts DESC LIMIT 1").fetchone()
    assert value == pytest.approx(cash + holdings)
    assert holdings == pytest.approx(expect.qty * 99.99 * (1 - COSTS.fee_rate))        # at the bid, minus the fee
    assert cash == pytest.approx(10_000 - expect.notional - expect.fee)
    p = rig.e.portfolios["Hold BTC"]
    rebuilt = ledger.load_portfolio(rig.conn, 1, "Hold BTC")                             # from fills alone
    assert (rebuilt.cash, rebuilt.qty) == (pytest.approx(p.cash), p.qty)
    summary = {r["name"]: r for r in ledger.session_summary(rig.conn, 1)}["Hold BTC"]
    assert summary["value"] - summary["start"] == pytest.approx(value - 10_000)
    assert summary["return_pct"] == pytest.approx((value / 10_000 - 1) * 100)


def test_human_and_agent_identical_orders_at_same_time_get_identical_fills(rig):
    rig.start([HUMAN, "Mean reversion"])
    t = "2026-12-24 10:02:00"
    rig.e.create_order("Mean reversion", "BUY", "ETHUSDT", "market", utc(t), "same order",
                       spend_usdt=1000.0, stop_loss_pct=3.0)
    rig.quote("ETHUSDT", 49.99, 50.0, "2026-12-24 10:02:00.300")
    # Human clicked at 10:02:00; the engine only reads the command at 10:02:00.500 - it must still
    # use the first quote after the CLICK (10:02:00.300), not a later one.
    rig.human(t, tick_at="2026-12-24 10:02:00.500", symbol="ETHUSDT", side="BUY", amount_usdt=1000.0, stop_loss_pct=3.0)
    [a], [h] = rig.fills("Mean reversion"), rig.fills(HUMAN)
    for k in ("price", "qty", "notional", "fee", "slippage_cost", "quote_update_id", "quote_received_at"):
        assert a[k] == h[k], k


def test_market_order_without_fresh_quote_is_cancelled(rig):
    rig.start([HUMAN])
    rig.human("2026-12-24 10:02:00", symbol="ETHUSDT", side="BUY", amount_usdt=500.0, stop_loss_pct=3.0)
    rig.tick("2026-12-24 10:02:11")
    assert rig.orders(HUMAN)[-1][2:] == ("cancelled", "no fresh quote within 10s")


def test_limit_order_waits_for_its_price_and_can_be_cancelled(rig):
    rig.start([HUMAN])
    rig.human("2026-12-24 10:02:00", symbol="ETHUSDT", side="BUY", kind="limit", limit_price=49.5,
              amount_usdt=500.0, stop_loss_pct=3.0)
    rig.quote("ETHUSDT", 49.99, 50.0, "2026-12-24 10:02:01")
    rig.tick("2026-12-24 10:02:30")                                      # limit orders do not expire
    assert rig.orders(HUMAN)[-1][2] == "pending"
    rig.quote("ETHUSDT", 49.39, 49.4, "2026-12-24 10:02:40")            # 49.4 x 1.0002 = 49.41 <= 49.5
    assert rig.fills(HUMAN)[-1]["price"] == pytest.approx(49.4 * 1.0002)
    rig.human("2026-12-24 10:03:00", symbol="ETHUSDT", side="BUY", kind="limit", limit_price=40.0,
              amount_usdt=500.0, stop_loss_pct=3.0)
    oid = rig.conn.execute("SELECT MAX(id) FROM orders").fetchone()[0]
    assert rig.command("cancel_order", {"order_id": oid}, "2026-12-24 10:03:05")[0] == "done"
    assert rig.orders(HUMAN)[-1][2:] == ("cancelled", "cancelled by you")


def test_stop_loss_fills_at_real_bid_even_while_everything_is_paused(rig):
    rig.start([HUMAN])
    rig.human("2026-12-24 10:02:00", symbol="BTCUSDT", side="BUY", amount_usdt=2000.0, stop_loss_pct=3.0)
    rig.quote("BTCUSDT", 99.99, 100.0, "2026-12-24 10:02:00.300")
    stop = rig.fills(HUMAN)[0]["price"] * 0.97
    assert rig.command("pause_all", {}, "2026-12-24 10:02:10")[0] == "done"
    status, result = rig.human("2026-12-24 10:02:20", symbol="ETHUSDT", side="BUY", amount_usdt=100.0, stop_loss_pct=3.0)
    assert "paused" in result                                            # no new trades while paused
    rig.quote("BTCUSDT", 97.0, 97.01, "2026-12-24 10:02:30")             # bid below the stop -> stop order
    rig.quote("BTCUSDT", 96.5, 96.51, "2026-12-24 10:02:30.400")         # fills on the NEXT quote
    f = rig.fills(HUMAN)[-1]
    assert f["kind"] == "stop" and f["side"] == "SELL"
    assert f["price"] == pytest.approx(96.5 * (1 - 0.0002)) and f["price"] < stop  # real bid, not the stop price
    assert rig.e.portfolios[HUMAN].qty == {}


def test_pause_all_holds_pending_limit_orders_until_resume(rig):
    rig.start([HUMAN])
    rig.human("2026-12-24 10:02:00", symbol="ETHUSDT", side="BUY", kind="limit", limit_price=49.5,
              amount_usdt=500.0, stop_loss_pct=3.0)
    rig.command("pause_all", {}, "2026-12-24 10:02:05")
    rig.quote("ETHUSDT", 49.0, 49.01, "2026-12-24 10:02:10")             # price reached, but paused
    assert rig.orders(HUMAN)[-1][2] == "pending"
    rig.command("resume_all", {}, "2026-12-24 10:02:20")
    rig.quote("ETHUSDT", 49.0, 49.01, "2026-12-24 10:02:21")
    assert rig.orders(HUMAN)[-1][2] == "filled"


def test_close_all_and_stop(rig):
    rig.start([HUMAN, "Hold BTC"])
    rig.quote("BTCUSDT", 99.99, 100.0, "2026-12-24 10:00:00.250")
    assert rig.command("close_and_stop", {"participant": "Hold BTC"}, "2026-12-24 10:03:00")[0] == "done"
    rig.quote("BTCUSDT", 101.0, 101.01, "2026-12-24 10:03:00.200")
    sell = rig.fills("Hold BTC")[-1]
    assert sell["kind"] == "close" and sell["price"] == pytest.approx(101.0 * (1 - 0.0002))
    assert rig.e.portfolios["Hold BTC"].qty == {} and rig.e.parts["Hold BTC"]["status"] == "stopped"
    rig.quote_all("2026-12-24 10:04:59.900")
    rig.tick("2026-12-24 10:05:00")                                      # next cycle: no decision from it
    assert rig.conn.execute("SELECT COUNT(*) FROM decisions WHERE participant='Hold BTC'").fetchone()[0] == 1


def test_daily_loss_limit_blocks_buys_allows_exits_and_resets_at_utc_midnight(rig):
    rig.start([HUMAN], minutes=None)
    rig.human("2026-12-24 10:02:00", symbol="BTCUSDT", side="BUY", amount_usdt=2500.0, stop_loss_pct=20.0)
    rig.quote("BTCUSDT", 99.99, 100.0, "2026-12-24 10:02:00.300")
    rig.quote("BTCUSDT", 84.0, 84.01, "2026-12-24 10:10:00")             # -16% on a 25% position = about -4%
    rig.quote("ETHUSDT", 49.99, 50.0, "2026-12-24 10:10:00")
    _, result = rig.human("2026-12-24 10:10:01", symbol="ETHUSDT", side="BUY", amount_usdt=100.0, stop_loss_pct=3.0)
    assert "daily loss limit" in result
    rig.human("2026-12-24 10:10:02", symbol="BTCUSDT", side="SELL", pct=100.0)
    rig.quote("BTCUSDT", 84.0, 84.01, "2026-12-24 10:10:02.200")
    assert rig.fills(HUMAN)[-1]["side"] == "SELL"                       # exits always allowed
    rig.quote_all("2026-12-25 00:00:29.900")
    rig.tick("2026-12-25 00:00:30")                                     # new UTC day: limit resets
    _, result = rig.human("2026-12-25 00:00:31", symbol="ETHUSDT", side="BUY", amount_usdt=100.0, stop_loss_pct=3.0)
    assert "daily loss" not in result


def test_human_cannot_exceed_25_percent_or_skip_reason_or_stop(rig):
    rig.start([HUMAN])
    assert "per-coin" in rig.human("2026-12-24 10:02:00", symbol="BTCUSDT", side="BUY", amount_usdt=3000.0,
                                   stop_loss_pct=3.0)[1]
    assert "stop-loss is required" in rig.human("2026-12-24 10:02:01", symbol="BTCUSDT", side="BUY",
                                                amount_usdt=100.0)[1]
    status, result = rig.command("human_order", {"symbol": "BTCUSDT", "side": "BUY", "amount_usdt": 100.0,
                                                 "stop_loss_pct": 3.0, "reason": ""}, "2026-12-24 10:02:02")
    assert status == "failed" and "reason" in result


def test_restart_keeps_portfolios_and_never_repeats_a_decision(rig):
    rig.start([HUMAN, "Hold BTC"])
    rig.quote("BTCUSDT", 99.99, 100.0, "2026-12-24 10:00:00.250")
    rig.human("2026-12-24 10:01:00", symbol="ETHUSDT", side="BUY", kind="limit", limit_price=40.0,
              amount_usdt=500.0, stop_loss_pct=3.0)
    rig.human("2026-12-24 10:01:30", symbol="SOLUSDT", side="BUY", amount_usdt=1000.0, stop_loss_pct=5.0)
    rig.quote("SOLUSDT", 19.99, 20.0, "2026-12-24 10:01:30.200")
    before = {n: (p.cash, dict(p.qty)) for n, p in rig.e.portfolios.items()}
    counts = lambda: rig.conn.execute("SELECT (SELECT COUNT(*) FROM decisions), (SELECT COUNT(*) FROM orders), "
                                      "(SELECT COUNT(*) FROM fills)").fetchone()
    n_before = counts()

    rig.clock.t = utc("2026-12-24 10:03:00")
    rig.e = rig.new_engine()                                            # the "restart"
    assert {n: (p.cash, dict(p.qty)) for n, p in rig.e.portfolios.items()} == before
    assert [o.kind for o in rig.e.pending.values()] == ["limit"]
    assert rig.e.stops["SOLUSDT"][HUMAN] == pytest.approx(rig.fills(HUMAN)[0]["price"] * 0.95)
    assert rig.e.next_cycle == utc("2026-12-24 10:05:00")
    rig.quote_all("2026-12-24 10:03:00.100")
    rig.e.run_cycle(utc("2026-12-24 10:00:00"))                         # replaying cycle 0 does nothing
    assert counts() == n_before


def test_session_end_values_positions_at_bid_minus_fee_and_cancels_pending(rig):
    rig.start([HUMAN, "Hold BTC"], minutes=60)
    rig.quote("BTCUSDT", 99.99, 100.0, "2026-12-24 10:00:00.250")
    rig.human("2026-12-24 10:01:00", symbol="ETHUSDT", side="BUY", kind="limit", limit_price=40.0,
              amount_usdt=500.0, stop_loss_pct=3.0)
    rig.quote_all("2026-12-24 10:59:59.800", move=1.1)
    rig.tick("2026-12-24 11:00:00")
    assert rig.conn.execute("SELECT status FROM sessions WHERE id=1").fetchone()[0] == "ended"
    assert rig.orders(HUMAN)[-1][2:] == ("cancelled", "session ended")
    p = ledger.load_portfolio(rig.conn, 1, "Hold BTC")
    value = rig.conn.execute("SELECT value FROM equity WHERE participant='Hold BTC' ORDER BY ts DESC LIMIT 1").fetchone()[0]
    assert value == pytest.approx(p.cash + p.qty["BTCUSDT"] * round(110.0 - 0.01, 4) * (1 - COSTS.fee_rate))
    assert rig.e.session is None


def test_every_participant_sees_the_same_saved_snapshot(rig):
    rig.start(["Hold BTC", "Equal-weight hold", "Mean reversion", "Random agents"])
    rows = rig.conn.execute("SELECT DISTINCT snapshot_id FROM decisions").fetchall()
    assert len(rows) == 1
    assert rig.conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 3 + CFG.baselines.random.count
    import json
    snap = json.loads(rig.conn.execute("SELECT content FROM snapshots").fetchone()[0])
    assert snap["coins"]["BTCUSDT"]["ask"] == 100.0 and snap["coins"]["BTCUSDT"]["tradable"]
    holds = rig.conn.execute("SELECT COUNT(*) FROM decisions WHERE proposals='[]'").fetchone()[0]
    assert holds > 0                                                     # HOLD decisions are saved too
    seeds = rig.conn.execute("SELECT MIN(seed), MAX(seed) FROM participants WHERE kind='random'").fetchone()
    assert seeds == (CFG.baselines.random.base_seed, CFG.baselines.random.base_seed + CFG.baselines.random.count - 1)


def test_starting_money_rules(rig):
    status, result = rig.start([HUMAN, "Hold BTC"], starting_cash={HUMAN: 5000.0})
    assert status == "done" and "differ" in result
    assert rig.conn.execute("SELECT starting_cash FROM participants WHERE name='Human'").fetchone()[0] == 5000.0
    r2 = Rig()
    status, result = r2.start([HUMAN, "Hold BTC"], starting_cash={"Hold BTC": 5000.0})
    assert status == "failed" and "always start with" in result


def test_every_panel_action_is_logged_with_time_and_result(rig):
    rig.start([HUMAN])
    rig.command("ui_reveal_agents", {}, "2026-12-24 10:01:00")
    rig.command("teleport", {}, "2026-12-24 10:01:01")
    rows = rig.conn.execute("SELECT kind, status, result, created_at, processed_at FROM commands ORDER BY id").fetchall()
    assert [(k, s) for k, s, *_ in rows] == [("start_session", "done"), ("ui_reveal_agents", "done"), ("teleport", "failed")]
    assert all(r[3] and r[4] for r in rows)


def test_start_command_waits_for_healthy_data_instead_of_failing():
    r = Rig()
    cid = ledger.add_command(r.conn, "start_session", {"participants": [HUMAN], "minutes": 60},
                             created_at=utc("2026-12-24 10:00:00"))
    r.tick("2026-12-24 10:00:01")                                        # no quotes yet
    assert r.conn.execute("SELECT status FROM commands WHERE id=?", (cid,)).fetchone()[0] == "new"
    r.quote_all("2026-12-24 10:00:02")
    r.tick("2026-12-24 10:00:02.500")
    assert r.conn.execute("SELECT status FROM commands WHERE id=?", (cid,)).fetchone()[0] == "done"
    r2 = Rig()
    cid2 = ledger.add_command(r2.conn, "start_session", {"participants": [HUMAN]}, created_at=utc("2026-12-24 10:00:00"))
    r2.tick("2026-12-24 10:01:01")                                       # waited over 60s with no data
    status, result = r2.conn.execute("SELECT status, result FROM commands WHERE id=?", (cid2,)).fetchone()
    assert status == "failed" and "after waiting 60s" in result


def test_first_decision_happens_at_session_start_even_if_clock_moved_on():
    from alphalab.engine import StartSession
    r = Rig()
    r.quote_all("2026-12-24 09:59:59.900")
    r.clock.t = utc("2026-12-24 10:00:00.005")                # a few ms pass while the command runs
    r.e.start_session(StartSession(participants=["Hold BTC"], minutes=60), utc("2026-12-24 10:00:00"))
    assert r.e.next_cycle == utc("2026-12-24 10:00:00")
    r.e.tick(utc("2026-12-24 10:00:00.010"))
    assert r.conn.execute("SELECT cycle_at FROM decisions").fetchall() == [("2026-12-24T10:00:00.000+00:00",)]


def test_trades_are_marked_assisted_only_after_reveal(rig):
    rig.start([HUMAN, "Hold BTC"])
    buy = dict(symbol="ETHUSDT", side="BUY", amount_usdt=100.0, stop_loss_pct=3.0)
    rig.human("2026-12-24 10:01:00", **buy)
    rig.command("ui_reveal_agents", {}, "2026-12-24 10:01:05")
    rig.human("2026-12-24 10:01:10", assisted=False, **buy)                # the panel cannot talk its way out of it
    assert [r[0] for r in rig.conn.execute("SELECT assisted FROM orders WHERE participant='Human' ORDER BY id")] == [0, 1]


def test_restart_refuses_if_settings_changed_during_a_session(rig):
    rig.start([HUMAN, "Mean reversion"])
    rig.new_engine()                                                       # unchanged: fine
    rig.cfg.slippage_bps = 0
    with pytest.raises(RuntimeError, match="slippage_bps"):
        rig.new_engine()
    rig.cfg.slippage_bps = CFG.slippage_bps
    rig.cfg.baselines.mean_reversion.entry_z = -1.0
    with pytest.raises(RuntimeError, match="Mean reversion"):
        rig.new_engine()


def test_status_row_and_only_one_engine_per_database(rig, tmp_path):
    rig.quote_all("2026-12-24 10:00:00")
    rig.e.save_status("running", utc("2026-12-24 10:00:01"))
    s = ledger.load_engine_status(rig.conn)
    assert s["quotes"]["BTCUSDT"]["bid"] == 99.99 and s["blockers"]["BTCUSDT"] is None
    first = ledger.engine_lock(tmp_path / "x.db")
    assert first and ledger.engine_lock(tmp_path / "x.db") is None and ledger.engine_lock(tmp_path / "y.db")
    first.close()                                                          # that engine ended, or crashed
    assert ledger.engine_lock(tmp_path / "x.db")


def always_on(rig):
    rig.e = Engine(rig.cfg, rig.conn, FakeExchange(), connect=lambda *a, **k: None, clock=rig.clock, always_on=True)
    rig.e.connected, rig.e.clock_offset_ms = True, 0.0
    return rig


def test_trading_opens_by_itself_for_everyone_and_never_ends(rig):
    always_on(rig).tick("2026-12-24 10:00:00")
    assert rig.e.session is None                                           # no prices yet: nothing to trade on
    rig.quote_all("2026-12-24 10:00:01")
    rig.tick("2026-12-24 10:00:02")
    assert rig.e.session["planned_end"] is None
    assert {HUMAN, "Hold BTC", "Equal-weight hold", "Mean reversion", "random-000"} <= rig.e.parts.keys()
    rig.quote_all("2027-01-24 10:00:01")                                   # a month later
    rig.tick("2027-01-24 10:00:02")
    assert rig.e.session["id"] == 1
    status, _ = rig.human("2027-01-24 10:00:03", symbol="ETHUSDT", side="BUY", amount_usdt=100.0, stop_loss_pct=3.0)
    assert status == "done"


def test_reset_gives_everyone_the_original_money_and_keeps_the_old_results(rig):
    always_on(rig).quote_all("2026-12-24 10:00:00")
    rig.tick("2026-12-24 10:00:01")
    rig.human("2026-12-24 10:01:00", symbol="ETHUSDT", side="BUY", amount_usdt=1000.0, stop_loss_pct=5.0)
    rig.quote_all("2026-12-24 10:01:00.300")
    old = rig.fills(HUMAN)
    assert old and rig.e.portfolios[HUMAN].cash < 10_000
    rig.command("pause_all", {}, "2026-12-24 10:01:05")
    assert rig.command("reset", {}, "2026-12-24 10:02:00", tick_at="2026-12-24 10:01:09")[0] == "done"
    assert rig.e.session["id"] == 2 and not rig.e.session["paused"]
    assert all(p.cash == 10_000 and not p.qty for p in rig.e.portfolios.values()) and not rig.e.stops["ETHUSDT"]
    assert rig.fills(HUMAN) == old                                         # history is never deleted
    assert rig.conn.execute("SELECT status FROM sessions ORDER BY id").fetchall() == [("ended",), ("running",)]


def test_reset_waits_for_live_prices(rig):
    always_on(rig).quote_all("2026-12-24 10:00:00")
    rig.tick("2026-12-24 10:00:01")
    assert rig.command("reset", {}, "2026-12-24 10:05:00")[0] == "new"     # prices are 5 minutes old
    assert rig.e.session["id"] == 1
    rig.quote_all("2026-12-24 10:05:01")
    rig.tick("2026-12-24 10:05:02")
    assert rig.e.session["id"] == 2


def test_changed_rules_need_a_fresh_start(rig):
    rig.start([HUMAN])
    rig.human("2026-12-24 10:01:00", symbol="ETHUSDT", side="BUY", kind="limit", limit_price=40.0,
              amount_usdt=500.0, stop_loss_pct=3.0)
    rig.cfg.slippage_bps = 0
    with pytest.raises(RuntimeError, match="--reset"):
        rig.new_engine()
    ledger.close_unfinished_session(rig.conn)                              # what --reset does first
    assert rig.new_engine().session is None
    assert rig.orders(HUMAN)[-1][2:] == ("cancelled", "money was reset")


def test_stop_command_stops_once(rig):
    ledger.add_command(rig.conn, "stop_engine", {}, created_at=utc("2026-12-24 10:00:00"))
    with pytest.raises(KeyboardInterrupt):
        rig.tick("2026-12-24 10:00:01")
    rig.tick("2026-12-24 10:00:02")                                        # not again after the next start


class FakeAI(Agent):
    """A stand-in AI agent: buys ETH once. `block` keeps it thinking until the test lets it go."""
    name, kind, every, uses_llm, stop_exempt, cap_exempt = "AI Solo", "agent", 1, True, False, False

    def __init__(self, fail=None):
        self.fail, self.block, self.views = fail, threading.Event(), []

    def settings(self):
        return {"type": "fake", "model": "none"}

    def think(self, snap, view, chat):
        self.block.wait(5)
        self.views.append(view)
        if self.fail:
            raise self.fail
        return Decision([] if view.qty else [Proposal(symbol="ETHUSDT", action="BUY", size_pct=10, stop_loss_pct=5,
                                                      reason="test idea")], "thought about it")


def with_ai(rig, ai):
    rig.e.agents[ai.name] = ai
    rig.start([HUMAN, ai.name], decision_minutes=5)
    return ai


def wait_for_ai(rig):
    end = time.time() + 5
    while rig.e.ai.done.empty():
        assert time.time() < end, "the AI thread never answered"
        time.sleep(0.01)


def test_ai_thinks_in_the_background_and_fills_only_after_it_finished(rig):
    ai = with_ai(rig, FakeAI())
    rig.quote_all("2026-12-24 10:00:01")                                       # the engine keeps working meanwhile
    rig.tick("2026-12-24 10:00:02")
    assert rig.conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
    rig.clock.t = utc("2026-12-24 10:00:08")                                   # the answer is ready 8 seconds later
    ai.block.set()
    wait_for_ai(rig)
    rig.quote("ETHUSDT", 50.99, 51.0, "2026-12-24 10:00:08")                   # not after the decision: not used
    rig.quote("ETHUSDT", 51.99, 52.0, "2026-12-24 10:00:08.400")
    rig.tick("2026-12-24 10:00:09")
    [f] = rig.fills(ai.name)
    assert (f["quote_ask"], f["quote_received_at"]) == (52.0, "2026-12-24T10:00:08.400+00:00")
    # next round: it is told what it paid, fee included
    rig.quote_all("2026-12-24 10:04:59.900")
    rig.tick("2026-12-24 10:05:00")
    wait_for_ai(rig)
    assert ai.views[-1].cost["ETHUSDT"] == pytest.approx((f["notional"] + f["fee"]) / f["qty"])


def test_an_ai_error_means_hold_and_is_shown(rig):
    ai = with_ai(rig, FakeAI(fail=LLMError("the model server is off")))
    ai.block.set()
    wait_for_ai(rig)
    rig.tick("2026-12-24 10:00:02")
    assert rig.conn.execute("SELECT proposals, reason FROM decisions").fetchall() == [
        ("[]", "no usable answer, so hold: the model server is off")]


def test_an_answer_from_before_a_reset_is_thrown_away(rig):
    ai = with_ai(rig, FakeAI())
    rig.quote_all("2026-12-24 10:00:30")
    assert rig.command("reset", {}, "2026-12-24 10:00:31")[0] == "done"
    ai.block.set()
    wait_for_ai(rig)
    rig.quote_all("2026-12-24 10:00:32")
    rig.tick("2026-12-24 10:00:33")
    assert rig.fills(ai.name) == [] and rig.conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE participant='AI Solo'").fetchone()[0] == 0


def test_a_quote_from_the_same_millisecond_as_the_click_is_not_used(rig):
    rig.start([HUMAN])
    rig.quote("ETHUSDT", 49.99, 50.0, "2026-12-24 10:02:00.300400")            # the click is stored as .300
    rig.human("2026-12-24 10:02:00.300900", symbol="ETHUSDT", side="BUY", amount_usdt=500.0, stop_loss_pct=3.0)
    assert rig.fills(HUMAN) == []
    rig.quote("ETHUSDT", 50.99, 51.0, "2026-12-24 10:02:00.301")
    assert rig.fills(HUMAN)[0]["quote_ask"] == 51.0


def test_slow_agents_skip_rounds(rig):
    rig.start([HUMAN, "Trend breakout", "Mean reversion"])                      # every 12th round and every round
    for minute in range(5, 61, 5):
        t = f"2026-12-24 {10 + minute // 60}:{minute % 60:02d}:00"
        rig.quote_all(t.replace(":00", ":00", 1))
        rig.tick(t)
    count = dict(rig.conn.execute("SELECT participant, COUNT(*) FROM decisions GROUP BY 1").fetchall())
    assert count == {"Trend breakout": 1, "Mean reversion": 12}


def test_calm_coins_can_be_valued_but_not_traded(rig):
    rig.quote_all("2026-12-24 10:00:00")
    now = utc("2026-12-24 10:00:40")                                            # last price change 40 s ago
    assert rig.e.all_fresh(now) and rig.e.trading_blocker("ETHUSDT", now) == "quote is 40.0s old"
    assert not rig.e.all_fresh(utc("2026-12-24 10:03:00"))


def test_a_turn_missed_while_the_computer_slept_is_made_up_for(rig):
    rig.start([HUMAN, "Patient rules"], minutes=None)                             # decides every 48th round (4 hours)
    turns = lambda: [t[11:16] for (t,) in rig.conn.execute("SELECT cycle_at FROM decisions WHERE participant='Patient rules' ORDER BY id")]
    for t in ("10:05", "13:55", "14:20", "14:25", "17:55", "18:00"):               # switched off from 13:55 to 14:20
        if t == "14:20":
            rig.clock.t = utc("2026-12-24 14:20:00")
            rig.e = rig.new_engine()
        rig.quote_all(f"2026-12-24 {t}:00")
        rig.tick(f"2026-12-24 {t}:01")
    assert turns() == ["10:00", "14:20", "18:00"]


def test_after_a_long_break_nothing_is_valued_until_every_held_coin_has_a_price(rig):
    rig.start([HUMAN, "Hold BTC", "Mean reversion"])
    for s in ("ETHUSDT", "SOLUSDT"):
        rig.human("2026-12-24 10:01:00", symbol=s, side="BUY", amount_usdt=1000.0, stop_loss_pct=5.0)
    rig.quote_all("2026-12-24 10:01:00.300")
    rounds = "SELECT COUNT(*) FROM decisions WHERE participant='Mean reversion'"
    before = rig.conn.execute(rounds).fetchone()
    rig.clock.t = utc("2026-12-24 10:29:00")                    # off for half an hour; prices fell 10% meanwhile
    rig.e = rig.new_engine()
    low = {s: p * 0.9 for s, p in PRICES.items()}
    for second in (1, 2):                                        # only ETH has a price: below its stop, and a round is due
        rig.quote("ETHUSDT", low["ETHUSDT"] - 0.01, low["ETHUSDT"], f"2026-12-24 10:30:0{second}")
        rig.tick(f"2026-12-24 10:30:0{second}.500")
    assert rig.conn.execute(rounds).fetchone() == before
    status, why = rig.human("2026-12-24 10:30:02.600", symbol="ETHUSDT", side="BUY", amount_usdt=10.0, stop_loss_pct=5.0)
    assert status == "failed" and "price" in why
    for second in (3, 4, 5):                                     # every coin has a price: stops (they sell on the next quote) and the round go ahead
        rig.quote_all(f"2026-12-24 10:30:0{second}", move=0.9)
        rig.tick(f"2026-12-24 10:30:0{second}.500")
    assert {(f["symbol"], f["kind"]) for f in rig.fills(HUMAN) if f["side"] == "SELL"} == {("ETHUSDT", "stop"), ("SOLUSDT", "stop")}
    assert rig.conn.execute(rounds).fetchone()[0] == before[0] + 1
