"""Every page runs without errors, and its buttons send the right commands. Uses a temporary database."""
import json
from datetime import timedelta

import pytest
from streamlit.testing.v1 import AppTest

from alphalab import ledger, store
from alphalab.config import ROOT
from alphalab.engine import HUMAN
from alphalab.store import iso, utc_now
from tests.test_engine import PRICES, Rig


def commands(conn):
    return [(k, json.loads(p)) for k, p in conn.execute("SELECT kind, payload FROM commands ORDER BY id")]


def page(name):
    at = AppTest.from_file(str(ROOT / "panel" / name), default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def engine_alive(rig):
    """The panel compares the status row with the real clock."""
    now = utc_now()
    ledger.save_engine_status(rig.conn, "running", now, {
        "clock_offset_ms": 1.0, "blockers": {s: None for s in PRICES},
        "quotes": {s: {"bid": p - 0.01, "ask": p, "received_at": iso(now)} for s, p in PRICES.items()}})


@pytest.fixture
def rig(tmp_path, monkeypatch):
    path = tmp_path / "panel.db"
    monkeypatch.setenv("ALPHALAB_DB", str(path))
    r = Rig()
    disk = store.connect(path)
    r.conn.backup(disk)
    r.conn = disk
    r.e = r.new_engine()
    return r


@pytest.fixture
def session(rig):
    """A running session where Human holds ETH."""
    rig.start([HUMAN, "Hold BTC", "Mean reversion", "Random agents"], minutes=None)
    rig.quote_all("2026-12-24 10:00:00.300")
    rig.human("2026-12-24 10:01:00", symbol="ETHUSDT", side="BUY", amount_usdt=1000.0, stop_loss_pct=5.0)
    rig.quote_all("2026-12-24 10:01:00.300")
    engine_alive(rig)
    return rig


PAGES = ["overview.py", "new_session.py", "trade.py", "agents.py", "history.py"]


@pytest.mark.parametrize("name", PAGES)
def test_pages_open_with_an_empty_database(rig, name):
    page(name)


@pytest.mark.parametrize("name", PAGES)
def test_pages_open_during_and_after_a_session(session, name):
    page(name)
    session.quote_all("2026-12-24 10:30:00")
    session.command("stop_session", {}, "2026-12-24 10:30:01")
    page(name)
    session.quote_all("2026-12-24 10:40:00")                             # a finished AND a running session together
    session.command("start_session", {"participants": [HUMAN]}, "2026-12-24 10:40:01")
    page(name)


def test_header_shows_paper_trading_and_pauses(session):
    at = page("app.py")
    assert any("PAPER TRADING - virtual money" in m.value for m in at.markdown)
    at.button(key="pause_all").click().run()
    assert commands(session.conn)[-1] == ("pause_all", {})


def test_new_session_needs_confirmation(rig):
    engine_alive(rig)
    at = page("new_session.py")
    at.number_input(key=f"cash_{HUMAN}").set_value(5000.0).run()
    assert any("ranked by % return only" in w.value for w in at.warning)
    at.button(key="review").click().run()
    assert commands(rig.conn) == []                                      # nothing sent before confirming
    at.button(key="confirm_start").click().run()
    kind, sent = commands(rig.conn)[-1]
    assert kind == "start_session" and sent["starting_cash"] == {HUMAN: 5000.0} and sent["minutes"] == 60


def test_trade_preview_matches_the_engine_and_order_is_sent(session):
    at = page("trade.py")
    assert at.button(key="place").disabled                               # no reason given yet
    at.selectbox(key="symbol").set_value("SOLUSDT").run()
    at.number_input(key="size_BUY_amount_usdt").set_value(3000.0).run()
    assert any("per-coin limit" in e.value for e in at.error)
    at.number_input(key="size_BUY_amount_usdt").set_value(500.0).run()
    at.text_input(key="reason").set_value("panel test").run()
    assert not at.error
    shown = next(m.value for m in at.markdown if m.value.startswith("About"))
    at.button(key="place").click().run()
    kind, sent = commands(session.conn)[-1]
    assert kind == "human_order" and sent["symbol"] == "SOLUSDT" and sent["reason"] == "panel test"
    session.human("2026-12-24 10:02:00", **{k: v for k, v in sent.items() if k != "reason"})
    session.quote("SOLUSDT", 19.99, 20.0, "2026-12-24 10:02:00.300")
    f = session.fills(HUMAN)[-1]
    assert f"{f['notional'] + f['fee']:,.2f} USDT" in shown and f"fee {f['fee']:.2f}" in shown


def test_agent_details_are_hidden_until_reveal(session):
    # the test session "started" in the past relative to the real clock, so Reveal counts from now on
    at = page("agents.py")
    assert not any("Every decision" in s.value for s in at.subheader)
    at.button(key="reveal").click().run()
    assert commands(session.conn)[-1][0] == "ui_reveal_agents"
    assert any("Every decision" in s.value for s in at.subheader)


def test_history_does_not_leak_other_trades_while_hidden(session):
    at = page("history.py")
    assert "(1 rows)" in at.get("download_button")[0].label              # only Human's own buy


def test_closing_an_agent_asks_first(session):
    at = page("agents.py")
    at.button(key="close").click().run()
    assert commands(session.conn)[-1][0] != "close_and_stop"
    at.button(key="confirm_close").click().run()
    assert commands(session.conn)[-1] == ("close_and_stop", {"participant": "Hold BTC"})


def test_shown_value_is_cash_plus_holdings_and_income_is_value_minus_start(session):
    from panel import common
    s, status = common.running_session(session.conn), common.engine_status(session.conn)
    for name in (HUMAN, "Hold BTC"):
        a = common.account(session.conn, s, name, status)
        assert a["live"] and a["holdings"] > 0
        assert a["value"] == a["cash"] + a["holdings"] and a["pnl"] == a["value"] - a["start"]
        assert a["value"] == pytest.approx(session.e.value_of(name))     # same number the engine uses


def test_dead_engine_is_reported(session):
    old = utc_now() - timedelta(minutes=5)
    ledger.save_engine_status(session.conn, "running", old, {"clock_offset_ms": 1.0, "blockers": {}, "quotes": {}})
    at = page("app.py")
    assert any("engine is not responding" in e.value for e in at.error)
