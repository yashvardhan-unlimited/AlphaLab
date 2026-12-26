"""The panel's server: right numbers, right commands, nothing leaked, nobody else let in. Temporary database."""
import json
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from alphalab import ledger, store, web
from alphalab.engine import HUMAN
from alphalab.store import iso, utc_now
from tests.test_engine import PRICES, Rig

READS = ["setup", "news", "live", "my_orders", "agents", "sessions", "across", "log", "bars?symbol=BTCUSDT"]


def commands(conn):
    return [(k, json.loads(p)) for k, p in conn.execute("SELECT kind, payload FROM commands ORDER BY id")]


def engine_alive(rig, age_seconds=0):
    now = utc_now() - timedelta(seconds=age_seconds)       # the server compares this with the real clock
    ledger.save_engine_status(rig.conn, "running", now, {
        "clock_offset_ms": 1.0, "blockers": {s: None for s in PRICES},
        "quotes": {s: {"bid": p - 0.01, "ask": p, "received_at": iso(now)} for s, p in PRICES.items()}})


@pytest.fixture
def api():
    return TestClient(web.app, base_url="http://127.0.0.1:8600", headers={"X-AlphaLab": "1"})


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


def get(api, path):
    r = api.get(f"/api/{path}")
    assert r.status_code == 200, (path, r.text)
    return r.json()


def test_everything_can_be_read_before_during_and_after_sessions(rig, api):
    for path in READS:
        get(api, path)
    rig.start([HUMAN, "Hold BTC", "Random agents"])
    one = ["results/1", "report/1", "agent/Hold BTC", "agent/random-007"]
    for path in READS + one:
        get(api, path)
    rig.quote_all("2026-12-24 10:30:00")
    rig.command("stop_session", {}, "2026-12-24 10:30:01")
    rig.command("start_session", {"participants": [HUMAN]}, "2026-12-24 10:30:02")   # finished AND running together
    for path in READS + ["results/1", "report/1", "results/2", "report/2"]:
        get(api, path)
    assert api.get("/api/results/99").status_code == 404


def test_values_match_the_engine_and_add_up(session, api):
    live = get(api, "live")
    assert [a["name"] for a in live["accounts"]] == [HUMAN, "Hold BTC", "Mean reversion"]   # random agents: only a band
    for a in live["accounts"]:
        assert a["live"] and a["value"] == pytest.approx(session.e.value_of(a["name"]))
        assert a["pnl"] == pytest.approx(a["value"] - a["start"])                           # income = value - start
    me = live["accounts"][0]
    assert me["holdings"] > 0 and me["value"] == pytest.approx(me["cash"] + me["holdings"])
    assert me["positions"][0]["symbol"] == "ETHUSDT" and me["positions"][0]["stop"] > 0
    res = get(api, "results/1")
    assert res["random"]["count"] == 100 and {"low", "high", "median", HUMAN} <= res["curve"][0].keys()


def test_others_stay_hidden_until_reveal(session, api):
    live = get(api, "live")
    assert live["hidden"] and live["accounts"][1]["positions"] is None and live["accounts"][1]["cash"] is None
    hold = get(api, "agent/Hold BTC")
    assert hold["hidden"] and hold["decisions"] is None and hold["fills"] is None and hold["account"]["positions"] is None
    assert get(api, "report/1")["fills"] == 1                                               # only Human's own trade
    csv = api.post("/api/export/1").text
    assert "Hold BTC" not in csv and HUMAN in csv
    assert api.post("/api/commands", json={"kind": "ui_reveal_agents"}).status_code == 200
    hold = get(api, "agent/Hold BTC")
    assert hold["decisions"][0]["symbol"] == "BTCUSDT" and hold["account"]["positions"]
    assert "Hold BTC" in api.post("/api/export/1").text


def test_preview_equals_the_real_fill(session, api):
    order = {"symbol": "SOLUSDT", "side": "BUY", "amount_usdt": 500.0, "stop_loss_pct": 3.0}
    est = api.post("/api/preview", json=order).json()
    assert est["problem"] is None
    cid = api.post("/api/commands", json={"kind": "human_order", "payload": {**order, "reason": "web test"}}).json()["id"]
    assert commands(session.conn)[-1][1]["reason"] == "web test"
    session.human("2026-12-24 10:02:00", **order)
    session.quote("SOLUSDT", 19.99, 20.0, "2026-12-24 10:02:00.300")
    f = session.fills(HUMAN)[-1]
    assert (est["estimate"]["price"], est["estimate"]["qty"], est["estimate"]["fee"]) == (f["price"], f["qty"], f["fee"])
    assert est["estimate"]["total"] == pytest.approx(f["notional"] + f["fee"])
    assert get(api, f"commands/{cid}")["status"] in ("done", "failed")
    too_big = api.post("/api/preview", json={**order, "amount_usdt": 3000.0}).json()
    assert "per-coin limit" in too_big["problem"]


def test_bad_orders_are_refused_before_they_are_queued(session, api):
    n = len(commands(session.conn))
    for bad in ({"symbol": "SOLUSDT", "side": "BUY", "amount_usdt": 5.0, "reason": ""},
                {"symbol": "SOLUSDT", "side": "BUY", "reason": "no size"},
                {"symbol": "SOLUSDT", "side": "SELL", "kind": "limit", "pct": 50, "reason": "no price"}):
        assert api.post("/api/commands", json={"kind": "human_order", "payload": bad}).status_code == 422
    assert api.post("/api/commands", json={"kind": "withdraw_money"}).status_code == 422
    assert len(commands(session.conn)) == n


def test_without_an_engine_only_pausing_is_accepted(session, api):
    engine_alive(session, age_seconds=60)
    assert get(api, "live")["engine"]["alive"] is False
    order = {"symbol": "SOLUSDT", "side": "BUY", "amount_usdt": 500.0, "stop_loss_pct": 3.0, "reason": "too late"}
    assert api.post("/api/commands", json={"kind": "human_order", "payload": order}).status_code == 409
    assert api.post("/api/preview", json=order).json()["problem"] == "no live price"
    assert api.post("/api/commands", json={"kind": "pause_all"}).status_code == 200


def test_quit_stops_the_engine_too(api, rig):
    rig.e.save_status("running", rig.clock())
    assert api.post("/api/quit").status_code == 200
    assert rig.conn.execute("SELECT kind FROM commands ORDER BY id DESC LIMIT 1").fetchone() == ("stop_engine",)


def test_the_panel_starts_an_engine_only_if_none_runs(rig, monkeypatch):
    started = []
    monkeypatch.setattr(web.subprocess, "Popen", lambda *a, **k: started.append(a[0]))
    monkeypatch.setattr(web, "ROOT", web.ROOT.__class__(web.cfg().db_path).parent)          # log goes to the temp folder
    lock = ledger.engine_lock(web.cfg().db_path)
    assert web.EngineKeeper().start() is False and not started
    lock.close()
    assert web.EngineKeeper().start() is True and started[0][-1] == "alphalab.engine"


def test_other_websites_and_host_names_are_refused(session, api):
    n = len(commands(session.conn))
    assert api.post("/api/commands", json={"kind": "pause_all"}, headers={"X-AlphaLab": ""}).status_code == 403
    preflight = api.options("/api/commands", headers={"Origin": "https://evil.example", "X-AlphaLab": "",
                                                      "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in preflight.headers
    assert api.get("/api/live", headers={"Host": "evil.example"}).status_code == 400
    assert len(commands(session.conn)) == n


def test_report_of_a_just_ended_session_is_final_not_cached(session, api):
    get(api, "results/1")                                                                   # now in the cache
    session.quote_all("2026-12-24 10:30:00", move=1.1)
    session.command("stop_session", {}, "2026-12-24 10:30:01")
    final = {r["name"]: r["value"] for r in get(api, "results/1")["board"]}
    value, = session.conn.execute("SELECT value FROM equity WHERE participant='Hold BTC' ORDER BY ts DESC LIMIT 1").fetchone()
    assert final["Hold BTC"] == pytest.approx(value) and value > 10_500
    assert {r["name"]: r["sessions"] for r in get(api, "across")}["Hold BTC"] == 1


def test_a_broken_config_file_does_not_take_the_panel_down(api, session, monkeypatch):
    get(api, "setup")

    def broken():
        raise ValueError("unknown setting")
    monkeypatch.setattr(web, "load_config", broken)
    assert get(api, "setup")["symbols"] and api.post("/api/quit").status_code == 200
    assert commands(session.conn)[-1][0] == "stop_engine"
