"""Rule-based agents and versioning. Snapshots here are small hand-made dicts."""
import pytest

from alphalab import ledger, store
from alphalab.agents import EqualWeightHold, HoldBTC, MeanReversion, RandomAgent, View
from tests.crypto_fakes import CFG

SYMBOLS = CFG.symbols


def snap(z=None, tradable=True):
    return {"coins": {s: {"tradable": tradable, "features": ({"zscore_20": z} if z is not None else {})}
                      for s in SYMBOLS}}


EMPTY = View(cash=10_000, qty={}, value=10_000)


def test_hold_btc_buys_once_then_holds_and_is_exempt():
    a = HoldBTC()
    d = a.decide(snap(), EMPTY, "c1")
    assert [(p.symbol, p.action, p.size_pct) for p in d.proposals] == [("BTCUSDT", "BUY", 100)]
    assert a.decide(snap(), View(0, {"BTCUSDT": 0.2}, 9_000), "c2").proposals == []
    assert a.stop_exempt and a.cap_exempt


def test_equal_weight_buys_each_coin_once():
    a = EqualWeightHold(SYMBOLS)
    d = a.decide(snap(), EMPTY, "c1")
    assert sorted(p.symbol for p in d.proposals) == sorted(SYMBOLS) and {p.size_pct for p in d.proposals} == {20}
    assert a.decide(snap(), View(0, {s: 1.0 for s in SYMBOLS}, 9_000), "c2").proposals == []
    assert a.stop_exempt and not a.cap_exempt


def test_mean_reversion_entry_and_exit():
    a = MeanReversion(CFG)
    buys = a.decide(snap(z=-2.5), EMPTY, "c1").proposals
    assert len(buys) == 5 and all(p.action == "BUY" and p.stop_loss_pct == 3 and p.size_pct == 10 for p in buys)
    assert a.decide(snap(z=-1.0), EMPTY, "c2").proposals == []                       # not extreme enough
    held = View(5_000, {"ETHUSDT": 1.0}, 10_000)
    sells = a.decide(snap(z=0.5), held, "c3").proposals
    assert [(p.symbol, p.action, p.size_pct) for p in sells] == [("ETHUSDT", "SELL", 100)]
    assert a.decide(snap(z=-2.5, tradable=False), EMPTY, "c4").proposals == []      # stale data: no trade


def test_random_agent_is_reproducible_and_trades_about_10_percent():
    a, b = RandomAgent(CFG, 0), RandomAgent(CFG, 1)
    runs = [a.decide(snap(), EMPTY, f"cycle-{i}") for i in range(3000)]
    again = [RandomAgent(CFG, 0).decide(snap(), EMPTY, f"cycle-{i}") for i in range(3000)]
    assert [r.proposals for r in runs] == [r.proposals for r in again]   # same seed + cycle = same choice
    rate = sum(bool(r.proposals) for r in runs) / len(runs)
    assert rate == pytest.approx(0.10, abs=0.02)
    other = [b.decide(snap(), EMPTY, f"cycle-{i}") for i in range(3000)]
    assert [r.proposals for r in other] != [r.proposals for r in runs]   # different seed = different luck
    assert a.seed == CFG.baselines.random.base_seed and b.seed == a.seed + 1
    buys = [p for r in runs for p in r.proposals]
    assert all(5 <= p.size_pct <= 20 and p.stop_loss_pct == 3 for p in buys)


def test_versions_are_new_on_any_change_and_never_overwritten():
    conn = store.connect(":memory:")
    ledger.init(conn)
    v1 = ledger.register_version(conn, "Agent B", {"prompt": "p1", "model": "m"})
    assert ledger.register_version(conn, "Agent B", {"model": "m", "prompt": "p1"}) == v1   # same settings
    v2 = ledger.register_version(conn, "Agent B", {"prompt": "p2", "model": "m"})
    assert v2 != v1
    rows = conn.execute("SELECT version, settings FROM agent_versions WHERE name='Agent B' ORDER BY version").fetchall()
    assert rows == [(1, '{"model": "m", "prompt": "p1"}'), (2, '{"model": "m", "prompt": "p2"}')]
    assert conn.execute("SELECT git_commit FROM agent_versions WHERE id=?", (v1,)).fetchone()[0]  # commit hash kept
