"""The mathematics of Quant and AI Quant. Invented prices, no network, no real model."""
import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from alphalab import quant, store
from alphalab.agents import View
from alphalab.ai_agents import AIQuant
from alphalab.llm import Chat, LLMError
from alphalab.strategies import QuantTrader
from tests.crypto_fakes import CFG, utc
from tests.test_engine import rig  # noqa: F401  (the engine test bench)

EMPTY = View(cash=10_000, qty={}, value=10_000)


def walk(hours=3000, coins=5, drift=0.0, seed=1):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(drift, 0.01, (hours, coins)), axis=0))


def snap(forecast, corr=0.6, vol=0.01):
    n = len(CFG.symbols)
    q = {"symbols": CFG.symbols, "forecast": list(forecast), "vol_hour": [vol] * n,
         "corr": (np.full((n, n), corr) + (1 - corr) * np.eye(n)).tolist()}
    slow = {"price": 100.0, "ret_1h_pct": 0.0, "ret_4h_pct": 0.0, "ret_24h_pct": 0.0, "ret_7d_pct": 0.0, "high_24h": 105.0, "low_24h": 95.0,
            "vs_avg_200h_pct": 0.0, "zscore_24h": 0.0, "vol_day_pct": 3.0, "volume_x": 1.0, "rsi_14h": 50.0}
    return {"coins": {s: {"tradable": True, "bid": 100.0, "ask": 100.0, "slow": slow} for s in CFG.symbols}, "quant": q,
            "news": {"items": [], "by_coin": {}, "fear_greed": None, "effects": []}}


def test_trend_scores_of_a_random_walk_have_standard_deviation_one():
    x = np.cumsum(np.random.default_rng(3).normal(0, 1, (6000, 60)), axis=0)
    z = quant.trend_scores(x, np.ones_like(x))[:, 4000:]
    assert z.std(axis=(1, 2)) == pytest.approx(1, abs=0.12) and abs(z.mean()) < 0.15


def test_the_model_never_looks_ahead():
    close = walk(1500)
    changed = close.copy()
    changed[1200:] *= 3                                                      # another future
    a, b = quant.model(close), quant.model(changed)
    for t in (800, 1199):
        assert quant.state(a, t, CFG.symbols) == quant.state(b, t, CFG.symbols)
    assert quant.state(a, 1300, CFG.symbols) != quant.state(b, 1300, CFG.symbols)
    assert quant.state(a, 500, CFG.symbols) is None                          # less than a month of prices


def test_a_new_coin_joins_after_a_month_and_does_not_disturb_the_others():
    close = walk(2000)
    late = close.copy()
    late[:1000, 4] = np.nan
    with_late, without = quant.model(late), quant.model(close)
    early = quant.state(with_late, 1600, CFG.symbols)
    assert early["symbols"] == CFG.symbols[:4]
    assert early["forecast"] == quant.state(without, 1600, CFG.symbols)["forecast"][:4]
    assert quant.state(with_late, 1800, CFG.symbols)["symbols"] == CFG.symbols


def test_sizes_respect_the_limits_and_risk():
    cov = np.diag([0.01, 0.02, 0.01]) ** 2
    w = quant.target_weights(np.array([1, 1, -1.0]), cov)
    assert w.sum() <= 1 and w.max() <= quant.CAP and w[2] == 0
    small = quant.target_weights(np.array([.1, .1, -1.0]), cov)
    assert small[0] == pytest.approx(2 * small[1])                           # twice as wild = half as much money


def test_no_trade_band():
    now, target = np.array([.10, .10, .10, .01]), np.array([.11, .15, .05, 0])
    assert quant.rebalance(now, target) == pytest.approx([.10, .13, .07, 0])


def test_quant_buys_uptrends_sells_downtrends_and_never_overspends():
    s = snap([.9, .9, .9, .9, -.9])
    d = QuantTrader().decide(s, View(cash=1_500, qty={"XRPUSDT": 85.0}, value=10_000), "")
    assert (d.proposals[0].action, d.proposals[0].symbol, d.proposals[0].size_pct) == ("SELL", "XRPUSDT", 100)
    buys = d.proposals[1:]
    assert {p.symbol for p in buys} == set(CFG.symbols[:4]) and sum(p.size_pct for p in buys) <= 15
    assert all(p.stop_loss_pct == 20 for p in buys)
    assert QuantTrader().decide(snap([-.5] * 5), EMPTY, "").proposals == []
    s["coins"]["BTCUSDT"]["tradable"] = False
    assert "BTCUSDT" not in {p.symbol for p in QuantTrader().decide(s, EMPTY, "").proposals}
    assert "not enough" in QuantTrader().decide({**s, "quant": None}, EMPTY, "").reason


# ---------- trust ----------

def rounds(true_worth, n=400, seed=5):
    rng, corr = np.random.default_rng(seed), np.full((5, 5), .6) + .4 * np.eye(5)
    root, out = np.linalg.cholesky(corr), []
    for _ in range(n):
        v = rng.choice([-1, -.5, 0, .5, 1], 5)
        out.append((v, true_worth * v + root @ rng.normal(size=5), corr))
    return out


def test_influence_starts_at_zero_and_must_be_earned():
    assert quant.skill([])[0] == 0
    assert abs(quant.skill(rounds(0.0))[0]) < 0.02                           # guessing stays close to worthless
    good, unsure = quant.skill(rounds(0.3))
    assert good > 0.1 and unsure < quant.TREND_WORTH
    assert abs(quant.skill(rounds(0.3)[:5])[0]) < 0.02                       # five lucky rounds prove almost nothing
    assert quant.skill(rounds(-0.3))[0] < -0.1                               # always wrong: AI Quant then uses 0


def test_forecasts_are_scored_only_when_the_day_is_over():
    t = pd.date_range("2026-01-01", periods=40, freq="1h", tz="UTC")
    close = pd.DataFrame({s: 100.0 for s in CFG.symbols}, index=t)
    close.loc[t[10]:, "ETHUSDT"] = 110.0
    said = snap([0] * 5)["quant"]
    v, happened, corr = quant.scored(said, {"ETHUSDT": 1.0}, t[4] + pd.Timedelta(minutes=8), close)
    assert v.tolist() == [0, 1, 0, 0, 0] and corr.shape == (5, 5)
    assert happened == pytest.approx([0, np.log(1.1) / (0.01 * np.sqrt(24)), 0, 0, 0])
    assert quant.scored(said, {}, t[20], close) is None                      # its 24 hours are not over
    assert quant.scored(said, {}, t[10] + pd.Timedelta(minutes=1), close)[1] == pytest.approx([0] * 5)   # moves before the answer don't count


def forecaster(lean, symbol="SOL"):
    return Chat(CFG.llm, post=lambda messages, shape: (json.dumps(
        {"market": "calm", "coins": [{"symbol": symbol, "reason": "test", "lean": lean}]}), 1, 1))


def test_ai_quant_equals_its_twin_until_its_forecasts_have_proven_something():
    s = snap([.3, .3, .3, .3, .3])
    twin = QuantTrader().decide(s, EMPTY, "")
    new = AIQuant(CFG).think(s, View(cash=10_000, qty={}, value=10_000), forecaster(2))
    assert new.proposals == twin.proposals and "Influence of my forecasts: 0%" in new.reason
    size = lambda d: {p.symbol: p.size_pct for p in d.proposals}
    proven = AIQuant(CFG).think(s, View(cash=10_000, qty={}, value=10_000, record=rounds(0.3)), forecaster(2))
    assert size(proven)["SOLUSDT"] > size(twin)["SOLUSDT"] and size(proven)["ETHUSDT"] == size(twin)["ETHUSDT"]
    wrong = AIQuant(CFG).think(s, View(cash=10_000, qty={}, value=10_000, record=rounds(-0.3)), forecaster(2))
    assert wrong.proposals == twin.proposals

    def busy(messages, shape):
        raise LLMError("busy")
    alone = AIQuant(CFG).think(s, EMPTY, Chat(CFG.llm, post=busy))
    assert alone.proposals == twin.proposals and "decided alone" in alone.reason


# ---------- in the engine ----------

def hourly_bars(conn, until, hours=1000):
    close = walk(hours, drift=0.0005)
    t = pd.date_range(end=pd.Timestamp(until) - pd.Timedelta(hours=1), periods=hours, freq="1h")
    for i, s in enumerate(CFG.symbols):
        c = close[:, i]
        store.save_bars(conn, s, "1h", pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=t), until, "test")
    return close


def test_engine_gives_the_model_to_the_agents_and_checks_old_forecasts(rig):  # noqa: F811
    close = hourly_bars(rig.conn, utc("2026-12-24 10:00"))
    now = utc("2026-12-24 10:00:01")
    q = rig.e.hourly_model(now)
    assert q == quant.state(quant.model(close), -1, CFG.symbols)
    assert rig.e.hourly[1].index[-1] == pd.Timestamp("2026-12-24 10:00", tz="UTC")      # a price is labelled with when it was known
    assert rig.e.hourly_model(now + timedelta(hours=4)) is None                          # old prices = no opinion

    rig.e.agents["AI Quant"] = ai = AIQuant(rig.cfg)
    ai.think = lambda *a: pytest.fail("not needed here")
    rig.conn.execute("INSERT INTO agent_versions VALUES (1, 'AI Quant', 1, '{}', 'x', '', '')")
    for sid, version, cycle in ((8, 1, "2026-12-22T10:00:00.000+00:00"), (8, 1, "2026-12-24T09:00:00.000+00:00")):
        rig.conn.execute("INSERT OR IGNORE INTO participants VALUES (?,?,?,?,?,?,0,0,NULL)", (sid, "AI Quant", "agent", version, 1e4, "running"))
        rig.conn.execute("INSERT INTO snapshots (session_id, cycle_at, taken_at, content) VALUES (?,?,?,?)", (sid, cycle, cycle, json.dumps({"quant": q})))
        rig.conn.execute("INSERT INTO llm_calls (session_id, participant, cycle_at, role, model, started_at, ms, prompt, answer, tokens_in, tokens_out) "
                         "VALUES (?,?,?,'forecaster','m',?,5000,'',?,1,1)",
                         (sid, "AI Quant", cycle, cycle, json.dumps({"market": "", "coins": [{"symbol": "ETH", "reason": "", "lean": 1}]})))
    rig.e.parts["AI Quant"] = {"version_id": 1}
    [(v, happened, _)] = rig.e.past_forecasts("AI Quant")                                # yesterday's forecast is not over yet
    assert v.tolist() == [0, .5, 0, 0, 0] and np.isfinite(happened).all()
    rig.e.parts["AI Quant"] = {"version_id": 2}
    assert rig.e.past_forecasts("AI Quant") == []                                        # another version earns its own trust
