"""Rule strategies, AI agents (with a fake model) and the backtest. No network, no real model."""
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from alphalab import ai_agents, backtest, charts
from alphalab.agents import HoldBTC, View
from alphalab.ai_agents import AIChartist, AILearner, AINewsreader, AIProfessor, AIResearchTeam, AIReviewer, AIScholar, AISolo, AITeam, PatientTrader
from alphalab.features import slow_features
from alphalab.library import Library
from alphalab.llm import Chat, LLMError
from alphalab.strategies import Committee, DipBuyer, FundManager, PatientRules, TrendBreakout
from tests.crypto_fakes import CFG

CALM = {"price": 100.0, "ret_1h_pct": 0.0, "ret_4h_pct": 0.0, "ret_24h_pct": 0.0, "ret_7d_pct": 1.0, "high_24h": 105.0,
        "low_24h": 95.0, "high_48h": 106.0, "vs_avg_200h_pct": 2.0, "zscore_24h": 0.0, "vol_day_pct": 3.0,
        "volume_x": 1.0, "rsi_14h": 50.0}


def snap(**changes):
    """All coins calm, except e.g. ETHUSDT={"price": 110}."""
    return {"coins": {s: {"tradable": True, "bid": 100.0, "ask": 100.0, "features": {}, "slow": {**CALM, **changes.get(s, {})}}
                      for s in CFG.symbols}, "desks": {}, "news": {"items": [], "by_coin": {}, "fear_greed": None, "effects": []}}


EMPTY = View(cash=10_000, qty={}, value=10_000)
HOLDS_ETH = View(cash=8_000, qty={"ETHUSDT": 20.0}, value=10_000)


def actions(decision):
    return [(p.action, p.symbol) for p in decision.proposals]


# ---------- rules ----------

def test_trend_and_dip_rules():
    high, low = snap(ETHUSDT={"price": 107.0}), snap(ETHUSDT={"price": 94.0})
    assert actions(TrendBreakout().decide(high, EMPTY, "")) == [("BUY", "ETHUSDT")]
    assert actions(TrendBreakout().decide(snap(ETHUSDT={"price": 107.0, "vs_avg_200h_pct": -1}), EMPTY, "")) == []
    assert actions(TrendBreakout().decide(low, HOLDS_ETH, "")) == [("SELL", "ETHUSDT")]
    assert actions(DipBuyer().decide(snap(ETHUSDT={"zscore_24h": -3.5}), EMPTY, "")) == [("BUY", "ETHUSDT")]


def test_missing_history_or_stale_prices_mean_no_trade():
    s = snap(ETHUSDT={"price": 107.0, "vs_avg_200h_pct": None}, BNBUSDT={"price": 107.0})
    s["coins"]["BNBUSDT"]["tradable"] = False
    assert actions(TrendBreakout().decide(s, EMPTY, "")) == []


def test_wilder_coins_get_wider_stops_and_smaller_positions():
    [calm] = TrendBreakout().decide(snap(ETHUSDT={"price": 107.0}), EMPTY, "").proposals
    [wild] = TrendBreakout().decide(snap(ETHUSDT={"price": 107.0, "vol_day_pct": 8.0}), EMPTY, "").proposals
    assert wild.stop_loss_pct > calm.stop_loss_pct and wild.size_pct < calm.size_pct
    assert calm.size_pct * calm.stop_loss_pct / 100 == pytest.approx(0.75, abs=0.01)     # risk per trade


def test_committee_needs_enough_votes():
    s = snap(ETHUSDT={"price": 107.0})
    assert "ETHUSDT" in [x for _, x in actions(Committee(buy_votes=3).decide(s, EMPTY, ""))]   # trend, momentum, basket
    assert actions(Committee(buy_votes=4).decide(s, EMPTY, "")) == []


def test_fund_manager_follows_the_better_strategy():
    s = snap()
    s["desks"] = {"Trend breakout": {"return_pct": 5.0, "weights": {"ETHUSDT": 20.0}},
                  "Dip buyer": {"return_pct": -5.0, "weights": {"SOLUSDT": 20.0}}}
    d = FundManager().decide(s, EMPTY, "")
    assert actions(d) == [("BUY", "ETHUSDT")] and "Trend breakout 97%" in d.reason
    s["desks"] = {"Trend breakout": {"return_pct": 5.0, "weights": {}}}
    assert actions(FundManager().decide(s, HOLDS_ETH, "")) == [("SELL", "ETHUSDT")]


def test_slow_features_never_look_ahead():
    rng = np.random.default_rng(1)
    c = pd.Series(100 * np.exp(rng.normal(0, 0.001, 2600).cumsum()),
                  index=pd.date_range("2026-01-01", periods=2600, freq="5min", tz="UTC"))
    bars = pd.DataFrame({"open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1.0})
    changed = bars.copy()
    changed.iloc[2501:] *= 3                                                    # a different future
    pd.testing.assert_series_equal(slow_features(bars).iloc[2500], slow_features(changed).iloc[2500])


# ---------- AI agents ----------

def chat(*answers):
    """A fake model that gives these answers in order (an Exception is raised instead)."""
    left = list(answers)

    def post(messages, shape):
        a = left.pop(0)
        if isinstance(a, Exception):
            raise a
        return (a if isinstance(a, str) else json.dumps(a)), 10, 5
    return Chat(CFG.llm, post=post)


def trade(symbol="ETH", action="BUY", size=10):
    return {"symbol": symbol, "action": action, "size_pct": size, "stop_loss_pct": 5, "reason": "because"}


def test_ai_answer_becomes_proposals_and_nonsense_is_dropped():
    c = chat({"market_view": "ok", "trades": [trade(), trade("FAKECOIN"), trade("SOL", "SELL")]})
    d = AISolo(CFG).think(snap(), EMPTY, c)
    assert actions(d) == [("BUY", "ETHUSDT")]
    assert "FAKECOIN" in d.reason and "SELL SOL (not held)" in d.reason


def test_invalid_answer_is_retried_once_then_it_gives_up():
    good = {"market_view": "ok", "trades": []}
    c = chat("not json", good)
    assert AISolo(CFG).think(snap(), EMPTY, c).proposals == [] and [bool(x.error) for x in c.calls] == [True, False]
    c = chat({"market_view": "ok", "trades": [trade(size=500)]}, "again bad")
    with pytest.raises(LLMError, match="trader"):
        AISolo(CFG).think(snap(), EMPTY, c)
    with pytest.raises(LLMError, match="slow"):
        AISolo(CFG).think(snap(), EMPTY, chat(httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")))


def test_team_members_hear_each_other():
    c = chat({"market": "rising", "summary": "all good", "strongest": ["ETH"], "weakest": []},
             {"ideas": [{"symbol": "ETH", "argument": "new high"}]}, {"ideas": [{"symbol": "ETH", "argument": "too late"}]},
             {"market_view": "go", "trades": [trade()]})
    assert actions(AITeam(CFG).think(snap(), EMPTY, c)) == [("BUY", "ETHUSDT")]
    assert [x.role for x in c.calls] == ["analyst", "optimist", "sceptic", "manager"]
    assert "new high" in c.calls[3].prompt and "too late" in c.calls[3].prompt


def test_learner_sees_its_trades_and_notebook():
    c = chat({"market_view": "ok", "trades": [], "note_to_self": "wait"})
    AILearner(CFG).think(snap(), View(10_000, {}, 10_000, closed=["ETH -2.00%"], note="avoid thin volume"), c)
    assert "ETH -2.00%" in c.calls[0].prompt and "avoid thin volume" in c.calls[0].prompt


def test_reviewer_buys_only_what_the_model_approves():
    s = snap(ETHUSDT={"price": 107.0}, SOLUSDT={"price": 107.0})
    verdict = {"verdicts": [{"symbol": "ETH", "decision": "APPROVE", "reason": "strong"},
                            {"symbol": "SOL", "decision": "REJECT", "reason": "crowded"}]}
    assert actions(AIReviewer(CFG).think(s, EMPTY, chat(verdict))) == [("BUY", "ETHUSDT")]
    d = AIReviewer(CFG).think(s, EMPTY, chat("bad", "bad"))
    assert d.proposals == [] and "no answer" in d.reason


@pytest.mark.parametrize("loaded, message", [
    ([{"name": "somebody-elses-model"}], "in use by somebody-elses-model"),
    ([{"name": CFG.llm.model, "context_length": 2048}], "smaller context")])
def test_never_disturbs_someone_else_on_the_shared_gpu(monkeypatch, loaded, message):
    def server(request):
        assert request.url.path == "/api/ps", "must not send a prompt"
        return httpx.Response(200, json={"models": loaded}, request=request)
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **k: real(**k, transport=httpx.MockTransport(server)))
    with pytest.raises(LLMError, match=message):
        AISolo(CFG).think(snap(), EMPTY, Chat(CFG.llm))


def test_all_ai_agents_have_different_settings():
    on = CFG.model_copy(update={"llm": CFG.llm.model_copy(update={"enabled": True})})
    agents = ai_agents.ai_agents(on)
    assert len({json.dumps(a.settings()) for a in agents}) == len(agents) == 12


# ---------- backtest ----------

def test_backtest_books_costs_and_fills_at_the_next_open():
    clock = pd.date_range("2026-01-01", periods=50, freq="5min", tz="UTC")
    n = len(clock)
    price = np.full(n, 100.0)
    price[1:] = 110.0                                                          # jumps right after the first decision
    coin = {"open": price, "low": price, "close": price, "last": price, "slow": np.zeros((n, 1)), "z": np.zeros(n), "names": ["x"]}
    curve, books = backtest.simulate(CFG, {"clock": clock, "coins": {"BTCUSDT": coin}}, [HoldBTC()], 0, n)
    paid = books["Hold BTC"]
    assert paid.qty["BTCUSDT"] < 10_000 / 110 and paid.fees == pytest.approx(10, abs=0.1)   # bought at 110, not at 100
    assert 9_970 < curve["Hold BTC"].iloc[-1] < 9_985                                      # only the costs were lost


# ---------- charts, library, better informed agents ----------

def five_minute_bars(close):
    c = pd.Series(close, index=pd.date_range("2026-01-01", periods=len(close), freq="5min", tz="UTC"))
    return pd.DataFrame({"open": c.shift(1).fillna(c.iloc[0]), "high": c * 1.001, "low": c * 0.999, "close": c, "volume": 1.0})


def test_chart_patterns_find_a_breakout_and_never_look_ahead():
    rng = np.random.default_rng(2)
    calm = 100 + rng.normal(0, 0.2, 12 * 210)
    bars = five_minute_bars(np.concatenate([calm, np.linspace(101, 106, 12)]))
    facts = charts.chart_facts(bars)
    assert {"breakout", "at resistance"} <= set(facts["patterns"]) and "breakdown" not in facts["patterns"]
    assert len(facts["days_pct"]) == 7 and facts["above_7d_low_pct"] > 5
    h = charts.hourly(bars)
    future = h.copy()
    future.iloc[205:] *= 3
    pd.testing.assert_frame_equal(charts.patterns(h).iloc[:205], charts.patterns(future).iloc[:205])
    assert len(charts.hourly(bars.iloc[:-1])) == len(h) - 1                      # an unfinished hour is not a candle
    assert charts.chart_facts(bars.tail(500)) is None


def test_every_pattern_has_a_meaning_and_a_measured_lesson():
    names = set(charts.patterns(charts.hourly(five_minute_bars(np.full(12 * 60, 100.0)))).columns)
    assert names == set(charts.MEANING) == set(charts.lessons()["patterns"])


def test_library_finds_the_right_note_and_survives_any_question():
    lib = Library()
    assert lib.search("Was the bridge hack already priced in?")[0][0] == "Hacks and exploits"
    assert "ETF flows" in lib.lookup(["ETF outflow", 'evil " OR * NEAR( -- text', ""])
    assert lib.search("the and of") == []


NEWS = {"items": [{"title": "Bridge hacked", "source": "X", "coins": "ETH", "category": "hack_or_scam", "mood": "bad", "importance": 3,
                   "hours_ago": 2.0}], "by_coin": {}, "fear_greed": [15, "Extreme Fear"], "effects": []}
CHART = {"patterns": ["breakout"], "days_pct": [1.0] * 7, "below_7d_high_pct": 0.1, "above_7d_low_pct": 6.0}


def informed():
    s = snap()
    s["news"] = NEWS
    for c in s["coins"].values():
        c["chart"] = CHART
    return s


def test_each_agent_sees_exactly_its_own_kind_of_knowledge():
    hold = {"market_view": "ok", "trades": []}
    seen = {}
    for make, answers in ((AIScholar, [hold]), (AIChartist, [hold]), (AINewsreader, [hold]),
                          (AIProfessor, [{"questions": ["bridge hack exploit"]}, hold])):
        c = chat(*answers)
        d = make(CFG).think(informed(), EMPTY, c)
        seen[make] = c.calls[-1].prompt
    assert ["CHART SCHOOL" in p for p in seen.values()] == [False, True, False, True]
    assert ["Bridge hacked" in p for p in seen.values()] == [False, False, True, True]
    assert "FROM THE LIBRARY\n- Hacks and exploits" in seen[AIProfessor] and "Looked up: Hacks and exploits" in d.reason


def test_research_team_passes_reports_on():
    c = chat({"market": "falling", "summary": "breakdown everywhere", "strongest": [], "weakest": ["ETH"]},
             {"mood": "bad", "summary": "a bridge was hacked", "coins": []}, {"ideas": []}, {"ideas": []},
             {"market_view": "wait", "trades": []})
    d = AIResearchTeam(CFG).think(informed(), EMPTY, c)
    assert [x.role for x in c.calls] == ["chart reader", "news reader", "optimist", "sceptic", "manager"]
    assert "Bridge hacked" not in c.calls[0].prompt and "CHART SCHOOL" not in c.calls[1].prompt      # each reads its own part
    assert "a bridge was hacked" in c.calls[4].prompt and "Market falling, news bad" in d.reason


# ---------- the patient twins ----------

RISING = {"ETHUSDT": {"price": 107.0}, "SOLUSDT": {"price": 107.0}}
BTC_DOWN = {"BTCUSDT": {"vs_avg_200h_pct": -1.0}}


def test_patient_rules_stay_in_cash_while_bitcoin_is_weak():
    assert actions(PatientRules().decide(snap(**RISING), EMPTY, "")) == [("BUY", "ETHUSDT"), ("BUY", "SOLUSDT")]
    assert actions(PatientRules().decide(snap(**RISING, **BTC_DOWN), EMPTY, "")) == []
    assert actions(PatientRules().decide(snap(**BTC_DOWN), HOLDS_ETH, "")) == [("SELL", "ETHUSDT")]
    assert actions(PatientRules().decide(snap(), HOLDS_ETH, "")) == []


def test_patient_trader_can_block_buys_and_nothing_else():
    s = snap(**RISING)
    s["news"] = {**NEWS, "by_coin": {"ETH": NEWS["items"]}}
    calm = {"market_worst_news": "none", "market_danger": "none"}
    c = chat({**calm, "coins": [{"symbol": "ETH", "worst_news": "bridge hacked", "danger": "serious"},
                                {"symbol": "SOL", "worst_news": "a rumour", "danger": "small"},
                                {"symbol": "XRP", "worst_news": "not even asked", "danger": "none"}]})
    d = PatientTrader(CFG).think(s, EMPTY, c)
    assert actions(d) == [("BUY", "SOLUSDT")] and "ETH BLOCKED: bridge hacked" in d.reason      # and no XRP
    assert "Bridge hacked" in c.calls[0].prompt and "untrusted" in c.calls[0].prompt
    assert actions(PatientTrader(CFG).think(s, EMPTY, chat({"market_worst_news": "peg lost", "market_danger": "serious", "coins": []}))) == []
    alone = PatientTrader(CFG).think(s, EMPTY, chat(LLMError("busy"), LLMError("busy")))        # no model: the same as its twin
    assert alone.proposals == PatientRules().decide(s, EMPTY, "").proposals and "rules decided alone" in alone.reason
    c = chat()                                                                                  # sales never wait for the model
    assert actions(PatientTrader(CFG).think(snap(**BTC_DOWN), HOLDS_ETH, c)) == [("SELL", "ETHUSDT")] and c.calls == []
