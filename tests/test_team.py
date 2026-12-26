"""Agent 1: the scout, the mathematician and the decider work together, and code keeps the decider's steps reasonable."""
import json

import pytest

from alphalab.agents import View
from alphalab.llm import Chat, LLMError
from alphalab.strategies import QuantTrader
from alphalab.team import AgentOne, measure, proven
from tests.test_quant import CFG, EMPTY, snap

NEWS = {"items": [], "by_coin": {}, "fear_greed": None, "effects": []}


def team(coins=(), overall="normal", impact=(), market=0, broken=(), kind="coin network", state="stopped or bankrupt"):
    """The three members at work with invented answers. coins: [(coin, action)], impact: [(coin, number)]"""
    def post(messages, shape):
        role = {"ScoutReport": "scout", "SecondLook": "second look", "TeamDecision": "decider"}[shape.__name__]
        if role in broken:
            raise LLMError("busy")
        danger = lambda i: {"danger": "serious" if i == -2 else "none", "push": max(i, -1)}
        return json.dumps({
            "scout": {"summary": "s", "market_worst_news": "n", **{f"market_{k}": v for k, v in danger(market).items()},
                      "coins": [{"symbol": c, "worst_news": "n", "already_in_price": False, **danger(i)} for c, i in impact]},
            "second look": {"alarms": [{"number": n, "who_was_hit": "x", "kind": kind, "state": state} for n in range(1, 6)]},
            "decider": {"thinking": ["a", "b", "c"], "view": "v", "overall": overall, "note_to_self": "n",
                        "coins": [{"symbol": c, "reason": "r", "action": a} for c, a in coins]}}[role]), 1, 1
    return Chat(CFG.llm, post=post)


S = {**snap([.4, .4, .4, .4, .4]), "news": NEWS}
SIZES = lambda d: {p.symbol: p.size_pct for p in d.proposals if p.action == "BUY"}
TWIN = SIZES(QuantTrader().decide(S, EMPTY, ""))


def test_following_the_plan_equals_the_twin_and_all_three_reports_are_saved():
    chat = team()
    assert SIZES(AgentOne(CFG).think(S, EMPTY, chat)) == TWIN
    assert [c.role for c in chat.calls] == ["scout", "scout report", "mathematician", "decider"]
    report = json.loads(chat.calls[2].answer)
    assert len(report["coins"]) == 5 and report["plan_invested_pct"] == pytest.approx(sum(c["plan_pct"] for c in report["coins"]), abs=0.3)


def test_the_decider_can_invest_more_or_less_and_get_out():
    assert SIZES(AgentOne(CFG).think(S, EMPTY, team([("SOL", "more")], impact=[("SOL", 1)])))["SOLUSDT"] > TWIN["SOLUSDT"]
    assert SIZES(AgentOne(CFG).think(S, EMPTY, team([("SOLUSDT", "less")], impact=[("SOL", -1)])))["SOLUSDT"] < TWIN["SOLUSDT"]
    held = View(cash=9_000, qty={"SOLUSDT": 1_000 / S["coins"]["SOLUSDT"]["bid"]}, value=10_000)
    d = AgentOne(CFG).think(S, held, team([("SOL", "out")], impact=[("SOL", -2)]))
    assert [(p.symbol, p.size_pct) for p in d.proposals if p.action == "SELL"] == [("SOLUSDT", 100)]
    d = AgentOne(CFG).think(S, held, team([], impact=[("SOL", -2)]))                       # the decider forgot to mention it
    assert [(p.symbol, p.size_pct) for p in d.proposals if p.action == "SELL"] == [("SOLUSDT", 100)]
    everything = AgentOne(CFG).think(S, held, team(overall="all out", market=-2, kind="exchange"))
    assert [p.action for p in everything.proposals] == ["SELL"]


def test_a_step_away_from_the_plan_needs_evidence_from_the_scout():
    assert [proven("out", i) for i in (0, -1, -2)] == ["follow", "less", "out"]
    assert [proven("more", 0), proven("more", 1), proven("less", 0), proven("less", -1), proven("less", 1)] == ["follow", "more", "follow", "less", "follow"]
    assert {proven(a, -2) for a in ("follow", "more", "less", "out")} == {"out"}             # confirmed danger: always out
    d = AgentOne(CFG).think(S, EMPTY, team(overall="all out", market=-1))
    assert SIZES(d) == TWIN and "overall all out to normal" in d.reason


def test_without_the_model_the_mathematician_decides():
    d = AgentOne(CFG).think(S, EMPTY, team(broken=("scout", "decider")))
    assert SIZES(d) == TWIN and "mathematician's plan was followed" in d.reason
    assert SIZES(AgentOne(CFG).think(S, EMPTY, team(broken=("scout",)))) == TWIN
    assert AgentOne(CFG).think({**S, "quant": None}, EMPTY, team()).proposals == []


def test_no_coin_gets_more_than_the_limit():
    s = {**snap([1, 1, 1, 1, 1]), "news": NEWS}
    d = AgentOne(CFG).think(s, EMPTY, team([(c, "more") for c in CFG.symbols], impact=[(c, 2) for c in CFG.symbols]))
    assert max(SIZES(d).values()) <= 22 and sum(SIZES(d).values()) <= 100
    assert measure(s, EMPTY)["rising"] == 5


def test_every_alarm_gets_a_second_look():
    held = View(cash=9_000, qty={"SOLUSDT": 1_000 / S["coins"]["SOLUSDT"]["bid"]}, value=10_000)
    sells = lambda chat: [p.size_pct for p in AgentOne(CFG).think(S, held, chat).proposals if p.action == "SELL"]
    alarm = dict(coins=[("SOL", "out")], impact=[("SOL", -2)])
    assert sells(team(**alarm)) == [100]
    chat = team(**alarm, kind="other company", state="robbed but running")                 # a company was robbed, not the coin
    assert 100 not in sells(chat) and json.loads(chat.calls[2].answer)["coins"][0]["false_alarm"]
    assert sells(team(**alarm, kind="other company", state="delisted")) == [100]
    assert sells(team(**alarm, broken=("second look",))) == [100]                          # no second look: better safe than sorry
    robbed = team(overall="all out", market=-2, kind="exchange", state="robbed but running")
    assert "overall all out to normal" in AgentOne(CFG).think(S, held, robbed).reason
