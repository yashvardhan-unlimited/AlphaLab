"""Agents that think with a local language model. They only PROPOSE; risk.py and the engine decide.

They differ in exactly one thing each, so the comparison teaches something:
  AI Solo      market numbers only
  AI Scholar   + the playbook (lessons from trading books)
  AI Thinker   + the playbook + must argue for and against each coin before deciding
  AI Learner   + the playbook + its own past trades and a notebook it writes for itself
  AI Team      four roles talk to each other: analyst, optimist, sceptic, portfolio manager
  AI Reviewer  the rule strategies propose, the model only says yes or no
"""
from typing import Literal

from pydantic import BaseModel, Field

from alphalab.agents import Agent, Decision, Proposal
from alphalab.config import ROOT, CryptoConfig
from alphalab.llm import Chat, LLMError
from alphalab.strategies import Committee, usable

PLAYBOOK = (ROOT / "alphalab" / "playbook.md").read_text(encoding="utf-8")

RULES = """You manage a virtual 10,000 USDT crypto portfolio in a paper-trading experiment. Goal: the best return after costs over the coming hours and days.
Rules:
- Spot only: you can buy coins with cash and sell coins you hold. No short selling, no borrowing.
- Every trade costs 0.1% fee plus about 0.03% spread and slippage. A buy and a later sale cost about 0.25% together.
- At most {cap}% of the portfolio in one coin. Every BUY needs stop_loss_pct between 2 and 15.
- BUY size_pct = % of the whole portfolio. SELL size_pct = % of the coin you hold (100 = all).
- You decide every 15 minutes, so there is no hurry. An empty trades list (hold) is the normal answer. At most 3 trades.
- Use only the numbers given. Never invent prices or news. Keep every text under 40 words."""

LEGEND = ("Meaning: 1h/4h/24h/7d = price change over that time. trend = distance from the 200-hour average. z = distance from "
          "the 24-hour average in standard deviations (below -2 = sharp dip). volume = last hour compared with normal. "
          "normal day = usual size of one day's move.")


class Trade(BaseModel):
    symbol: str
    action: Literal["BUY", "SELL"]
    size_pct: float = Field(gt=0, le=100)
    stop_loss_pct: float = Field(default=5, ge=0, le=20)
    reason: str


class Plan(BaseModel):
    market_view: str
    trades: list[Trade] = Field(max_length=3)


class Candidate(BaseModel):
    symbol: str
    case_for: str
    case_against: str
    score: int = Field(ge=0, le=10)


class PlanWithSteps(BaseModel):
    candidates: list[Candidate] = Field(max_length=8)      # filled in BEFORE the trades: reasoning comes first
    market_view: str
    trades: list[Trade] = Field(max_length=3)


class PlanWithNote(Plan):
    note_to_self: str


class Idea(BaseModel):
    symbol: str
    argument: str


class Analysis(BaseModel):
    market: Literal["rising", "falling", "sideways"]
    summary: str
    strongest: list[str] = Field(max_length=4)
    weakest: list[str] = Field(max_length=4)


class Opinion(BaseModel):
    ideas: list[Idea] = Field(max_length=4)


class Verdict(BaseModel):
    symbol: str
    decision: Literal["APPROVE", "REJECT"]
    reason: str


class Verdicts(BaseModel):
    verdicts: list[Verdict]


def market_text(snap: dict) -> str:
    lines = []
    for s, coin in snap["coins"].items():
        c = usable(coin)
        if c is None:
            lines.append(f"{s.removesuffix('USDT')} not tradable now")
            continue
        up = "UP" if c["vs_avg_200h_pct"] > 0 else "DOWN"
        lines.append(f"{s.removesuffix('USDT')}: 1h {c['ret_1h_pct']:+.1f}%, 4h {c['ret_4h_pct']:+.1f}%, 24h {c['ret_24h_pct']:+.1f}%, "
                     f"7d {c['ret_7d_pct']:+.1f}%, trend {up} {c['vs_avg_200h_pct']:+.1f}%, z {c['zscore_24h']:+.1f}, "
                     f"RSI {c['rsi_14h']:.0f}, volume {c['volume_x']:.1f}x, normal day {c['vol_day_pct']:.1f}%"
                     + (", NEW 24h HIGH" if c["price"] > c["high_24h"] else ", NEW 24h LOW" if c["price"] < c["low_24h"] else ""))
    return "MARKET\n" + "\n".join(lines) + "\n" + LEGEND


def portfolio_text(snap: dict, view) -> str:
    lines = [f"MY PORTFOLIO: {view.value:.0f} USDT, cash {100 * view.cash / view.value:.0f}%"]
    for s, q in view.qty.items():
        bid = snap["coins"][s]["bid"]
        cost = view.cost.get(s)
        gain = f", {100 * (bid / cost - 1):+.2f}% since I bought" if cost else ""
        lines.append(f"- {s.removesuffix('USDT')}: {100 * q * bid / view.value:.1f}% of portfolio{gain}")
    return "\n".join(lines) + ("" if view.qty else "\n- no coins")


class AIAgent(Agent):
    kind = "agent"
    uses_llm = True
    every = 3                       # every 15 minutes
    playbook = False

    def __init__(self, cfg: CryptoConfig):
        self.cfg, self.symbols = cfg.llm, cfg.symbols
        self.rules = RULES.format(cap=int(cfg.risk.max_position_pct - 3))
        self.system = self.rules + ("\n\n" + PLAYBOOK if self.playbook else "")

    def settings(self):
        return {"type": type(self).__name__, "idea": " ".join(self.__doc__.split()), "model": self.cfg.model,
                "temperature": 0, "seed": self.cfg.seed, "every": self.every, "prompt": self.system}

    def think(self, snap: dict, view, chat: Chat) -> Decision:
        """Runs in a background thread, so slow answers never delay prices or stop-losses."""
        raise NotImplementedError

    def to_decision(self, plan: Plan | PlanWithSteps, view, intro: str = "") -> Decision:
        """Turn the model's answer into proposals. Impossible trades are dropped, and we say so."""
        out, dropped, seen = [], [], set()
        for t in plan.trades:
            s = t.symbol.upper().removesuffix("USDT") + "USDT"
            if s not in self.symbols or s in seen:
                dropped.append(f"{t.action} {t.symbol} (unknown or repeated coin)")
            elif t.action == "SELL" and view.qty.get(s, 0) <= 0:
                dropped.append(f"SELL {t.symbol} (not held)")
            else:
                seen.add(s)
                out.append(Proposal(symbol=s, action=t.action, size_pct=t.size_pct, reason=t.reason,
                                    stop_loss_pct=t.stop_loss_pct if t.action == "BUY" else None))
        out.sort(key=lambda p: p.action == "BUY")            # sales first: they free cash
        return Decision(out, intro + plan.market_view + (f" [ignored: {'; '.join(dropped)}]" if dropped else ""))


class AISolo(AIAgent):
    """One language model that sees only the market numbers and its own portfolio."""
    name = "AI Solo"

    def think(self, snap, view, chat):
        return self.to_decision(chat.ask("trader", self.system, f"{market_text(snap)}\n\n{portfolio_text(snap, view)}", Plan), view)


class AIScholar(AISolo):
    """Like AI Solo, but it has studied the playbook: lessons from classic trading books."""
    name, playbook = "AI Scholar", True


class AIThinker(AIAgent):
    """Like AI Scholar, but it must argue for AND against each candidate and score it before it may decide."""
    name, playbook = "AI Thinker", True

    def think(self, snap, view, chat):
        user = (f"{market_text(snap)}\n\n{portfolio_text(snap, view)}\n\nFirst fill in candidates: every coin you hold, plus at most "
                "3 you might buy. Give the case for, the case against, and a score from 0 (sell or avoid) to 10 (excellent, clearly "
                "worth the 0.25% cost). Buy only scores of 8 or more. Sell a coin you hold only if it scores 3 or less.")
        plan = chat.ask("trader", self.system, user, PlanWithSteps)
        scores = ", ".join(f"{c.symbol} {c.score}" for c in plan.candidates)
        return self.to_decision(plan, view, f"Scores: {scores or 'none'}. ")


class AILearner(AIAgent):
    """Like AI Scholar, but it also reviews its own past trades and keeps a notebook for itself."""
    name, playbook = "AI Learner", True

    def think(self, snap, view, chat):
        past = "\n".join(f"- {t}" for t in view.closed) or "- none yet"
        user = (f"{market_text(snap)}\n\n{portfolio_text(snap, view)}\n\nMY LAST CLOSED TRADES\n{past}\n\n"
                f"MY NOTEBOOK\n{view.note or 'empty'}\n\nLearn from your own trades. In note_to_self write what to remember "
                "next time (it replaces the notebook, at most 80 words).")
        plan = chat.ask("trader", self.system, user, PlanWithNote)
        return self.to_decision(plan, view)          # the note is read back from the saved answer next time


class AITeam(AIAgent):
    """Multi-agent team: an analyst describes the market, an optimist and a sceptic argue, a manager decides."""
    name, playbook = "AI Team", True

    def settings(self):
        return {**super().settings(), "roles": self.ROLES}

    ROLES = {
        "analyst": "You are the market ANALYST of a crypto trading team. Describe the market from the numbers. Do not propose trades.",
        "optimist": "You are the OPTIMIST of a crypto trading team. Give the best evidence-based arguments for buying or keeping "
                    "up to 4 coins. If nothing deserves it, return no ideas.",
        "sceptic": "You are the SCEPTIC (risk officer) of a crypto trading team. Attack the optimist's ideas and the current positions: "
                   "what would make each one lose money? Name up to 4 coins to avoid or sell, with the reason.",
        "manager": "You are the PORTFOLIO MANAGER of a crypto trading team. Weigh the optimist against the sceptic and decide."}

    def think(self, snap, view, chat):
        base = f"{market_text(snap)}\n\n{portfolio_text(snap, view)}"
        a = chat.ask("analyst", f"{self.ROLES['analyst']}\n{LEGEND}", base, Analysis)
        talk = f"{base}\n\nANALYST: the market is {a.market}. {a.summary} Strongest: {', '.join(a.strongest)}. Weakest: {', '.join(a.weakest)}."
        for role in ("optimist", "sceptic"):
            said = chat.ask(role, f"{self.ROLES[role]}\n\n{self.system}", talk, Opinion)
            talk += f"\n\n{role.upper()}: " + (" | ".join(f"{i.symbol}: {i.argument}" for i in said.ideas) or "no ideas")
        return self.to_decision(chat.ask("manager", f"{self.ROLES['manager']}\n\n{self.system}", talk, Plan), view,
                                f"Market {a.market}. ")


class AIReviewer(AIAgent):
    """Code and AI together: the five rule strategies propose buys, the model approves or rejects each one. Sales follow the rules."""
    name, playbook = "AI Reviewer", True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.proposer = Committee(buy_votes=1, sell_votes=3)

    def settings(self):
        return {**super().settings(), "proposer": self.proposer.params}

    def think(self, snap, view, chat):
        plan = self.proposer.decide(snap, view, "")
        buys = [p for p in plan.proposals if p.action == "BUY"][:4]
        sells = [p for p in plan.proposals if p.action == "SELL"]
        if not buys:
            return Decision(sells, "no buy proposals to review")
        listed = "\n".join(f"- {p.symbol}: buy {p.size_pct}% with stop-loss {p.stop_loss_pct}%. Reason: {p.reason}" for p in buys)
        try:
            answer = chat.ask("reviewer", self.system, f"{market_text(snap)}\n\n{portfolio_text(snap, view)}\n\nPROPOSED BUYS\n{listed}\n\n"
                              "You review proposals from trading rules. For each one answer APPROVE or REJECT. Reject weak or crowded "
                              "ideas; approve ones worth the cost.", Verdicts)
        except LLMError as e:
            return Decision(sells, f"buys rejected, no answer from the model ({e})")
        said = {v.symbol.upper().removesuffix("USDT") + "USDT": v for v in answer.verdicts}
        ok = [p for p in buys if p.symbol in said and said[p.symbol].decision == "APPROVE"]
        for p in ok:
            p.reason = f"approved: {said[p.symbol].reason} (proposal: {p.reason})"
        text = "; ".join(f"{p.symbol.removesuffix('USDT')} {said[p.symbol].decision}: {said[p.symbol].reason}" if p.symbol in said
                         else f"{p.symbol.removesuffix('USDT')} REJECT: no verdict" for p in buys)
        return Decision(sells + ok, text)


def ai_agents(cfg: CryptoConfig) -> list[AIAgent]:
    return [AISolo(cfg), AIScholar(cfg), AIThinker(cfg), AILearner(cfg), AITeam(cfg), AIReviewer(cfg)] if cfg.llm.enabled else []
