"""Participants that decide by rules (no LLM). Agents only PROPOSE; risk.py and the engine decide.

Each agent sees the same frozen snapshot (a dict, also saved to the database) and its own portfolio.
"""
import random
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from alphalab.config import CryptoConfig


class Proposal(BaseModel):
    """One proposed trade. BUY size = % of portfolio value; SELL size = % of the coin held (100 = all)."""
    symbol: str
    action: Literal["BUY", "SELL"]
    size_pct: float = Field(gt=0, le=100)
    stop_loss_pct: float | None = None
    reason: str


@dataclass
class Decision:
    proposals: list[Proposal] = field(default_factory=list)   # empty = HOLD
    reason: str = ""


@dataclass
class View:
    """What an agent knows about its own portfolio at decision time."""
    cash: float
    qty: dict[str, float]
    value: float
    # only filled in for the AI agents:
    cost: dict[str, float] = field(default_factory=dict)      # average price paid per coin, fees included
    closed: list[str] = field(default_factory=list)           # its last closed trades, in words
    note: str = ""                                            # what it wrote to itself last time
    record: list[tuple] = field(default_factory=list)         # AI Quant: its old forecasts and what happened (quant.scored)


class Agent:
    name = "agent"
    kind = "baseline"         # baseline | random | agent
    stop_exempt = False
    cap_exempt = False
    every = 1            # decide at every n-th decision round
    uses_llm = False     # True = decides in the background, see ai_agents.py
    forecasts = False    # True = its forecasts are compared with real prices, see quant.scored

    def settings(self) -> dict:
        """Everything that defines this agent's behaviour. A change here = a new version."""
        raise NotImplementedError

    def decide(self, snap: dict, view: View, cycle_at: str) -> Decision:
        raise NotImplementedError


class HoldBTC(Agent):
    """Buy BTC with all cash at the first decision, then never trade. Benchmark: exempt from stop-loss
    and the 25% per-coin cap (otherwise it could not be 'hold BTC')."""
    name, stop_exempt, cap_exempt = "Hold BTC", True, True

    def settings(self):
        return {"type": "hold", "symbol": "BTCUSDT"}

    def decide(self, snap, view, cycle_at):
        if view.qty.get("BTCUSDT", 0) > 0:
            return Decision(reason="holding BTC")
        return Decision([Proposal(symbol="BTCUSDT", action="BUY", size_pct=100, reason="initial buy")], "initial buy")


class EqualWeightHold(Agent):
    """Split cash equally across all coins at the first decision, then never trade. Exempt from stop-loss."""
    name, stop_exempt = "Equal-weight hold", True

    def __init__(self, symbols: list[str]):
        self.symbols = symbols

    def settings(self):
        return {"type": "equal_weight_hold", "symbols": self.symbols}

    def decide(self, snap, view, cycle_at):
        missing = [s for s in self.symbols if view.qty.get(s, 0) <= 0]
        if len(missing) < len(self.symbols):  # already bought (a failed coin is not retried mid-session)
            return Decision(reason="holding")
        share = 100 / len(self.symbols)
        return Decision([Proposal(symbol=s, action="BUY", size_pct=share, reason="initial equal-weight buy")
                         for s in self.symbols], "initial buy")


class MeanReversion(Agent):
    """Buy a coin when its price is far below its recent average (z-score), sell when it recovers."""
    name = "Mean reversion"

    def __init__(self, cfg: CryptoConfig):
        self.p = cfg.baselines.mean_reversion

    def settings(self):
        return {"type": "zscore_mean_reversion", **self.p.model_dump()}

    def decide(self, snap, view, cycle_at):
        out, notes = [], []
        for symbol, coin in snap["coins"].items():
            z = coin.get("features", {}).get("zscore_20")
            if z is None or not coin["tradable"]:
                continue
            held = view.qty.get(symbol, 0) > 0
            if not held and z < self.p.entry_z:
                out.append(Proposal(symbol=symbol, action="BUY", size_pct=self.p.size_pct,
                                    stop_loss_pct=self.p.stop_loss_pct, reason=f"z-score {z:.2f} < {self.p.entry_z}"))
            elif held and z > self.p.exit_z:
                out.append(Proposal(symbol=symbol, action="SELL", size_pct=100, reason=f"z-score {z:.2f} > {self.p.exit_z}"))
            notes.append(f"{symbol.removesuffix('USDT')} z={z:.2f}")
        return Decision(out, "; ".join(notes) or "no data")


class RandomAgent(Agent):
    """Trades at random with a fixed chance per decision. Shows how much a result could be pure luck.
    The random numbers depend only on (seed, cycle time), so a restart replays exactly the same choices."""
    kind = "random"

    def __init__(self, cfg: CryptoConfig, index: int):
        self.p = cfg.baselines.random
        self.seed = self.p.base_seed + index
        self.name = f"random-{index:03d}"

    def settings(self):
        return {"type": "random", **self.p.model_dump(exclude={"count"})}  # one version for the whole group

    def decide(self, snap, view, cycle_at):
        rng = random.Random(f"{self.seed}|{cycle_at}")
        if rng.random() >= self.p.trade_prob:
            return Decision(reason="no trade this time")
        tradable = sorted(s for s, c in snap["coins"].items() if c["tradable"])
        if not tradable:
            return Decision(reason="nothing tradable")
        symbol = rng.choice(tradable)
        if view.qty.get(symbol, 0) > 0:
            return Decision([Proposal(symbol=symbol, action="SELL", size_pct=100, reason="random sell")], "random sell")
        size = round(rng.uniform(self.p.size_pct_min, self.p.size_pct_max), 2)
        return Decision([Proposal(symbol=symbol, action="BUY", size_pct=size, stop_loss_pct=self.p.stop_loss_pct,
                                  reason="random buy")], "random buy")


def baseline_agents(cfg: CryptoConfig) -> list[Agent]:
    return [HoldBTC(), EqualWeightHold(cfg.symbols), MeanReversion(cfg)]


def random_agents(cfg: CryptoConfig) -> list[Agent]:
    return [RandomAgent(cfg, i) for i in range(cfg.baselines.random.count)]
