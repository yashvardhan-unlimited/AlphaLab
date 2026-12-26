"""Rule-based trading agents. Each one is a classic idea from trading books, written as a few lines of code.

They all use "slow" indicators (hours to days, see features.slow_features), because a round trip costs about
0.25% in fees and spread: small, fast moves can't pay for that.

A strategy answers two questions per coin:  enter(coin) - would I buy this now?   leave(coin) - would I sell it now?
Because the answers depend only on the snapshot, other agents (Committee, AI Reviewer) can ask them too.
"""
import math

import numpy as np

from alphalab import quant
from alphalab.agents import Agent, Decision, Proposal

PER_COIN_MAX = 22          # % of the portfolio; a little below the 25% risk limit


def usable(coin: dict) -> dict | None:
    """The coin's slow indicators, or None if it can't be traded or lacks history."""
    slow = coin.get("slow") or {}
    return slow if coin["tradable"] and slow and all(v is not None for v in slow.values()) else None


def stop_pct(slow: dict, days: float = 1.5) -> float:
    """A stop-loss outside normal noise: 1.5 times a normal day's move, between 2% and 15%."""
    return round(min(15.0, max(2.0, days * slow["vol_day_pct"])), 2)


class Strategy(Agent):
    kind = "agent"
    every = 3               # decide every 3rd round (15 minutes)
    max_coins = 6
    risk_pct = 0.75         # lose about this much of the portfolio if the stop-loss is hit

    def enter(self, slow: dict, snap: dict) -> str | None:
        raise NotImplementedError       # a reason to buy, or None

    def leave(self, slow: dict, snap: dict) -> str | None:
        raise NotImplementedError       # a reason to sell, or None

    def rank(self, slow: dict) -> float:
        return slow["ret_7d_pct"] / slow["vol_day_pct"]   # which coin first, if several qualify

    def settings(self):
        return {"type": type(self).__name__, "idea": " ".join(self.__doc__.split()), "every": self.every,
                "max_coins": self.max_coins, "risk_pct": self.risk_pct, **self.params}

    params: dict = {}

    def size(self, slow: dict) -> float:
        return round(min(PER_COIN_MAX, 100 * self.risk_pct / stop_pct(slow)), 2)

    def decide(self, snap, view, cycle_at):
        out, held = [], {s for s, q in view.qty.items() if q > 0}
        good = {s: slow for s, c in snap["coins"].items() if (slow := usable(c))}
        for s in sorted(held & good.keys()):
            if why := self.leave(good[s], snap):
                out.append(Proposal(symbol=s, action="SELL", size_pct=100, reason=why))
        room, cash = self.max_coins - len(held) + len(out), 100 * view.cash / view.value
        for s in sorted(good.keys() - held, key=lambda s: (-self.rank(good[s]), s)):
            size = self.size(good[s])
            if room > 0 and cash >= size and (why := self.enter(good[s], snap)):
                out.append(Proposal(symbol=s, action="BUY", size_pct=size, stop_loss_pct=stop_pct(good[s]), reason=why))
                room, cash = room - 1, cash - size
        return Decision(out, f"{len(good)} coins checked, {len(held)} held")


class TrendBreakout(Strategy):
    """Turtle-style trend following: buy a new 2-day high in a rising market, sell at a new 1-day low."""
    name = "Trend breakout"
    every = 12

    def enter(self, c, snap):
        if c["price"] > c["high_48h"] and c["vs_avg_200h_pct"] > 0:
            return f"new 48h high, {c['vs_avg_200h_pct']:+.1f}% above the 200h average"

    def leave(self, c, snap):
        if c["price"] < c["low_24h"]:
            return "new 24h low: the trend has broken"


class DipBuyer(Strategy):
    """Buy a sharp dip only while the long trend is up; sell once it is clearly above its 1-day average again."""
    name = "Dip buyer"
    params = {"entry_z": -3.0, "exit_z": 1.0}

    def rank(self, slow):
        return -slow["zscore_24h"]

    def enter(self, c, snap):
        if c["zscore_24h"] < self.params["entry_z"] and c["vs_avg_200h_pct"] > 0:
            return f"dip (z {c['zscore_24h']:.1f}) in an uptrend ({c['vs_avg_200h_pct']:+.1f}% vs 200h average)"

    def leave(self, c, snap):
        if c["zscore_24h"] > self.params["exit_z"]:
            return f"recovered (z {c['zscore_24h']:.1f})"


class VolumeSurge(Strategy):
    """Buy a strong hour with unusually heavy trading that makes a new 1-day high; sell when it loses its average."""
    name = "Volume surge"
    params = {"volume_x": 2.5, "move_x": 1.5}

    def enter(self, c, snap):
        big = c["ret_1h_pct"] > self.params["move_x"] * c["vol_day_pct"] / math.sqrt(24)
        if big and c["volume_x"] > self.params["volume_x"] and c["price"] > c["high_24h"]:
            return f"{c['ret_1h_pct']:+.1f}% in an hour on {c['volume_x']:.1f}x normal volume, new 24h high"

    def leave(self, c, snap):
        if c["zscore_24h"] < 0:
            return "back below its 24h average"


class MomentumRotation(Strategy):
    """Dual momentum: hold the 4 strongest coins of the last week, only if they also rose. Checked every 4 hours."""
    name = "Momentum rotation"
    every, max_coins = 48, 4
    params = {"keep_top": 6}

    def _place(self, c, snap):
        scores = sorted((self.rank(x) for x in map(usable, snap["coins"].values()) if x), reverse=True)
        return scores.index(self.rank(c)) + 1

    def enter(self, c, snap):
        place = self._place(c, snap)
        if place <= self.max_coins and c["ret_7d_pct"] > 0 and c["vs_avg_200h_pct"] > 0:
            return f"no. {place} by 7-day momentum ({c['ret_7d_pct']:+.1f}%)"

    def leave(self, c, snap):
        place = self._place(c, snap)
        if place > self.params["keep_top"] or c["ret_7d_pct"] <= 0:
            return f"now no. {place} by momentum, 7 days {c['ret_7d_pct']:+.1f}%"


class SafeBasket(Strategy):
    """Risk parity with a safety switch: own many coins, less of the wild ones, but only while Bitcoin is rising."""
    name = "Safe basket"
    every, max_coins, risk_pct = 48, 12, 0.6

    def enter(self, c, snap):
        btc = usable(snap["coins"]["BTCUSDT"])
        if btc and btc["vs_avg_200h_pct"] > 0.5 and c["vs_avg_200h_pct"] > 0:
            return f"Bitcoin is {btc['vs_avg_200h_pct']:+.1f}% vs its 200h average: market switched on"

    def leave(self, c, snap):
        btc = usable(snap["coins"]["BTCUSDT"])
        if btc and btc["vs_avg_200h_pct"] < -0.5:
            return "Bitcoin fell below its 200h average: market switched off"


def members() -> list[Strategy]:
    return [TrendBreakout(), DipBuyer(), VolumeSurge(), MomentumRotation(), SafeBasket()]


class Committee(Strategy):
    """Multi-agent vote: the five strategies vote on every coin. Buying and selling both need 3 votes."""
    name = "Committee"

    def __init__(self, buy_votes: int = 3, sell_votes: int = 3):
        self.members, self.params = members(), {"buy_votes": buy_votes, "sell_votes": sell_votes}

    def _votes(self, question, c, snap, needed):
        yes = [m.name for m in self.members if getattr(m, question)(c, snap)]
        return f"{len(yes)} of 5 vote for it: {', '.join(yes)}" if len(yes) >= needed else None

    def enter(self, c, snap):
        return self._votes("enter", c, snap, self.params["buy_votes"])

    def leave(self, c, snap):
        return self._votes("leave", c, snap, self.params["sell_votes"])


class FundManager(Agent):
    """Learns online: spreads its money over the five strategies, moves it towards those that earn more in this
    round (the "multiplicative weights" method), and copies their positions once an hour."""
    name, kind, every = "Fund manager", "agent", 12
    learning_rate, min_change = 0.35, 4.0      # min_change: skip trades below 4% of the portfolio (fees)

    def settings(self):
        return {"type": "FundManager", "idea": " ".join(self.__doc__.split()), "every": self.every,
                "learning_rate": self.learning_rate, "min_change": self.min_change}

    def decide(self, snap, view, cycle_at):
        desks = snap.get("desks") or {}
        if not desks:
            return Decision(reason="no strategies to follow")
        best = max(d["return_pct"] for d in desks.values())
        raw = {n: math.exp(self.learning_rate * (d["return_pct"] - best)) for n, d in desks.items()}
        trust = {n: w / sum(raw.values()) for n, w in raw.items()}
        target: dict[str, float] = {}
        for n, d in desks.items():
            for s, pct in d["weights"].items():
                target[s] = target.get(s, 0) + trust[n] * pct
        why = "trust: " + ", ".join(f"{n} {t:.0%}" for n, t in sorted(trust.items(), key=lambda x: -x[1]))
        sells, buys = [], []
        for s, coin in snap["coins"].items():
            slow = usable(coin)
            if not slow:
                continue
            want = min(PER_COIN_MAX, target.get(s, 0))
            have = 100 * view.qty.get(s, 0) * coin["bid"] / view.value
            if have > 0 and want < 0.5:
                sells.append(Proposal(symbol=s, action="SELL", size_pct=100, reason="no trusted strategy holds it; " + why))
            elif have - want > self.min_change:
                sells.append(Proposal(symbol=s, action="SELL", size_pct=round(100 * (have - want) / have, 2), reason=why))
            elif want - have > self.min_change:
                buys.append(Proposal(symbol=s, action="BUY", size_pct=round(want - have, 2),
                                     stop_loss_pct=stop_pct(slow, 2.5), reason=why))
        cash = 100 * view.cash / view.value
        kept = []
        for b in sorted(buys, key=lambda b: -b.size_pct):
            if b.size_pct <= cash:
                kept.append(b)
                cash -= b.size_pct
        return Decision(sells + kept, why)


class PatientRules(TrendBreakout):
    """Trend breakout with patience: looks only every 4 hours, buys only while Bitcoin is above its 200-hour average, and
    goes to cash when Bitcoin falls below it. The twin of Patient Trader, without the AI."""
    name = "Patient rules"
    every = 48

    def _btc(self, snap):
        btc = usable(snap["coins"]["BTCUSDT"])
        return btc["vs_avg_200h_pct"] if btc else None

    def enter(self, c, snap):
        btc, why = self._btc(snap), super().enter(c, snap)
        if why and btc is not None and btc > 0:
            return f"{why}, Bitcoin {btc:+.1f}% above its own"

    def leave(self, c, snap):
        btc = self._btc(snap)
        if btc is not None and btc < 0:
            return "Bitcoin fell below its 200h average: go to cash"
        return super().leave(c, snap)


class QuantTrader(Agent):
    """Pure mathematics, every 4 hours: a trend score per coin (four speeds, 1 to 24 days), positions sized by risk with the
    covariance of all coins, and a no-trade band against costs. No uptrend = cash. Tested on 2021 to 2026, see quant.py."""
    name, kind, every = "Quant", "agent", 48
    stop = 20.0             # a safety net for crashes only: the trend score normally leaves long before

    def settings(self):
        return {"type": "QuantTrader", "idea": " ".join(self.__doc__.split()), "every": self.every, "stop_loss_pct": self.stop,
                "speeds_hours": [list(s) for s in quant.SPEEDS], "vol_span": quant.VOL_SPAN, "cov_span": quant.COV_SPAN,
                "target_vol": quant.TARGET_VOL, "cap": quant.CAP, "band": quant.BAND, "smallest": quant.SMALLEST}

    def decide(self, snap, view, cycle_at, extra: dict[str, float] | None = None, times: dict[str, float] | None = None):
        """extra: what somebody else (AI Quant) wants to add to the trend score of a coin.
        times: by how much somebody else (Agent 1) wants to multiply the planned size of a coin."""
        q = snap.get("quant")
        if not q:
            return Decision(reason="not enough hourly price history, so hold")
        names, sd = q["symbols"], np.array(q["vol_hour"])
        score = np.clip(np.array(q["forecast"]) + [(extra or {}).get(s, 0.0) for s in names], -1, 1)
        now = np.array([view.qty.get(s, 0) * (snap["coins"][s]["bid"] or 0) / view.value for s in names])
        target = quant.target_weights(score, np.array(q["corr"]) * np.outer(sd, sd))
        if times:
            target = np.minimum(target * [times.get(s, 1.0) for s in names], quant.CAP)
            target /= max(1.0, target.sum())
        new = quant.rebalance(now, target)
        sells, buys = [], []
        for s, f, a, b in zip(names, score, now, new):
            if not snap["coins"][s]["tradable"] or a == b:
                continue
            why = f"trend score {f:+.2f}: from {a:.1%} to {b:.1%} of the portfolio"
            if b < a:
                sells.append(Proposal(symbol=s, action="SELL", size_pct=round(100 * (a - b) / a, 2), reason=why))
            else:
                buys.append((s, 100 * (b - a), why))
        # sales pay out only after this decision, so buys share the cash that is there now; the rest follows in 4 hours
        fits = min(1.0, 99.9 * view.cash / view.value / max(1e-9, sum(size for _, size, _ in buys)))
        buys = [Proposal(symbol=s, action="BUY", size_pct=round(size * fits, 2), stop_loss_pct=self.stop, reason=why)
                for s, size, why in buys if size * fits >= 100 * quant.SMALLEST]
        up = sorted(zip(score, names), reverse=True)[:3]
        return Decision(sells + buys, f"{(score > 0).sum()} of {len(names)} coins trend up; strongest: "
                        + ", ".join(f"{s.removesuffix('USDT')} {f:+.2f}" for f, s in up))


def strategy_agents() -> list[Agent]:
    return members() + [Committee(), FundManager(), PatientRules(), QuantTrader()]
