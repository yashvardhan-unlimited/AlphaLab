"""The trading engine: a separate, long-running process. Closing the browser never stops it.

It is the live data collector (collect.py) plus trading:
- every quote: fill pending orders (first quote AFTER the order time) and check stop-losses
- every second: run control-panel commands, expire orders that got no fresh quote, end the session on time
- every decision interval (5 minutes; some agents skip rounds): freeze ONE market snapshot, let each participant decide on it, turn
  proposals into orders (risk-checked), and save everything
- every minute: record each participant's value (equity curve)

It is the ONLY writer of portfolios. Everything is in SQLite, so a restart continues the session
without losing money or repeating a decision.

Trading never ends by itself: if nothing is running, the engine opens a session for everyone with no end
time. "Reset" closes it (it stays in History) and opens a new one with the original money.

The control panel starts this process. By hand:
      .venv\\Scripts\\python -m alphalab.engine              run until Ctrl+C
      .venv\\Scripts\\python -m alphalab.engine --stop       ask the running engine to stop
      .venv\\Scripts\\python -m alphalab.engine --reset      start with fresh money (needed after changing rules)
      .venv\\Scripts\\python -m alphalab.engine --new-session 1h     one session with an end time (experiments)
"""
import argparse
import json
import math
import queue
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from alphalab import ledger, news, quant, stats, store
from alphalab.agents import Agent, Decision, View, baseline_agents, random_agents
from alphalab.ai_agents import ai_agents, leans
from alphalab.binance import BinanceProvider, Quote
from alphalab.calendars import fmt_ist
from alphalab.charts import chart_facts
from alphalab.collect import CAL, Collector
from alphalab.config import CryptoConfig, load_config
from alphalab.execution import Costs, buy_calc, holdings_value, liquidation_value, sell_calc
from alphalab.features import SLOW_BARS, add_features, slow_features
from alphalab.llm import Chat, LLMError
from alphalab.risk import EXITS, OrderRequest, RiskContext, check_order
from alphalab.store import iso, utc_now
from alphalab.strategies import members, strategy_agents
from alphalab.team import AgentOne

HUMAN = "Human"
RANDOM_GROUP = "Random agents"
VALUE_MAX_AGE = 120                    # seconds. A calm coin's price may not change for a while; good enough to VALUE it
AI_TOO_LATE = timedelta(minutes=10)    # an AI answer based on older prices than this is not worth having
COMMAND_WAIT = timedelta(seconds=60)   # how long a command may wait for healthy data before failing


class NotReady(Exception):
    """The command cannot run YET (e.g. prices still arriving); it stays queued and is retried."""


# ---------- commands from the control panel (validated: they cross a trust boundary) ----------

class StartSession(BaseModel):
    participants: list[str]
    minutes: int | None = Field(default=None, gt=0)           # None = until stopped
    decision_minutes: int | None = Field(default=None, gt=0)
    starting_cash: dict[str, float] = {}                       # per participant (Human / LLM agents only)


class HumanOrder(BaseModel):
    symbol: str
    side: Literal["BUY", "SELL"]
    kind: Literal["market", "limit"] = "market"
    amount_usdt: float | None = Field(default=None, gt=0)      # BUY by amount (fee included)
    pct: float | None = Field(default=None, gt=0, le=100)      # BUY: % of portfolio value; SELL: % of holding
    qty: float | None = Field(default=None, gt=0)              # SELL by quantity
    limit_price: float | None = Field(default=None, gt=0)
    stop_loss_pct: float | None = None
    reason: str = Field(min_length=3)

    @model_validator(mode="after")
    def one_size(self):
        given = [x is not None for x in (self.amount_usdt, self.pct, self.qty)]
        if sum(given) != 1:
            raise ValueError("give exactly one of amount_usdt, pct or qty")
        if self.side == "BUY" and self.qty is not None:
            raise ValueError("buy by amount_usdt or pct")
        if self.side == "SELL" and self.amount_usdt is not None:
            raise ValueError("sell by qty or pct")
        if self.kind == "limit" and self.limit_price is None:
            raise ValueError("limit orders need limit_price")
        return self


@dataclass
class PendingOrder:
    id: int
    participant: str
    created_at: datetime
    symbol: str
    side: str
    kind: str
    spend_usdt: float | None
    qty: float | None
    limit_price: float | None
    stop_loss_pct: float | None


def known_agents(cfg: CryptoConfig) -> dict[str, Agent]:
    return {a.name: a for a in named_agents(cfg) + random_agents(cfg)}


def named_agents(cfg: CryptoConfig) -> list[Agent]:
    return baseline_agents(cfg) + strategy_agents() + ai_agents(cfg) + [AgentOne(cfg)] * cfg.llm.enabled


@dataclass
class AIJob:
    """One decision of one AI agent: filled in by the background thread, then booked by the engine."""
    agent: Agent
    session_id: int
    cycle_at: datetime
    snap_id: int
    snap: dict
    view: View
    chat: Chat
    started: datetime | None = None
    finished: datetime | None = None
    decision: Decision | None = None

    @property
    def name(self) -> str:
        return self.agent.name

    def run(self, clock) -> None:
        self.started = clock()
        try:
            if self.started - datetime.fromisoformat(self.snap["taken_at"]) > AI_TOO_LATE:
                raise LLMError("the model was busy too long, prices are out of date")
            self.decision = self.agent.think(self.snap, self.view, self.chat)
        except LLMError as e:
            self.decision = Decision(reason=f"no usable answer, so hold: {e}")
        except Exception as e:                        # a bug in one agent must not stop the others
            self.decision = Decision(reason=f"error, so hold: {e!r}")
        self.finished = clock()


class AIWorker:
    """Runs AI work (decisions, and the hourly news) one after the other in a background thread, so prices and
    stop-losses never wait."""

    def __init__(self, clock):
        self.clock, self.jobs, self.done, self.busy = clock, queue.Queue(), queue.Queue(), set()
        self.thread = None

    def submit(self, job: AIJob | news.NewsJob) -> None:
        self.busy.add(job.name)
        self.jobs.put(job)
        if self.thread is None:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self) -> None:
        while True:
            job = self.jobs.get()
            job.run(self.clock)
            self.done.put(job)


class Engine(Collector):
    def __init__(self, cfg: CryptoConfig, conn, provider, connect=None, sleep=None, clock=utc_now, always_on=False):
        super().__init__(cfg, conn, provider, connect=connect, sleep=sleep or self.wait)
        self.always_on = always_on      # keep a session without an end time open for everyone
        ledger.init(conn)
        self.news_at = news.last_run(conn)            # None = never fetched
        self.clock = clock
        self.costs = Costs(cfg.fees.taker_rate, cfg.slippage_bps)
        self.fill_method = (f"live: first quote received after order time; buy at ask, sell at bid; "
                            f"+{cfg.slippage_bps:g} bps slippage; {cfg.fees.taker_rate:.3%} taker fee")
        self.agents = known_agents(cfg)
        self.ai = AIWorker(clock)
        self.recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=2000))  # for click-time fills
        self.hourly = (None, pd.DataFrame(), None)      # (newest bars, closing prices, quant.state): see hourly_model
        self.last_equity_at: datetime | None = None
        self.last_status_at: datetime | None = None
        self.load_state()

    # ---------- state (rebuilt from the database: restart-safe) ----------

    def load_state(self) -> None:
        self.session, self.parts, self.portfolios = None, {}, {}
        self.pending: dict[int, PendingOrder] = {}
        self.stops: dict[str, dict[str, float]] = defaultdict(dict)   # symbol -> {participant: stop price}
        self.stop_orders: set[tuple[str, str]] = set()
        self.day_start: dict[str, tuple] = {}
        row = self.conn.execute("SELECT id, started_at, planned_end, paused, decision_minutes, settings FROM sessions "
                                "WHERE status='running' ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            return
        sid, started, planned_end, paused, every, settings = row
        self.refuse_changed_settings(sid, every, settings)
        self.session = {"id": sid, "started_at": datetime.fromisoformat(started), "paused": bool(paused),
                        "planned_end": datetime.fromisoformat(planned_end) if planned_end else None,
                        "every": timedelta(minutes=every)}
        for name, kind, version_id, status, stop_x, cap_x in self.conn.execute(
                "SELECT name, kind, version_id, status, stop_exempt, cap_exempt FROM participants WHERE session_id=?", (sid,)):
            self.parts[name] = {"kind": kind, "version_id": version_id, "status": status,
                                "stop_exempt": bool(stop_x), "cap_exempt": bool(cap_x)}
            self.portfolios[name] = ledger.load_portfolio(self.conn, sid, name)
        for r in self.conn.execute("SELECT id, participant, created_at, symbol, side, kind, spend_usdt, qty, "
                                   "limit_price, stop_loss_pct FROM orders WHERE session_id=? AND status='pending'", (sid,)):
            o = PendingOrder(r[0], r[1], datetime.fromisoformat(r[2]), *r[3:])
            self.pending[o.id] = o
            if o.kind == "stop":
                self.stop_orders.add((o.participant, o.symbol))
        for name, symbol, price in self.conn.execute(
                "SELECT participant, symbol, stop_price FROM stops WHERE session_id=?", (sid,)):
            self.stops[symbol][name] = price
        # continue the cycle schedule: next cycle is the next multiple of the interval after the start
        elapsed = (self.clock() - self.session["started_at"]) / self.session["every"]
        self.next_cycle = self.session["started_at"] + max(0, math.ceil(elapsed)) * self.session["every"]

    def session_settings(self, every: int) -> dict:
        return {"symbols": self.cfg.symbols, "fees": self.cfg.fees.model_dump(mode="json"),
                "slippage_bps": self.cfg.slippage_bps, "risk": self.cfg.risk.model_dump(),
                "quote_max_age_seconds": self.cfg.quote_max_age_seconds, "decision_minutes": every,
                "default_cash": self.cfg.session.starting_cash}

    def refuse_changed_settings(self, sid: int, every: int, settings: str) -> None:
        """A session keeps the rules and agent settings it started with. If config.yaml was edited while the
        engine was off, continuing would mix two sets of rules in one result, so refuse instead."""
        changed = [k for k, v in self.session_settings(every).items() if json.loads(settings).get(k) != v]
        for name, saved in self.conn.execute(
                "SELECT p.name, v.settings FROM participants p JOIN agent_versions v ON v.id = p.version_id "
                "WHERE p.session_id=?", (sid,)):
            if name not in self.agents or self.agents[name].settings() != json.loads(saved):
                changed.append(name)
        if changed:
            raise RuntimeError(f"config.yaml or an agent changed while session #{sid} is still running ({', '.join(changed[:5])}). "
                               "Undo the change, or start fresh with: python -m alphalab.engine --reset")

    @property
    def rules(self) -> dict[str, tuple]:
        return {s: (step, mn) for s, step, mn in
                self.conn.execute("SELECT symbol, step_size, min_notional FROM symbol_rules")}

    def bids(self) -> dict[str, float]:
        return {s: q.bid for s, q in self.latest.items()}

    def all_priced(self) -> bool:
        """After a start, prices arrive coin by coin. Until every coin somebody holds has one, no portfolio can be
        valued, so nothing is decided, filled or stopped."""
        return len(self.latest) == len(self.cfg.symbols) or all(
            s in self.latest for p in self.portfolios.values() for s, q in p.qty.items() if q > 0)

    def value_of(self, name: str) -> float:
        p = self.portfolios[name]
        return liquidation_value(p.cash, p.qty, self.bids(), self.costs.fee_rate)

    def day_start_value(self, name: str, now: datetime) -> float:
        """Value at 00:00 UTC today (first equity record of the day), or now if there is none yet."""
        today = now.date()
        cached = self.day_start.get(name)
        if cached and cached[0] == today:
            return cached[1]
        value = ledger.first_value_today(self.conn, self.session["id"], name, now)
        if value is None:
            value = self.value_of(name)
        self.day_start[name] = (today, value)
        return value

    def risk_context(self, name: str, now: datetime) -> RiskContext:
        p, part = self.portfolios[name], self.parts[name]
        return RiskContext(cash=p.cash, qty=dict(p.qty), bids=self.bids(), value=self.value_of(name),
                           day_start_value=self.day_start_value(name, now), stop_exempt=part["stop_exempt"],
                           cap_exempt=part["cap_exempt"], participant_status=part["status"],
                           session_paused=self.session["paused"])

    # ---------- orders ----------

    def create_order(self, name: str, side: str, symbol: str, kind: str, created_at: datetime, reason: str,
                     spend_usdt=None, qty=None, limit_price=None, stop_loss_pct=None,
                     decision_id=None, command_id=None, assisted=False) -> tuple[int, str, str | None]:
        """Risk-check and record an order. Returns (order id, status, reason if rejected)."""
        problem = None
        if kind != "stop":
            if symbol not in self.cfg.symbols:
                problem = f"unknown symbol {symbol}"
            elif symbol not in self.latest:
                problem = "no live price yet"
            else:
                problem = check_order(OrderRequest(side, symbol, kind, spend_usdt or 0.0, qty or 0.0, stop_loss_pct),
                                      self.risk_context(name, created_at), self.cfg.risk)
        status = "rejected" if problem else "pending"
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO orders (session_id, participant, decision_id, command_id, created_at, symbol, side, kind, "
                "spend_usdt, qty, limit_price, stop_loss_pct, reason, assisted, status, status_reason, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (self.session["id"], name, decision_id, command_id, iso(created_at), symbol, side, kind, spend_usdt,
                 qty, limit_price, stop_loss_pct, reason, int(assisted), status, problem, iso(self.clock())))
        oid = cur.lastrowid
        if problem:
            return oid, status, problem
        o = PendingOrder(oid, name, created_at, symbol, side, kind, spend_usdt, qty, limit_price, stop_loss_pct)
        self.pending[oid] = o
        if kind == "stop":
            self.stop_orders.add((name, symbol))
        for q in list(self.recent[symbol]):         # quotes that arrived after the click but before now
            if oid not in self.pending:
                break
            self.try_fill(o, q)
        return oid, self.order_status(oid), None

    def order_status(self, oid: int) -> str:
        return self.conn.execute("SELECT status FROM orders WHERE id=?", (oid,)).fetchone()[0]

    def close_order(self, o: PendingOrder, status: str, reason: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE orders SET status=?, status_reason=?, updated_at=? WHERE id=?",
                              (status, reason, iso(self.clock()), o.id))
        self.pending.pop(o.id, None)
        if o.kind == "stop":
            self.stop_orders.discard((o.participant, o.symbol))

    def try_fill(self, o: PendingOrder, q: Quote) -> None:
        if iso(q.received_at) <= iso(o.created_at):
            return  # only a quote received strictly AFTER the order time may fill it (same millisecond = not after)
        if o.kind != "limit" and (q.received_at - o.created_at).total_seconds() > self.cfg.quote_max_age_seconds:
            return self.close_order(o, "cancelled", f"no fresh quote within {self.cfg.quote_max_age_seconds:g}s")
        if self.session["paused"] and o.kind not in EXITS:
            if o.kind == "limit":
                return  # waits while trading is paused
            return self.close_order(o, "cancelled", "all trading is paused")
        slip = self.costs.slippage_bps / 10_000
        step, min_notional = self.rules[o.symbol]
        p = self.portfolios[o.participant]
        if o.side == "BUY":
            if o.kind == "limit" and q.ask * (1 + slip) > o.limit_price:
                return
            req = OrderRequest("BUY", o.symbol, o.kind, o.spend_usdt, 0.0, o.stop_loss_pct)
        else:
            if o.kind == "limit" and q.bid * (1 - slip) < o.limit_price:
                return
            held = p.qty.get(o.symbol, 0.0)
            qty = held if o.kind in EXITS else min(o.qty, held)
            req = OrderRequest("SELL", o.symbol, o.kind, 0.0, qty)
        problem = check_order(req, self.risk_context(o.participant, q.received_at), self.cfg.risk)
        if problem:
            return self.close_order(o, "rejected", f"at fill time: {problem}")
        calc = (buy_calc(q.ask, req.spend_usdt, self.costs, step, min_notional) if o.side == "BUY"
                else sell_calc(q.bid, req.qty, self.costs, step))
        if isinstance(calc, str):
            return self.close_order(o, "rejected", calc)
        self.record_fill(o, q, calc)

    def record_fill(self, o: PendingOrder, q: Quote, calc) -> None:
        sid, now = self.session["id"], self.clock()
        p = self.portfolios[o.participant]
        held_after = p.qty.get(o.symbol, 0.0) + (calc.qty if o.side == "BUY" else -calc.qty)
        new_stop = None
        if o.side == "BUY" and o.stop_loss_pct is not None and not self.parts[o.participant]["stop_exempt"]:
            new_stop = calc.price * (1 - o.stop_loss_pct / 100)   # the latest buy sets the coin's stop
        with self.conn:  # one transaction: the fill, the order status and the stop change together
            self.conn.execute("INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                              (o.id, sid, o.participant, o.symbol, o.side, iso(q.received_at), iso(q.received_at),
                               q.bid, q.ask, q.update_id, calc.price, calc.qty, calc.notional, calc.fee,
                               calc.slippage_cost, self.fill_method))
            self.conn.execute("UPDATE orders SET status='filled', updated_at=? WHERE id=?", (iso(now), o.id))
            if new_stop is not None:
                self.conn.execute("INSERT OR REPLACE INTO stops VALUES (?,?,?,?,?)",
                                  (sid, o.participant, o.symbol, new_stop, o.id))
            if o.side == "SELL" and held_after <= 1e-12:
                self.conn.execute("DELETE FROM stops WHERE session_id=? AND participant=? AND symbol=?",
                                  (sid, o.participant, o.symbol))
        # memory is updated only after the database write succeeded
        p.apply(o.side, o.symbol, calc.qty, calc.notional, calc.fee)
        if new_stop is not None:
            self.stops[o.symbol][o.participant] = new_stop
        if o.side == "SELL" and held_after <= 1e-12:
            self.stops[o.symbol].pop(o.participant, None)
        self.pending.pop(o.id, None)
        self.stop_orders.discard((o.participant, o.symbol))

    def on_quote(self, q: Quote) -> None:
        self.recent[q.symbol].append(q)
        if self.session is None or not self.all_priced():
            return
        for o in [o for o in self.pending.values() if o.symbol == q.symbol]:
            self.try_fill(o, q)
        for name, stop in list(self.stops[q.symbol].items()):
            if q.bid <= stop and (name, q.symbol) not in self.stop_orders and self.portfolios[name].qty.get(q.symbol, 0) > 0:
                # the stop fills on the NEXT quote at the real bid (with slippage and fee), not at the stop price
                self.create_order(name, "SELL", q.symbol, "stop", q.received_at,
                                  f"stop-loss: bid {q.bid} <= stop {stop:.8g}")

    def expire_orders(self, now: datetime) -> None:
        for o in list(self.pending.values()):
            if o.kind != "limit" and (now - o.created_at).total_seconds() > self.cfg.quote_max_age_seconds:
                self.close_order(o, "cancelled", f"no fresh quote within {self.cfg.quote_max_age_seconds:g}s")

    # ---------- decision cycles ----------

    def hourly_model(self, now: datetime) -> dict | None:
        """The numbers of the Quant agents from the stored 1-hour bars. Calculated again only when a new bar has arrived."""
        newest = [store.last_bar_start(self.conn, s, "1h") for s in self.cfg.symbols]
        if newest != self.hourly[0]:
            since = now - timedelta(days=self.cfg.hourly_days)
            close = pd.DataFrame({s: store.bars_available_at(self.conn, CAL, s, "1h", now, start=since)["close"] for s in self.cfg.symbols})
            if len(close):
                close = close.asfreq("1h")
                close.index += timedelta(hours=1)                    # label a price with the time at which it was known
            state = quant.state(quant.model(close.to_numpy(float)), -1, self.cfg.symbols) if len(close) else None
            self.hourly = (newest, close, state)
        _, close, state = self.hourly
        return state if len(close) and now - close.index[-1] < timedelta(hours=3) else None      # old prices = no opinion

    def build_snapshot(self, cycle_at: datetime, now: datetime) -> dict:
        coins = {}
        since = now - timedelta(minutes=5 * (SLOW_BARS + 5))
        for s in self.cfg.symbols:
            q = self.latest.get(s)
            long = store.bars_available_at(self.conn, CAL, s, "5m", now, start=since)
            bars, feats, slow, chart = long.tail(100), {}, {}, None
            if len(bars):
                chart = chart_facts(long)
                slow = {k: (None if v != v else round(float(v), 8)) for k, v in slow_features(long).iloc[-1].items()}
                last = add_features(bars, "5m").iloc[-1]
                feats = {k: (None if v != v else round(float(v), 6)) for k, v in last.items()
                         if k not in ("open", "high", "low", "close", "volume")}
            blocker = self.trading_blocker(s, now)
            coins[s] = {"tradable": blocker is None, "blocker": blocker,
                        "bid": q.bid if q else None, "ask": q.ask if q else None,
                        "quote_received_at": iso(q.received_at) if q else None,
                        "last_5m_bar": iso(bars.index[-1]) if len(bars) else None,
                        "closes_5m": [round(float(c), 8) for c in bars["close"].tail(24)] if len(bars) else [],
                        "features": feats, "slow": slow, "chart": chart}
        return {"cycle_at": iso(cycle_at), "taken_at": iso(now), "coins": coins, "desks": self.desks(),
                "news": news.for_snapshot(self.conn, now), "quant": self.hourly_model(now)}

    def desks(self) -> dict:
        """What the Fund manager learns from: the return and the positions (in %) of each rule strategy."""
        out, bids = {}, self.bids()
        for name in (m.name for m in members()):
            if name in self.portfolios:
                p, value = self.portfolios[name], self.value_of(name)
                out[name] = {"return_pct": (value / p.starting_cash - 1) * 100,
                             "weights": {s: 100 * q * bids[s] / value for s, q in p.qty.items() if q > 0}}
        return out

    def round_number(self, cycle_at: datetime) -> int:
        return round((cycle_at - self.session["started_at"]) / self.session["every"])

    def run_cycle(self, cycle_at: datetime) -> None:
        sid, now = self.session["id"], self.clock()
        row = self.conn.execute("SELECT id, content FROM snapshots WHERE session_id=? AND cycle_at=?",
                                (sid, iso(cycle_at))).fetchone()
        if row:  # restarted in the middle of this cycle: reuse the same frozen snapshot
            snap_id, text = row
        else:
            text = json.dumps(self.build_snapshot(cycle_at, now))
            with self.conn:
                snap_id = self.conn.execute("INSERT INTO snapshots (session_id, cycle_at, taken_at, content) "
                                            "VALUES (?,?,?,?)", (sid, iso(cycle_at), iso(now), text)).lastrowid
        if not any(c["tradable"] for c in json.loads(text)["coins"].values()):
            store.log_health(self.conn, "cycle_skipped", detail=f"session {sid} {iso(cycle_at)}: no tradable data")
            return
        round_no = self.round_number(cycle_at)
        ai_jobs = []
        for name, part in self.parts.items():
            agent = self.agents.get(name)
            if agent is None or part["status"] != "running":
                continue
            last = self.conn.execute("SELECT MAX(cycle_at) FROM decisions WHERE session_id=? AND participant=?", (sid, name)).fetchone()[0]
            if last and self.round_number(datetime.fromisoformat(last)) // agent.every >= round_no // agent.every:
                continue  # not its turn, or already decided. A turn missed while the computer slept is made up for now
            p = self.portfolios[name]
            view = View(cash=p.cash, qty=dict(p.qty), value=self.value_of(name))
            if agent.uses_llm:
                if name not in self.ai.busy:             # still thinking about the last round: skip this one
                    self.add_memory(name, view)
                    if agent.forecasts:
                        view.record = self.past_forecasts(name)
                    ai_jobs.append(AIJob(agent, sid, cycle_at, snap_id, json.loads(text), view, Chat(self.cfg.llm)))
                continue
            started = self.clock()
            decision = agent.decide(json.loads(text), view, iso(cycle_at))   # each gets its own identical copy
            finished = self.clock()                                         # fill clock starts HERE
            self.book_decision(name, cycle_at, snap_id, started, finished, decision, view)
        turn = round_no // 3 % max(1, len(ai_jobs))      # another agent goes first each time (first = freshest prices)
        # agents that decide rarely come before the others: they have more to lose from a long queue
        for job in sorted(ai_jobs[turn:] + ai_jobs[:turn], key=lambda j: -j.agent.every):
            self.ai.submit(job)

    def book_decision(self, name, cycle_at, snap_id, started, finished, decision: Decision, view: View) -> None:
        """Save a decision (also HOLD) and turn its proposals into orders."""
        with self.conn:
            did = self.conn.execute(
                "INSERT INTO decisions (session_id, participant, version_id, cycle_at, snapshot_id, started_at, "
                "finished_at, proposals, reason) VALUES (?,?,?,?,?,?,?,?,?)",
                (self.session["id"], name, self.parts[name]["version_id"], iso(cycle_at), snap_id, iso(started),
                 iso(finished), json.dumps([pr.model_dump() for pr in decision.proposals]), decision.reason)).lastrowid
        for pr in decision.proposals:
            if pr.action == "BUY":
                self.create_order(name, "BUY", pr.symbol, "market", finished, pr.reason,
                                  spend_usdt=view.value * pr.size_pct / 100, stop_loss_pct=pr.stop_loss_pct,
                                  decision_id=did)
            else:
                self.create_order(name, "SELL", pr.symbol, "market", finished, pr.reason,
                                  qty=view.qty.get(pr.symbol, 0.0) * pr.size_pct / 100, decision_id=did)

    # ---------- AI agents (they think in the background, the engine books the result) ----------

    def add_memory(self, name: str, view: View) -> None:
        """What an AI agent may know about its own past: prices paid, last closed trades, its notebook."""
        sid = self.session["id"]
        fills = stats.load_fills(self.conn, sid)
        fills = fills[fills["participant"] == name]
        for s, held in view.qty.items():
            left, paid = held, 0.0
            for f in fills[(fills["symbol"] == s) & (fills["side"] == "BUY")].iloc[::-1].itertuples():
                used = min(left, f.qty)
                paid, left = paid + used * (f.notional + f.fee) / f.qty, left - used
                if left <= 1e-12:
                    break
            view.cost[s] = paid / held
        for t in stats.closed_trades(fills).tail(6).itertuples():
            how = "stop-loss" if t.exit == "stop" else "sold"
            view.closed.append(f"{t.symbol.removesuffix('USDT')} {t.pnl_pct:+.2f}% after costs ({how}). Bought because: "
                               f"{str(t.buy_reason)[:140]}")
        row = self.conn.execute("SELECT answer FROM llm_calls WHERE session_id=? AND participant=? AND error IS NULL "
                                "ORDER BY id DESC LIMIT 1", (sid, name)).fetchone()
        view.note = str(json.loads(row[0]).get("note_to_self", ""))[:800] if row else ""

    def past_forecasts(self, name: str) -> list[tuple]:
        """Every earlier forecast of this version of the agent, also from earlier rounds of the game, next to what happened."""
        out = []
        for answer, started, ms, snap in self.conn.execute(
                "SELECT c.answer, c.started_at, c.ms, s.content FROM llm_calls c "
                "JOIN participants p ON p.session_id = c.session_id AND p.name = c.participant "
                "JOIN snapshots s ON s.session_id = c.session_id AND s.cycle_at = c.cycle_at "
                "WHERE c.participant=? AND p.version_id=? AND c.role='forecaster' AND c.error IS NULL",
                (name, self.parts[name]["version_id"])):
            said = json.loads(snap).get("quant")
            said_at = pd.Timestamp(started) + timedelta(milliseconds=ms)
            if said and (row := quant.scored(said, leans(answer), said_at, self.hourly[1])):
                out.append(row)
        return out

    def fetch_news(self, now: datetime) -> None:
        """Once an hour, in the background. The agents see the headlines from the next snapshot on."""
        every = timedelta(minutes=self.cfg.news.every_minutes)
        if self.cfg.llm.enabled and news.NAME not in self.ai.busy and (self.news_at is None or now - self.news_at >= every):
            self.news_at = now
            self.ai.submit(news.next_job(self.conn, self.cfg, self.session["id"], now))

    def collect_ai(self) -> None:
        while not self.ai.done.empty():
            job = self.ai.done.get()
            name = job.name
            self.ai.busy.discard(name)
            with self.conn:
                self.conn.executemany(
                    "INSERT INTO llm_calls (session_id, participant, cycle_at, role, model, started_at, ms, prompt, answer, "
                    "error, tokens_in, tokens_out) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(job.session_id, name, iso(job.cycle_at), c.role, self.cfg.llm.model, iso(c.started_at), c.ms, c.prompt,
                      c.answer, c.error, c.tokens_in, c.tokens_out) for c in job.chat.calls])
            if isinstance(job, news.NewsJob):
                news.save(self.conn, job, self.cfg.symbols, self.clock())
            elif self.session and self.session["id"] == job.session_id:    # else the money was reset meanwhile
                self.book_decision(name, job.cycle_at, job.snap_id, job.started, job.finished, job.decision, job.view)

    def record_equity(self, now: datetime) -> None:
        bids = self.bids()
        with self.conn:
            for name, p in self.portfolios.items():
                h = holdings_value(p.qty, bids, self.costs.fee_rate)
                self.conn.execute("INSERT OR REPLACE INTO equity VALUES (?,?,?,?,?,?)",
                                  (self.session["id"], name, iso(now), p.cash, h, p.cash + h))
        self.last_equity_at = now

    def all_fresh(self, now: datetime) -> bool:
        """Can everything be VALUED? (Trading needs a newer quote, see trading_blocker.)"""
        return all(self.trading_blocker(s, now, VALUE_MAX_AGE) is None for s in self.cfg.symbols)

    def equity_interval(self, now: datetime) -> timedelta:
        """Every minute on the first day, then every 5 minutes, so months of trading stay quick to read."""
        return timedelta(minutes=1 if now - self.session["started_at"] < timedelta(days=1) else 5)

    def open_session(self, now: datetime) -> str:
        """Everyone, the original money, no end time."""
        everyone = [HUMAN] + [a.name for a in named_agents(self.cfg)] + [RANDOM_GROUP]
        return self.start_session(StartSession(participants=everyone), now)

    def wait(self, seconds: float) -> None:
        """While reconnecting, keep telling the panel that the engine is alive (and that prices are not)."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.save_status("running", utc_now())
            time.sleep(min(1.0, max(0.0, until - time.monotonic())))

    def tick(self, now: datetime) -> None:
        self.process_commands(now)
        if self.session is None and self.always_on and self.cfg.fees.confirmed_by_user and self.all_fresh(now):
            print(f"{fmt_ist(now)} | {self.open_session(now)}", flush=True)
        if self.session is None:
            return
        self.expire_orders(now)
        self.collect_ai()
        end = self.session["planned_end"]
        if end and now >= end:
            self.end_session(now)
            return
        self.fetch_news(now)
        if now >= self.next_cycle and self.all_priced():
            cycle_at = self.next_cycle
            self.next_cycle += self.session["every"] * max(1, math.ceil((now - cycle_at) / self.session["every"]))
            self.run_cycle(cycle_at)
        if (self.last_equity_at is None or now - self.last_equity_at >= self.equity_interval(now)) and self.all_fresh(now):
            self.record_equity(now)

    def periodic(self, now: datetime) -> None:
        super().periodic(now)
        self.tick(now)
        if self.last_status_at is None or now - self.last_status_at >= timedelta(seconds=1):
            self.last_status_at = now
            self.save_status("running", now)

    def save_status(self, state: str, now: datetime) -> None:
        """What the control panel shows as live: prices, data health, clock."""
        ledger.save_engine_status(self.conn, state, now, {
            "clock_offset_ms": self.clock_offset_ms,
            "blockers": {s: self.trading_blocker(s, now) for s in self.cfg.symbols},
            "quotes": {s: {"bid": q.bid, "ask": q.ask, "received_at": iso(q.received_at)}
                       for s, q in self.latest.items()}})

    def run(self, seconds: float | None = None) -> None:
        self.save_status("starting", utc_now())   # filling history can take a minute
        try:
            super().run(seconds)
        except KeyboardInterrupt:                 # Ctrl+C or --stop
            print("Engine stopped. Trading continues from here when it starts again.", flush=True)
        self.save_status("stopped", utc_now())    # not reached after a crash: then the panel restarts the engine

    # ---------- sessions ----------

    def start_session(self, cmd: StartSession, now: datetime) -> str:
        if self.session:
            raise ValueError(f"session #{self.session['id']} is already running")
        if not self.cfg.fees.confirmed_by_user:
            raise ValueError("fee rate not confirmed: set crypto.fees.confirmed_by_user: true in config.yaml")
        if not self.all_fresh(now):
            raise NotReady("market data is not healthy: " + "; ".join(
                f"{s}: {why}" for s in self.cfg.symbols if (why := self.trading_blocker(s, now, VALUE_MAX_AGE))))
        names = []
        for n in cmd.participants:
            names += [a.name for a in random_agents(self.cfg)] if n == RANDOM_GROUP else [n]
        unknown = [n for n in names if n != HUMAN and n not in self.agents]
        if unknown or not names:
            raise ValueError(f"unknown participants: {unknown}" if unknown else "no participants")
        default = self.cfg.session.starting_cash
        for n, amount in cmd.starting_cash.items():
            if amount <= 0 or n not in names:
                raise ValueError(f"bad starting cash for {n}")
            if n in self.agents and self.agents[n].kind in ("baseline", "random") and amount != default:
                raise ValueError(f"baselines and random agents always start with {default}")
        every = cmd.decision_minutes or self.cfg.session.decision_minutes
        settings = self.session_settings(every)
        end = now + timedelta(minutes=cmd.minutes) if cmd.minutes else None
        with self.conn:
            sid = self.conn.execute(
                "INSERT INTO sessions (created_at, started_at, planned_end, status, decision_minutes, settings) "
                "VALUES (?,?,?,?,?,?)", (iso(now), iso(now), iso(end) if end else None, "running", every,
                                         json.dumps(settings))).lastrowid
        for n in dict.fromkeys(names):
            agent = self.agents.get(n)
            kind = "human" if n == HUMAN else agent.kind
            version = ledger.register_version(self.conn, n if kind != "random" else RANDOM_GROUP,
                                              agent.settings()) if agent else None
            with self.conn:
                self.conn.execute("INSERT INTO participants VALUES (?,?,?,?,?,?,?,?,?)",
                                  (sid, n, kind, version, cmd.starting_cash.get(n, default), "running",
                                   int(bool(agent and agent.stop_exempt)), int(bool(agent and agent.cap_exempt)),
                                   getattr(agent, "seed", None)))
        self.load_state()
        self.next_cycle = self.session["started_at"]  # first decision right at the start (not "next after")
        self.record_equity(now)
        differs = len(set(cmd.starting_cash.values()) | {default}) > 1
        return (f"session #{sid} started with {len(self.parts)} participants"
                + (" (starting amounts differ: compare % return only)" if differs else ""))

    def end_session(self, now: datetime) -> None:
        if not self.all_fresh(now):
            store.log_health(self.conn, "session_end_waiting", detail="waiting for fresh prices to value positions")
            return
        for o in list(self.pending.values()):
            self.close_order(o, "cancelled", "session ended")
        self.record_equity(now)  # final value: positions at the bid minus the fee
        with self.conn:
            self.conn.execute("UPDATE sessions SET status='ended', ended_at=? WHERE id=?", (iso(now), self.session["id"]))
        sid = self.session["id"]
        print(f"\n=== Session #{sid} ended {fmt_ist(now)} ===")
        for r in ledger.session_summary(self.conn, sid)[:12]:
            print(f"  {r['name']:<20} {r['start']:>10.2f} -> {r['value']:>10.2f}  {r['return_pct']:+7.3f}%  "
                  f"trades {r['trades']:>3}  fees {r['fees']:.2f}")
        self.load_state()

    # ---------- control-panel commands ----------

    def process_commands(self, now: datetime) -> None:
        for cid, created, kind, payload in self.conn.execute(
                "SELECT id, created_at, kind, payload FROM commands WHERE status='new' ORDER BY id").fetchall():
            try:
                result, status = self.run_command(cid, datetime.fromisoformat(created), kind, json.loads(payload), now), "done"
            except NotReady as e:
                if now - datetime.fromisoformat(created) < COMMAND_WAIT:
                    continue  # try again on the next tick
                result, status = f"refused after waiting {COMMAND_WAIT.seconds}s: {e}", "failed"
            except Exception as e:
                result, status = f"refused: {e}", "failed"
            except KeyboardInterrupt:
                with self.conn:                   # mark it done first, or the next start would stop again
                    self.conn.execute("UPDATE commands SET status='done', result='engine stopped', processed_at=? "
                                      "WHERE id=?", (iso(now), cid))
                raise
            with self.conn:
                self.conn.execute("UPDATE commands SET status=?, result=?, processed_at=? WHERE id=?",
                                  (status, result, iso(now), cid))
            print(f"{fmt_ist(now)} | command #{cid} {kind}: {status} - {result}", flush=True)

    def run_command(self, cid: int, clicked: datetime, kind: str, payload: dict, now: datetime) -> str:
        if kind.startswith("ui_"):
            return "logged"  # panel-only actions (e.g. revealing agent decisions) are just recorded
        if kind == "start_session":
            return self.start_session(StartSession(**payload), now)
        if kind == "stop_engine":
            raise KeyboardInterrupt
        if kind == "reset":
            if not self.all_fresh(now):
                raise NotReady("prices are not live, so the old positions can't be valued")
            if self.session:
                self.end_session(now)
            return "everyone is back to the original money: " + self.open_session(now)
        if self.session is None:
            raise ValueError("no running session")
        sid = self.session["id"]
        if kind == "stop_session":
            self.session["planned_end"] = now
            self.end_session(now)
            return "session stopped" if self.session is None else "stopping as soon as prices are fresh"
        if kind in ("pause_all", "resume_all"):
            self.session["paused"] = kind == "pause_all"
            with self.conn:
                self.conn.execute("UPDATE sessions SET paused=? WHERE id=?", (int(self.session["paused"]), sid))
            return "all trading paused (stop-losses still active)" if self.session["paused"] else "trading resumed"
        name = payload.get("participant", HUMAN)
        if name not in self.parts:
            raise ValueError(f"{name} is not in this session")
        if kind in ("pause", "resume"):
            if self.parts[name]["status"] == "stopped":
                raise ValueError(f"{name} is stopped")
            self.set_status(name, "paused" if kind == "pause" else "running")
            return f"{name} {self.parts[name]['status']}"
        if not self.all_priced():
            raise ValueError("prices are still arriving after the start; try again in a few seconds")
        if kind == "close_and_stop":
            for o in [o for o in self.pending.values() if o.participant == name]:
                self.close_order(o, "cancelled", "participant closed and stopped")
            for symbol in list(self.portfolios[name].qty):
                self.create_order(name, "SELL", symbol, "close", clicked, "close all positions and stop",
                                  qty=self.portfolios[name].qty[symbol])
            self.set_status(name, "stopped")
            return f"{name}: closing all positions; stopped"
        if kind == "cancel_order":
            o = self.pending.get(int(payload["order_id"]))
            if o is None or o.participant != name:
                raise ValueError("no such pending order")
            self.close_order(o, "cancelled", "cancelled by you")
            return f"order #{o.id} cancelled"
        if kind == "human_order":
            if name != HUMAN:
                raise ValueError("orders can only be placed for Human")
            h = HumanOrder(**payload)
            value, p = self.value_of(HUMAN), self.portfolios[HUMAN]
            spend = h.amount_usdt or (value * h.pct / 100 if h.side == "BUY" else None)
            qty = h.qty or (p.qty.get(h.symbol, 0.0) * h.pct / 100 if h.side == "SELL" else None)
            oid, status, problem = self.create_order(
                HUMAN, h.side, h.symbol, h.kind, clicked, h.reason, spend_usdt=spend, qty=qty,
                limit_price=h.limit_price, stop_loss_pct=h.stop_loss_pct, command_id=cid,
                assisted=ledger.agents_revealed(self.conn, self.session["started_at"], clicked))
            return f"order #{oid} {status}" + (f": {problem}" if problem else "")
        raise ValueError(f"unknown command {kind!r}")

    def set_status(self, name: str, status: str) -> None:
        self.parts[name]["status"] = status
        with self.conn:
            self.conn.execute("UPDATE participants SET status=? WHERE session_id=? AND name=?",
                              (status, self.session["id"], name))

    def status_line(self, now: datetime) -> str:
        s = self.session
        extra = (f" | session #{s['id']}{' PAUSED' if s['paused'] else ''}, {len(self.pending)} pending"
                 if s else " | no session")
        return super().status_line(now) + extra


def main() -> None:
    ap = argparse.ArgumentParser(description="AlphaLab paper-trading engine (virtual money only)")
    ap.add_argument("--new-session", metavar="LENGTH", help="15m, 1h, 6h, 24h or forever")
    ap.add_argument("--decision-minutes", type=int)
    ap.add_argument("--no-human", action="store_true")
    ap.add_argument("--seconds", type=float, help="stop the engine after this many seconds")
    ap.add_argument("--reset", action="store_true", help="close the running session and start with fresh money")
    ap.add_argument("--stop", action="store_true", help="ask the running engine to stop")
    args = ap.parse_args()
    cfg = load_config().crypto
    conn = store.connect(cfg.db_path)
    ledger.init(conn)
    lock = ledger.engine_lock(cfg.db_path)        # held until this process ends
    if args.stop:
        if lock:
            print("No engine is running.")
        else:
            ledger.add_command(conn, "stop_engine", {})
            print("Asked the engine to stop.")
        return
    if lock is None:
        print("An engine is already running on this database.")
        return
    conn.execute("UPDATE commands SET status='failed', result='the engine was not running' "
                 "WHERE status='new' AND kind NOT IN ('pause_all', 'ui_reveal_agents', 'ui_export_csv')")
    conn.commit()                                 # a click from hours ago must not act now
    if args.reset:
        ledger.close_unfinished_session(conn)
    if args.new_session:
        units = {"m": 1, "h": 60}
        minutes = None if args.new_session == "forever" else int(args.new_session[:-1]) * units[args.new_session[-1]]
        who = ([] if args.no_human else [HUMAN]) + [a.name for a in named_agents(cfg)] + [RANDOM_GROUP]
        ledger.add_command(conn, "start_session", {"participants": who, "minutes": minutes,
                                                   "decision_minutes": args.decision_minutes})
    Engine(cfg, conn, BinanceProvider(cfg.rest_url), always_on=not args.new_session).run(args.seconds)


if __name__ == "__main__":
    main()
