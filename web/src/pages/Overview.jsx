import { useEffect, useRef, useState } from "react";
import { usePoll } from "../api.js";
import { EquityChart } from "../charts.jsx";
import { coin, dateTime, duration, num, pct, price, timeSeconds, tone } from "../format.js";
import { ActionButton, Dialog, Empty, Money, Panel, useApp, Who } from "../ui.jsx";
import { Leaderboard, LuckWarning } from "./shared.jsx";

function Price({ symbol, quote, blocked }) {
  const last = useRef(quote?.bid);
  const [move, setMove] = useState("");
  useEffect(() => {
    if (quote && last.current && quote.bid !== last.current) setMove(quote.bid > last.current ? "up" : "down");
    last.current = quote?.bid;
  }, [quote?.bid]);
  return (
    <a className="price" href={`#/trade/${symbol}`} title={`Trade ${coin(symbol)}`}>
      <span>{coin(symbol)}</span>
      <b className={move}>{price(quote?.bid)}</b>
      <small>{blocked ? "not live" : `spread ${quote ? num(((quote.ask - quote.bid) / quote.bid) * 10_000, 2) : "–"} bps`}</small>
    </a>
  );
}

function Account({ a, running, hidden }) {
  const status = running ? a.status : "finished";
  return (
    <a className="account" href={a.name === "Human" ? "#/trade" : `#/agents/${encodeURIComponent(a.name)}`}>
      <header><Who name={a.name} version={a.version} /><span className={`status ${status}`}>{status}</span></header>
      <div className="value"><Money value={a.value} /><b className={tone(a.return_pct)}>{pct(a.return_pct)}</b></div>
      <dl>
        <dt>Profit/loss</dt><dd className={tone(a.pnl)}><Money value={a.pnl} sign /></dd>
        <dt>Today</dt><dd className={tone(a.today)}><Money value={a.today} sign /></dd>
        <dt>Started with</dt><dd><Money value={a.start} /></dd>
        <dt>Fees paid</dt><dd><Money value={a.fees} /></dd>
        <dt>Open positions</dt><dd>{a.positions ? a.positions.length : hidden ? "hidden" : "–"}</dd>
      </dl>
      {a.stop_exempt && <small className="muted">No stop-loss (exempt baseline)</small>}
    </a>
  );
}

export default function Overview() {
  const { live, setup } = useApp();
  const { engine, session, accounts, hidden, now } = live.data;
  const results = usePoll(session && `results/${session.id}`, session?.status === "running" ? 10_000 : 0);
  const [ending, setEnding] = useState(false);
  const running = session?.status === "running";
  const quotes = Object.values(engine.quotes);
  const newest = quotes.length ? Math.max(...quotes.map((q) => new Date(q.received_at))) : null;

  return (
    <>
      <div className="prices">
        {setup.symbols.map((s) => <Price key={s} symbol={s} quote={engine.quotes[s]} blocked={!engine.alive || engine.blockers[s]} />)}
      </div>
      <p className="health">
        <span className={engine.alive ? "dot good" : "dot bad"} />
        {engine.alive ? "Engine running" : "Engine not running"}
        <span>Last price {newest ? timeSeconds(newest) : "–"} IST</span>
        <span>Clock {engine.clock_offset_ms === null ? "unknown" : `${num(Math.abs(engine.clock_offset_ms), 0)} ms ${engine.clock_offset_ms >= 0 ? "ahead of" : "behind"} the exchange`}</span>
        <span>LLM not used yet</span>
      </p>

      {!session ? (
        <Panel><Empty>No sessions yet. <a href="#/new">Start your first session</a></Empty></Panel>
      ) : (
        <>
          <div className="page-title">
            <div>
              <h1>Session {session.id}</h1>
              <p className="muted">
                {running ? `Started ${dateTime(session.started_at)} IST, decisions every ${session.decision_minutes} min`
                  : `Finished ${dateTime(session.ended_at)} IST after ${duration(new Date(session.ended_at) - new Date(session.started_at))}`}
              </p>
            </div>
            {running ? <button type="button" className="button" onClick={() => setEnding(true)}>End session</button>
              : <a className="button primary" href="#/new">New session</a>}
          </div>
          <div className="accounts">{accounts.map((a) => <Account key={a.name} a={a} running={running} hidden={hidden} />)}</div>
          {results.data && (
            <>
              <Panel title="Return after fees" aside={results.data.curve.length > 0 && `Recorded ${dateTime(results.data.curve.at(-1).t)} IST`}>
                <EquityChart curve={results.data.curve} names={accounts.map((a) => a.name)} />
              </Panel>
              <Panel title="Leaderboard">
                <Leaderboard board={results.data.board} />
                <LuckWarning results={results.data} />
              </Panel>
            </>
          )}
          <p className="muted small">“Today” starts at 05:30 IST (00:00 UTC), when the daily loss limit resets.</p>
        </>
      )}
      {ending && (
        <Dialog title={`End session ${session.id}?`} onClose={() => setEnding(false)}
          actions={<ActionButton kind="stop_session" done="Session ended" className="danger" onDone={() => setEnding(false)}>End session</ActionButton>}>
          <p>It has run for {duration(new Date(now) - new Date(session.started_at))}. Waiting orders are cancelled and open positions are valued at the
            current bid minus the fee. An ended session can't be continued.</p>
        </Dialog>
      )}
    </>
  );
}
