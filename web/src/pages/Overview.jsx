import { useEffect, useRef, useState } from "react";
import { RotateCcw } from "lucide-react";
import { usePoll } from "../api.js";
import { coin, dateTime, GROUPS, num, pct, price, timeSeconds, tone } from "../format.js";
import { ActionButton, Dialog, Empty, Money, Note, Panel, useApp, Who } from "../ui.jsx";
import { GroupedChart, Leaderboard, LuckWarning } from "./shared.jsx";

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
  const { engine, session, accounts, hidden, llm, ai } = live.data;
  const results = usePoll(session && `results/${session.id}`, session?.status === "running" ? 10_000 : 0);
  const [resetting, setResetting] = useState(false);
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
        {llm ? <span className={llm.last_error ? "down" : ""} title={llm.last_error ?? undefined}>AI {llm.model}: {llm.calls} calls, {num(llm.avg_ms / 1000, 1)} s each{llm.failed > 0 && `, ${llm.failed} failed`}</span> : <span>AI not used yet</span>}
        {ai.rounds > 0 && <span className={ai.missed ? "down" : ""}>AI missed {ai.missed} of {ai.rounds} rounds</span>}
      </p>

      {!session ? (
        <Panel><Empty>Trading opens by itself as soon as live prices arrive.</Empty></Panel>
      ) : (
        <>
          <div className="page-title">
            <div>
              <h1>Accounts</h1>
              <p className="muted">
                {running ? `Since ${dateTime(session.started_at)} IST. Decisions every ${session.decision_minutes} minutes or more, depending on the agent.`
                  : `Final values of ${dateTime(session.ended_at)} IST. A new round opens as soon as live prices arrive.`}
              </p>
            </div>
            {running && <button type="button" className="button" onClick={() => setResetting(true)}><RotateCcw size={16} />Reset money</button>}
          </div>
          {results.data && (
            <>
              <Panel title="Return after fees" aside={results.data.curve.length > 0 && `Recorded ${dateTime(results.data.curve.at(-1).t)} IST`}>
                <GroupedChart results={results.data} />
              </Panel>
              <Panel title="Leaderboard">
                <Leaderboard board={results.data.board} />
                <LuckWarning results={results.data} />
                {ai.missed > ai.rounds / 10 && (
                  <Note kind="warn">The AI gave no answer in {ai.missed} of {ai.rounds} rounds, so this table says little about the AI agents.</Note>
                )}
              </Panel>
            </>
          )}
          {GROUPS.map(([g, title]) => {
            const people = accounts.filter((a) => a.group === g);
            return people.length > 0 && (
              <section key={g} className="account-group">
                <h2>{title}</h2>
                <div className="accounts">{people.map((a) => <Account key={a.name} a={a} running={running} hidden={hidden} />)}</div>
              </section>
            );
          })}
          <p className="muted small">“Today” starts at 05:30 IST (00:00 UTC), when the daily loss limit resets.</p>
        </>
      )}
      {resetting && (
        <Dialog title="Reset everyone's money?" onClose={() => setResetting(false)}
          actions={<ActionButton kind="reset" done={`Everyone is back to ${num(setup.starting_cash, 0)} USDT`} className="danger" onDone={() => setResetting(false)}>Reset money</ActionButton>}>
          <p>You and all agents go back to {num(setup.starting_cash, 0)} USDT with no positions, and trading carries on straight away. Waiting orders are cancelled.</p>
          <p className="muted">The results so far stay in History. You can't go back to the old positions.</p>
        </Dialog>
      )}
    </>
  );
}
