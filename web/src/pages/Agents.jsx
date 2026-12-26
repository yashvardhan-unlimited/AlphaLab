import { useState } from "react";
import { EyeOff } from "lucide-react";
import { usePoll } from "../api.js";
import { coin, dateTime, GROUPS, num, pct, price, tone } from "../format.js";
import Team from "./Team.jsx";
import { ActionButton, Dialog, Empty, Money, Note, Panel, Segmented, Table, useApp, Who } from "../ui.jsx";

function Detail({ name, running, minTrades }) {
  const { data: a, error, reload } = usePoll(`agent/${encodeURIComponent(name)}`, running ? 4000 : 0);
  const [closing, setClosing] = useState(false);
  const [filter, setFilter] = useState("all");
  if (error && !a) return <Note kind="bad">{error.message}</Note>;
  if (!a) return <p className="muted">Loading…</p>;
  const s = a.stats, active = running && a.status !== "stopped";
  const decisions = a.decisions?.filter((d) => filter === "all" || (filter === "HOLD" ? d.side === "HOLD" : filter === "rejected" ? d.status === "rejected" : d.side !== "HOLD"));
  return (
    <div className="agent-detail">
      <div className="page-title">
        <div><h1><Who name={a.name} version={a.version} /></h1><span className={`status ${running ? a.status : "finished"}`}>{running ? a.status : "finished"}</span></div>
        {active && (
          <div className="buttons">
            {a.status === "paused" ? <ActionButton kind="resume" payload={{ participant: name }} done={`${name} resumed`} onDone={reload}>Resume</ActionButton>
              : <ActionButton kind="pause" payload={{ participant: name }} done={`${name} paused. Its stop-losses keep working.`} onDone={reload} title="No new trades. Stop-losses keep working.">Pause</ActionButton>}
            <button type="button" className="button danger-text" onClick={() => setClosing(true)}>Close all and stop</button>
          </div>
        )}
      </div>
      {a.settings.idea && <p className="agent-idea">{a.settings.idea}</p>}
      <div className="figures">
        <div><small>Value</small><b><Money value={a.account.value} /></b></div>
        <div><small>Profit/loss</small><b className={tone(a.account.pnl)}><Money value={a.account.pnl} sign /></b><small className={tone(a.account.pnl)}>{pct(a.account.return_pct)}</small></div>
        <div><small>Fees</small><b><Money value={a.account.fees} /></b></div>
        <div><small>Closed trades</small><b>{s.closed}</b></div>
        <div><small>Win rate</small><b>{s.win_rate_pct === null ? "–" : `${num(s.win_rate_pct, 0)}%`}</b></div>
        <div><small>Average win / loss</small><b>{pct(s.avg_win_pct)} / {pct(s.avg_loss_pct)}</b></div>
      </div>
      {s.closed < minTrades && <p className="muted small">Fewer than {minTrades} closed trades: too few to judge the win rate.</p>}

      {a.settings.team && <Team agent={a} />}

      {a.hidden ? (
        <Panel className="hidden-panel">
          <EyeOff size={22} />
          <div><h2>Hidden while you trade</h2><p>Positions and decisions stay out of sight so they don't influence you. If you reveal them, your later trades are marked as assisted until the next reset.</p></div>
          <ActionButton kind="ui_reveal_agents" payload={{ participant: name }} done="Agents revealed" onDone={reload}>Reveal agents</ActionButton>
        </Panel>
      ) : (
        <>
          <Panel title="Positions" aside={<>Cash <Money value={a.account.cash} /></>}>
            <Table rows={a.account.positions} rowKey={(p) => p.symbol} empty="No open positions." columns={[
              { key: "symbol", label: "Coin", render: (p) => coin(p.symbol) },
              { key: "qty", label: "Quantity", num: true, render: (p) => price(p.qty) },
              { key: "value", label: "Value", num: true, render: (p) => <Money value={p.value} /> },
              { key: "stop", label: "Stop-loss at", num: true, render: (p) => price(p.stop) },
            ]} />
          </Panel>
          <Panel title="Decisions" aside={<Segmented label="Show" value={filter} onChange={setFilter} options={[["all", "All"], ["trades", "Trades"], ["HOLD", "Hold"], ["rejected", "Rejected"]]} />}>
            {a.decisions?.[0]?.thinking && <p className="muted small">Latest thinking: {a.decisions[0].thinking}</p>}
            <Table tall rows={decisions} rowKey={(d) => `${d.id} ${d.symbol}`} empty="No decisions of this kind yet." columns={[
              { key: "cycle_at", label: "Time (IST)", render: (d) => dateTime(d.cycle_at) },
              { key: "side", label: "Decision", render: (d) => (d.side === "HOLD" ? <span className="muted">Hold</span> : `${d.side === "BUY" ? "Buy" : "Sell"} ${coin(d.symbol)}`) },
              { key: "status", label: "Result", render: (d) => (d.status ? <span className={`status ${d.status}`}>{d.status}</span> : "–") },
              { key: "price", label: "Price", num: true, render: (d) => price(d.price) },
              { key: "fee", label: "Fee", num: true, render: (d) => num(d.fee) },
              { key: "reason", label: "Reason", wide: true, render: (d) => <>{d.reason}{d.status_reason && <small>{d.status_reason}</small>}</> },
            ]} />
          </Panel>
          {!a.settings.team && a.llm_calls?.length > 0 && (
            <Panel title="What the model answered" aside="Newest first">
              {a.llm_calls.map((c, i) => (
                <details key={i}>
                  <summary>{dateTime(c.cycle_at)} {c.role} <span className="muted">{num(c.ms / 1000, 1)} s{c.error && `, failed: ${c.error}`}</span></summary>
                  <pre>{c.answer || "No answer"}</pre>
                </details>
              ))}
            </Panel>
          )}
          <Panel title="All trades">
            <Table tall rows={a.fills} empty="No trades yet." columns={[
              { key: "filled_at", label: "Time (IST)", render: (f) => dateTime(f.filled_at) },
              { key: "side", label: "Trade", render: (f) => `${f.side === "BUY" ? "Buy" : "Sell"} ${coin(f.symbol)}${f.kind === "stop" ? " (stop-loss)" : ""}` },
              { key: "qty", label: "Quantity", num: true, render: (f) => price(f.qty) },
              { key: "price", label: "Price", num: true, render: (f) => price(f.price) },
              { key: "fee", label: "Fee", num: true, render: (f) => num(f.fee) },
              { key: "reason", label: "Reason", wide: true },
            ]} />
          </Panel>
        </>
      )}
      <Panel title="Settings of this version">
        <dl className="summary">
          {Object.entries(a.settings).filter(([k]) => !["idea", "prompt", "roles", "team", "chart_lessons", "chart_rules", "news_rules"].includes(k)).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{k === "news_feeds" ? Object.keys(v).join(", ") : Array.isArray(v) ? v.join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v)}</dd></div>)}
          <div><dt>Code version</dt><dd>{a.git_commit}</dd></div>
        </dl>
        {a.settings.prompt && <details><summary>Instructions given to the model</summary><pre>{a.settings.prompt}{a.settings.roles && `\n\nROLES\n${Object.values(a.settings.roles).join("\n")}`}</pre></details>}
        <p className="muted small">To change these, stop the engine, edit config.yaml and start the engine with --reset. The agent then gets a new version; old ones never change.</p>
      </Panel>
      {closing && (
        <Dialog title={`Close ${name} and stop it?`} onClose={() => setClosing(false)}
          actions={<ActionButton kind="close_and_stop" payload={{ participant: name }} done={`${name} is closing its positions and has stopped`} className="danger" onDone={() => { setClosing(false); reload(); }}>Close all and stop</ActionButton>}>
          <p>This sells everything it holds at the current bid and stops it until the next reset. It can't be resumed before that.</p>
        </Dialog>
      )}
    </div>
  );
}

export default function Agents({ detail }) {
  const { live, setup } = useApp();
  const { session } = live.data;
  const { data: agents } = usePoll("agents", 5000);
  if (!agents) return <p className="muted">Loading…</p>;
  if (!agents.length) return <><h1>Agents</h1><Panel><Empty>Agents appear when trading opens.</Empty></Panel></>;
  const named = agents.filter((a) => a.kind !== "random"), random = agents.filter((a) => a.kind === "random");
  const name = agents.some((a) => a.name === detail) ? detail : agents[0].name;
  const link = (n) => `#/agents/${encodeURIComponent(n)}`;
  return (
    <div className="agents">
      <aside className="agent-list" aria-label="Agents">
        {GROUPS.map(([g, title]) => {
          const people = named.filter((a) => a.group === g);
          return people.length > 0 && (
            <div key={g} className="agent-group">
              <small>{g === "yardstick" ? "Yardsticks" : title}</small>
              {people.map((a) => <a key={a.name} href={link(a.name)} aria-current={a.name === name ? "true" : undefined}><Who name={a.name} version={a.version} /></a>)}
            </div>
          );
        })}
        {random.length > 0 && (
          <label className="field"><span>Random agents</span>
            <select value={random.some((a) => a.name === name) ? name : ""} onChange={(e) => { window.location.hash = link(e.target.value); }}>
              <option value="" disabled>Choose one of {random.length}</option>
              {random.map((a) => <option key={a.name}>{a.name}</option>)}
            </select>
          </label>
        )}
      </aside>
      <Detail key={name} name={name} running={session.status === "running"} minTrades={setup.min_closed_trades} />
    </div>
  );
}
