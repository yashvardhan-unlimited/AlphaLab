import { useState } from "react";
import { Download } from "lucide-react";
import { downloadTrades, usePoll } from "../api.js";
import { EquityChart } from "../charts.jsx";
import { coin, dateTime, duration, num, pct, tone } from "../format.js";
import { Empty, Note, Panel, Table, useApp, Who } from "../ui.jsx";
import { Leaderboard, LuckWarning } from "./shared.jsx";

const span = (s) => duration(new Date(s.ended_at ?? Date.now()) - new Date(s.started_at));

function Report({ id }) {
  const { toast } = useApp();
  const results = usePoll(`results/${id}`, 0);
  const report = usePoll(`report/${id}`, 0);
  if (!results.data || !report.data) return <p className="muted">Loading…</p>;
  const { board, curve, random, session } = results.data, r = report.data, rules = session.settings;
  return (
    <>
      <LuckWarning results={results.data} />
      <Panel title="Results"><Leaderboard board={board} /></Panel>
      <Panel title="Return after fees" aside={random && `Random agents: median ${pct(random.median)}, middle 90% from ${pct(random.low)} to ${pct(random.high)}`}>
        <EquityChart curve={curve} names={board.map((b) => b.name)} />
      </Panel>
      <Panel title="Best and worst closed trades" aside={
        <button type="button" className="button small" onClick={() => downloadTrades(id).catch((e) => toast(false, "Export failed", e.message))}><Download size={14} />Export {r.fills} trades (CSV)</button>}>
        {r.hidden && <Note>Only your own trades are shown while this round is running.</Note>}
        <Table rows={r.best_worst} empty="No closed trades in this round." columns={[
          { key: "participant", label: "Participant", render: (t) => <Who name={t.participant} /> },
          { key: "which", label: "", render: (t) => (t.which === "best" ? "Best" : "Worst") },
          { key: "symbol", label: "Coin", render: (t) => coin(t.symbol) },
          { key: "pnl_pct", label: "Result", num: true, render: (t) => <span className={tone(t.pnl_pct)}>{pct(t.pnl_pct)}</span> },
          { key: "opened_at", label: "Bought", render: (t) => dateTime(t.opened_at) },
          { key: "closed_at", label: "Sold", render: (t) => dateTime(t.closed_at) },
          { key: "buy_reason", label: "Why bought", wide: true },
          { key: "sell_reason", label: "Why sold", wide: true },
        ]} />
      </Panel>
      <Panel title="Rules of this round">
        <dl className="summary">
          <div><dt>Coins</dt><dd>{rules.symbols.map(coin).join(", ")}</dd></div>
          <div><dt>Decisions</dt><dd>Every {rules.decision_minutes} minutes</dd></div>
          <div><dt>Costs</dt><dd>{num(rules.fees.taker_rate * 100, 3)}% fee, {rules.slippage_bps / 100}% slippage</dd></div>
          <div><dt>Limits</dt><dd>{rules.risk.max_position_pct}% per coin, {rules.risk.max_daily_loss_pct}% daily loss, stop-loss {rules.risk.stop_loss_min_pct} to {rules.risk.stop_loss_max_pct}%</dd></div>
        </dl>
      </Panel>
    </>
  );
}

const Compared = ({ id }) => {
  const { data } = usePoll(`results/${id}`, 0);
  return data && (
    <Panel title={`Round ${id}`}>
      <Table rows={data.board} rowKey={(r) => r.name} columns={[
        { key: "name", label: "Participant", render: (r) => <Who name={r.name} version={r.version} /> },
        { key: "return_pct", label: "Return", num: true, render: (r) => <span className={tone(r.return_pct)}>{pct(r.return_pct)}</span> },
        { key: "vs_btc_pct", label: "vs Hold BTC", num: true, render: (r) => pct(r.vs_btc_pct) },
        { key: "max_drawdown_pct", label: "Max drawdown", num: true, render: (r) => pct(r.max_drawdown_pct) },
        { key: "closed", label: "Closed trades", num: true },
      ]} />
    </Panel>
  );
};

export default function History({ detail }) {
  const sessions = usePoll("sessions", 15_000);
  const across = usePoll("across", 30_000);
  const log = usePoll("log", 5000);
  const [compare, setCompare] = useState([]);
  if (!sessions.data) return <p className="muted">Loading…</p>;
  const list = sessions.data;
  const id = list.some((s) => String(s.id) === detail) ? Number(detail) : list[0]?.id;
  const flip = (n) => setCompare(compare.includes(n) ? compare.filter((x) => x !== n) : [...compare, n].slice(-3));
  return (
    <>
      <h1>History</h1>
      <p className="muted">Each reset closes one round and starts the next.</p>
      <Panel title="Rounds" aside="Tick up to 3 to compare">
        <Table rows={list} rowKey={(s) => s.id} empty="No rounds yet." columns={[
          { key: "cmp", label: "", render: (s) => <input type="checkbox" aria-label={`Compare round ${s.id}`} checked={compare.includes(s.id)} onChange={() => flip(s.id)} /> },
          { key: "id", label: "Round", render: (s) => <a href={`#/history/${s.id}`} aria-current={s.id === id ? "true" : undefined}>Round {s.id}</a> },
          { key: "started_at", label: "Started (IST)", render: (s) => dateTime(s.started_at) },
          { key: "length", label: "Length", num: true, render: span },
          { key: "decision_minutes", label: "Decides every", num: true, render: (s) => `${s.decision_minutes} min` },
          { key: "participants", label: "Participants", num: true },
          { key: "status", label: "Status", render: (s) => <span className={`status ${s.status === "ended" ? "finished" : "running"}`}>{s.status === "ended" ? "finished" : "running"}</span> },
        ]} />
      </Panel>
      {compare.length > 1 && <div className="compare">{compare.map((n) => <Compared key={n} id={n} />)}</div>}
      {id && <><h1 className="spaced">Round {id} report</h1><Report key={id} id={id} /></>}
      <h1 className="spaced">All finished rounds</h1>
      <Panel title="Per participant and version">
        {across.data?.length ? <Table rows={across.data} rowKey={(r) => r.name + r.version} columns={[
          { key: "name", label: "Participant", render: (r) => <Who name={r.name} version={r.version} /> },
          { key: "sessions", label: "Rounds", num: true },
          { key: "hours", label: "Hours", num: true, render: (r) => num(r.hours, 1) },
          { key: "closed", label: "Closed trades", num: true },
          { key: "avg_return_pct", label: "Average return", num: true, render: (r) => pct(r.avg_return_pct) },
          { key: "std_return_pct", label: "Spread (std dev)", num: true, render: (r) => (r.std_return_pct === null ? "–" : `${num(r.std_return_pct)}%`) },
          { key: "worst_drawdown_pct", label: "Worst drawdown", num: true, render: (r) => pct(r.worst_drawdown_pct) },
          { key: "avg_vs_btc_pct", label: "Average vs Hold BTC", num: true, render: (r) => pct(r.avg_vs_btc_pct) },
        ]} /> : <Empty>Appears after the first reset.</Empty>}
        <p className="muted small">Different versions are never mixed.</p>
      </Panel>
      <Panel title="Log of your actions">
        <Table tall rows={log.data} rowKey={(r) => r.id} columns={[
          { key: "created_at", label: "Time (IST)", render: (r) => dateTime(r.created_at) },
          { key: "kind", label: "Action", render: (r) => r.kind.replace("ui_", "").replaceAll("_", " ") },
          { key: "status", label: "Status", render: (r) => <span className={`status ${r.status}`}>{r.status}</span> },
          { key: "result", label: "What happened", wide: true },
        ]} />
      </Panel>
    </>
  );
}
