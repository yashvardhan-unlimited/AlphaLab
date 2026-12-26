// Agent 1 from the inside: three members, one after the other, and what came out of it.
import { useState } from "react";
import { ArrowRight, Calculator, Newspaper, Scale } from "lucide-react";
import { coin, dateTime, num, pct, signed, tone } from "../format.js";
import { Note, Panel, useApp } from "../ui.jsx";

const IMPACT = { 2: "strong push up", 1: "small push up", 0: "no effect", [-1]: "small push down", [-2]: "serious danger" };
const ACTION = { more: "1.5× the plan", less: "half the plan", out: "get out", follow: "follow the plan" };
const parse = (call) => { try { return JSON.parse(call.answer); } catch { return null; } };

/** The calls of one meeting: { "scout report", mathematician, decider, ... }, each { answer, ms } or missing if it failed. */
function meetings(calls) {
  const rounds = new Map();
  for (const c of calls) {                                           // newest first, so the first good answer of a role is the final one
    const round = rounds.get(c.cycle_at) ?? rounds.set(c.cycle_at, {}).get(c.cycle_at);
    if (!c.error && !round[c.role]) round[c.role] = { answer: parse(c), ms: c.ms };
  }
  return [...rounds];
}

const Impact = ({ value }) => <b className={tone(value)}>{signed(value, 0)} <small>{IMPACT[value]}</small></b>;

function Scout({ says }) {
  return (
    <>
      <p>{says.summary}</p>
      <p>Whole market: <Impact value={says.market_impact} /></p>
      <ul className="team-list">
        {says.coins.map((c, i) => <li key={i}><span><b>{coin(c.symbol)}</b> <Impact value={c.impact} /></span><small>{/^none\b/i.test(c.news) ? "No bad news" : c.news}{c.already_in_price && " (already in the price)"}{c.false_alarm && " (looked serious at first, cleared by a second look)"}</small></li>)}
      </ul>
      {!says.coins.length && <p className="muted small">No coin has important news of its own.</p>}
    </>
  );
}

function Mathematician({ says }) {
  const shown = says.coins.filter((c) => c.plan_pct > 0 || c.now_pct > 0), rest = says.coins.length - shown.length;
  return (
    <>
      <p>{says.rising} of {says.coins.length} coins trend up. The plan invests <b>{num(says.plan_invested_pct, 1)}%</b> of the money.</p>
      <table className="team-plan">
        <thead><tr><th>Coin</th><th className="num">Trend</th><th className="num">Usual day</th><th className="num">Plan</th><th className="num">Had</th></tr></thead>
        <tbody>
          {shown.map((c) => (
            <tr key={c.symbol} title={c.patterns.join(", ") || "no chart pattern"}>
              <td>{coin(c.symbol)}</td><td className={`num ${tone(c.trend)}`}>{signed(c.trend)}</td><td className="num">±{num(c.day_risk_pct, 1)}%</td>
              <td className="num"><b>{num(c.plan_pct, 1)}%</b></td><td className="num">{num(c.now_pct, 1)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">Trend from −1 to +1. {rest > 0 && `${rest} more without an uptrend: plan 0%. `}Differences below about 2% are skipped, because they cost more than they bring.</p>
    </>
  );
}

function Decider({ says }) {
  const against = says.coins.filter((c) => c.action !== "follow");
  return (
    <>
      <ol className="team-thinking">{says.thinking.map((t, i) => <li key={i}>{t}</li>)}</ol>
      <p><b>{says.view}</b></p>
      <ul className="team-list">
        {against.map((c, i) => <li key={i}><span><b>{coin(c.symbol)}</b> {ACTION[c.action]}</span><small>{c.reason}</small></li>)}
      </ul>
      {against.length > 0 && <p className="muted small">Where it wants to differ from the plan. This only counts if the scout found news to support it.</p>}
      {!against.length && <p>Follows the plan for every coin.</p>}
      {says.overall !== "normal" && <p>For everything: <b>{says.overall === "half" ? "invest only half" : "get out completely"}</b></p>}
      {says.note_to_self && <p className="muted small">Note for next time: {says.note_to_self}</p>}
    </>
  );
}

const MEMBERS = [
  { role: "scout report", timed: ["scout", "second look"], title: "Scout", Icon: Newspaper, by: "AI model", job: "Reads the news and judges its impact on each coin.", Show: Scout, failed: "No usable answer. The others went on without news." },
  { role: "mathematician", timed: [], title: "Mathematician", Icon: Calculator, by: "Pure maths", job: "Measures the charts and plans how much to hold of each coin.", Show: Mathematician, failed: "No numbers." },
  { role: "decider", timed: ["decider"], title: "Decider", Icon: Scale, by: "AI model, thinks in steps", job: "Weighs both reports. Decides how much to invest and when to get out.", Show: Decider, failed: "No usable answer. The mathematician's plan was followed." },
];

export default function Team({ agent }) {
  const { live } = useApp();
  const [chosen, setChosen] = useState(null);
  const rounds = meetings(agent.llm_calls ?? []);
  const [at, members] = rounds.find(([t]) => t === chosen) ?? rounds[0] ?? [null, null];
  const made = (agent.decisions ?? []).filter((d) => d.cycle_at === at);
  const trades = made.filter((d) => d.side !== "HOLD");
  const twin = live.data.accounts.find((a) => a.name === "Quant");
  return (
    <Panel title="Inside the team" className="team" aside={rounds.length > 0 && (
      <label className="team-round">Meeting <select value={at} onChange={(e) => setChosen(e.target.value === rounds[0][0] ? null : e.target.value)}>
        {rounds.map(([t], i) => <option key={t} value={t}>{dateTime(t)}{i === 0 ? " (latest)" : ""}</option>)}
      </select></label>
    )}>
      {twin && <p className="muted">The same maths without AI is <a href="#/agents/Quant">Quant</a>. Agent 1 {pct(agent.account.return_pct)}, Quant {pct(twin.return_pct)}: the difference is what the AI is worth so far.</p>}
      <div className="team-flow">
        {MEMBERS.map(({ role, timed, title, Icon, by, job, Show, failed }, i) => {
          const m = members?.[role], ms = timed.reduce((sum, r) => sum + (members?.[r]?.ms ?? 0), 0);
          return (
            <section key={role} className="team-member">
              <header><Icon size={18} /><h3>{title}</h3><small>{by}{ms > 0 && `, ${num(ms / 1000, 1)} s`}</small>{i < 2 && <ArrowRight className="team-arrow" size={18} />}</header>
              <p className="muted small">{job}</p>
              {m?.answer ? <Show says={m.answer} /> : members && <Note kind="warn">{failed}</Note>}
            </section>
          );
        })}
      </div>
      {members && (
        <div className="team-result">
          <h3>What came out of it</h3>
          <p>{trades.length ? trades.map((d, i) => <span key={i} className="team-trade"><b className={d.side === "BUY" ? "up" : "down"}>{d.side === "BUY" ? "Buy" : "Sell"} {coin(d.symbol)}</b> <span className={`status ${d.status}`}>{d.status}</span></span>) : "No trades: nothing was far enough from the plan."}</p>
          {made[0]?.thinking && <p className="muted small">{made[0].thinking}</p>}
        </div>
      )}
      {!members && <p className="muted">{agent.hidden ? "What they say is hidden while you trade. Use “Reveal agents” below to see it." : "Their first meeting hasn't finished yet. They meet every 4 hours."}</p>}
    </Panel>
  );
}
