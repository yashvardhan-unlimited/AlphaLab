// Leaderboard pieces used by both Overview and History.
import { useState } from "react";
import { EquityChart } from "../charts.jsx";
import { GROUPS, num, pct, tone } from "../format.js";
import { Money, Note, Segmented, Table, useApp, Who } from "../ui.jsx";

const coloured = (key, digits) => (r) => <span className={tone(r[key])}>{pct(r[key], digits)}</span>;

const COLUMNS = [
  { key: "rank", label: "#", render: (_, i) => i + 1 },
  { key: "name", label: "Participant", render: (r) => <Who name={r.name} version={r.version} /> },
  { key: "group", label: "Type", render: (r) => ({ rules: "Rules", ai: "AI", ai_plus: "AI+", twins: { "Agent 1": "Team of 3", "Patient Trader": "Rules + AI", Quant: "Maths", "AI Quant": "Maths + AI" }[r.name] ?? "Rules" })[r.group] ?? (r.name === "Human" ? "You" : "Yardstick") },
  { key: "return_pct", label: "Return", num: true, render: coloured("return_pct") },
  { key: "pnl", label: "Profit/loss", num: true, render: (r) => <Money value={r.pnl} sign /> },
  { key: "vs_btc_pct", label: "vs Hold BTC", num: true, render: coloured("vs_btc_pct") },
  { key: "vs_equal_pct", label: "vs Equal-weight", num: true, render: coloured("vs_equal_pct") },
  { key: "beats_random_pct", label: "Beats random", num: true, render: (r) => (r.beats_random_pct === null ? "–" : `${num(r.beats_random_pct, 0)}%`) },
  { key: "max_drawdown_pct", label: "Max drawdown", num: true, render: (r) => pct(r.max_drawdown_pct) },
  { key: "trades", label: "Trades", num: true },
  { key: "closed", label: "Closed", num: true },
  { key: "win_rate_pct", label: "Win rate", num: true, render: (r) => (r.win_rate_pct === null ? "–" : `${num(r.win_rate_pct, 0)}%`) },
  { key: "fees", label: "Fees", num: true, render: (r) => <Money value={r.fees} /> },
  { key: "after_tax_pct", label: "After tax (est.)", num: true, render: (r) => pct(r.after_tax_pct) },
];

export function Leaderboard({ board }) {
  return (
    <>
      <Table columns={COLUMNS} rows={board} rowKey={(r) => r.name} />
      <p className="muted small">
        Ranked by % return after fees. Open positions count at the bid minus the fee. The Indian tax figure is a rough estimate: 30% of each
        profitable sale, with no deduction for losses.
      </p>
    </>
  );
}

/** One group at a time, always with Hold BTC to compare with: sixteen lines at once can't be read. */
export function GroupedChart({ results }) {
  const groups = GROUPS.filter(([g]) => results.board.some((r) => r.group === g));
  const [group, setGroup] = useState(null);
  const shown = group ?? (["twins", "ai_plus", "ai"].find((x) => groups.some(([g]) => g === x)) ?? groups[0]?.[0]);
  const names = results.board.filter((r) => r.group === shown || r.name === "Hold BTC").map((r) => r.name).sort();
  return (
    <>
      {groups.length > 1 && <Segmented label="Show" value={shown} onChange={setGroup} options={groups} />}
      <EquityChart curve={results.curve} names={names} />
    </>
  );
}

export function LuckWarning({ results }) {
  const { setup } = useApp();
  const few = results.board.filter((r) => r.closed < setup.min_closed_trades).length;
  if (results.hours >= 24 && !few) return null;
  const length = results.hours < 1 ? `${num(results.hours * 60, 0)} minutes` : `${num(results.hours, 1)} hours`;
  return (
    <Note kind="warn">
      These results mostly show luck: {length} of trading{few > 0 && `, and ${few} of ${results.board.length} participants have fewer than ${setup.min_closed_trades} closed trades`}.
    </Note>
  );
}
