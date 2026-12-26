import { useState } from "react";
import { usePoll } from "../api.js";
import { dateTime, num, pct, tone } from "../format.js";
import { Note, Panel, Segmented, Table } from "../ui.jsx";

const words = (text) => (text ? text.replaceAll("_", " ") : "not sorted yet");
const move = (key) => (r) => <span className={tone(r[key])}>{pct(r[key])}</span>;
const MOVES = [
  { key: "before_1h", label: "Hour before", num: true, render: move("before_1h") },
  { key: "after_1h", label: "Hour after", num: true, render: move("after_1h") },
  { key: "after_4h", label: "4 h after", num: true, render: move("after_4h") },
];
const MOOD = { good: "up", bad: "down" };

export default function News() {
  const { data, error } = usePoll("news", 30_000);
  const [show, setShow] = useState("facts");
  if (error && !data) return <Note kind="bad">{error.message}</Note>;
  if (!data) return <p className="muted">Loading…</p>;
  const run = data.last_run;
  const items = data.items.filter((n) => show === "all" || (show === "big" ? n.importance === 3 : n.category !== "price_commentary"));
  const enough = data.effects.filter((e) => e.cases >= data.min_cases);
  return (
    <>
      <div className="page-title">
        <div>
          <h1>News</h1>
          <p className="muted">
            {run ? `Read ${dateTime(run.finished_at)} IST, ${run.new_items} new. Next reading ${data.every_minutes} minutes after the last.` : "The first reading starts when trading opens."}
          </p>
        </div>
        {run?.fear_greed != null && (
          <p>Fear &amp; Greed <b>{run.fear_greed}</b> of 100, {run.fear_greed_label.toLowerCase()} <a className="small" href="https://alternative.me/crypto/fear-and-greed-index/" target="_blank" rel="noreferrer">alternative.me</a></p>
        )}
      </div>
      {run?.problems && <Note kind="warn">The last reading had problems: {run.problems}. They are tried again next time.</Note>}
      <Panel title="What prices really did around news" aside="Average move">
        <Table rows={enough} rowKey={(e) => `${e.category} ${e.mood}`} empty={`No kind of news has ${data.min_cases} measured cases yet.`} columns={[
          { key: "category", label: "Kind of news", render: (e) => <>{words(e.category)}, <span className={MOOD[e.mood]}>{e.mood}</span></> },
          { key: "cases", label: "Cases", num: true },
          ...MOVES,
          { key: "as_expected_pct", label: "Moved as expected", num: true, render: (e) => `${num(e.as_expected_pct, 0)}%` },
        ]} />
        <p className="muted small">
          News about a coin is compared with the average of all coins; news about the whole market shows that average. “Moved as expected” means up
          4 hours after good news, or down after bad news: 50% is a coin toss. Several websites often report the same story, so the real number of
          separate cases is smaller.
        </p>
      </Panel>
      <Panel title="Headlines" aside={<Segmented label="Show" value={show} onChange={setShow} options={[["facts", "Without price talk"], ["big", "Most important"], ["all", "All"]]} />}>
        <Table rows={items} rowKey={(n) => n.id} empty="No headlines of this kind yet." columns={[
          { key: "published_at", label: "Time (IST)", render: (n) => dateTime(n.published_at) },
          { key: "coins", label: "Coins", render: (n) => n.coins || <span className="muted">whole market</span> },
          { key: "title", label: "Headline", wide: true, render: (n) => <><a href={n.link} target="_blank" rel="noreferrer">{n.title}</a><small>{n.source}</small></> },
          { key: "category", label: "Kind", render: (n) => <>{words(n.category)}{n.mood && <small className={MOOD[n.mood]}>{n.mood}, {n.importance} of 3</small>}</> },
          ...MOVES,
        ]} />
        <p className="muted small">The AI model sorts the headlines and can be wrong. The agents see only news that had arrived before they decide.</p>
      </Panel>
    </>
  );
}
