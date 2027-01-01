import { useEffect, useState } from "react";
import { Bot, ChartCandlestick, History as HistoryIcon, LayoutDashboard, Moon, Newspaper, Pause, Play, Sun } from "lucide-react";
import { startEngine, usePoll } from "./api.js";
import { dateTime, duration } from "./format.js";
import { ActionButton, AppContext, Note, useToasts } from "./ui.jsx";
import Overview from "./pages/Overview.jsx";
import Trade from "./pages/Trade.jsx";
import Agents from "./pages/Agents.jsx";
import News from "./pages/News.jsx";
import History from "./pages/History.jsx";

const PAGES = {
  overview: ["Overview", LayoutDashboard, Overview],
  trade: ["Trade", ChartCandlestick, Trade],
  agents: ["Agents", Bot, Agents],
  news: ["News", Newspaper, News],
  history: ["History", HistoryIcon, History],
};

/** The page is kept in the address (#/trade), so refresh and the back button work. */
function useRoute() {
  const read = () => window.location.hash.slice(2).split("/").map(decodeURIComponent);
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const update = () => { setRoute(read()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return route;
}

function SessionState({ live }) {
  const s = live.session;
  if (!s || s.status !== "running") return <span className="session-state muted">Not trading</span>;
  const now = new Date(live.now), start = new Date(s.started_at), end = s.planned_end && new Date(s.planned_end);
  return (
    <span className="session-state">
      <b>Trading</b>
      <span className={`status ${s.paused ? "paused" : "running"}`}>{s.paused ? "Paused" : "Running"}</span>
      {end ? (
        <>
          <progress max={end - start} value={Math.min(now - start, end - start)} aria-label="Session progress" />
          <span className="muted">{duration(end - now)} left</span>
        </>
      ) : <span className="muted">for {duration(now - start)}</span>}
    </span>
  );
}

function EngineProblem({ engine, toast }) {
  if (engine.alive) {
    const blocked = Object.entries(engine.blockers).filter(([, why]) => why);
    return blocked.length ? <Note kind="warn">No trading right now on {blocked.map(([s, why]) => `${s.replace("USDT", "")} (${why})`).join(", ")}.</Note> : null;
  }
  if (engine.state === "starting") return <Note>The engine is starting and loading price history. The first time this takes a few minutes.</Note>;
  return (
    <div className="note bad with-button">
      <span>
        The trading engine is not running, so nothing is being traded.
        {engine.problem && <> It stopped with: <code>{engine.problem}</code></>}
      </span>
      <button type="button" className="button" onClick={() => startEngine().then(() => toast(true, "Starting the engine")).catch((e) => toast(false, "Not started", e.message))}>Start engine</button>
    </div>
  );
}

/** Shown on every page: without the model, the AI agents are not really playing. */
function AIProblem({ ai }) {
  if (ai?.online !== false) return null;
  return (
    <Note kind="bad">
      <b>AI offline.</b> {ai.message} Until it is back, the AI agents only hold or follow their rules without AI.
      {ai.last_answer && <> Last answer: {dateTime(ai.last_answer)} IST.</>}
    </Note>
  );
}

export default function App() {
  const [page = "overview", detail] = useRoute();
  const live = usePoll("live", 1000);
  const setup = usePoll("setup", 0);
  const { toast, view: toasts } = useToasts();
  const [theme, setTheme] = useState(document.documentElement.dataset.theme);
  const [showInr, setShowInr] = useState(localStorage.inr === "1");
  const inr = usePoll(showInr ? "inr" : null, 3_600_000);

  const flipTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = localStorage.theme = next;
    setTheme(next);
  };
  const flipInr = () => { localStorage.inr = showInr ? "0" : "1"; setShowInr(!showInr); };

  const [title, , Page] = PAGES[page] ?? PAGES.overview;
  const session = live.data?.session;
  const running = session?.status === "running";
  const ready = live.data && setup.data;
  const error = live.error || setup.error;

  return (
    <AppContext.Provider value={{ live, setup: setup.data, toast, theme, rate: showInr ? inr.data : null }}>
      <nav className="rail" aria-label="Pages">
        <a className="brand" href="#/overview">AlphaLab</a>
        {Object.entries(PAGES).map(([key, [label, Icon]]) => (
          <a key={key} href={`#/${key}`} aria-current={title === label ? "page" : undefined}><Icon size={18} /><span>{label}</span></a>
        ))}
        <div className="rail-end">
          <button type="button" role="switch" aria-checked={showInr} onClick={flipInr}><b>₹</b><span>Show INR</span></button>
          <button type="button" onClick={flipTheme}>
            {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}<span>{theme === "dark" ? "Light theme" : "Dark theme"}</span>
          </button>
        </div>
      </nav>
      <div className="main">
        <header className="topbar">
          <strong className="paper">PAPER TRADING - virtual money</strong>
          {live.data && <SessionState live={live.data} />}
          {running && session.paused
            ? <ActionButton kind="resume_all" done="Trading resumed" className="primary"><Play size={16} />Resume all trading</ActionButton>
            : <ActionButton kind="pause_all" done="All trading paused. Stop-losses keep working." disabled={!running} className="pause"
                title="No new trades and no fills of waiting orders. Stop-losses keep working."><Pause size={16} />Pause all trading</ActionButton>}
        </header>
        <main>
          {error && <Note kind="bad">{error.message}</Note>}
          {live.data && <EngineProblem engine={live.data.engine} toast={toast} />}
          <AIProblem ai={live.data?.ai} />
          {showInr && (inr.data
            ? <p className="muted small">1 USD = ₹{inr.data.rate.toFixed(2)}, ECB daily rate of {inr.data.date}. Assumes USDT ≈ USD.</p>
            : inr.error && <Note kind="warn">{inr.error.message}. Amounts are in USDT only.</Note>)}
          {ready ? <Page detail={detail} /> : !error && <p className="muted">Loading…</p>}
        </main>
      </div>
      {toasts}
    </AppContext.Provider>
  );
}
