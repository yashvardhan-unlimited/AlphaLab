import { useState } from "react";
import { ActionButton, Dialog, Note, Panel, Segmented, useApp, Who } from "../ui.jsx";
import { num } from "../format.js";

const LENGTHS = [[60, "1 hour"], [360, "6 hours"], [1440, "24 hours"], [null, "Until I stop it"]];
const ABOUT = {
  "Hold BTC": "Buys BTC once and holds it",
  "Equal-weight hold": "Splits its money over all coins and holds",
  "Mean reversion": "Buys unusual dips, sells on recovery",
};

export default function NewSession() {
  const { live, setup } = useApp();
  const { engine, session } = live.data;
  const everyone = [setup.human, ...setup.baselines, setup.random_group];
  const [who, setWho] = useState(everyone);
  const [minutes, setMinutes] = useState(60);
  const [every, setEvery] = useState(String(setup.decision_minutes));
  const [cash, setCash] = useState(String(setup.starting_cash));
  const [confirming, setConfirming] = useState(false);

  if (session?.status === "running") {
    return (
      <>
        <h1>New session</h1>
        <Note>Session {session.id} is still running. <a href="#/overview">End it on the Overview page</a> before you start another.</Note>
      </>
    );
  }

  const human = who.includes(setup.human);
  const badCash = human && !(Number(cash) >= 100);
  const badEvery = !(Number.isInteger(Number(every)) && Number(every) >= 1 && Number(every) <= 60);
  const toggle = (name) => setWho(who.includes(name) ? who.filter((n) => n !== name) : everyone.filter((n) => n === name || who.includes(n)));
  const about = (name) => (name === setup.human ? "You, on the Trade page"
    : name === setup.random_group ? `${setup.random_count} agents that trade at random, to show what luck alone gives` : ABOUT[name]);
  const start = { participants: who, minutes, decision_minutes: Number(every), starting_cash: human ? { [setup.human]: Number(cash) } : {} };
  const length = LENGTHS.find(([m]) => m === minutes)[1];

  return (
    <div className="narrow">
      <h1>New session</h1>
      <Panel title="Who takes part">
        <div className="choices">
          {everyone.map((name) => (
            <label key={name} className="choice">
              <input type="checkbox" checked={who.includes(name)} onChange={() => toggle(name)} />
              <span><Who name={name} /><small>{about(name)}</small></span>
            </label>
          ))}
        </div>
      </Panel>
      <Panel title="Time">
        <div className="fields">
          <div className="field"><span>Session length</span><Segmented label="Session length" options={LENGTHS} value={minutes} onChange={setMinutes} /></div>
          <label className="field"><span>Agents decide every</span>
            <span className="input"><input inputMode="numeric" value={every} onChange={(e) => setEvery(e.target.value)} aria-invalid={badEvery} /><i>minutes</i></span>
            {badEvery && <small className="error">Enter a whole number from 1 to 60</small>}
          </label>
        </div>
      </Panel>
      <Panel title="Starting money">
        <div className="fields">
          {human && (
            <label className="field"><span>You start with</span>
              <span className="input"><input inputMode="decimal" value={cash} onChange={(e) => setCash(e.target.value)} aria-invalid={badCash} /><i>USDT</i></span>
              {badCash && <small className="error">Enter at least 100</small>}
            </label>
          )}
        </div>
        <p className="muted small">Baselines and random agents always start with {num(setup.starting_cash, 0)} USDT.</p>
        {human && !badCash && Number(cash) !== setup.starting_cash &&
          <Note kind="warn">Starting amounts differ, so compare % return only. USDT profits aren't comparable.</Note>}
      </Panel>
      <button type="button" className="button primary large" disabled={!engine.alive || !who.length || badCash || badEvery} onClick={() => setConfirming(true)}>
        Review session
      </button>
      {!who.length && <p className="error">Choose at least one participant.</p>}
      {!engine.alive && <p className="muted small">The engine has to be running before you can start a session.</p>}

      {confirming && (
        <Dialog title="Start this session?" onClose={() => setConfirming(false)}
          actions={<ActionButton kind="start_session" payload={start} done="Session started" className="primary"
            onDone={() => { window.location.hash = "#/overview"; }}>Start session</ActionButton>}>
          <dl className="summary">
            <dt>Participants</dt><dd>{who.join(", ")}</dd>
            <dt>Length</dt><dd>{length}</dd>
            <dt>Decisions</dt><dd>Every {every} minutes</dd>
            <dt>Money</dt><dd>{human && `You: ${num(Number(cash), 0)} USDT. `}Others: {num(setup.starting_cash, 0)} USDT</dd>
            <dt>Costs</dt><dd>{num(setup.fee_rate * 100, 3)}% fee per trade, plus {setup.slippage_bps / 100}% slippage</dd>
            <dt>Limits</dt><dd>{setup.risk.max_position_pct}% per coin. No new buys after a {setup.risk.max_daily_loss_pct}% daily loss</dd>
          </dl>
          <p className="muted">Starting money is locked once the session begins: no deposits or withdrawals.</p>
        </Dialog>
      )}
    </div>
  );
}
