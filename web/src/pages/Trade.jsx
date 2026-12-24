import { useEffect, useState } from "react";
import { preview, send, usePoll } from "../api.js";
import { PriceChart } from "../charts.jsx";
import { coin, dateTime, num, pct, price, timeSeconds, tone } from "../format.js";
import { ActionButton, Money, Note, Panel, Segmented, Table, useApp } from "../ui.jsx";

const INDICATORS = { rsi_14: "RSI (14)", zscore_20: "Z-score (20)", atr_14: "ATR (14)", vwap_dev: "Distance from VWAP", rel_volume: "Relative volume" };
const positive = (text) => (Number(text) > 0 ? Number(text) : null);

function Field({ label, unit, value, onChange, hint, ...rest }) {
  return (
    <label className="field"><span>{label}</span>
      <span className="input"><input inputMode="decimal" value={value} onChange={(e) => onChange(e.target.value)} {...rest} />{unit && <i>{unit}</i>}</span>
      {hint && <small className="muted">{hint}</small>}
    </label>
  );
}

function OrderTicket({ symbol, me, reloadOrders }) {
  const { live, setup, toast } = useApp();
  const { engine } = live.data;
  const [side, setSide] = useState("BUY");
  const [kind, setKind] = useState("market");
  const [unit, setUnit] = useState("amount_usdt");
  const [size, setSize] = useState("500");
  const [limit, setLimit] = useState("");
  const [stop, setStop] = useState("3");
  const [reason, setReason] = useState("");
  const [check, setCheck] = useState(null);
  const [busy, setBusy] = useState(false);

  const held = me.positions.find((p) => p.symbol === symbol);
  const units = side === "BUY" ? [["amount_usdt", "USDT"], ["pct", "% of portfolio"]] : [["pct", "% of holding"], ["qty", coin(symbol)]];
  const chips = side === "BUY" ? [5, 10, 25] : [25, 50, 100];
  const chooseSide = (s) => { setSide(s); setUnit(s === "BUY" ? "amount_usdt" : "pct"); setSize(s === "BUY" ? "500" : "100"); };
  const chooseKind = (k) => { setKind(k); if (k === "limit" && !limit) setLimit(String(engine.quotes[symbol]?.bid ?? "")); };
  useEffect(() => { setLimit(""); setKind("market"); if (unit === "qty") { setUnit("pct"); setSize("100"); } }, [symbol]);

  const order = positive(size) && (kind === "market" || positive(limit)) ? {
    symbol, side, kind, [unit]: positive(size),
    ...(kind === "limit" && { limit_price: positive(limit) }),
    ...(side === "BUY" && { stop_loss_pct: positive(stop) }),
  } : null;
  const key = JSON.stringify(order);

  // the estimate follows the live price: it is asked for again every 2 seconds
  useEffect(() => {
    setCheck(null);
    if (!order) return undefined;
    let stopped = false, timer;
    const run = async () => {
      let answer;
      try { answer = await preview(order); } catch (e) { answer = { problem: e.message, estimate: null }; }
      if (stopped) return;
      setCheck(answer);
      timer = setTimeout(run, 2000);
    };
    timer = setTimeout(run, 200);
    return () => { stopped = true; clearTimeout(timer); };
  }, [key]);

  const place = async (event) => {
    event.preventDefault();
    setBusy(true);
    try {
      const { ok, order: o, text } = await send("human_order", { ...order, reason: reason.trim() });
      if (!ok) toast(false, "Order not filled", text);
      else if (o?.status === "filled") toast(true, `${o.side === "BUY" ? "Bought" : "Sold"} ${price(o.qty)} ${coin(o.symbol)}`, `At ${price(o.price)}, fee ${num(o.fee)} USDT`);
      else toast(true, "Limit order placed", "It waits until the price is reached.");
      if (ok) setReason("");
    } catch (e) { toast(false, "Order not sent", e.message); }
    setBusy(false);
    reloadOrders();
    live.reload();
  };

  const est = check?.estimate;
  const reasonOk = reason.trim().length >= 3;
  const nothingToSell = side === "SELL" && !held;
  return (
    <form className="ticket" onSubmit={place}>
      <Segmented label="Side" tone="sides" options={[["BUY", "Buy"], ["SELL", "Sell"]]} value={side} onChange={chooseSide} />
      <Segmented label="Order type" options={[["market", "Market"], ["limit", "Limit"]]} value={kind} onChange={chooseKind} />
      {kind === "limit" && <Field label="Limit price" unit="USDT" value={limit} onChange={setLimit} />}
      <div className="field"><span>Size</span>
        <Segmented label="Size in" options={units} value={unit} onChange={(u) => { setUnit(u); setSize(u === "amount_usdt" ? "500" : u === "qty" ? String(held?.qty ?? "") : side === "BUY" ? "5" : "100"); }} />
        <span className="input"><input inputMode="decimal" aria-label="Size" value={size} onChange={(e) => setSize(e.target.value)} /><i>{unit === "amount_usdt" ? "USDT" : unit === "qty" ? coin(symbol) : "%"}</i></span>
        {unit === "pct" && <span className="chips">{chips.map((c) => <button type="button" key={c} onClick={() => setSize(String(c))}>{c}%</button>)}</span>}
        {held && <small className="muted">You hold {price(held.qty)} {coin(symbol)}</small>}
      </div>
      {side === "BUY" && <Field label="Stop-loss" unit="% below buy price" value={stop} onChange={setStop}
        hint={held ? "Replaces this coin's current stop-loss" : `Required, ${setup.risk.stop_loss_min_pct} to ${setup.risk.stop_loss_max_pct}%`} />}
      <label className="field"><span>Reason</span>
        <textarea rows={2} maxLength={300} value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Why this trade, in a few words" />
      </label>
      <dl className="estimate" aria-live="polite">
        <dt>Estimated price</dt><dd>{price(est?.price)}</dd>
        <dt>Quantity</dt><dd>{est ? `${price(est.qty)} ${coin(symbol)}` : "–"}</dd>
        <dt>Fee</dt><dd>{num(est?.fee)}</dd>
        <dt>{side === "BUY" ? "Total cost" : "You receive"}</dt><dd><b>{num(est?.total)} USDT</b></dd>
      </dl>
      {nothingToSell ? <p className="error">You don't hold any {coin(symbol)}.</p> : check?.problem && <p className="error">{check.problem}</p>}
      <button className={`button large ${side === "BUY" ? "buy" : "sell"}`} disabled={busy || !order || !check || check.problem || !reasonOk}>
        {busy ? "Waiting for the next price…" : `${side === "BUY" ? "Buy" : "Sell"} ${coin(symbol)}`}
      </button>
      {!reasonOk && order && !check?.problem && <small className="muted">Write a short reason to place the order.</small>}
    </form>
  );
}

export default function Trade({ detail }) {
  const { live, setup } = useApp();
  const { engine, session, accounts } = live.data;
  const symbol = setup.symbols.includes(detail) ? detail : setup.symbols[0];
  const [interval, setInterval] = useState("1m");
  const [indicator, setIndicator] = useState("rsi_14");
  const bars = usePoll(`bars?symbol=${symbol}&interval=${interval}`, 10_000);
  const orders = usePoll("my_orders", 3000);
  const quote = engine.quotes[symbol];
  const isLive = engine.alive && !engine.blockers[symbol];
  const running = session?.status === "running";
  const me = running && accounts.find((a) => a.name === setup.human);
  const waiting = (me && orders.data?.filter((o) => o.status === "pending")) || [];

  return (
    <>
      <nav className="tabs" aria-label="Coin">
        {setup.symbols.map((s) => (
          <a key={s} href={`#/trade/${s}`} aria-current={s === symbol ? "true" : undefined}><b>{coin(s)}</b><span>{price(engine.quotes[s]?.bid)}</span></a>
        ))}
      </nav>
      <div className="trade">
        <Panel className="chart-panel">
          <div className="quote">
            <div><small>Bid</small><b>{price(quote?.bid)}</b></div>
            <div><small>Ask</small><b>{price(quote?.ask)}</b></div>
            <span className={`status ${isLive ? "running" : "stopped"}`}>{isLive ? "Live" : "Not live: orders won't fill"}</span>
            {quote && <time className="muted">{timeSeconds(quote.received_at)} IST</time>}
            <div className="quote-tools">
              <Segmented label="Bar length" options={[["1m", "1m"], ["5m", "5m"]]} value={interval} onChange={setInterval} />
              <select aria-label="Indicator" value={indicator} onChange={(e) => setIndicator(e.target.value)}>
                {Object.entries(INDICATORS).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
              </select>
            </div>
          </div>
          {bars.data?.length === 0 ? <Note>No recent bars stored. They appear while the engine runs.</Note>
            : <PriceChart bars={bars.data} indicator={indicator} view={`${symbol} ${interval}`} />}
          <p className="muted small">Finished bars only, IST. Lower pane: {INDICATORS[indicator]}.</p>
        </Panel>
        <Panel title={`Trade ${coin(symbol)}`}>
          {me ? (me.status === "stopped" ? <Note>You closed your account for this session.</Note> : <OrderTicket symbol={symbol} me={me} reloadOrders={orders.reload} />)
            : <Note>{running ? "You are not part of this session, so you can only watch. Include Human in the next one to trade." : <>No session is running. <a href="#/new">Start one that includes Human</a> to trade.</>}</Note>}
        </Panel>
      </div>
      {me && (
        <>
          <div className="figures">
            <div><small>Total value</small><b><Money value={me.value} /></b></div>
            <div><small>Cash</small><b><Money value={me.cash} /></b></div>
            <div><small>Holdings</small><b><Money value={me.holdings} /></b></div>
            <div><small>Profit/loss</small><b className={tone(me.pnl)}><Money value={me.pnl} sign /></b><small className={tone(me.pnl)}>{pct(me.return_pct)}</small></div>
          </div>
          <Panel title="Holdings">
            <Table rows={me.positions} rowKey={(p) => p.symbol} empty="You hold no coins." columns={[
              { key: "symbol", label: "Coin", render: (p) => <a href={`#/trade/${p.symbol}`}>{coin(p.symbol)}</a> },
              { key: "qty", label: "Quantity", num: true, render: (p) => price(p.qty) },
              { key: "bid", label: "Bid", num: true, render: (p) => price(p.bid) },
              { key: "value", label: "Value", num: true, render: (p) => <Money value={p.value} /> },
              { key: "stop", label: "Stop-loss at", num: true, render: (p) => price(p.stop) },
            ]} />
          </Panel>
          {waiting.length > 0 && (
            <Panel title="Waiting orders">
              <Table rows={waiting} rowKey={(o) => o.id} columns={[
                { key: "side", label: "Order", render: (o) => `${o.side === "BUY" ? "Buy" : "Sell"} ${coin(o.symbol)}` },
                { key: "limit_price", label: "Limit price", num: true, render: (o) => price(o.limit_price) },
                { key: "size", label: "Size", num: true, render: (o) => (o.spend_usdt ? `${num(o.spend_usdt)} USDT` : price(o.qty)) },
                { key: "reason", label: "Reason", wide: true },
                { key: "x", label: "", render: (o) => <ActionButton kind="cancel_order" payload={{ order_id: o.id }} done="Order cancelled" className="small" onDone={orders.reload}>Cancel order</ActionButton> },
              ]} />
            </Panel>
          )}
          <Panel title="My orders this session">
            <Table tall rows={orders.data} rowKey={(o) => o.id} empty="No orders yet." columns={[
              { key: "created_at", label: "Time (IST)", render: (o) => dateTime(o.created_at) },
              { key: "side", label: "Order", render: (o) => `${o.side === "BUY" ? "Buy" : "Sell"} ${coin(o.symbol)}${o.kind === "market" ? "" : ` (${o.kind})`}` },
              { key: "status", label: "Status", render: (o) => <span className={`status ${o.status}`}>{o.status}</span> },
              { key: "price", label: "Price", num: true, render: (o) => price(o.price) },
              { key: "filled_qty", label: "Quantity", num: true, render: (o) => price(o.filled_qty) },
              { key: "fee", label: "Fee", num: true, render: (o) => num(o.fee) },
              { key: "reason", label: "Reason", wide: true, render: (o) => <>{o.reason}{o.status_reason && <small>{o.status_reason}</small>}{o.assisted === 1 && <small>Assisted: agents were revealed</small>}</> },
            ]} />
          </Panel>
        </>
      )}
    </>
  );
}
