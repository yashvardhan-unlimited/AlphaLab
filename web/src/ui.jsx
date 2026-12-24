// Small building blocks used on every page.
import { createContext, useContext, useEffect, useRef, useState } from "react";
import { CircleCheck, CircleX, X } from "lucide-react";
import { colour, inr, num, signed } from "./format.js";
import { send } from "./api.js";

export const AppContext = createContext(null);
export const useApp = () => useContext(AppContext);

/** An amount in USDT, with INR underneath when that is switched on. */
export function Money({ value, sign = false }) {
  const { rate } = useApp();
  if (value === null || value === undefined) return <>{"\u2013"}</>;
  return (
    <span className="money">
      {sign ? signed(value) : num(value)}
      {rate && <small>{inr(value, rate.rate, sign)}</small>}
    </span>
  );
}

export const Who = ({ name, version }) => (
  <span className="who">
    <i style={{ background: colour(name) }} />
    {name}
    {version > 0 && <small>v{version}</small>}
  </span>
);

export function Panel({ title, aside, children, className = "" }) {
  return (
    <section className={`panel ${className}`}>
      {(title || aside) && (
        <header>
          {title && <h2>{title}</h2>}
          {aside && <div className="aside">{aside}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export const Empty = ({ children }) => <p className="empty">{children}</p>;
export const Note = ({ kind = "info", children }) => <p className={`note ${kind}`}>{children}</p>;

export function Segmented({ label, options, value, onChange, tone }) {
  return (
    <div className={`segmented ${tone ?? ""}`} role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button key={key} type="button" aria-pressed={value === key} data-value={key} onClick={() => onChange(key)}>
          {text}
        </button>
      ))}
    </div>
  );
}

/** columns: [{ key, label, num?, render? }] */
export function Table({ columns, rows, rowKey, empty = "Nothing here yet.", tall = false }) {
  if (!rows?.length) return <Empty>{empty}</Empty>;
  return (
    <div className={`table ${tall ? "tall" : ""}`} tabIndex={0}>
      <table>
        <thead>
          <tr>{columns.map((c) => <th key={c.key} className={c.num ? "num" : ""}>{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={rowKey ? rowKey(r, i) : i}>
              {columns.map((c) => (
                <td key={c.key} className={`${c.num ? "num" : ""} ${c.wide ? "wide" : ""}`}>
                  {c.render ? c.render(r, i) : (r[c.key] ?? "\u2013")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Dialog({ title, onClose, children, actions }) {
  const ref = useRef(null);
  useEffect(() => ref.current.showModal(), []);
  return (
    <dialog ref={ref} onClose={onClose} onClick={(e) => e.target === ref.current && onClose()}>
      <div className="dialog-body">
        <h2>{title}</h2>
        {children}
        <footer>
          <button type="button" className="button" onClick={onClose}>Cancel</button>
          {actions}
        </footer>
      </div>
    </dialog>
  );
}

let nextId = 1;
export function useToasts() {
  const [toasts, setToasts] = useState([]);
  const close = (id) => setToasts((all) => all.filter((t) => t.id !== id));
  const toast = (ok, title, text = "") => {
    const id = nextId++;
    setToasts((all) => [...all.slice(-3), { id, ok, title, text }]);
    if (ok) setTimeout(() => close(id), 6000); // problems stay until you close them
  };
  const view = (
    <div className="toasts" role="status" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast ${t.ok ? "ok" : "bad"}`}>
          {t.ok ? <CircleCheck size={18} /> : <CircleX size={18} />}
          <div><strong>{t.title}</strong>{t.text && <p>{t.text}</p>}</div>
          <button type="button" className="icon" aria-label="Close message" onClick={() => close(t.id)}><X size={16} /></button>
        </div>
      ))}
    </div>
  );
  return { toast, view };
}

/** A button that sends one action to the engine and reports what happened. */
export function ActionButton({ kind, payload, done, className = "", onDone, children, ...rest }) {
  const { toast, live } = useApp();
  const [busy, setBusy] = useState(false);
  const run = async () => {
    setBusy(true);
    try {
      const { ok, text } = await send(kind, payload);
      toast(ok, ok ? done : "Not done", ok ? "" : text);
      live.reload();
      if (ok) onDone?.();
    } catch (error) {
      toast(false, "Not done", error.message);
    }
    setBusy(false);
  };
  return (
    <button type="button" className={`button ${className}`} {...rest} disabled={busy || rest.disabled} onClick={run}>
      {children}
    </button>
  );
}
