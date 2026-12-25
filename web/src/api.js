// Talking to the local Python server (alphalab/web.py).
import { useCallback, useEffect, useState } from "react";

const NOT_RUNNING = "The panel's server is not running. Double-click start.bat; this page then reconnects by itself.";

async function request(path, options) {
  let response;
  try {
    response = await fetch(`/api/${path}`, options);
  } catch {
    throw new Error(NOT_RUNNING);
  }
  if (!response.ok) {
    const text = await response.text();
    if (!text) throw new Error(NOT_RUNNING); // `npm run dev` answers with an empty error when it can't reach the server
    let body = {};
    try { body = JSON.parse(text); } catch { /* not JSON: show the status below */ }
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return response;
}

export const get = (path) => request(path).then((r) => r.json());

const post = (path, body = {}) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-AlphaLab": "1" },
    body: JSON.stringify(body),
  });

export const preview = (order) => post("preview", order).then((r) => r.json());

export const startEngine = () => post("engine/start");

/** Load `path` now and again every `ms`. Keeps showing the last data if one request fails. */
export function usePoll(path, ms) {
  const [state, setState] = useState({ path: null, data: null, error: null });
  const load = useCallback(async () => {
    if (!path) return;
    try {
      const data = await get(path);
      setState({ path, data, error: null });
      return true;
    } catch (error) {
      setState((old) => ({ path, data: old.path === path ? old.data : null, error }));
      return false;
    }
  }, [path]);

  useEffect(() => {
    let timer;
    let stopped = false;
    const loop = async () => {
      const failed = !document.hidden && (await load()) === false;
      if (!stopped && (ms || failed)) timer = setTimeout(loop, failed ? Math.min(ms || 3000, 3000) : ms);
    };
    loop();
    const onShow = () => !document.hidden && load();
    document.addEventListener("visibilitychange", onShow);
    return () => {
      stopped = true;
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", onShow);
    };
  }, [load, ms]);

  const current = state.path === path;
  return { data: current ? state.data : null, error: current ? state.error : null, reload: load };
}

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Send one action and wait until the engine has answered (and, for a market order, filled it). */
export async function send(kind, payload = {}) {
  const { id } = await post("commands", { kind, payload }).then((r) => r.json());
  if (kind.startsWith("ui_")) return { ok: true, text: "" };
  const until = Date.now() + 70_000; // the engine may wait up to 60 s for healthy prices
  while (Date.now() < until) {
    await wait(300);
    const { status, result, order } = await get(`commands/${id}`);
    if (status === "failed") return { ok: false, text: result };
    if (status !== "done") continue;
    if (!order) return { ok: true, text: result };
    if (order.status === "filled") return { ok: true, order, text: "" };
    if (order.status !== "pending") return { ok: false, order, text: order.status_reason };
    if (payload.kind === "limit") return { ok: true, order, text: "" };
  }
  return { ok: false, text: "No answer from the engine yet. Check the action log on the History page." };
}

export async function downloadTrades(sessionId) {
  const blob = await post(`export/${sessionId}`).then((r) => r.blob());
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `alphalab_session_${sessionId}_trades.csv`;
  link.click();
  URL.revokeObjectURL(link.href);
}
