// Numbers and times. All times are shown in IST.
const MINUS = "\u2212";
const NONE = "\u2013";
const missing = (x) => x === null || x === undefined || Number.isNaN(x);
const fix = (text) => text.replace("-", MINUS);

export const num = (x, digits = 2) =>
  missing(x) ? NONE : fix(x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }));

export const signed = (x, digits = 2) => (missing(x) ? NONE : (x > 0 ? "+" : "") + num(x, digits));

export const pct = (x, digits = 2) => (missing(x) ? NONE : signed(x, digits) + "%");

/** Prices and quantities keep their own precision: 48,804.75 or 0.8045 */
export const price = (x) => (missing(x) ? NONE : x.toLocaleString("en-US", { maximumSignificantDigits: x >= 1000 ? 8 : 6 }));

export const inr = (x, rate, sign = false) =>
  (sign && x > 0 ? "+" : x < 0 ? MINUS : "") +
  "\u20b9" + Math.abs(x * rate).toLocaleString("en-IN", { maximumFractionDigits: 0 });

export const coin = (symbol) => symbol.replace("USDT", "");

const ist = (options) => new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Kolkata", hourCycle: "h23", ...options });
const clock = ist({ hour: "2-digit", minute: "2-digit" });
const seconds = ist({ hour: "2-digit", minute: "2-digit", second: "2-digit" });
const full = ist({ day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

export const time = (t) => (t ? clock.format(new Date(t)) : NONE);
export const timeSeconds = (t) => (t ? seconds.format(new Date(t)) : NONE);
export const dateTime = (t) => (t ? full.format(new Date(t)) : NONE);

export function duration(ms) {
  const minutes = Math.max(0, Math.floor(ms / 60_000));
  if (minutes >= 2880) return `${Math.floor(minutes / 1440)} days`;
  return minutes < 60 ? `${minutes}m` : `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, "0")}m`;
}

export const tone = (x) => (missing(x) || Math.abs(x) < 0.005 ? "" : x > 0 ? "up" : "down");

/** Each participant keeps one colour everywhere (see --who-* in styles.css). */
const COLOURS = {
  Human: "human", "Hold BTC": "btc", "Equal-weight hold": "equal", "Mean reversion": "mean",
  // the three groups of agents are never in the same chart, so they use the same six colours
  "Trend breakout": "equal", "Dip buyer": "mean", "Volume surge": "a", "Momentum rotation": "b", "Safe basket": "c",
  Committee: "d", "Fund manager": "human",
  "AI Solo": "equal", "AI Scholar": "mean", "AI Thinker": "a", "AI Learner": "b", "AI Team": "c", "AI Reviewer": "d",
  "AI Chartist": "equal", "AI Newsreader": "mean", "AI Professor": "a", "AI Research Team": "c",
  "Patient rules": "equal", "Patient Trader": "c", Quant: "mean", "AI Quant": "a", "Agent 1": "human",
};
export const GROUPS = [["yardstick", "You and the yardsticks"], ["twins", "Agent 1 and the tested agents"], ["rules", "Rule agents"], ["ai", "AI agents"], ["ai_plus", "AI with charts and news"]];
export const colour = (name) => `var(--who-${COLOURS[name] ?? "random"})`;
