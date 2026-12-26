"""Reading charts with code: candle patterns, trend structure, support and resistance on 1-hour candles.

The language model never looks at a picture. It gets facts ("ETH: bullish engulfing, 0.8% below resistance") plus
LESSONS: what really happened after each pattern on our own coins, measured by scripts/learn_charts.py.
"""
import json

import pandas as pd

from alphalab.config import ROOT

LESSONS_FILE = ROOT / "alphalab" / "knowledge" / "chart_lessons.json"

MEANING = {   # what the textbooks say
    "bullish engulfing": "a green candle swallows the red one before it; textbooks: buyers take over",
    "bearish engulfing": "a red candle swallows the green one before it; textbooks: sellers take over",
    "hammer": "long lower wick after a fall; textbooks: the drop was bought",
    "shooting star": "long upper wick after a rise; textbooks: the rise was sold",
    "breakout": "first close above the last 48 hours; textbooks: a new move up starts",
    "breakdown": "first close below the last 48 hours; textbooks: a new move down starts",
    "breakout on volume": "breakout with twice the normal volume; textbooks: more reliable",
    "golden cross": "20-hour average crosses above the 50-hour one; textbooks: uptrend begins",
    "death cross": "20-hour average crosses below the 50-hour one; textbooks: downtrend begins",
    "squeeze": "price range at its tightest of the week; textbooks: a big move is near, direction unknown",
    "oversold": "RSI below 25; textbooks: a bounce is due",
    "overbought": "RSI above 75; textbooks: a pause is due",
    "higher highs and lows": "each day's high and low above the day before; textbooks: healthy uptrend",
    "lower highs and lows": "each day's high and low below the day before; textbooks: downtrend",
    "at support": "within 1% of the 7-day low; textbooks: buyers often defend it",
    "at resistance": "within 1% of the 7-day high; textbooks: sellers often defend it",
}


def hourly(bars: pd.DataFrame) -> pd.DataFrame:
    """1-hour candles from 5-minute bars. Unfinished hours are left out, so nothing is known too early."""
    g = bars.groupby(bars.index.floor("h"))
    h = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                      "close": g["close"].last(), "volume": g["volume"].sum()})
    return h[g.size() == 12]


def patterns(h: pd.DataFrame) -> pd.DataFrame:
    """One True/False column per pattern, known at the END of each hour."""
    o, hi, lo, c, v = h["open"], h["high"], h["low"], h["close"], h["volume"]
    body, green, span = (c - o).abs(), c > o, hi - lo
    top, bottom = pd.concat([o, c], axis=1).max(axis=1), pd.concat([o, c], axis=1).min(axis=1)
    usual = body.rolling(24).mean()
    delta = c.diff()
    up, down = delta.clip(lower=0).rolling(14).mean(), -delta.clip(upper=0).rolling(14).mean()
    rsi = 100 - 100 / (1 + up / down)
    fast, slow = c.rolling(20).mean(), c.rolling(50).mean()
    width = c.rolling(20).std() / fast
    above, below = c > hi.shift(1).rolling(48).max(), c < lo.shift(1).rolling(48).min()
    day_hi, day_lo = hi.rolling(24).max(), lo.rolling(24).min()
    swallows = (top >= top.shift(1)) & (bottom <= bottom.shift(1)) & (body > usual)
    return pd.DataFrame({
        "bullish engulfing": green & ~green.shift(1, fill_value=True) & swallows,
        "bearish engulfing": ~green & green.shift(1, fill_value=False) & swallows,
        "hammer": (bottom - lo > 2 * body) & (hi - top < 0.3 * span) & (span > 1.5 * usual) & (c < c.shift(6)),
        "shooting star": (hi - top > 2 * body) & (bottom - lo < 0.3 * span) & (span > 1.5 * usual) & (c > c.shift(6)),
        "breakout": above & ~above.shift(1, fill_value=False),
        "breakdown": below & ~below.shift(1, fill_value=False),
        "breakout on volume": above & ~above.shift(1, fill_value=False) & (v > 2 * v.rolling(168).mean()),
        "golden cross": (fast > slow) & (fast.shift(1) <= slow.shift(1)),
        "death cross": (fast < slow) & (fast.shift(1) >= slow.shift(1)),
        "squeeze": width <= width.rolling(168).min() * 1.05,
        "oversold": rsi < 25,
        "overbought": rsi > 75,
        "higher highs and lows": (day_hi > day_hi.shift(24)) & (day_lo > day_lo.shift(24)) & (day_hi.shift(24) > day_hi.shift(48)),
        "lower highs and lows": (day_hi < day_hi.shift(24)) & (day_lo < day_lo.shift(24)) & (day_lo.shift(24) < day_lo.shift(48)),
        "at support": c < lo.rolling(168).min() * 1.01,
        "at resistance": c > hi.rolling(168).max() * 0.99,
    })


def chart_facts(bars: pd.DataFrame) -> dict | None:
    """The chart of one coin right now, for the snapshot. Candle patterns count for the last 3 finished hours."""
    h = hourly(bars)
    if len(h) < 200:
        return None
    p, price = patterns(h), float(bars["close"].iloc[-1])
    states = ["squeeze", "oversold", "overbought", "higher highs and lows", "lower highs and lows", "at support", "at resistance"]
    now = [n for n in p.columns if (p[n].iloc[-1] if n in states else p[n].iloc[-3:].any())]
    low, high = float(h["low"].iloc[-168:].min()), float(h["high"].iloc[-168:].max())
    days = h["close"].iloc[::-24].iloc[::-1].pct_change().dropna().tail(7) * 100      # one number per day, newest last
    return {"patterns": now, "days_pct": [round(float(x), 1) for x in days], "below_7d_high_pct": round((high / price - 1) * 100, 2),
            "above_7d_low_pct": round((price / low - 1) * 100, 2)}


def lessons() -> dict:
    return json.loads(LESSONS_FILE.read_text(encoding="utf-8")) if LESSONS_FILE.exists() else {}


def lessons_text(names: list[str]) -> str:
    """The chart school for these patterns: textbook meaning next to the measured result."""
    data = lessons()
    lines = [f"CHART SCHOOL. Measured on {data['coins']} coins, {data['from']} to {data['to']} (1-hour candles). 'extra' = average move "
             "after the pattern compared with a normal period of the same coin. A trade costs 0.25%, so an extra below that is useless."]
    for name, r in data["patterns"].items():
        if name not in names:
            continue
        lines.append(f"- {name}: {MEANING[name]}. MEASURED: extra {r['extra_4h_pct']:+.2f}% after 4h, {r['extra_24h_pct']:+.2f}% after 24h, "
                     f"{r['times']} times. {r['verdict']}")
    return "\n".join(lines)
