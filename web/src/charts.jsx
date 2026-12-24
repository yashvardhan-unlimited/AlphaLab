import { useEffect, useRef } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { CandlestickSeries, ColorType, createChart, HistogramSeries, LineSeries } from "lightweight-charts";
import { colour, dateTime, pct, time } from "./format.js";
import { Empty, useApp, Who } from "./ui.jsx";

const MEDIAN = "Random agents (median)";

function EquityTip({ active, payload, label, names }) {
  if (!active || !payload?.length) return null;
  const point = payload[0].payload;
  const shown = [...names].sort((a, b) => (point[b] ?? -1e9) - (point[a] ?? -1e9));
  return (
    <div className="chart-tip">
      <time>{dateTime(label)}</time>
      {shown.map((n) => <div key={n}><Who name={n} /><b>{pct(point[n], 3)}</b></div>)}
      {point.median !== undefined && (
        <>
          <div><Who name={MEDIAN} /><b>{pct(point.median, 3)}</b></div>
          <div className="muted"><span>Random, middle 90%</span><b>{pct(point.low, 2)} to {pct(point.high, 2)}</b></div>
        </>
      )}
    </div>
  );
}

/** % return of everyone; the random agents are one shaded band plus their median. */
export function EquityChart({ curve, names, height = 320 }) {
  if (!curve || curve.length < 2) return <Empty>The chart appears after two recorded minutes.</Empty>;
  const hasRandom = curve[0].median !== undefined;
  const data = curve.map((p) => ({ ...p, band: [p.low, p.high] }));
  const long = curve.at(-1).t - curve[0].t > 86_400_000;
  return (
    <>
      <div className="legend">
        {names.map((n) => <Who key={n} name={n} />)}
        {hasRandom && <span className="who"><i className="dash" />{MEDIAN}</span>}
        {hasRandom && <span className="who"><i className="band" />Middle 90% of random agents</span>}
      </div>
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} tickFormatter={long ? dateTime : time}
            minTickGap={60} stroke="var(--axis)" tick={{ fill: "var(--ink-2)", fontSize: 12 }} tickLine={false} />
          <YAxis width={62} tickFormatter={(v) => pct(v, 2)} stroke="none" domain={["auto", "auto"]}
            tick={{ fill: "var(--ink-2)", fontSize: 12 }} />
          <ReferenceLine y={0} stroke="var(--axis)" />
          {hasRandom && <Area dataKey="band" fill="var(--who-random)" fillOpacity={0.16} stroke="none" isAnimationActive={false} activeDot={false} />}
          {hasRandom && <Line dataKey="median" stroke="var(--who-random)" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />}
          {names.map((n) => (
            <Line key={n} dataKey={(p) => p[n]} name={n} stroke={colour(n)} strokeWidth={2} dot={false} isAnimationActive={false}
              activeDot={{ r: 4, stroke: "var(--surface)", strokeWidth: 2 }} />
          ))}
          <Tooltip content={<EquityTip names={names} />} cursor={{ stroke: "var(--axis)" }} />
        </ComposedChart>
      </ResponsiveContainer>
    </>
  );
}

const IST = 5.5 * 3600; // the chart library prints UTC, so times are shifted to read as IST
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Finished candles with volume, and one indicator below. */
export function PriceChart({ bars, indicator, view }) {
  const { theme } = useApp();
  const box = useRef(null);
  const chart = useRef(null);

  useEffect(() => {
    const c = createChart(box.current, {
      autoSize: true,
      layout: {
        background: { type: ColorType.Solid, color: css("--surface") }, textColor: css("--ink-2"),
        fontFamily: "IBM Plex Sans", panes: { separatorColor: css("--line") },
      },
      grid: { vertLines: { visible: false }, horzLines: { color: css("--grid") } },
      rightPriceScale: { borderVisible: false },
      timeScale: { borderColor: css("--line"), timeVisible: true, secondsVisible: false },
    });
    const candles = c.addSeries(CandlestickSeries, {
      upColor: css("--candle-up"), wickUpColor: css("--candle-up"), downColor: css("--candle-down"),
      wickDownColor: css("--candle-down"), borderVisible: false,
    });
    const volume = c.addSeries(HistogramSeries, { priceScaleId: "", priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false });
    volume.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
    candles.priceScale().applyOptions({ scaleMargins: { top: 0.06, bottom: 0.22 } });
    const line = c.addSeries(LineSeries, { color: css("--ink-2"), lineWidth: 2, priceLineVisible: false }, 1);
    c.panes()[0].setStretchFactor(3);
    c.panes()[1].setStretchFactor(1);
    chart.current = { c, candles, volume, line, view: null };
    return () => c.remove();
  }, [theme]);

  useEffect(() => {
    const { c, candles, volume, line } = chart.current;
    if (!bars?.length) return;
    const last = bars.at(-1).close;
    const digits = last >= 1000 ? 2 : last >= 10 ? 3 : 4;
    candles.applyOptions({ priceFormat: { type: "price", precision: digits, minMove: 10 ** -digits } });
    const small = ["vwap_dev"].includes(indicator);
    line.applyOptions({ priceFormat: { type: "price", precision: small ? 4 : 2, minMove: small ? 0.0001 : 0.01 } });
    candles.setData(bars.map((b) => ({ time: b.time + IST, open: b.open, high: b.high, low: b.low, close: b.close })));
    volume.setData(bars.map((b) => ({
      time: b.time + IST, value: b.volume, color: css(b.close >= b.open ? "--candle-up" : "--candle-down") + "66",
    })));
    line.setData(bars.map((b) => (b[indicator] === null ? { time: b.time + IST } : { time: b.time + IST, value: b[indicator] })));
    if (chart.current.view !== view) {
      c.timeScale().setVisibleLogicalRange({ from: bars.length - 120, to: bars.length + 3 });
      chart.current.view = view; // new bars later don't move the part you are looking at
    }
  }, [bars, indicator, view, theme]);

  return <div className="price-chart" ref={box} />;
}
