"""Download/refresh market data into SQLite and print a quality report.

Run:  .venv\\Scripts\\python scripts\\update_data.py
Safe to re-run any time; it only adds new bars. Run it at least every ~3 weeks
(daily is better) so no 1-minute bars are lost: Yahoo keeps them for only ~30 days.
"""
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from alphalab import quality, store
from alphalab.config import load_config
from alphalab.market_time import IST, bar_end, expected_bar_starts, is_market_open, now_ist
from alphalab.providers import YFinanceProvider

INTERVALS = ["1d", "15m", "1m"]


def main() -> None:
    cfg = load_config()
    conn = store.connect(cfg.data.db_path)
    store.check_universe(conn, cfg)
    provider = YFinanceProvider(cfg)
    now = now_ist()
    delays = []
    print(f"Update started {now:%Y-%m-%d %H:%M:%S} IST, market {'OPEN' if is_market_open(cfg, now) else 'closed'}")

    for symbol in cfg.all_symbols:
        fetched_at = now_ist().isoformat(timespec="seconds")
        try:
            store.save_actions(conn, symbol, provider.fetch_actions(symbol), fetched_at, provider.name)
        except Exception as e:  # without splits we cannot convert prices correctly -> skip symbol
            store.log_issue(conn, symbol, "-", "fetch_error", f"actions: {e!r}")
            print(f"  {symbol}: FAILED to get corporate actions ({e!r}); skipped")
            continue
        for interval in INTERVALS:
            last = conn.execute("SELECT MAX(ts) FROM bars WHERE symbol=? AND interval=?",
                                (symbol, interval)).fetchone()[0]
            if last:  # re-fetch a little overlap to catch late revisions
                start = datetime.fromisoformat(last) - timedelta(days=5 if interval == "1d" else 1)
            elif interval == "1d":
                start = datetime.combine(cfg.data.daily_history_start, datetime.min.time(), IST)
            else:
                start = provider.earliest_start(interval, now)
            try:
                df = provider.fetch_bars(symbol, interval, start, now)
            except Exception as e:
                store.log_issue(conn, symbol, interval, "fetch_error", f"{start:%Y-%m-%d}: {e!r}")
                print(f"  {symbol} {interval}: FAILED ({e!r})")
                continue
            if interval == "1m" and is_market_open(cfg, now) and len(df):
                delays.append((now - bar_end(cfg, df.index[-1], "1m")).total_seconds() / 60)
            df, issues = quality.clean_bars(cfg, df, interval, now)
            for kind, detail in issues:
                store.log_issue(conn, symbol, interval, kind, detail)
            res = store.save_bars(conn, symbol, interval, df, fetched_at, provider.name)
            print(f"  {symbol:<11} {interval:>3}: +{res['inserted']} new, {res['revised']} revised"
                  + (f", {len(issues)} issue(s)" if issues else ""))

    report(cfg, conn, now, delays)


def report(cfg, conn, now, delays) -> None:
    print("\n=== Quality report ===")
    rows, whole_day_gaps = [], {}
    newest_1m = {}
    for symbol in cfg.all_symbols:
        for interval in INTERVALS:
            df = store.load_bars(conn, symbol, interval)
            if df.empty:
                rows.append((symbol, interval, 0, "-", "-", "-"))
                continue
            days = quality.calendar_days(cfg, df.index[0].date(), now.date())
            gaps = quality.missing_bars(cfg, df.index, interval, days)
            # bars that may simply not have arrived yet (data delay) are not "missing"
            cutoff = now - timedelta(minutes=cfg.data.stale_after_minutes)
            gaps = {d: [t for t in ts if bar_end(cfg, t, interval) <= cutoff] for d, ts in gaps.items()}
            gaps = {d: ts for d, ts in gaps.items() if ts}
            for d, ts in gaps.items():
                store.log_issue(conn, symbol, interval, "missing",
                                f"{d}: {len(ts)} bars missing, first {ts[0]:%H:%M}")
                if interval in ("1d", "15m") and len(ts) == len(expected_bar_starts(cfg, d, interval)):
                    whole_day_gaps.setdefault((d, interval), set()).add(symbol)
            if interval == "1m":
                newest_1m[symbol] = bar_end(cfg, df.index[-1], "1m")
            rows.append((symbol, interval, len(df), df.index[0].strftime("%Y-%m-%d %H:%M"),
                         df.index[-1].strftime("%Y-%m-%d %H:%M"), sum(len(t) for t in gaps.values())))
    table = pd.DataFrame(rows, columns=["symbol", "interval", "bars", "first", "last", "missing"])
    print(table.to_string(index=False))

    print("\nSplit/bonus check (as-traded prices must jump by the split ratio on the ex-date):")
    any_split = False
    for symbol in cfg.stocks:
        splits = store.load_splits(conn, symbol)
        daily = store.load_bars(conn, symbol, "1d")
        for ex, ratio in splits:
            if daily.empty or ex < daily.index[0].date():
                continue
            any_split = True
            probs = quality.split_jump_problems(daily, [(ex, ratio)])
            for p in probs:
                store.log_issue(conn, symbol, "1d", "split_check", p)
            print(f"  {symbol} {ex} x{ratio}: {'PROBLEM - ' + probs[0] if probs else 'ok'}")
    if not any_split:
        print("  no splits in stored history")

    everyone = set(cfg.all_symbols)
    suspects = sorted({d for (d, _), s in whole_day_gaps.items() if s == everyone})
    print("\nTrading days (per config) with NO data for ANY symbol (possible holiday missing from config):",
          [d.isoformat() for d in suspects] or "none")

    if delays:
        print(f"\nMeasured Yahoo delay (now - end of newest 1m bar): median {statistics.median(delays):.1f} min, "
              f"max {max(delays):.1f} min over {len(delays)} symbols")
        stale = quality.stale_symbols(cfg, newest_1m, now)
        print("Stale symbols (would be skipped for trading):", stale or "none")
    else:
        print("\nDelay not measured: market is closed. Re-run between 09:15 and 15:30 IST on a trading day.")

    n = conn.execute("SELECT kind, COUNT(*) FROM data_issues GROUP BY kind").fetchall()
    print("Logged data issues (all time):", dict(n) or "none")


if __name__ == "__main__":
    main()
