from datetime import date, timedelta

import pandas as pd
import pytest

from alphalab import quality, store
from alphalab.market_time import IST
from alphalab.providers import raw_dividend, undo_split_adjustment
from tests.fakes import CAL, CFG, DEC_2026, ist, make_bars


@pytest.fixture
def conn():
    return store.connect(":memory:")


def fetched(t: str):
    return ist(t)


# ---------- splits, bonuses, dividends ----------

def two_day_daily(before: float, after: float):
    idx = pd.DatetimeIndex([ist("2026-12-10 09:15"), ist("2026-12-11 09:15")], name="ts")
    return pd.DataFrame({"open": [before, after], "high": [before, after], "low": [before, after],
                         "close": [before, after], "volume": [100.0, 200.0]}, index=idx)


def test_undo_yahoo_split_adjustment():
    # 1:1 bonus (Yahoo ratio 2.0) on 11 Dec. Yahoo shows the 10 Dec price already halved (500).
    yahoo = two_day_daily(500, 505)
    raw = undo_split_adjustment(yahoo, [(date(2026, 12, 11), 2.0)], fetch_date=date(2026, 12, 20))
    assert raw["close"].tolist() == [1000, 505]     # as traded: 1000 before the bonus
    assert raw["volume"].tolist() == [50, 200]      # half as many shares before the bonus


def test_split_not_yet_known_to_yahoo_is_not_undone():
    yahoo = two_day_daily(1000, 505)  # fetched BEFORE the ex-date: Yahoo had not adjusted yet
    raw = undo_split_adjustment(yahoo, [(date(2026, 12, 11), 2.0)], fetch_date=date(2026, 12, 10))
    assert raw["close"].tolist() == [1000, 505]


def test_adjust_for_splits_only_uses_splits_known_at_decision_time():
    raw = two_day_daily(1000, 505)
    splits = [(date(2026, 12, 11), 2.0)]
    adj = store.adjust_for_splits(raw, splits, as_of=date(2026, 12, 11))
    assert adj["close"].tolist() == [500, 505]      # comparable prices: no fake 50% crash
    assert adj["volume"].tolist() == [200, 200]
    before = store.adjust_for_splits(raw.iloc[:1], splits, as_of=date(2026, 12, 10))
    assert before["close"].tolist() == [1000]       # on 10 Dec nobody knew about the split yet


def test_raw_dividend_undoes_yahoo_scaling():
    # Real case: RELIANCE paid Rs 10 on 2024-08-19, then a 1:1 bonus on 2024-10-28; Yahoo shows 5.0.
    splits = [(date(2024, 10, 28), 2.0)]
    assert raw_dividend(5.0, date(2024, 8, 19), splits, fetch_date=date(2026, 12, 23)) == 10.0
    assert raw_dividend(5.5, date(2025, 8, 14), splits, fetch_date=date(2026, 12, 23)) == 5.5


def test_split_jump_check():
    splits = [(date(2026, 12, 11), 2.0)]
    assert quality.split_jump_problems(two_day_daily(1000, 505), splits) == []  # correct as-traded
    assert quality.split_jump_problems(two_day_daily(500, 505), splits)         # forgot to undo
    assert quality.split_jump_problems(two_day_daily(2000, 505), splits)        # undid twice


# ---------- store ----------

def test_saving_twice_never_duplicates(conn):
    bars = make_bars(DEC_2026[:2])
    assert store.save_bars(conn, "X", "15m", bars, fetched("2026-12-02 16:00"), "test")["inserted"] == 50
    again = store.save_bars(conn, "X", "15m", bars, fetched("2026-12-02 17:00"), "test")
    assert again == {"inserted": 0, "revised": 0, "unchanged": 50}
    assert conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 50


def test_revised_bar_is_updated_and_logged(conn):
    bars = make_bars(DEC_2026[:1])
    store.save_bars(conn, "X", "15m", bars, fetched("2026-12-01 16:00"), "test")
    bars.iloc[3, bars.columns.get_loc("close")] += 1
    assert store.save_bars(conn, "X", "15m", bars, fetched("2026-12-01 17:00"), "test")["revised"] == 1
    assert conn.execute("SELECT COUNT(*) FROM data_issues WHERE kind='revised'").fetchone()[0] == 1


def test_bars_available_at_blocks_unfinished_and_not_yet_received(conn):
    bars = make_bars(DEC_2026[:1])
    store.save_bars(conn, "X", "15m", bars.iloc[:3], fetched("2026-12-01 10:01"), "test")   # 09:15..09:45
    store.save_bars(conn, "X", "15m", bars.iloc[3:4], fetched("2026-12-01 10:16"), "test")  # 10:00 bar
    store.save_bars(conn, "X", "15m", bars.iloc[4:], fetched("2026-12-01 16:00"), "test")
    assert store.bars_available_at(conn, CAL, "X", "15m", ist("2026-12-01 10:00")).empty  # nothing received yet
    # At 10:14 the 10:00 bar has not ended yet -> only 3 bars.
    assert len(store.bars_available_at(conn, CAL, "X", "15m", ist("2026-12-01 10:14"))) == 3
    # At 10:15 it has ended but we only received it at 10:16 -> still 3 (live).
    assert len(store.bars_available_at(conn, CAL, "X", "15m", ist("2026-12-01 10:15"))) == 3
    assert len(store.bars_available_at(conn, CAL, "X", "15m", ist("2026-12-01 10:16"))) == 4
    # Backtest ignores download time but still never sees unfinished bars.
    bt = store.bars_available_at(conn, CAL, "X", "15m", ist("2026-12-01 10:15"), respect_fetch_time=False)
    assert len(bt) == 4 and bt.index[-1] == ist("2026-12-01 10:00")


def test_bars_available_at_adjusts_splits(conn):
    store.save_bars(conn, "X", "1d", two_day_daily(1000, 505), fetched("2026-12-11 16:00"), "test")
    acts = pd.DataFrame([(date(2026, 12, 11), "split", 2.0)], columns=["ex_date", "kind", "value"])
    store.save_actions(conn, "X", acts, fetched("2026-12-11 16:00"), "test")
    df = store.bars_available_at(conn, CAL, "X", "1d", ist("2026-12-11 16:00"))
    assert df["close"].tolist() == [500, 505]


def test_stock_list_frozen_per_experiment(conn):
    store.check_universe(conn, "exp-1", CFG.all_symbols)
    store.check_universe(conn, "exp-1", CFG.all_symbols)  # same list: fine
    with pytest.raises(RuntimeError, match="Symbol list changed"):
        store.check_universe(conn, "exp-1", CFG.all_symbols[:-1])
    store.check_universe(conn, "exp-2", CFG.all_symbols[:-1])  # new experiment name: fine


def test_same_issue_logged_once(conn):
    assert store.log_issue(conn, "X", "15m", "missing", "2026-12-01: 1 bars")
    assert not store.log_issue(conn, "X", "15m", "missing", "2026-12-01: 1 bars")


# ---------- quality ----------

def test_clean_bars_drops_duplicates_offsession_broken_and_unfinished():
    # At 11:20 a real-time feed returns bars up to the in-progress 11:15 bar.
    bars = make_bars(DEC_2026[:1]).iloc[:9]                             # 09:15 .. 11:15
    extra = bars.iloc[[0]].copy()                                       # duplicate of 09:15
    pre_open = bars.iloc[[0]].copy(); pre_open.index = pd.DatetimeIndex([ist("2026-12-01 09:00")])
    holiday = bars.iloc[[0]].copy(); holiday.index = pd.DatetimeIndex([ist("2026-12-25 10:00")])
    df = pd.concat([pre_open, bars, extra, holiday])
    df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["low"] - 1     # 10:15 bar: impossible candle
    clean, issues = quality.clean_bars(CAL, df, "15m", now=ist("2026-12-01 11:20"), newest_may_be_partial=True)
    assert {k for k, _ in issues} == {"duplicate", "outside_session", "bad_candle"}
    # 11:15 has not ended; 09:15..11:00 = 8 bars, minus the broken one.
    assert clean.index[-1] == ist("2026-12-01 11:00") and len(clean) == 7
    assert not clean.index.duplicated().any()


def test_clean_bars_drops_newest_bar_of_a_delayed_feed():
    # Delayed feed at 11:20 only reaches 11:00; that newest bar may still be filling in.
    bars = make_bars(DEC_2026[:1]).iloc[:8]                             # 09:15 .. 11:00
    clean, _ = quality.clean_bars(CAL, bars, "15m", now=ist("2026-12-01 11:20"), newest_may_be_partial=True)
    assert clean.index[-1] == ist("2026-12-01 10:45")
    after_close, _ = quality.clean_bars(CAL, bars, "15m", now=ist("2026-12-01 18:00"))
    assert len(after_close) == 8                                        # market closed: all final


def test_filler_daily_bars_dropped_but_real_index_days_kept():
    df = two_day_daily(100, 100)
    df.loc[df.index[1], ["high", "volume"]] = [101.0, 0.0]   # index-like real day: range > 0, no volume
    df.loc[df.index[0], "volume"] = 0.0                      # flat + zero volume = Yahoo filler
    clean, issues = quality.clean_bars(CAL, df, "1d", now=ist("2026-12-23 18:00"))
    assert [k for k, _ in issues] == ["filler"] and list(clean.index) == [df.index[1]]


def test_missing_bars_found():
    bars = make_bars(DEC_2026[:2]).drop([ist("2026-12-01 10:00"), ist("2026-12-02 15:15")])
    gaps = quality.missing_bars(CAL, bars.index, "15m", DEC_2026[:2] + [date(2026, 12, 25)])
    assert gaps == {date(2026, 12, 1): [ist("2026-12-01 10:00")], date(2026, 12, 2): [ist("2026-12-02 15:15")]}


def test_stale_symbols_only_while_open():
    now = ist("2026-12-24 11:00")
    newest = {"FRESH": now - timedelta(minutes=16), "OLD": now - timedelta(minutes=45), "NONE": None}
    limit = timedelta(minutes=CFG.data.stale_after_minutes)
    assert quality.stale_symbols(newest, now, limit, market_open=True) == ["NONE", "OLD"]
    assert quality.stale_symbols(newest, now, limit, market_open=False) == []
