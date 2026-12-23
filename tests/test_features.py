import numpy as np
import pandas as pd
import pytest

from alphalab.features import add_features
from tests.fakes import DEC_2026, ist, make_bars


def frame(close, volume=None, start="2026-12-01 09:15", freq="15min"):
    idx = pd.date_range(ist(start), periods=len(close), freq=freq, name="ts")
    c = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c,
                         "volume": volume if volume is not None else 1000.0}, index=idx)


def test_no_look_ahead_cutting_the_future_changes_nothing():
    bars = make_bars(DEC_2026, "15m", seed=1)
    full = add_features(bars, "15m")
    for n in (30, 200, 333):
        part = add_features(bars.iloc[:n], "15m")
        pd.testing.assert_frame_equal(part, full.iloc[:n])


def test_returns():
    f = add_features(frame([100, 110, 99]), "1d")
    assert f["ret_1"].iloc[1] == pytest.approx(0.10)
    assert f["ret_1"].iloc[2] == pytest.approx(-0.10)


def test_rsi_only_gains_is_100():
    assert add_features(frame(np.arange(1, 31)), "1d")["rsi_14"].iloc[-1] == pytest.approx(100)


def test_rsi_matches_hand_written_wilder_loop():
    close = [44, 44.3, 44.1, 43.6, 44.3, 44.8, 45.1, 45.4, 45.8, 46.1, 45.9, 46.2, 45.6, 46.3, 46.3, 46.0, 46.4]
    gain = loss = None
    for prev, cur in zip(close, close[1:]):
        g, l = max(cur - prev, 0), max(prev - cur, 0)
        gain = g if gain is None else gain + (g - gain) / 14   # Wilder: new = old + (x - old)/14
        loss = l if loss is None else loss + (l - loss) / 14
    expected = 100 - 100 / (1 + gain / loss)
    assert add_features(frame(close), "1d")["rsi_14"].iloc[-1] == pytest.approx(expected)


def test_atr_with_constant_range():
    df = frame([100.0] * 30)
    df["high"], df["low"] = 101.0, 99.0           # every bar's true range = 2
    assert add_features(df, "1d")["atr_14"].iloc[-1] == pytest.approx(2.0)


def test_zscore():
    close = [100.0] * 19 + [110.0]
    expected = (110 - np.mean(close)) / np.std(close, ddof=1)
    assert add_features(frame(close), "1d")["zscore_20"].iloc[-1] == pytest.approx(expected)


def test_vwap_deviation_resets_daily():
    df = frame([100, 200], volume=[1.0, 3.0])     # same day; flat candles so typical price = close
    f = add_features(df, "15m")
    vwap = (100 * 1 + 200 * 3) / 4                # 175
    assert f["vwap_dev"].iloc[1] == pytest.approx(200 / vwap - 1)
    next_day = pd.concat([df, frame([50], volume=[5.0], start="2026-12-02 09:15")])
    assert add_features(next_day, "15m")["vwap_dev"].iloc[-1] == pytest.approx(0.0)


def test_relative_volume_compares_same_time_slot():
    bars = make_bars(DEC_2026[:12], "15m")
    bars["volume"] = 100.0
    bars.loc[bars.index[-1], "volume"] = 300.0    # last 15:15 bar has 3x the usual volume
    f = add_features(bars, "15m")
    assert f["rel_volume"].iloc[-1] == pytest.approx(3.0)
    assert f["rel_volume"].iloc[-2] == pytest.approx(1.0)


def test_index_without_volume_gives_nan_not_inf():
    f = add_features(frame([100, 101, 102], volume=0.0), "15m")
    assert f["vwap_dev"].isna().all() and not np.isinf(f.select_dtypes("number")).any().any()


def test_ret_day_uses_previous_session_close():
    df = pd.concat([frame([100, 102]), frame([105, 99], start="2026-12-02 09:15")])
    f = add_features(df, "15m")
    assert f["ret_day"].iloc[2] == pytest.approx(105 / 102 - 1)
    assert np.isnan(f["ret_day"].iloc[0])
