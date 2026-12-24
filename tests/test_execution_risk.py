"""Costs, rounding and risk rules. Numbers are worked out by hand in the comments."""
import pytest

from alphalab.execution import Costs, buy_calc, liquidation_value, round_down, sell_calc
from alphalab.risk import OrderRequest, RiskContext, check_order
from tests.crypto_fakes import CFG

COSTS = Costs(fee_rate=0.001, slippage_bps=2)
LIMITS = CFG.risk  # 25% per coin, 3% daily loss, stop 0.5-20%


def test_round_down_handles_float_noise():
    assert round_down(0.30000000000000004, 0.1) == 0.3
    assert round_down(0.29999999999, 0.1) == 0.3
    assert round_down(1.23456, 0.001) == 1.234
    assert round_down(0.000019, 0.00001) == 0.00001


def test_buy_at_ask_plus_slippage_and_fee_never_overspends():
    f = buy_calc(ask=100.0, spend_usdt=1000.0, costs=COSTS, step=0.001, min_notional=5)
    assert f.price == pytest.approx(100.02)                 # 100 x (1 + 0.0002)
    assert f.qty == 9.988                                   # 1000 / (100.02 x 1.001) = 9.98801 -> down to 0.001
    assert f.notional == pytest.approx(9.988 * 100.02)      # 998.99976
    assert f.fee == pytest.approx(0.99899976)               # 0.1% of notional
    assert f.notional + f.fee <= 1000.0
    assert f.slippage_cost == pytest.approx(9.988 * 0.02)   # paid 0.02 above the ask per coin


def test_buy_below_exchange_minimum_is_refused():
    assert "minimum" in buy_calc(100.0, 4.0, COSTS, 0.001, 5)


def test_sell_at_bid_minus_slippage_and_fee():
    f = sell_calc(bid=100.0, qty=1.23456, costs=COSTS, step=0.001)
    assert f.qty == 1.234 and f.price == pytest.approx(99.98)
    assert f.cash_change_sell == pytest.approx(1.234 * 99.98 * 0.999)


def test_liquidation_value_is_cash_plus_holdings_at_bid_minus_fee():
    v = liquidation_value(500.0, {"BTCUSDT": 0.1, "ETHUSDT": 2.0}, {"BTCUSDT": 40000, "ETHUSDT": 3000}, 0.001)
    assert v == pytest.approx(500 + 0.1 * 40000 * 0.999 + 2 * 3000 * 0.999)


def ctx(**kw):
    base = dict(cash=10_000.0, qty={}, bids={"BTCUSDT": 100.0}, value=10_000.0, day_start_value=10_000.0)
    return RiskContext(**{**base, **kw})


def buy(amount, stop=3.0, symbol="BTCUSDT", kind="market"):
    return OrderRequest("BUY", symbol, kind, spend_usdt=amount, stop_loss_pct=stop)


def test_allowed_buy():
    assert check_order(buy(2000), ctx(), LIMITS) is None


def test_stop_loss_required_and_in_range_except_for_exempt_holds():
    assert "stop-loss is required" in check_order(buy(2000, stop=None), ctx(), LIMITS)
    assert "outside allowed" in check_order(buy(2000, stop=25), ctx(), LIMITS)
    assert check_order(buy(2000, stop=None), ctx(stop_exempt=True), LIMITS) is None


def test_max_25_percent_per_coin_counts_what_is_already_held():
    assert "25" in check_order(buy(2600), ctx(), LIMITS)
    held = ctx(cash=8_000.0, qty={"BTCUSDT": 20.0})          # already 2000 USDT of BTC
    assert check_order(buy(500), held, LIMITS) is None       # 2500 = exactly 25%
    assert "per-coin" in check_order(buy(600), held, LIMITS)
    assert check_order(buy(9000, stop=None), ctx(stop_exempt=True, cap_exempt=True), LIMITS) is None  # Hold BTC


def test_no_leverage():
    assert "not enough cash" in check_order(buy(2000), ctx(cash=1000.0, value=10_000.0), LIMITS)


def test_daily_loss_blocks_buys_but_never_exits():
    down = ctx(value=9_690.0, cash=7_000.0, qty={"BTCUSDT": 30.0})   # -3.1% vs 10,000 at 00:00 UTC
    assert "daily loss limit" in check_order(buy(100), down, LIMITS)
    assert check_order(OrderRequest("SELL", "BTCUSDT", qty=30.0), down, LIMITS) is None


def test_long_only():
    assert "long-only" in check_order(OrderRequest("SELL", "BTCUSDT", qty=1.0), ctx(), LIMITS)
    assert check_order(OrderRequest("SELL", "BTCUSDT", qty=1.0), ctx(qty={"BTCUSDT": 1.0}), LIMITS) is None


def test_pause_blocks_new_trades_but_not_protective_exits():
    held = {"BTCUSDT": 1.0}
    assert "paused" in check_order(buy(100), ctx(session_paused=True), LIMITS)
    assert "paused" in check_order(buy(100), ctx(participant_status="paused"), LIMITS)
    stop = OrderRequest("SELL", "BTCUSDT", "stop", qty=1.0)
    assert check_order(stop, ctx(qty=held, session_paused=True), LIMITS) is None
    assert check_order(stop, ctx(qty=held, participant_status="paused"), LIMITS) is None
    close = OrderRequest("SELL", "BTCUSDT", "close", qty=1.0)
    assert check_order(close, ctx(qty=held, participant_status="stopped"), LIMITS) is None
