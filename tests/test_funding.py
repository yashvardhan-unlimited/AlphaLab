"""The bookkeeping of scripts/test_funding.py on invented prices where the right answer can be worked out by hand."""
import numpy as np
import pandas as pd
import pytest

from scripts.test_funding import rule, run

HOURS = pd.date_range("2025-01-01", periods=24 * 30 + 1, freq="1h", tz="UTC")


def frames(spot, future, rate=0.0):
    paid = pd.DataFrame({"A": np.where(HOURS.hour % 8 == 7, rate, np.nan)}, HOURS)
    return pd.DataFrame({"A": spot}, HOURS, dtype=float), pd.DataFrame({"A": future}, HOURS, dtype=float), paid


def go(spot, future, rate=0.0, costs=0.0, choose=lambda yearly, held: np.array([True])):
    result, r = run(*frames(spot, future, rate), np.zeros((len(HOURS), 1)), 0, len(HOURS) - 1, choose, 0.5, costs)
    return result, np.prod(1 + r) - 1


def test_constant_price_earns_exactly_the_funding():
    # The bar of 07:00 ends at 08:00: 90 payments of 0.01% on half the money. The position is opened at the end of the first bar.
    assert go(100, 100, rate=0.0001)[1] == pytest.approx(90 * 0.0001 * 0.5, rel=0.01)


def test_a_price_move_cancels_out_and_a_gap_does_not():
    rise = np.linspace(100, 130, len(HOURS))
    assert go(rise, rise)[1] == pytest.approx(0, abs=1e-12)
    assert go(rise, np.linspace(100, 131, len(HOURS)))[1] < -0.003          # the future rose more than the coin: we lose


def test_costs_are_charged_on_both_halves():
    assert go(100, 100, costs=1.0)[1] == pytest.approx(-0.5 * (0.00135 + 0.0008), rel=1e-6)


def test_a_doubling_of_the_price_never_uses_up_the_deposit():
    up = np.concatenate([np.full(30, 100.0), np.linspace(100, 300, len(HOURS) - 30)])
    assert go(up, up)[0]["thinnest_deposit"] > 0.4


def test_the_rule_has_two_borders_and_ignores_unknown_coins():
    keep = rule(0.15, 0.05)(np.array([0.10, 0.10, 0.20, np.nan]), np.array([True, False, False, True]))
    assert list(keep) == [True, False, True, False]
