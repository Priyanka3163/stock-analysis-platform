import pandas as pd
from src.indicators import sma, max_drawdown, rsi


def test_sma():
    s = pd.Series([1, 2, 3, 4, 5])
    assert sma(s, 3).iloc[-1] == 4


def test_max_drawdown():
    s = pd.Series([100, 120, 60, 90])
    assert round(max_drawdown(s), 2) == -0.50


def test_rsi_all_up_is_100():
    s = pd.Series(range(1, 40), dtype=float)
    assert rsi(s).iloc[-1] > 99