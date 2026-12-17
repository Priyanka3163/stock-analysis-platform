from src.analyst import score

BASE = dict(close=110, sma50=105, sma200=100, rsi=55, macd_hist=1,
            ret_3m=0.05, ret_12m=0.2, volatility=0.2, max_drawdown=-0.1,
            atr=2, high_52w=115, low_52w=80)


def test_bullish_is_accumulate():
    assert score(BASE)[0] == "ACCUMULATE"


def test_bearish_is_avoid():
    f = {**BASE, "close": 80, "sma50": 90, "macd_hist": -1, "ret_12m": -0.3, "volatility": 0.6}
    assert score(f)[0] == "AVOID"


def test_volatility_pref_respected():
    f = {**BASE, "volatility": 0.5}
    _, s_default, _, _ = score(f)
    _, s_loose, _, _ = score(f, {"max_volatility": 0.8})
    assert s_loose > s_default