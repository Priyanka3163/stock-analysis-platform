import logging

import src.db as db
from src.data import fetch_history
import src.indicators as ind

log = logging.getLogger(__name__)

DEFAULT_PREFS = {"max_volatility": 0.45}

def compute_features(df) -> dict:
    close = df["Close"]
    last = float(close.iloc[-1])
    hist, sig = None, None
    macd_line, signal_line = ind.macd(close)
    last_year = close.iloc[-252:]
    return {
        "close": last,
        "sma50": float(ind.sma(close, 50).iloc[-1]),
        "sma200": float(ind.sma(close, 200).iloc[-1]),
        "rsi": float(ind.rsi(close).iloc[-1]),
        "macd_hist": float(macd_line.iloc[-1] - signal_line.iloc[-1]),
        "ret_3m": ind.pct_return(close, 63),
        "ret_12m": ind.pct_return(close, 252),
        "volatility": ind.annualized_volatility(close),
        "max_drawdown": ind.max_drawdown(close),
        "atr": float(ind.atr(df).iloc[-1]),
        "high_52w": float(last_year.max()),
        "low_52w": float(last_year.min()),
    }


def score(f: dict, prefs: dict | None = None):
    prefs = {**DEFAULT_PREFS, **(prefs or {})}
    s, reasons = 0.0, []

    if f["close"] > f["sma200"]:
        s += 1; reasons.append(f"Price is {f['close']/f['sma200']-1:.1%} above SMA200 (long-term uptrend).")
    else:
        s -= 1; reasons.append(f"Price is {1-f['close']/f['sma200']:.1%} below SMA200 (long-term downtrend).")

    if f["sma50"] > f["sma200"]:
        s += 1; reasons.append("SMA50 is above SMA200 (golden-cross regime).")
    else:
        s -= 1; reasons.append("SMA50 is below SMA200 (death-cross regime).")

    if f["rsi"] < 30:
        s += 1; reasons.append(f"RSI is {f['rsi']:.0f} (oversold).")
    elif f["rsi"] > 70:
        s -= 1; reasons.append(f"RSI is {f['rsi']:.0f} (overbought).")

    if f["macd_hist"] > 0:
        s += 0.5; reasons.append("MACD is above its signal line (positive momentum).")
    else:
        s -= 0.5; reasons.append("MACD is below its signal line (weak momentum).")

    if f["ret_12m"] > 0.10:
        s += 1; reasons.append(f"12-month return is {f['ret_12m']:.1%}.")
    elif f["ret_12m"] < -0.10:
        s -= 1; reasons.append(f"12-month return is {f['ret_12m']:.1%}.")

    if f["volatility"] > prefs["max_volatility"]:
        s -= 1; reasons.append(
            f"Annualized volatility {f['volatility']:.0%} exceeds your limit of {prefs['max_volatility']:.0%}.")

    if s >= 2:
        posture = "ACCUMULATE"
    elif s >= -1:
        posture = "HOLD"
    elif s >= -3:
        posture = "TRIM"
    else:
        posture = "AVOID"

    confidence = min(abs(s) / 4.5, 1.0)
    return posture, s, confidence, reasons


def zones(f: dict):
    """Placeholder zone logic. Tune after backtesting."""
    buy_high = min(f["close"], f["sma50"])
    buy_low = buy_high - 1.5 * f["atr"]
    sell_zone = f["high_52w"]
    return buy_low, buy_high, sell_zone


def run_analyst(ticker: str):
    df = fetch_history(ticker, period="2y")
    if df is None or len(df) < 260:
        log.warning("not enough data for %s", ticker)
        return None
    f = compute_features(df)
    posture, s, conf, reasons = score(f)
    buy_low, buy_high, sell_zone = zones(f)
    db.save_report(ticker, posture, s, conf, buy_low, buy_high, sell_zone, reasons)

    print(f"\n{ticker}: {posture} (score {s:+.1f}, confidence {conf:.0%})")
    print(f"  Buy zone: {buy_low:.2f} - {buy_high:.2f} | Sell zone: {sell_zone:.2f}")
    for r in reasons:
        print("  -", r)
    return posture