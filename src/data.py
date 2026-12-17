import logging
import pandas as pd
import yfinance as yf
import time
from config import DEFAULT_CACHE_DIR


log = logging.getLogger(__name__)

def fetch_history(ticker:str, period:str='1y', interval:str='1d', cache_dir:str=DEFAULT_CACHE_DIR, max_age_hours:int=24) -> pd.DataFrame:
    '''
    Fetches the historical price data for a given stock ticker.
    '''
    if not ticker or not isinstance(ticker, str):
        raise ValueError("Ticker must be a non-empty string.")
    
    cache_dir.mkdir(parents=True, exist_ok=True)
    file_path = cache_dir / f"{ticker}_{period}_{interval}.csv"

    if file_path.exists() and (time.time() - file_path.stat().st_mtime) < (max_age_hours * 3600):
        return pd.read_csv(file_path, index_col=0, parse_dates=True)

    try:
        df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    except Exception as e:
        log.warning("fetch failed for %s: %s", ticker, e)
        return None

    if df is None or df.empty:
        log.warning("no data for %s", ticker)
        return None

    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.to_csv(file_path)
    return df