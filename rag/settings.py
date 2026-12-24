"""Central configuration for the RAG pipeline.

Everything tunable lives here so the methodology (rag/METHODOLOGY.md) and the
code stay in sync. Secrets come from environment variables, never from code.
"""
import os
from pathlib import Path

from config import DB_PATH  # repo-level config: data/stock.db

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

RAG_DIR = Path(__file__).resolve().parent
RAG_DATA_DIR = RAG_DIR / "data"
CHROMA_DIR = RAG_DATA_DIR / "chroma"
SEC_CACHE_DIR = RAG_DATA_DIR / "submissions"
TICKER_FILE = RAG_DATA_DIR / "company_tickers.json"
SQLITE_PATH = DB_PATH

# --- HTTP -------------------------------------------------------------------
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
# SEC requires a descriptive UA with a contact address: "Name email@domain".
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "stock-agents research vmanya708@gmail.com")
HTTP_TIMEOUT = 15          # seconds per request
PER_DOMAIN_DELAY = 0.6     # seconds between requests to the same host
SEC_DELAY = 0.15           # SEC fair-access limit is 10 req/s; stay well below

# --- Discovery --------------------------------------------------------------
NEWS_LOOKBACK_DAYS = 30    # ignore articles older than this
YAHOO_NEWS_COUNT = 40      # yfinance news items per ticker
GOOGLE_NEWS_WINDOW = "7d"  # Google News RSS "when:" window
SEC_FORMS_PERIODIC = ("10-Q", "10-K", "20-F", "40-F")
SEC_FORMS_EVENT = ("8-K", "6-K")
SEC_MAX_EVENT_FILINGS = 3  # most recent 8-K/6-K within the lookback
SEC_EVENT_LOOKBACK_DAYS = 45
SEC_MAX_CHARS = 60_000     # cap on text taken from one filing

# --- Text processing --------------------------------------------------------
MIN_FULLTEXT_CHARS = 400   # below this, extraction is treated as failed
CHUNK_CHARS = 1_200        # ~250-300 tokens: inside FinBERT's 512-token window
CHUNK_OVERLAP = 150

# --- Models -----------------------------------------------------------------
SENTIMENT_MODEL = "ProsusAI/finbert"
SENTIMENT_BATCH = 16
CHROMA_COLLECTION = "company_kb"   # embeddings: Chroma default (all-MiniLM-L6-v2, ONNX)

# --- Aggregation (see METHODOLOGY.md §5) ------------------------------------
HALF_LIFE_DAYS = 7.0
SOURCE_WEIGHTS = {
    "news_full": 1.0,       # independent journalism, full body
    "news_summary": 0.6,    # headline + snippet only: noisier
    "news_headline": 0.4,   # headline only (Google News): least context
    "sec_filing": 0.5,      # company-authored: systematically upbeat tone
}
GOOGLE_NEWS_MAX = 40        # cap so headline-only items don't swamp the sample
OFF_TOPIC_WEIGHT = 0.3      # ticker-tagged but company not mentioned in text

# --- Optional third-party sentiment providers ------------------------------
ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY")
