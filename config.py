from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "data" / "stock.db"
