import json
import sqlite3
from contextlib import contextmanager
from config import DB_PATH


SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (
    ticker     TEXT PRIMARY KEY,
    added_at   TEXT DEFAULT CURRENT_TIMESTAMP,
    active     INTEGER DEFAULT 1,
    notes      TEXT
);
CREATE TABLE IF NOT EXISTS analyst_reports (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker        TEXT NOT NULL,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP,
    posture       TEXT NOT NULL,
    score         REAL,
    confidence    REAL,
    buy_low       REAL,
    buy_high      REAL,
    sell_zone     REAL,
    reasons_json  TEXT
);
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker      TEXT NOT NULL,
    alert_type  TEXT NOT NULL,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP,
    price       REAL,
    message     TEXT,
    notified    INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS user_preferences (
    key        TEXT PRIMARY KEY,
    value_json TEXT
);
"""


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with connect() as c:
        c.executescript(SCHEMA)


def add_ticker(ticker: str, notes: str | None = None):
    with connect() as c:
        c.execute(
            "INSERT OR IGNORE INTO watchlist (ticker, notes) VALUES (?, ?)",
            (ticker.upper(), notes),
        )


def remove_ticker(ticker: str):
    with connect() as c:
        c.execute(
            "DELETE FROM watchlist WHERE ticker = ?",
            (ticker.upper(),),
        )


def list_tickers(active_only: bool = True) -> list[str]:
    q = "SELECT ticker FROM watchlist" + (" WHERE active = 1" if active_only else "")
    with connect() as c:
        return [r["ticker"] for r in c.execute(q)]


def save_report(ticker, posture, score, confidence, buy_low, buy_high, sell_zone, reasons):
    with connect() as c:
        c.execute(
            """INSERT INTO analyst_reports
               (ticker, posture, score, confidence, buy_low, buy_high, sell_zone, reasons_json)
               VALUES (?,?,?,?,?,?,?,?)""",
            (ticker, posture, score, confidence, buy_low, buy_high, sell_zone, json.dumps(reasons)),
        )


def latest_report(ticker: str):
    with connect() as c:
        return c.execute(
            "SELECT * FROM analyst_reports WHERE ticker=? ORDER BY id DESC LIMIT 1",
            (ticker,),
        ).fetchone()