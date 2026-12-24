"""Persistence: SQLite (data/stock.db) for document registry + signals,
Chroma (rag/data/chroma) for chunk embeddings used in retrieval."""
import json
import sqlite3
from contextlib import contextmanager
from functools import lru_cache

from rag import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_documents (
    doc_id        TEXT PRIMARY KEY,
    ticker        TEXT NOT NULL,
    source        TEXT NOT NULL,
    kind          TEXT NOT NULL,
    text_kind     TEXT NOT NULL,          -- full | summary | headline
    publisher     TEXT,
    title         TEXT,
    url           TEXT,
    published_at  TEXT NOT NULL,          -- ISO-8601 UTC
    fetched_at    TEXT DEFAULT CURRENT_TIMESTAMP,
    n_chars       INTEGER,
    n_chunks      INTEGER,
    on_topic      INTEGER,
    sent_score    REAL,
    sent_pos      REAL,
    sent_neg      REAL,
    sent_neu      REAL,
    sent_label    TEXT,
    ext_sentiment REAL,                   -- provider score (e.g. Alpha Vantage), if any
    meta_json     TEXT
);
CREATE INDEX IF NOT EXISTS ix_rag_docs_ticker_time ON rag_documents (ticker, published_at);
CREATE TABLE IF NOT EXISTS sentiment_snapshots (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker        TEXT NOT NULL,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP,
    score_7d      REAL,
    score_30d     REAL,
    momentum      REAL,
    n_docs_7d     INTEGER,
    n_docs_30d    INTEGER,
    pos_share     REAL,
    neg_share     REAL,
    confidence    REAL,
    ext_score     REAL,
    details_json  TEXT
);
CREATE TABLE IF NOT EXISTS analyst_forecasts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker           TEXT NOT NULL,
    created_at       TEXT DEFAULT CURRENT_TIMESTAMP,
    consensus_score  REAL,
    n_analysts       INTEGER,
    target_mean      REAL,
    implied_upside   REAL,
    growth_0y        REAL,
    growth_1y        REAL,
    upgrades_90d     INTEGER,
    downgrades_90d   INTEGER,
    raw_json         TEXT
);
"""


@contextmanager
def db():
    settings.SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init():
    with db() as c:
        c.executescript(SCHEMA)


def doc_status(doc_id: str) -> str | None:
    with db() as c:
        r = c.execute("SELECT text_kind FROM rag_documents WHERE doc_id=?", (doc_id,)).fetchone()
    return r["text_kind"] if r else None


def save_document(row: dict):
    cols = ", ".join(row)
    with db() as c:
        c.execute(f"INSERT OR REPLACE INTO rag_documents ({cols}) VALUES ({', '.join('?' * len(row))})",
                  list(row.values()))


def documents(ticker: str, since_iso: str) -> list[sqlite3.Row]:
    with db() as c:
        return c.execute("SELECT * FROM rag_documents WHERE ticker=? AND published_at>=? ORDER BY published_at DESC",
                         (ticker, since_iso)).fetchall()


def save_snapshot(ticker: str, s: dict):
    with db() as c:
        c.execute("""INSERT INTO sentiment_snapshots (ticker, score_7d, score_30d, momentum, n_docs_7d, n_docs_30d,
                     pos_share, neg_share, confidence, ext_score, details_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                  (ticker, s["score_7d"], s["score_30d"], s["momentum"], s["n_docs_7d"], s["n_docs_30d"],
                   s["pos_share"], s["neg_share"], s["confidence"], s["ext_score"], json.dumps(s["details"])))


def save_forecast(f: dict):
    g = f.get("growth") or {}
    with db() as c:
        c.execute("""INSERT INTO analyst_forecasts (ticker, consensus_score, n_analysts, target_mean, implied_upside,
                     growth_0y, growth_1y, upgrades_90d, downgrades_90d, raw_json) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                  (f["ticker"], f.get("consensus_score"), f.get("n_analysts"), f.get("target_mean"),
                   f.get("implied_upside"), g.get("0y"), g.get("+1y"), f.get("upgrades_90d"),
                   f.get("downgrades_90d"), json.dumps(f, default=str)))


def latest(table: str, ticker: str):
    assert table in ("sentiment_snapshots", "analyst_forecasts")
    with db() as c:
        return c.execute(f"SELECT * FROM {table} WHERE ticker=? ORDER BY id DESC LIMIT 1", (ticker,)).fetchone()


# --- Vector store -----------------------------------------------------------

@lru_cache(maxsize=1)
def collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(settings.CHROMA_DIR))
    return client.get_or_create_collection(settings.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})


def upsert_chunks(doc_id: str, chunks: list[str], metadatas: list[dict]):
    col = collection()
    col.delete(where={"doc_id": doc_id})  # replace on re-ingest (e.g. summary -> full text)
    col.upsert(ids=[f"{doc_id}:{i}" for i in range(len(chunks))], documents=chunks, metadatas=metadatas)
