"""Retrieval API for downstream agents (analyst / recommender / LLM)."""
import json
import time

from rag import store


def retrieve(query: str, ticker: str | None = None, k: int = 6, since_days: int | None = None,
             kinds: list[str] | None = None) -> list[dict]:
    """Semantic search over the knowledge base with metadata filters."""
    conds = []
    if ticker:
        conds.append({"ticker": ticker.upper()})
    if since_days:
        conds.append({"published_ts": {"$gte": int(time.time() - since_days * 86400)}})
    if kinds:
        conds.append({"kind": {"$in": kinds}})
    where = conds[0] if len(conds) == 1 else ({"$and": conds} if conds else None)
    res = store.collection().query(query_texts=[query], n_results=k, where=where)
    return [{**m, "text": d, "distance": dist}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def company_brief(ticker: str) -> dict:
    """Everything a recommender needs for one ticker: scores + supporting evidence."""
    snap, fc = store.latest("sentiment_snapshots", ticker), store.latest("analyst_forecasts", ticker)
    evidence = {
        "growth_and_outlook": retrieve("revenue growth outlook guidance demand expansion", ticker, k=4, since_days=30),
        "risks": retrieve("risk decline lawsuit downgrade weak demand margin pressure", ticker, k=4, since_days=30),
    }
    slim = lambda hs: [{"date": h["published_at"][:10], "source": h["publisher"] or h["source"], "title": h["title"],
                        "sentiment": round(h["chunk_score"], 2), "url": h["url"], "excerpt": h["text"][:400]} for h in hs]
    return {
        "ticker": ticker,
        "sentiment": dict(snap) | {"details_json": json.loads(snap["details_json"])} if snap else None,
        "analyst_forecast": json.loads(fc["raw_json"]) if fc else None,
        "evidence": {k: slim(v) for k, v in evidence.items()},
    }
