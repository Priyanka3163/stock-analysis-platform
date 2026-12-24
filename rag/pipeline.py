"""Ingestion pipeline + CLI.

    python -m rag.pipeline ingest --top 20          # first 20 companies in company_tickers.json
    python -m rag.pipeline ingest --tickers AAPL MSFT
    python -m rag.pipeline brief MSFT               # sentiment + forecast + key passages
    python -m rag.pipeline query "AI capex guidance" --ticker MSFT

Stages per company (METHODOLOGY.md §3):
  discover -> dedupe -> extract full text -> relevance check -> chunk
  -> FinBERT sentiment -> embed + store -> analyst snapshot -> aggregate
"""
import argparse
import hashlib
import json
import logging
import math
import re
import time
from datetime import datetime, timezone

from bs4 import BeautifulSoup

from rag import fetch, sentiment, settings, sources, store

log = logging.getLogger("rag")

# Preference when the same story arrives from several feeds: the first one with
# extractable full text wins; Yahoo-hosted copies are the most reliably extractable.
SOURCE_PRIORITY = {"sec": 0, "yahoo": 1, "alphavantage": 2, "yahoo_rss": 3, "google_news": 4}


def doc_id(c: sources.Candidate) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", c.title.lower()).strip()[:120]
    return hashlib.sha1(f"{c.ticker}|{norm}".encode()).hexdigest()[:20]


def chunk(text: str, size: int = settings.CHUNK_CHARS, overlap: int = settings.CHUNK_OVERLAP) -> list[str]:
    """Paragraph-aware packing; long paragraphs are split on sentence ends."""
    pieces = []
    for para in re.split(r"\n{1,}", text):
        para = para.strip()
        while len(para) > size:
            cut = para.rfind(". ", 0, size)
            cut = cut + 1 if cut > size // 2 else size
            pieces.append(para[:cut])
            para = para[cut:].strip()
        if para:
            pieces.append(para)
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            cur = cur[-overlap:].split(" ", 1)[-1] + " " + p if overlap else p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def _on_topic(company: sources.Company, cand: sources.Candidate, text: str) -> bool:
    if cand.kind == "filing":
        return True
    hay = f"{cand.title}\n{text[:3000]}"
    if any(re.search(rf"\b{re.escape(a)}\b", hay, re.I) for a in company.aliases):
        return True
    return len(company.ticker) >= 2 and re.search(rf"\b{re.escape(company.ticker)}\b", hay) is not None


def _strip_html(s: str) -> str:
    return BeautifulSoup(s, "lxml").get_text(" ").strip() if "<" in s else s.strip()


def discover(company: sources.Company) -> list[sources.Candidate]:
    found: list[sources.Candidate] = []
    for fn in sources.NEWS_SOURCES:
        items = fn(company)
        if fn is sources.google_news:
            items = sorted(items, key=lambda x: x.published, reverse=True)[: settings.GOOGLE_NEWS_MAX]
        log.info("  %-18s %3d items", fn.__name__, len(items))
        found += items
    filings = sources.sec_filings(company)
    log.info("  %-18s %3d items", "sec_filings", len(filings))
    found += filings

    # Dedupe on (ticker, normalised title); keep the best-ranked copy, but carry
    # a provider sentiment score across if any copy had one.
    best: dict[str, sources.Candidate] = {}
    for c in sorted(found, key=lambda x: SOURCE_PRIORITY[x.source]):
        k = doc_id(c)
        if k not in best:
            best[k] = c
        elif c.external_sentiment is not None and best[k].external_sentiment is None:
            best[k].external_sentiment = c.external_sentiment
    return list(best.values())


def ingest_company(company: sources.Company) -> dict:
    log.info("%s (%s) aliases=%s", company.ticker, company.name, company.aliases)
    cands = discover(company)
    prepared = []  # (candidate, doc_id, text, text_kind, chunks)
    skipped = 0
    for c in cands:
        did = doc_id(c)
        existing = store.doc_status(did)
        if existing == "full" or (existing and not c.fulltext_url):
            skipped += 1
            continue
        text, kind = c.text, "full" if c.text else None
        if text is None and c.fulltext_url:
            text = fetch.extract_article(c.fulltext_url)
            kind = "full" if text else None
        if text is None:
            if existing:          # we'd only re-store the same summary
                skipped += 1
                continue
            summ = _strip_html(c.summary)
            text, kind = (f"{c.title}. {summ}", "summary") if len(summ) >= 80 else (c.title, "headline")
        prepared.append((c, did, text, kind, chunk(text)))

    # One FinBERT pass over every chunk of this company (batching is much faster).
    flat = [ch for *_, chs in prepared for ch in chs]
    scores = iter(sentiment.score_texts(flat))
    n_full = 0
    for c, did, text, kind, chs in prepared:
        ch_scores = [next(scores) for _ in chs]
        agg = sentiment.aggregate(ch_scores)
        on_topic = _on_topic(company, c, text)
        n_full += kind == "full"
        pub = c.published.astimezone(timezone.utc).isoformat()
        store.upsert_chunks(did, [f"{c.title}\n{ch}" for ch in chs], [{
            "doc_id": did, "ticker": c.ticker, "source": c.source, "kind": c.kind, "text_kind": kind,
            "publisher": c.publisher, "title": c.title[:300], "url": c.url, "published_at": pub,
            "published_ts": int(c.published.timestamp()), "on_topic": on_topic,
            "chunk_score": s["score"], "chunk_label": s["label"],
        } for s in ch_scores])
        store.save_document({
            "doc_id": did, "ticker": c.ticker, "source": c.source, "kind": c.kind, "text_kind": kind,
            "publisher": c.publisher, "title": c.title, "url": c.url, "published_at": pub,
            "n_chars": len(text), "n_chunks": len(chs), "on_topic": int(on_topic),
            "sent_score": agg["score"], "sent_pos": agg["pos"], "sent_neg": agg["neg"], "sent_neu": agg["neu"],
            "sent_label": agg["label"], "ext_sentiment": c.external_sentiment, "meta_json": json.dumps(c.meta),
        })

    forecast = sources.analyst_snapshot(company)
    if forecast:
        store.save_forecast(forecast)
        txt = sources.analyst_summary_text(company, forecast)
        did = hashlib.sha1(f"{company.ticker}|analyst|{datetime.now(timezone.utc).date()}".encode()).hexdigest()[:20]
        now = datetime.now(timezone.utc)
        # Retrievable context only: excluded from text-sentiment aggregation (kind="forecast").
        store.upsert_chunks(did, [txt], [{
            "doc_id": did, "ticker": company.ticker, "source": "analyst_consensus", "kind": "forecast",
            "text_kind": "full", "publisher": "Yahoo Finance (analyst data)", "title": f"{company.ticker} analyst consensus",
            "url": f"https://finance.yahoo.com/quote/{company.ticker}/analysis", "published_at": now.isoformat(),
            "published_ts": int(now.timestamp()), "on_topic": True, "chunk_score": 0.0, "chunk_label": "n/a",
        }])

    snap = compute_snapshot(company.ticker)
    store.save_snapshot(company.ticker, snap)
    log.info("  -> %d new/updated docs (%d full text), %d already stored | sentiment 7d %+.2f 30d %+.2f conf %.2f",
             len(prepared), n_full, skipped, snap["score_7d"] or 0, snap["score_30d"] or 0, snap["confidence"])
    return {"ticker": company.ticker, "new_docs": len(prepared), "full_text": n_full, "skipped": skipped,
            **{k: snap[k] for k in ("score_7d", "score_30d", "momentum", "n_docs_30d", "confidence")},
            "consensus": (forecast or {}).get("consensus_score"), "implied_upside": (forecast or {}).get("implied_upside")}


def _weight(row, now: datetime) -> float:
    age = (now - datetime.fromisoformat(row["published_at"])).total_seconds() / 86400
    decay = 0.5 ** (max(age, 0) / settings.HALF_LIFE_DAYS)
    src = "sec_filing" if row["kind"] == "filing" else f"news_{row['text_kind']}"
    return decay * settings.SOURCE_WEIGHTS[src] * (1.0 if row["on_topic"] else settings.OFF_TOPIC_WEIGHT)


def compute_snapshot(ticker: str) -> dict:
    """Recency-, source- and relevance-weighted mean of document scores (METHODOLOGY.md §5)."""
    now = datetime.now(timezone.utc)
    since = datetime.fromtimestamp(now.timestamp() - settings.NEWS_LOOKBACK_DAYS * 86400, timezone.utc).isoformat()
    rows = store.documents(ticker, since)
    age = lambda r: (now - datetime.fromisoformat(r["published_at"])).total_seconds() / 86400

    def wmean(rs):
        ws = [_weight(r, now) for r in rs]
        return (sum(w * r["sent_score"] for w, r in zip(ws, rs)) / sum(ws)) if rs and sum(ws) > 0 else None

    recent, prior = [r for r in rows if age(r) <= 7], [r for r in rows if age(r) > 7]
    ws = [_weight(r, now) for r in rows]
    tot = sum(ws) or 1.0
    n_eff = (sum(ws) ** 2 / sum(w * w for w in ws)) if ws else 0.0
    ext = [(r["ext_sentiment"]) for r in recent if r["ext_sentiment"] is not None]
    s7, sprior = wmean(recent), wmean(prior)
    contrib = sorted(((w * r["sent_score"], r["title"], r["publisher"], r["published_at"][:10])
                      for w, r in zip(ws, rows)), key=lambda x: x[0])
    return {
        "score_7d": s7, "score_30d": wmean(rows),
        "momentum": (s7 - sprior) if s7 is not None and sprior is not None else None,
        "n_docs_7d": len(recent), "n_docs_30d": len(rows),
        "pos_share": sum(w for w, r in zip(ws, rows) if r["sent_label"] == "positive") / tot,
        "neg_share": sum(w for w, r in zip(ws, rows) if r["sent_label"] == "negative") / tot,
        "confidence": 1 - math.exp(-n_eff / 10),
        "ext_score": sum(ext) / len(ext) if ext else None,
        "details": {"n_eff": n_eff,
                    "top_negative": contrib[:3], "top_positive": contrib[::-1][:3]},
    }


def main():
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--top", type=int, default=20)
    i.add_argument("--tickers", nargs="*")
    b = sub.add_parser("brief"); b.add_argument("ticker")
    q = sub.add_parser("query"); q.add_argument("text"); q.add_argument("--ticker"); q.add_argument("-k", type=int, default=6)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "urllib3", "trafilatura", "chromadb", "yfinance", "filelock", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    store.init()

    if args.cmd == "ingest":
        t0 = time.time()
        results = []
        for c in sources.companies(top=None if args.tickers else args.top, tickers=args.tickers):
            try:
                results.append(ingest_company(c))
            except Exception:
                log.exception("ingest failed for %s", c.ticker)
        fmt = lambda v, f: "   n/a" if v is None else format(v, f)
        print(f"\n{'ticker':7} {'new':>4} {'full':>4} {'docs30d':>7} {'sent7d':>7} {'sent30d':>7} {'mom':>6} "
              f"{'conf':>5} {'consensus':>9} {'upside':>7}")
        for r in results:
            print(f"{r['ticker']:7} {r['new_docs']:>4} {r['full_text']:>4} {r['n_docs_30d']:>7} "
                  f"{fmt(r['score_7d'], '+7.2f')} {fmt(r['score_30d'], '+7.2f')} {fmt(r['momentum'], '+6.2f')} "
                  f"{r['confidence']:>5.2f} {fmt(r['consensus'], '+9.2f')} {fmt(r['implied_upside'], '+7.1%')}")
        print(f"\ndone in {time.time() - t0:.0f}s")
    elif args.cmd == "brief":
        from rag.query import company_brief
        print(json.dumps(company_brief(args.ticker.upper()), indent=2, default=str))
    elif args.cmd == "query":
        from rag.query import retrieve
        for h in retrieve(args.text, ticker=args.ticker, k=args.k):
            print(f"[{h['distance']:.3f}] {h['ticker']} {h['published_at'][:10]} {h['source']}/{h['publisher']} "
                  f"sent={h['chunk_score']:+.2f}\n  {h['title']}\n  {h['text'][:300]!r}\n")


if __name__ == "__main__":
    main()
