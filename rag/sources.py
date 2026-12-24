"""Document discovery: every source yields `Candidate` records of one shape.

Sources (no API key needed unless stated):
  yahoo        yfinance Ticker.get_news   - Yahoo-hosted copies, full text usually extractable
  yahoo_rss    Yahoo Finance headline RSS - wider publisher mix, often summary-only
  google_news  Google News RSS search     - broadest coverage, headline + publisher only
  sec          SEC EDGAR filings          - 10-Q/10-K MD&A, 8-K press-release exhibits
  alphavantage NEWS_SENTIMENT (API key)   - articles + provider's own per-ticker sentiment
Analyst consensus / targets / growth estimates come from `analyst_snapshot`.
"""
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import feedparser
import yfinance as yf

from rag import fetch, settings
from rag.retrieve_data import get_company_submissions, get_company_tickers

log = logging.getLogger(__name__)

# Names that headlines use but the legal name does not contain.
EXTRA_ALIASES = {
    "GOOGL": ["Google", "YouTube"], "GOOG": ["Google", "YouTube"],
    "META": ["Facebook", "Instagram", "WhatsApp"], "LLY": ["Lilly"],
    "BRK-B": ["Berkshire", "Buffett"], "V": ["Visa"], "MA": ["Mastercard"],
    "JPM": ["JPMorgan", "JP Morgan"], "SKHY": ["SK Hynix", "Hynix"], "XOM": ["Exxon"],
}
_SUFFIX = re.compile(
    r"[,.]?\s+\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|n\.?v|s\.?a|ag|"
    r"holdings?|group|new|class [a-c]|/de/|/md/)\b\.?", re.I)


@dataclass
class Company:
    ticker: str
    cik: int
    legal_name: str
    name: str
    aliases: list[str]


@dataclass
class Candidate:
    ticker: str
    source: str
    kind: str                     # "news" | "filing"
    title: str
    url: str
    published: datetime
    publisher: str = ""
    summary: str = ""
    text: str | None = None       # filled by extraction
    fulltext_url: str | None = None
    external_sentiment: float | None = None
    meta: dict = field(default_factory=dict)


def _clean_name(name: str) -> str:
    prev = None
    while prev != name:
        prev, name = name, _SUFFIX.sub("", name).strip(" ,.")
    return name


def companies(top: int | None = None, tickers: list[str] | None = None) -> list[Company]:
    data = list(get_company_tickers().values())
    if tickers:
        wanted = [t.upper() for t in tickers]
        data = [d for d in data if d["ticker"].upper() in wanted]
    elif top:
        data = data[:top]
    out = []
    for d in data:
        t = d["ticker"].upper()
        try:
            short = yf.Ticker(t).info.get("shortName") or d["title"]
        except Exception:
            short = d["title"]
        name = _clean_name(short).replace(".com", "")
        name = name if not name.isupper() else name.title()
        aliases = {name, *EXTRA_ALIASES.get(t, [])}
        first = name.split()[0]
        if len(first) >= 4 and first.lower() not in {"bank", "first", "general", "american", "united"}:
            aliases.add(first)
        out.append(Company(t, int(d["cik_str"]), d["title"], name, sorted(aliases)))
    return out


def _recent(dt: datetime, days: int = settings.NEWS_LOOKBACK_DAYS) -> bool:
    return dt >= datetime.now(timezone.utc) - timedelta(days=days)


# --- News -------------------------------------------------------------------

def yahoo_news(c: Company) -> list[Candidate]:
    out = []
    try:
        items = yf.Ticker(c.ticker).get_news(count=settings.YAHOO_NEWS_COUNT, tab="news")
    except Exception as e:
        log.warning("yahoo news failed for %s: %s", c.ticker, e)
        return out
    for it in items:
        ct = it.get("content") or {}
        if ct.get("contentType") != "STORY":
            continue
        url = (ct.get("clickThroughUrl") or {}).get("url") or (ct.get("canonicalUrl") or {}).get("url")
        if not url or not ct.get("pubDate"):
            continue
        pub = datetime.fromisoformat(ct["pubDate"].replace("Z", "+00:00"))
        if not _recent(pub):
            continue
        out.append(Candidate(
            c.ticker, "yahoo", "news", ct.get("title", ""), url, pub,
            publisher=(ct.get("provider") or {}).get("displayName", ""),
            summary=ct.get("summary") or "", fulltext_url=url,
            meta={"tagged_tickers": [s["symbol"] for s in ((ct.get("finance") or {}).get("stockTickers") or [])]},
        ))
    return out


def _rss(url: str):
    r = fetch.get(url, check_robots=False)  # feeds are published for programmatic use
    return feedparser.parse(r.content).entries if r is not None else []


def yahoo_rss(c: Company) -> list[Candidate]:
    out = []
    for e in _rss(f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={c.ticker}&region=US&lang=en-US"):
        if not e.get("published"):
            continue
        pub = parsedate_to_datetime(e.published).astimezone(timezone.utc)
        if not _recent(pub):
            continue
        out.append(Candidate(c.ticker, "yahoo_rss", "news", e.title, e.link, pub,
                             summary=e.get("summary", ""), fulltext_url=e.link))
    return out


def google_news(c: Company) -> list[Candidate]:
    q = quote_plus(f'"{c.name}" stock when:{settings.GOOGLE_NEWS_WINDOW}')
    out = []
    for e in _rss(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"):
        if not e.get("published"):
            continue
        pub = parsedate_to_datetime(e.published).astimezone(timezone.utc)
        publisher = (e.get("source") or {}).get("title", "")
        title = e.title
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -len(publisher) - 3]
        # Google News links are opaque redirects; no full-text attempt.
        out.append(Candidate(c.ticker, "google_news", "news", title, e.link, pub, publisher=publisher))
    return out


def alphavantage_news(c: Company) -> list[Candidate]:
    """Alpha Vantage NEWS_SENTIMENT (free key: 25 calls/day). Skipped without a key."""
    if not settings.ALPHAVANTAGE_API_KEY:
        return []
    url = ("https://www.alphavantage.co/query?function=NEWS_SENTIMENT"
           f"&tickers={c.ticker.replace('-', '.')}&limit=50&sort=LATEST&apikey={settings.ALPHAVANTAGE_API_KEY}")
    r = fetch.get(url, check_robots=False)
    if r is None:
        return []
    payload = r.json()
    if "feed" not in payload:
        log.warning("alphavantage: %s", payload.get("Information") or payload.get("Note") or payload)
        return []
    out = []
    for a in payload["feed"]:
        pub = datetime.strptime(a["time_published"], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        ts = next((t for t in a.get("ticker_sentiment", [])
                   if t["ticker"].upper() == c.ticker.replace("-", ".").upper()), None)
        out.append(Candidate(
            c.ticker, "alphavantage", "news", a["title"], a["url"], pub, publisher=a.get("source", ""),
            summary=a.get("summary", ""), fulltext_url=a["url"],
            external_sentiment=float(ts["ticker_sentiment_score"]) if ts else None,
            meta={"av_relevance": float(ts["relevance_score"]) if ts else None},
        ))
    return out


# --- SEC filings ------------------------------------------------------------

_MDA = re.compile(r"item\s*(2|5|7)\.?\s*(management['’]s\s+discussion\s+and\s+analysis|operating\s+and\s+financial\s+review)", re.I)
_MDA_END = re.compile(r"item\s*(3|6|7a|8)\.?\s*(quantitative|directors|financial\s+statements)", re.I)


def _mda_section(text: str) -> str:
    """Pick the longest MD&A span (the table of contents also matches, but briefly)."""
    best = ""
    for m in _MDA.finditer(text):
        end = _MDA_END.search(text, m.end())
        span = text[m.start(): end.start() if end else m.start() + settings.SEC_MAX_CHARS]
        if len(span) > len(best):
            best = span
    return (best or text)[: settings.SEC_MAX_CHARS]


def _sec_get(url: str):
    return fetch.get(url, headers={"User-Agent": settings.SEC_USER_AGENT}, delay=settings.SEC_DELAY)


def sec_filings(c: Company) -> list[Candidate]:
    try:
        subs = get_company_submissions(c.ticker)
    except Exception as e:
        log.warning("SEC submissions failed for %s: %s", c.ticker, e)
        return []
    if not subs:
        return []
    rec = subs["filings"]["recent"]
    rows = [dict(zip(rec.keys(), vals)) for vals in zip(*rec.values())]
    periodic = next((r for r in rows if r["form"] in settings.SEC_FORMS_PERIODIC), None)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=settings.SEC_EVENT_LOOKBACK_DAYS)).date().isoformat()
    events = [r for r in rows if r["form"] in settings.SEC_FORMS_EVENT and r["filingDate"] >= cutoff]
    picked = ([periodic] if periodic else []) + events[: settings.SEC_MAX_EVENT_FILINGS]

    out = []
    for r in picked:
        acc = r["accessionNumber"].replace("-", "")
        base = f"https://www.sec.gov/Archives/edgar/data/{c.cik}/{acc}"
        primary = f"{base}/{r['primaryDocument']}"
        if r["form"] in settings.SEC_FORMS_EVENT:
            # 8-K bodies are cover pages; the substance is in Exhibit 99 (press release).
            idx = _sec_get(f"{base}/index.json")
            names = [i["name"] for i in (idx.json()["directory"]["item"] if idx is not None else [])]
            docs = [f"{base}/{n}" for n in names if re.search(r"ex-?99", n, re.I) and n.lower().endswith((".htm", ".html"))]
            docs = docs or [primary]
            text = "\n\n".join(fetch.html_to_text(d.text) for u in docs if (d := _sec_get(u)) is not None)
            text = text[: settings.SEC_MAX_CHARS]
        else:
            d = _sec_get(primary)
            text = _mda_section(fetch.html_to_text(d.text)) if d is not None else ""
        if len(text) < settings.MIN_FULLTEXT_CHARS:
            continue
        items = f" (items {r['items']})" if r.get("items") else ""
        title = f"{c.name} {r['form']} filed {r['filingDate']}{items}"
        pub = datetime.fromisoformat(r["filingDate"]).replace(tzinfo=timezone.utc)
        out.append(Candidate(c.ticker, "sec", "filing", title, primary, pub, publisher="SEC EDGAR",
                             text=text, meta={"form": r["form"]}))
    return out


# --- Analyst forecasts (structured, not text sentiment) --------------------

_REC_WEIGHTS = {"strongBuy": 2, "buy": 1, "hold": 0, "sell": -1, "strongSell": -2}


def analyst_snapshot(c: Company) -> dict | None:
    t = yf.Ticker(c.ticker)
    snap: dict = {"ticker": c.ticker}
    try:
        rec = t.recommendations
        if rec is not None and not rec.empty:
            row = rec.iloc[0]
            n = int(sum(row[k] for k in _REC_WEIGHTS))
            snap["n_analysts"] = n
            snap["rec_counts"] = {k: int(row[k]) for k in _REC_WEIGHTS}
            # mean rating mapped to [-1, 1]
            snap["consensus_score"] = sum(_REC_WEIGHTS[k] * row[k] for k in _REC_WEIGHTS) / (2 * n) if n else None
    except Exception as e:
        log.debug("recommendations %s: %s", c.ticker, e)
    try:
        pt = t.analyst_price_targets or {}
        snap.update({f"target_{k}": pt.get(k) for k in ("mean", "median", "high", "low")})
        snap["current_price"] = pt.get("current")
        if pt.get("current") and pt.get("mean"):
            snap["implied_upside"] = pt["mean"] / pt["current"] - 1
    except Exception as e:
        log.debug("price targets %s: %s", c.ticker, e)
    try:
        g = t.growth_estimates
        if g is not None and not g.empty:
            col = g["stockTrend"]
            snap["growth"] = {k: (None if col.get(k) != col.get(k) else float(col.get(k)))
                              for k in ("0q", "+1q", "0y", "+1y", "LTG") if k in col.index}
    except Exception as e:
        log.debug("growth %s: %s", c.ticker, e)
    try:
        ud = t.upgrades_downgrades
        if ud is not None and not ud.empty:
            since = ud[ud.index >= (datetime.now() - timedelta(days=90))]
            actions = since["Action"].str.lower()
            snap["upgrades_90d"] = int((actions == "up").sum())
            snap["downgrades_90d"] = int((actions == "down").sum())
            snap["recent_actions"] = [
                {"date": str(i.date()), "firm": r["Firm"], "action": r["Action"],
                 "to": r["ToGrade"], "target": r.get("currentPriceTarget")}
                for i, r in since.head(8).iterrows()]
    except Exception as e:
        log.debug("upgrades %s: %s", c.ticker, e)
    return snap if len(snap) > 1 else None


def analyst_summary_text(c: Company, s: dict) -> str:
    """Natural-language rendering so the consensus is retrievable by the RAG layer."""
    parts = [f"Analyst consensus for {c.name} ({c.ticker}) as of {datetime.now(timezone.utc).date()}."]
    if s.get("rec_counts"):
        parts.append(f"{s['n_analysts']} analysts: " + ", ".join(f"{v} {k}" for k, v in s["rec_counts"].items())
                     + f"; consensus score {s['consensus_score']:+.2f} on a -1 (strong sell) to +1 (strong buy) scale.")
    if s.get("target_mean") and s.get("current_price"):
        parts.append(f"Mean 12-month price target {s['target_mean']:.2f} vs current {s['current_price']:.2f} "
                     f"({s['implied_upside']:+.1%} implied); range {s['target_low']}-{s['target_high']}.")
    if s.get("growth"):
        parts.append("Consensus EPS growth estimates: " + ", ".join(
            f"{k} {v:+.1%}" for k, v in s["growth"].items() if v is not None) + ".")
    if "upgrades_90d" in s:
        parts.append(f"Last 90 days: {s['upgrades_90d']} upgrades, {s['downgrades_90d']} downgrades.")
    for a in s.get("recent_actions", []):
        parts.append(f"{a['date']}: {a['firm']} {a['action']} to {a['to']}"
                     + (f", target {a['target']}" if a.get("target") else "") + ".")
    return " ".join(parts)


NEWS_SOURCES = [yahoo_news, yahoo_rss, google_news, alphavantage_news]
