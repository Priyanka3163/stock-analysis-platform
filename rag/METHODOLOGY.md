# RAG knowledge base for company sentiment: methodology

This describes how `rag/` collects documents about companies, scores their sentiment, and turns that into
per-company signals for the stock recommender. Every number referred to here is set in `rag/settings.py`.

## 1. Goal and scope

The knowledge base has two jobs:

1. **Sentiment signal.** Produce a number per company that says whether recent coverage is positive or negative
   and whether that is changing. Store it next to the existing price-based analyst output in `data/stock.db`.
2. **Retrievable evidence.** Store the underlying text so an agent (or an LLM, later) can explain *why*:
   growth drivers, guidance, risks, analyst actions.

Analyst forecasts (consensus rating, price targets, growth estimates) are collected as a **separate, structured
signal**. They are not mixed into text sentiment, because they measure something different: what analysts predict,
not how the news reads.

The first build covers the first 20 companies in `rag/data/company_tickers.json` (SEC order, roughly by market cap).

## 2. Data sources

| Source | What it gives | Key needed | Text depth | Why it's used |
|---|---|---|---|---|
| Yahoo Finance news (`yfinance.get_news`) | ~40 recent stories per ticker, tagged to tickers | No | Full article when Yahoo hosts it | Best rate of full-text extraction |
| Yahoo Finance headline RSS | ~20 headlines from a wider set of publishers | No | Summary (most publishers block scripts) | More publishers |
| Google News RSS search | Up to 40 headlines from the last 7 days | No | Headline + publisher only | Widest coverage (Reuters, Barron's, CNBC, …) |
| SEC EDGAR | Latest 10-Q/10-K (MD&A section), up to 3 recent 8-K/6-K (Exhibit 99 press releases) | No (SEC asks for a contact User-Agent) | Full | Primary, official source for guidance and results |
| Alpha Vantage `NEWS_SENTIMENT` | Articles + the provider's own sentiment score per ticker | Yes (free, 25 calls/day) | Summary | Independent cross-check on our sentiment scores |
| yfinance analyst data | Ratings breakdown, price targets, EPS growth estimates, upgrades/downgrades | No | Structured | Forecast/projected-growth signal |

**Reliability notes**

- Third-party publishers such as TheStreet, Benzinga and Barchart return 403 or JavaScript walls to scripts. The
  pipeline does not try to get around them. It keeps the headline and summary and records `text_kind` so those
  items are down-weighted.
- Google News links are opaque redirects, so those items are headline-only by design.
- Ticker-tagged feeds include tangential stories (e.g. a ChatGPT story on MSFT's feed). These are kept but marked
  off-topic (§4.4).

## 3. Pipeline stages

Run with `python -m rag.pipeline ingest --top 20` (or `--tickers AAPL MSFT`). For each company:

```
discover ─▶ dedupe ─▶ extract text ─▶ relevance ─▶ chunk ─▶ FinBERT ─▶ embed+store ─▶ analyst snapshot ─▶ aggregate
```

1. **Discover** (`sources.py`): every source returns the same `Candidate` record (ticker, source, title, URL,
   publish time, publisher, summary, and optionally text or a provider sentiment score). News older than 30 days is
   dropped.
2. **Dedupe** (`pipeline.discover`): the same story arrives through several feeds. The key is
   `sha1(ticker | normalised title)`. The copy kept is the one most likely to have full text
   (SEC > Yahoo-hosted > Alpha Vantage > Yahoo RSS > Google News). A provider sentiment score is carried over from
   any duplicate. Across runs, a stored full-text document is never fetched again. A stored summary is only
   replaced if full text later becomes available.
3. **Extract** (`fetch.py`): `trafilatura` pulls the article body and drops navigation, ads and comments. A result
   under 400 characters counts as a failure. SEC filings are converted from HTML/iXBRL to text. For 10-Q/10-K only
   the MD&A section is kept (the longest "Management's Discussion and Analysis" span, which skips the table of
   contents), capped at 60k characters. Fallback order: full text → title + summary → title only.
4. **Relevance**: a document is on-topic if the company name, a known alias (e.g. Google for GOOGL, Lilly for LLY)
   or the ticker appears in the title or first 3,000 characters. Filings are always on-topic.
5. **Chunk**: paragraph-aware chunks of about 1,200 characters (~250–300 tokens) with 150 characters of overlap.
   The size keeps each chunk well inside FinBERT's 512-token limit and is a normal size for retrieval.
6. **Sentiment**: FinBERT scores every chunk (§4).
7. **Embed + store** (`store.py`): chunks go into a local Chroma collection (`rag/data/chroma`, cosine distance,
   all-MiniLM-L6-v2 ONNX embeddings, no API needed). The stored text is prefixed with the title for context, and
   the metadata holds ticker, source, publish timestamp, relevance and chunk sentiment so searches can be filtered.
   One row per document goes into SQLite `rag_documents`.
8. **Analyst snapshot**: the structured forecast goes into `analyst_forecasts`. A plain-language version is also
   stored in Chroma (`kind="forecast"`) so retrieval can return it. It is excluded from sentiment aggregation.
9. **Aggregate**: compute the company sentiment snapshot (§5) and save it to `sentiment_snapshots`.

## 4. Sentiment model

### 4.1 Why FinBERT
General-purpose sentiment models (VADER, generic BERT) misread financial language: "liability", "tax" and
"volatile" read as negative, and "beat" or "cut" depend entirely on context. FinBERT (Araci, 2019;
`ProsusAI/finbert`) is BERT further pre-trained on financial text and fine-tuned on the Financial PhraseBank.
It is the standard open baseline for financial sentiment, runs on CPU, and costs nothing per call.

### 4.2 Chunk score
For each chunk FinBERT returns P(positive), P(negative), P(neutral). We use:

```
score = P(positive) − P(negative)        ∈ [−1, 1]
```

### 4.3 Document score
A document's score is the weighted mean of its chunk scores, with weight = 1 − P(neutral). Long documents
(filings especially) are mostly neutral boilerplate. This weighting lets the opinionated passages decide the
document score without throwing the neutral evidence away. Label: positive if the score is above +0.15,
negative if below −0.15, otherwise neutral.

### 4.4 Known limitations
- FinBERT scores **tone, not the impact on the price**. "Revenue fell less than feared" can read as negative.
- Headline-only items carry little context, so they get the lowest weight (§5).
- Company-authored text (press releases, MD&A) is systematically upbeat, so it is down-weighted (§5).
- FinBERT sees one chunk at a time and has no knowledge of what the market already expected.

## 5. Aggregation into a company signal

Each document *d* published in the last 30 days gets a weight:

```
w(d) = 0.5^(age_days / 7)  ×  source_weight  ×  relevance_weight
```

| Factor | Values | Reason |
|---|---|---|
| Recency (half-life 7 days) | 1.0 today, 0.5 a week old, 0.06 a month old | News is priced in quickly |
| Source: news, full text | 1.0 | Independent, full context |
| Source: news, summary | 0.6 | Partial context |
| Source: news, headline only | 0.4 | Least context, most clickbait-prone |
| Source: SEC filing | 0.5 | Company-authored, upbeat tone |
| Relevance: off-topic | 0.3 (on-topic 1.0) | Ticker-tagged but about something else |

Outputs saved to `sentiment_snapshots`:

- `score_7d`, `score_30d`: weighted mean document score over the last 7 and last 30 days.
- `momentum` = `score_7d − score(days 8–30)`: is sentiment improving or getting worse? This needs at least a week
  of collected history, so it shows `n/a` on the first runs.
- `pos_share`, `neg_share`: weighted share of positive and negative documents.
- `confidence` = 1 − exp(−n_eff / 10), where n_eff = (Σw)² / Σw² (Kish effective sample size). A handful of fresh
  articles scores low; dozens of independent ones approach 1.
- `ext_score`: mean Alpha Vantage sentiment over 7 days, when a key is set. It is kept separate as a cross-check.
- `details_json`: the three most positive and three most negative documents by weighted contribution, for
  explanations.

## 6. Forecast / projected-growth signal

From yfinance's analyst data, saved to `analyst_forecasts`:

- **Consensus score**: mean rating (strong buy = +2 … strong sell = −2), divided by 2 to give [−1, 1].
- **Implied upside**: mean 12-month price target ÷ current price − 1.
- **Growth estimates**: consensus EPS growth for the current and next quarter and year, and long-term growth
  where available.
- **Revision momentum**: count of upgrades and downgrades in the last 90 days, plus the latest 8 actions
  (firm, new grade, target).

These numbers summarise what analysts predict. They are known to be optimistic on average, so the recommender
should use them as one input, and changes over time (revisions) are usually more informative than levels.

## 7. Using the knowledge base

```python
from rag.query import retrieve, company_brief

retrieve("AI capex guidance", ticker="MSFT", k=6, since_days=14)   # semantic search with filters
company_brief("AAPL")   # latest sentiment snapshot + forecast + supporting / risk passages
```

CLI: `python -m rag.pipeline brief AAPL`, `python -m rag.pipeline query "margin pressure" --ticker NVDA`.

## 8. Storage layout

| What | Where |
|---|---|
| Document registry, sentiment snapshots, forecasts | `data/stock.db`: `rag_documents`, `sentiment_snapshots`, `analyst_forecasts` |
| Chunk embeddings + metadata | `rag/data/chroma/` |
| SEC submissions cache (1 day) | `rag/data/submissions/` |
| Model caches (outside the repo) | `~/.cache/huggingface` (FinBERT), `~/.cache/chroma` (MiniLM) |

## 9. Ethics and access

- robots.txt is honoured. Requests are throttled per site (0.6 s between requests to the same site; SEC well under
  its 10 requests/second limit).
- Sites that block scripted access are skipped for the rest of the run. No bot-wall circumvention is attempted.
- Only text needed for analysis is stored, and every document keeps its source URL. Article text is for personal
  research use and should not be republished.

## 10. Validation and next steps

- **Sanity check:** compare `score_7d` with the Alpha Vantage `ext_score` (once a key is set) and with next-day /
  next-week returns.
- **Backtest:** collect daily snapshots for a few weeks, then test whether `score_7d`, `momentum` and analyst
  revisions add predictive value on top of the technical score in `src/analyst.py`. Only then give sentiment a
  weight in the posture.
- **Scheduling:** run ingest daily (e.g. with APScheduler, already in requirements) so momentum and revision
  signals build up.
- **LLM layer (optional):** feed `company_brief()` output to an LLM (Gemini via an AI Studio / GCP key, or
  another provider) to write the recommendation explanation.
- **Coverage:** add Finnhub (free key) for company news, or use earnings-call transcripts where a licensed source
  is available.

## References
- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063.
- Malo, P. et al. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts* (Financial PhraseBank).
- Loughran, T. & McDonald, B. (2011). *When is a liability not a liability?* Journal of Finance. (Why generic
  sentiment word lists fail on finance text.)
- Kish, L. (1965). *Survey Sampling* (effective sample size).
- SEC EDGAR fair-access policy: https://www.sec.gov/os/accessing-edgar-data
