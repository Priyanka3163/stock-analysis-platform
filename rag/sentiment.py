"""FinBERT sentence/chunk sentiment.

FinBERT (Araci 2019, ProsusAI/finbert) is BERT further trained on financial
text and fine-tuned on the Financial PhraseBank. It outputs P(positive),
P(negative), P(neutral); we use score = P(pos) - P(neg) in [-1, 1].
Generic sentiment models misread finance language ("liability", "tax",
"share cut" vs "rate cut"), which is why a domain model is used here.
"""
from functools import lru_cache

from rag import settings


@lru_cache(maxsize=1)
def _model():
    from transformers import pipeline  # heavy import, only when needed
    return pipeline("text-classification", model=settings.SENTIMENT_MODEL, top_k=None,
                    truncation=True, max_length=512, device=-1)


def score_texts(texts: list[str]) -> list[dict]:
    if not texts:
        return []
    out = []
    for res in _model()(texts, batch_size=settings.SENTIMENT_BATCH):
        p = {r["label"]: r["score"] for r in res}
        pos, neg, neu = p.get("positive", 0.0), p.get("negative", 0.0), p.get("neutral", 0.0)
        out.append({"pos": pos, "neg": neg, "neu": neu, "score": pos - neg,
                    "label": max(p, key=p.get)})
    return out


def aggregate(chunk_scores: list[dict]) -> dict:
    """Document score = mean of chunk scores, each weighted by its non-neutral mass.

    Long documents are mostly neutral boilerplate; weighting by (1 - P(neutral))
    lets the opinionated passages drive the document score without discarding
    the neutral evidence entirely.
    """
    if not chunk_scores:
        return {"pos": 0, "neg": 0, "neu": 1, "score": 0.0, "label": "neutral"}
    w = [max(1e-3, 1 - s["neu"]) for s in chunk_scores]
    tot = sum(w)
    agg = {k: sum(wi * s[k] for wi, s in zip(w, chunk_scores)) / tot for k in ("pos", "neg", "score")}
    agg["neu"] = sum(s["neu"] for s in chunk_scores) / len(chunk_scores)
    agg["label"] = "positive" if agg["score"] > 0.15 else "negative" if agg["score"] < -0.15 else "neutral"
    return agg
