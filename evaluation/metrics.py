"""Deterministic retrieval metrics. No LLM calls are made here."""

def _source(document):
    return (document.metadata or {}).get("source", "").rstrip("/").casefold()


def _matches_source(document, relevant_sources):
    expected = {url.rstrip("/").casefold() for url in relevant_sources}
    return _source(document) in expected


def _matches_phrase(document, relevant_phrases):
    content = document.page_content.casefold()
    return any(phrase.casefold() in content for phrase in relevant_phrases)


def hit_rate_at_k(documents, relevant_sources):
    """1 if at least one top-k chunk comes from a labelled relevant source."""
    return float(bool(documents) and any(
        _matches_source(doc, relevant_sources) for doc in documents
    ))


def precision_at_k(documents, relevant_sources):
    """Fraction of top-k chunks originating from labelled relevant sources."""
    if not documents:
        return 0.0
    return sum(_matches_source(doc, relevant_sources) for doc in documents) / len(documents)


def reciprocal_rank(documents, relevant_sources):
    """Reciprocal rank of the first chunk from a relevant source."""
    for rank, document in enumerate(documents, start=1):
        if _matches_source(document, relevant_sources):
            return 1.0 / rank
    return 0.0


def phrase_hit_rate_at_k(documents, relevant_phrases):
    """Fraction of questions with at least one top-k chunk containing a label phrase."""
    return float(bool(documents) and any(
        _matches_phrase(doc, relevant_phrases) for doc in documents
    ))


def calculate_metrics(documents, relevant_sources, relevant_phrases=None):
    return {
        "hit_rate": hit_rate_at_k(documents, relevant_sources),
        "precision": precision_at_k(documents, relevant_sources),
        "reciprocal_rank": reciprocal_rank(documents, relevant_sources),
        "phrase_hit": phrase_hit_rate_at_k(documents, relevant_phrases or []),
    }


def aggregate_metrics(results):
    """Macro-average per-question scores."""
    if not results:
        return {
            "hit_rate": 0.0, "precision": 0.0, "mrr": 0.0,
            "phrase_hit_rate": 0.0, "questions": 0,
        }
    count = len(results)
    return {
        "hit_rate": sum(r["hit_rate"] for r in results) / count,
        "precision": sum(r["precision"] for r in results) / count,
        "mrr": sum(r["reciprocal_rank"] for r in results) / count,
        "phrase_hit_rate": sum(r["phrase_hit"] for r in results) / count,
        "questions": count,
    }
