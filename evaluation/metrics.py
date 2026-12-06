"""Deterministic, dependency-free retrieval metrics."""

def _is_relevant(document, relevant_phrases):
    content = document.page_content.casefold()
    return any(phrase.casefold() in content for phrase in relevant_phrases)


def hit_rate_at_k(documents, relevant_phrases):
    """1 when at least one top-k result contains a labelled relevant phrase."""
    return float(bool(documents) and any(_is_relevant(d, relevant_phrases) for d in documents))


def precision_at_k(documents, relevant_phrases):
    """Fraction of returned top-k chunks containing a labelled relevant phrase."""
    if not documents:
        return 0.0
    return sum(_is_relevant(d, relevant_phrases) for d in documents) / len(documents)


def reciprocal_rank(documents, relevant_phrases):
    """1/rank of the first relevant result, or 0 if no relevant result is found."""
    for rank, document in enumerate(documents, start=1):
        if _is_relevant(document, relevant_phrases):
            return 1.0 / rank
    return 0.0


def calculate_metrics(documents, relevant_phrases):
    return {
        "hit_rate": hit_rate_at_k(documents, relevant_phrases),
        "precision": precision_at_k(documents, relevant_phrases),
        "reciprocal_rank": reciprocal_rank(documents, relevant_phrases),
    }


def aggregate_metrics(results):
    """Macro-average question-level scores."""
    if not results:
        return {"hit_rate": 0.0, "precision": 0.0, "mrr": 0.0, "questions": 0}
    count = len(results)
    return {
        "hit_rate": sum(r["hit_rate"] for r in results) / count,
        "precision": sum(r["precision"] for r in results) / count,
        "mrr": sum(r["reciprocal_rank"] for r in results) / count,
        "questions": count,
    }
