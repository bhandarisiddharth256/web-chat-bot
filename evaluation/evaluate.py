"""Run from the repository root with: python -m evaluation.evaluate"""

import json
from pathlib import Path

from config import RETRIEVAL_K
from evaluation.metrics import aggregate_metrics, calculate_metrics
from evaluation.sources import EVALUATION_URLS
from ingestion_pipeline import ingest_urls
from llm_service import get_embedding_model
from retriever import retrieve_documents

HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "dataset.json"
REPORT_PATH = HERE / "results" / "evaluation_report.json"


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("evaluation/dataset.json must contain a non-empty list.")
    for index, item in enumerate(dataset):
        if not item.get("question"):
            raise ValueError(f"Dataset item {index + 1} has no question.")
        phrases = item.get("relevant_phrases", [])
        if not isinstance(phrases, list):
            raise ValueError(f"Dataset item {index + 1}: relevant_phrases must be a list.")
    return dataset


def main():
    dataset = load_dataset()
    urls = list(dict.fromkeys(
        url for item in dataset for url in item.get("urls", [])
    )) or EVALUATION_URLS

    print("Loading webpages and building the evaluation vector store...")
    vector_store, chunk_count, loaded_urls, failed_urls = ingest_urls(
        urls, get_embedding_model()
    )
    print(f"Indexed {chunk_count} chunks from {len(loaded_urls)} page(s).")
    for url, error in failed_urls.items():
        print(f"WARNING: {url} could not be loaded: {error}")

    per_question = []
    skipped = 0
    for item in dataset:
        question = item["question"]
        phrases = item.get("relevant_phrases", [])
        if not phrases:
            print(f"SKIPPED — add relevance labels for: {question}")
            skipped += 1
            continue

        # Evaluate raw-query retrieval to isolate the retriever from query rewriting.
        documents = retrieve_documents(vector_store, question, k=RETRIEVAL_K)
        scores = calculate_metrics(documents, phrases)
        per_question.append({"question": question, **scores})

        print(f"\n{question}")
        print(f"  Hit Rate@{RETRIEVAL_K}: {scores['hit_rate']:.2f}")
        print(f"  Precision@{RETRIEVAL_K}: {scores['precision']:.2f}")
        print(f"  Reciprocal Rank: {scores['reciprocal_rank']:.2f}")
        for rank, document in enumerate(documents, start=1):
            source = document.metadata.get("source", "unknown")
            preview = document.page_content[:160].replace("\n", " ")
            print(f"  [{rank}] {source} | {preview}...")

    summary = aggregate_metrics(per_question)
    report = {
        "retrieval_k": RETRIEVAL_K,
        "indexed_chunks": chunk_count,
        "loaded_urls": loaded_urls,
        "failed_urls": failed_urls,
        "evaluated_questions": per_question,
        "skipped_questions": skipped,
        "summary": summary,
        "labeling_note": (
            "Starter phrases are broad category labels. For a rigorous benchmark, "
            "replace them with distinctive phrases from chunks that genuinely "
            "answer each question. Phrase matching is deterministic, not semantic."
        ),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    print(f"Evaluated questions: {summary['questions']}")
    print(f"Skipped questions:   {skipped}")
    print(f"Hit Rate@{RETRIEVAL_K}:       {summary['hit_rate']:.3f}")
    print(f"Precision@{RETRIEVAL_K}:      {summary['precision']:.3f}")
    print(f"MRR:                  {summary['mrr']:.3f}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
