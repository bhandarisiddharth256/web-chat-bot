"""Run with: python -m evaluation.evaluate [--k 4] [--judge-answers]."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from config import RETRIEVAL_K
from evaluation.metrics import aggregate_metrics, calculate_metrics
from evaluation.sources import EVALUATION_URLS
from ingestion_pipeline import ingest_urls
from llm_service import get_embedding_model, get_llm
from retriever import retrieve_documents
from answer_service import generate_answer
from retriever import build_context

HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "dataset.json"
REPORT_PATH = HERE / "results" / "evaluation_report.json"


def load_dataset():
    with DATASET_PATH.open(encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("evaluation/dataset.json must contain a non-empty list.")
    seen_ids = set()
    for index, item in enumerate(dataset):
        if not item.get("id") or item["id"] in seen_ids:
            raise ValueError(f"Dataset item {index + 1} needs a unique id.")
        seen_ids.add(item["id"])
        if not item.get("question", "").strip():
            raise ValueError(f"Dataset item {index + 1} has no question.")
        if not item.get("relevant_sources"):
            raise ValueError(f"Dataset item {index + 1} needs relevant_sources.")
        if not isinstance(item.get("relevant_phrases", []), list):
            raise ValueError(f"Dataset item {index + 1}: relevant_phrases must be a list.")
    return dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval quality.")
    parser.add_argument("--k", type=int, default=RETRIEVAL_K, help="Number of chunks to retrieve.")
    parser.add_argument(
        "--judge-answers", action="store_true",
        help="Also ask Gemini to score answer faithfulness, relevance and correctness.",
    )
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1.")
    return args


def main():
    args = parse_args()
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

    llm = get_llm() if args.judge_answers else None
    per_question = []
    answer_scores = []
    skipped = 0

    for item in dataset:
        question = item["question"]
        relevant_sources = item["relevant_sources"]
        documents = retrieve_documents(vector_store, question, k=args.k)
        scores = calculate_metrics(
            documents, relevant_sources, item.get("relevant_phrases", [])
        )
        per_question.append({"id": item["id"], "question": question, **scores})

        print(f"\n{question}")
        print(f"  Source Hit Rate@{args.k}: {scores['hit_rate']:.2f}")
        print(f"  Source Precision@{args.k}: {scores['precision']:.2f}")
        print(f"  Source Reciprocal Rank: {scores['reciprocal_rank']:.2f}")
        print(f"  Phrase Hit: {scores['phrase_hit']:.2f}")
        for rank, document in enumerate(documents, start=1):
            source = document.metadata.get("source", "unknown")
            preview = document.page_content[:160].replace("\n", " ")
            print(f"  [{rank}] {source} | {preview}...")

        if args.judge_answers:
            context = build_context(documents)
            answer = generate_answer(question, context, "", llm)
            from evaluation.answer_judge import judge_answer
            judged = judge_answer(llm, question, context, answer)
            answer_scores.append({"id": item["id"], "question": question, **judged})
            print(
                "  Answer judge — "
                f"faithfulness: {judged['faithfulness']}, "
                f"relevance: {judged['relevance']}, "
                f"correctness: {judged['correctness']}"
            )

    summary = aggregate_metrics(per_question)
    answer_summary = {}
    if answer_scores:
        answer_summary = {
            key: round(sum(item[key] for item in answer_scores) / len(answer_scores), 3)
            for key in ("faithfulness", "relevance", "correctness")
        }

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "retrieval_k": args.k,
        "indexed_chunks": chunk_count,
        "loaded_urls": loaded_urls,
        "failed_urls": failed_urls,
        "retrieval_results": per_question,
        "retrieval_summary": summary,
        "answer_judge_enabled": args.judge_answers,
        "answer_results": answer_scores,
        "answer_summary": answer_summary,
        "labeling_note": (
            "Source-level scores indicate whether retrieved chunks came from an expected page; "
            "they do not prove each chunk contains the exact answer. Phrase Hit is a simple "
            "substring diagnostic, not semantic relevance. Review labels and retrieved chunks."
        ),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Retrieval Summary ===")
    print(f"Questions: {summary['questions']}")
    print(f"Source Hit Rate@{args.k}: {summary['hit_rate']:.3f}")
    print(f"Source Precision@{args.k}: {summary['precision']:.3f}")
    print(f"MRR: {summary['mrr']:.3f}")
    print(f"Phrase Hit Rate: {summary['phrase_hit_rate']:.3f}")
    if answer_summary:
        print("\n=== Answer Judge Summary (Gemini) ===")
        for name, score in answer_summary.items():
            print(f"{name.title()}: {score:.3f}")
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
