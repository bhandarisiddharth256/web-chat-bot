# Offline RAG retrieval evaluation

Run from the repository root:

```bash
python -m evaluation.evaluate
```

The runner ingests the three fixed test pages through the same loader, chunker,
embedding model and Chroma vector-store code as the application. It retrieves
the configured top K chunks for each test question and saves a JSON report.

## Metrics

- **Hit Rate@K:** fraction of questions where at least one of the top K chunks
  contains a labelled relevant phrase.
- **Precision@K:** fraction of the returned top K chunks that contain a
  labelled relevant phrase, averaged across questions.
- **MRR:** average reciprocal rank of the first relevant chunk. Rank 1 = 1.0,
  rank 2 = 0.5, rank 3 = 0.333, and no relevant result = 0.

## Relevance labels matter

The initial dataset uses broad phrases (`AirPods`, `jeans`, `shirts`) as a
quick smoke-test baseline. These labels are intentionally simple, not a
rigorous semantic ground truth. For meaningful evaluation, inspect retrieved
content and replace them with distinctive phrases from chunks that actually
contain information needed to answer each question. Add multiple phrases if
multiple chunks are genuinely relevant.

The metric implementation uses transparent substring matching to avoid an
LLM judge and additional Gemini generation costs. It cannot understand
synonyms or determine whether a chunk fully answers a question.

## Scope and limitations

This is **offline evaluation** on a fixed benchmark. It evaluates raw-query
retrieval, without chat-history query rewriting, so it isolates the retriever.
It does not prove that arbitrary answers for arbitrary user URLs are correct.
The webpages can change or block automated loading, so record the date and
review labels when refreshing the benchmark. Ingestion calls the embedding
model and may incur API usage.
