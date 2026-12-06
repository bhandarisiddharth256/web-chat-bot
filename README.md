# WebChat — Modular RAG Chatbot

A Streamlit-based Retrieval-Augmented Generation (RAG) application that ingests webpage content, splits it into chunks, creates Gemini embeddings, stores them in ChromaDB, retrieves relevant context, and generates grounded answers with Gemini.

The project is organized as small Python modules so that ingestion, retrieval, prompt construction, answer generation, evaluation, and monitoring can be understood and maintained independently.

## Features

- **Multi-URL ingestion:** Load content from multiple webpages in one ingestion run.
- **Text chunking:** Split loaded documents into overlapping chunks (default: 1,000 characters with 200 characters of overlap).
- **Gemini embeddings:** Generate vector embeddings with `gemini-embedding-001`.
- **Persistent ChromaDB storage:** Store embeddings locally in a persistent Chroma collection rather than an in-memory-only vector store.
- **Semantic retrieval:** Retrieve the top 4 chunks by default; the retrieval count is configurable.
- **Conversational query rewriting:** Use recent chat history to rewrite follow-up questions into standalone retrieval queries.
- **Grounded answer generation:** Generate answers using retrieved webpage context and the configured prompt.
- **Retrieval evaluation:** Run a fixed benchmark and calculate source-level retrieval metrics.
- **Optional answer judging:** Use Gemini as an LLM judge for answer faithfulness, relevance, and correctness.
- **Runtime monitoring:** Record request status and pipeline latency without logging raw questions, answers, or webpage content.
- **Automated checks:** GitHub Actions runs dependency installation, syntax/import checks, evaluation unit tests, and Streamlit smoke/health checks.

## Tech stack

- Python
- Streamlit
- LangChain
- Google Gemini chat and embedding models
- ChromaDB via `langchain-chroma`
- python-dotenv
- GitHub Actions

## Project structure

```text
web-chat-bot/
├── main.py
├── config.py
├── llm_service.py
├── document_loader.py
├── chunker.py
├── embedding_service.py
├── vector_store.py
├── retriever.py
├── query_rewriter.py
├── prompt_builder.py
├── answer_service.py
├── ingestion_pipeline.py
├── chat_pipeline.py
├── monitoring.py
├── evaluation/
│   ├── __init__.py
│   ├── sources.py
│   ├── dataset.json
│   ├── metrics.py
│   ├── evaluate.py
│   ├── answer_judge.py
│   ├── test_metrics.py
│   └── README.md
├── .github/
│   └── workflows/
│       └── ci.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/bhandarisiddharth256/web-chat-bot.git
cd web-chat-bot
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project root (or copy `.env.example`) and add your Google AI Studio API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Do not commit `.env` or expose your API key. The `.env` file is ignored by Git.

For Streamlit Community Cloud, configure `GOOGLE_API_KEY` in the app's Streamlit secrets instead of uploading a local `.env` file.

### 5. Run the application

```bash
streamlit run main.py
```

## How the application works

### 1. Webpage ingestion

1. `document_loader.py` loads webpage content using LangChain's `WebBaseLoader`.
2. `chunker.py` splits documents into chunks using the configured chunk size and overlap.
3. `embedding_service.py` connects the documents to the embedding workflow.
4. `vector_store.py` creates or opens a persistent ChromaDB collection and adds chunks that are not already present.
5. `ingestion_pipeline.py` coordinates loading, chunking, embedding, and vector-store creation for the submitted URLs.

The ChromaDB persistence directory defaults to `.chroma/` and can be changed with the `CHROMA_PERSIST_DIRECTORY` environment variable.

### 2. Question answering

1. `query_rewriter.py` uses recent conversation history to turn a follow-up question into a standalone search query.
2. `retriever.py` retrieves the top K relevant chunks (K defaults to 4) and builds the context.
3. `prompt_builder.py` constructs the prompt that instructs the model to ground its response in the supplied context.
4. `answer_service.py` invokes the Gemini chat model to generate the response.
5. `chat_pipeline.py` coordinates rewriting, retrieval, and answer generation.

The application keeps up to 15 recent chat-history messages for the conversational workflow.

### 3. Model and configuration

- `llm_service.py` initializes the Gemini chat and embedding clients and provides shared response-handling helpers.
- `config.py` loads environment variables, reads Streamlit secrets when available, and defines model and retrieval settings.
- Chat model: `gemini-3.6-flash`.
- Embedding model: `gemini-embedding-001`.

## RAG evaluation

The `evaluation/` package contains a fixed retrieval benchmark based on three webpage category pages (AirPods, jeans, and shirts). The evaluator uses the same webpage loading, chunking, embedding, and ChromaDB pipeline as the application.

Run the benchmark from the repository root:

```bash
python -m evaluation.evaluate
```

Run retrieval with a different top-K value:

```bash
python -m evaluation.evaluate --k 8
```

Optionally generate answers and ask Gemini to judge their faithfulness, relevance, and correctness:

```bash
python -m evaluation.evaluate --judge-answers
```

The optional answer judge makes additional Gemini generation calls and may incur additional API usage.

### Current evaluation metrics

- **Source Hit Rate@K:** Whether at least one of the top-K retrieved chunks comes from an expected source URL.
- **Source Precision@K:** The fraction of retrieved top-K chunks that come from an expected source URL.
- **Source MRR:** The reciprocal rank of the first retrieved chunk from an expected source URL, averaged across questions.
- **Phrase Hit Rate:** Whether at least one retrieved chunk contains one of the question's configured relevance phrases. This is a simple substring diagnostic.

**Important evaluation limitation:** The current benchmark primarily uses source-URL labels. A chunk can come from the expected webpage without containing the information needed to answer the question. Phrase matching is also lexical, not semantic. Therefore, perfect source-level scores do not prove that retrieval is fully relevant or that generated answers are correct. The current evaluation is an initial benchmark/smoke test, not a rigorous chunk-level ground-truth evaluation.

The evaluator writes its generated report to:

```text
evaluation/results/evaluation_report.json
```

Generated evaluation reports are ignored by Git. Review the retrieved chunk previews and relevance labels before using the scores to compare retrieval approaches.

### Run evaluation unit tests

These deterministic tests do not call Gemini:

```bash
python -m unittest discover -s evaluation -p "test_*.py" -v
```

The current tests cover the retrieval metric calculations, including empty results, source URL normalization, and aggregation.

See [evaluation/README.md](evaluation/README.md) for more details and limitations.

## Runtime monitoring

`monitoring.py` records operational events for live chat requests in JSON Lines format.

Default output:

```text
logs/rag_events.jsonl
```

Override the path with:

```env
RAG_METRICS_PATH=logs/rag_events.jsonl
```

Recorded fields include:

- Request timestamp and status
- Total request latency
- Query-rewriting latency
- Retrieval latency
- Generation latency
- Number of retrieved chunks
- Number of sources
- Error type, when applicable

Raw user questions, generated answers, and webpage content are deliberately excluded from these logs. Monitoring failures are handled so they do not interrupt the chat request.

The current implementation writes local log files. Ephemeral hosting filesystems may not retain those files across restarts or redeployments; durable production monitoring would require external log/metrics storage.

## Continuous integration

The GitHub Actions workflow in `.github/workflows/ci.yml` runs on pushes and pull requests targeting `main` (and can also be started manually).

It currently checks:

1. Dependency installation from `requirements.txt`.
2. Python syntax compilation.
3. Application and evaluation module imports.
4. Evaluation metric unit tests.
5. Streamlit app execution with `AppTest`.
6. Streamlit server health endpoint.

CI uses a placeholder API key for import and UI smoke checks; it does not run the live Gemini-backed webpage ingestion/evaluation benchmark.

## Configuration reference

| Setting | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | — | Gemini API authentication |
| `CHROMA_PERSIST_DIRECTORY` | `.chroma` | Local ChromaDB persistence directory |
| `LLM_MODEL` | `gemini-3.6-flash` | Chat model configured in `config.py` |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model configured in `config.py` |
| `CHUNK_SIZE` | `1000` | Text chunk size |
| `CHUNK_OVERLAP` | `200` | Overlap between adjacent chunks |
| `RETRIEVAL_K` | `4` | Default number of retrieved chunks |
| `MAX_HISTORY_MESSAGES` | `15` | Recent messages retained for conversational context |
| `RAG_METRICS_PATH` | `logs/rag_events.jsonl` | Local runtime telemetry path |

## Current limitations

- Retrieval evaluation is source-level and phrase-based; manually validated chunk-level relevance labels are not yet implemented.
- The benchmark contains only three starter questions and three fixed webpages, so its scores should not be generalized to arbitrary user queries or websites.
- Webpage content may change or block automated loading, which can affect repeatability.
- Gemini-backed ingestion and optional answer judging require a valid API key and may incur API usage.
- ChromaDB persistence is configured locally. A local persistent directory is not automatically durable on ephemeral cloud hosting; production deployment needs a persistent volume or external vector database.
- Runtime telemetry is currently written to a local JSONL file rather than a centralized monitoring service.

## Generated files and secrets

The following are intentionally excluded from Git:

- `.env` and Streamlit secrets
- Local ChromaDB data (`.chroma/`)
- Runtime logs (`logs/`)
- Generated evaluation reports (`evaluation/results/*.json`)

Keep source code, benchmark definitions, tests, and documentation in version control; regenerate local data and reports when needed.

## License

Add a license file if you intend to publish this project for reuse under a specific license.
