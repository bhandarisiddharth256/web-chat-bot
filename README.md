# WebChat — Modular RAG Refactor

A Streamlit chatbot that loads a webpage, chunks its text, embeds the chunks with Gemini, stores them in an in-memory vector store, retrieves relevant chunks, and generates grounded answers.

## Architecture

```text
main.py
  ├── ingestion_pipeline.py
  │     ├── document_loader.py
  │     ├── chunker.py
  │     ├── embedding_service.py
  │     └── vector_store.py
  └── chat_pipeline.py
        ├── query_rewriter.py
        ├── retriever.py
        ├── prompt_builder.py
        └── answer_service.py
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your Google API key.
4. Run: `streamlit run main.py`

## Current behavior and limitations

- Uses `WebBaseLoader` to fetch webpage content.
- Uses chunk size 1000 and overlap 200.
- Uses Gemini `gemini-embedding-001` for embeddings.
- Uses `InMemoryVectorStore`; vectors are lost when the app process restarts.
- Retrieves the top 4 chunks.
- Rewrites follow-up questions using recent chat history.
- Answers are instructed to use only retrieved webpage context.

## Module responsibilities

- `app/ingestion/`: webpage loading.
- `app/processing/`: document chunking.
- `app/embeddings/` and `app/database/`: embedding and vector-store creation.
- `app/retrieval/`: similarity retrieval and context construction.
- `app/generation/`: query rewriting, prompt construction and answer generation.
- `app/pipeline/`: ingestion and chat orchestration.
- `main.py`: Streamlit UI and session state.
