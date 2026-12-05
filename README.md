# WebChat — Modular RAG Chatbot

A Streamlit chatbot that loads a webpage, splits its text into chunks, embeds the chunks with Gemini, stores them in an in-memory vector store, retrieves relevant chunks, and generates grounded answers.

## Project structure

All Python modules are kept directly in the project root to make the project easy to navigate without unnecessary nested packages.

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
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your Google API key.
4. Run: `streamlit run main.py`

## How it works

### 1. Document ingestion

- `document_loader.py` fetches webpage content using LangChain's `WebBaseLoader`.
- `chunker.py` splits the content using a chunk size of 1000 and overlap of 200.
- `embedding_service.py` creates embeddings and adds the chunks to a vector store.
- `vector_store.py` configures the in-memory vector store.
- `ingestion_pipeline.py` orchestrates these steps.

### 2. Question answering

- `query_rewriter.py` turns follow-up questions into standalone search queries using chat history.
- `retriever.py` retrieves the top 4 relevant chunks and builds the context.
- `prompt_builder.py` defines the grounded-answer prompt.
- `answer_service.py` generates the final answer.
- `chat_pipeline.py` orchestrates retrieval and answer generation.

### 3. Application and model setup

- `main.py` contains the Streamlit UI and session-state handling.
- `llm_service.py` initializes Gemini chat and embedding clients and provides a shared invocation helper.
- `config.py` contains environment loading and model/retrieval settings.

## Current behavior and limitations

- Uses Gemini `gemini-embedding-001` for embeddings.
- Uses Gemini `gemini-3.6-flash` for chat completion.
- Uses `InMemoryVectorStore`; vectors are lost when the app process restarts.
- Retrieves the top 4 chunks.
- Keeps up to 15 recent chat-history messages for query rewriting and answer generation.
- Answers are instructed to use only retrieved webpage context.
