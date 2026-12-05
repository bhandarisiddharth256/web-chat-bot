def embed_and_store(chunks, embedding_model, vector_store_class):
    """Create a vector store; the store calls the embedding model for each chunk."""
    try:
        vector_store = vector_store_class(embedding=embedding_model)
        vector_store.add_documents(chunks)
        return vector_store
    except Exception as exc:
        raise RuntimeError(
            "Creating embeddings or adding them to the vector store failed. "
            f"Check your Gemini API quota and configuration. Details: {exc}"
        ) from exc
