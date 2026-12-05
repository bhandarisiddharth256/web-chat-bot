from langchain_core.vectorstores import InMemoryVectorStore
from app.embeddings.embedding_service import embed_and_store

def create_vector_store(chunks, embedding_model):
    """Build an in-memory vector store from document chunks."""
    return embed_and_store(chunks, embedding_model, InMemoryVectorStore)
