from app.ingestion.document_loader import load_webpage
from app.processing.chunker import split_documents
from app.database.vector_store import create_vector_store

def ingest_url(url: str, embedding_model):
    """URL -> Documents -> Chunks -> Embeddings -> Vector store."""
    documents = load_webpage(url)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks, embedding_model)
    return vector_store, len(chunks)
