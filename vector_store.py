import hashlib
import json

from langchain_chroma import Chroma

from config import CHROMA_PERSIST_DIRECTORY


def _collection_name(chunks) -> str:
    """
    Build a stable collection name from the source URLs and chunk content.

    The same webpage content reuses its collection. Changed content creates
    a new collection so old chunks are not mixed with refreshed content.
    """
    fingerprint_items = sorted(
        (
            str(chunk.metadata.get("source", "")),
            chunk.page_content,
        )
        for chunk in chunks
    )
    fingerprint = json.dumps(fingerprint_items, ensure_ascii=False)
    digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    return f"webchat_{digest[:32]}"


def create_vector_store(chunks, embedding_model):
    """
    Open or create a persistent ChromaDB collection for these webpage chunks.

    ChromaDB persists its data automatically in CHROMA_PERSIST_DIRECTORY.
    Existing collections are reused to avoid embedding identical content again.
    """
    if not chunks:
        raise ValueError("Cannot create a vector store without document chunks.")

    collection_name = _collection_name(chunks)

    try:
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_model,
            persist_directory=CHROMA_PERSIST_DIRECTORY,
        )

        # Reuse the collection when this exact content was indexed before.
        if vector_store._collection.count() == 0:
            chunk_ids = [
                hashlib.sha256(
                    f"{chunk.metadata.get('source', '')}\0{index}\0{chunk.page_content}".encode("utf-8")
                ).hexdigest()
                for index, chunk in enumerate(chunks)
            ]
            vector_store.add_documents(chunks, ids=chunk_ids)

        return vector_store

    except Exception as exc:
        raise RuntimeError(
            "Could not open or update the persistent ChromaDB vector store. "
            f"Check the storage directory and embedding configuration. Details: {exc}"
        ) from exc
