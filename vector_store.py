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


def _chunk_ids(chunks) -> list[str]:
    """Generate stable IDs while preserving identical repeated chunks."""
    occurrences = {}
    ids = []

    for chunk in chunks:
        source = str(chunk.metadata.get("source", ""))
        key = (source, chunk.page_content)
        occurrence = occurrences.get(key, 0)
        occurrences[key] = occurrence + 1

        identity = f"{source}\0{occurrence}\0{chunk.page_content}"
        ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())

    return ids


def create_vector_store(chunks, embedding_model):
    """
    Open or create a persistent ChromaDB collection for these webpage chunks.

    ChromaDB persists its data automatically in CHROMA_PERSIST_DIRECTORY.
    Existing chunks are reused, and any missing chunks are added.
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

        chunk_ids = _chunk_ids(chunks)
        existing_ids = set(vector_store.get()["ids"])
        missing_chunks = []
        missing_ids = []

        for chunk, chunk_id in zip(chunks, chunk_ids):
            if chunk_id not in existing_ids:
                missing_chunks.append(chunk)
                missing_ids.append(chunk_id)

        if missing_chunks:
            vector_store.add_documents(missing_chunks, ids=missing_ids)

        return vector_store

    except Exception as exc:
        raise RuntimeError(
            "Could not open or update the persistent ChromaDB vector store. "
            f"Check the storage directory and embedding configuration. Details: {exc}"
        ) from exc
