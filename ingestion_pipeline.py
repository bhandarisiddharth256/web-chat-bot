from document_loader import load_webpage
from chunker import split_documents
from vector_store import create_vector_store


def ingest_urls(urls: list[str], embedding_model):
    """
    Load multiple webpages, combine their chunks, and index them
    in one vector store.

    Returns:
        vector_store: Searchable store containing chunks from all loaded URLs.
        chunk_count: Total number of chunks indexed.
        loaded_urls: URLs successfully loaded.
        failed_urls: Mapping of URLs to their loading/chunking errors.
    """
    all_chunks = []
    loaded_urls = []
    failed_urls = {}

    for url in urls:
        try:
            documents = load_webpage(url)

            # Keep the source URL in each chunk's metadata for traceability.
            for document in documents:
                document.metadata["source"] = url

            chunks = split_documents(documents)
            all_chunks.extend(chunks)
            loaded_urls.append(url)
        except Exception as exc:
            failed_urls[url] = str(exc)

    if not all_chunks:
        details = "\\n".join(
            f"- {url}: {error}" for url, error in failed_urls.items()
        )
        raise ValueError(
            "Could not extract usable content from any of the provided URLs."
            + (f"\\n{details}" if details else "")
        )

    vector_store = create_vector_store(all_chunks, embedding_model)
    return vector_store, len(all_chunks), loaded_urls, failed_urls


def ingest_url(url: str, embedding_model):
    """Backward-compatible single-URL ingestion helper."""
    vector_store, chunk_count, _, _ = ingest_urls([url], embedding_model)
    return vector_store, chunk_count
