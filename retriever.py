from config import RETRIEVAL_K


def retrieve_documents(vector_store, search_query: str, k: int = RETRIEVAL_K):
    """Retrieve the top-k chunks; k can be overridden for evaluation experiments."""
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(search_query)


def build_context(documents) -> str:
    return "\n\n".join(doc.page_content for doc in documents)
