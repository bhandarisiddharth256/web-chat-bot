from app.config import RETRIEVAL_K

def retrieve_documents(vector_store, search_query: str):
    retriever = vector_store.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    return retriever.invoke(search_query)

def build_context(documents) -> str:
    return "\n\n".join(doc.page_content for doc in documents)
