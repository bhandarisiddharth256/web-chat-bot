from langchain_community.document_loaders import WebBaseLoader


def load_webpage(url: str):
    loader = WebBaseLoader(url, requests_kwargs={"timeout": 15})
    documents = loader.load()

    if not documents or not any(doc.page_content.strip() for doc in documents):
        raise ValueError(
            "No readable text was found on this page. "
            "It might be JavaScript-heavy, blocked, or empty."
        )

    return documents
