from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from config import GOOGLE_API_KEY, LLM_MODEL, EMBEDDING_MODEL


def get_llm():
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=0.2,
        api_key=GOOGLE_API_KEY,
    )


def get_embedding_model():
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=GOOGLE_API_KEY,
    )


def extract_text(response) -> str:
    if isinstance(response.content, str):
        return response.content.strip()

    return "".join(
        block.get("text", "")
        for block in response.content
        if isinstance(block, dict) and block.get("type") == "text"
    ).strip()


def safe_invoke(chain, inputs, fallback_message):
    try:
        return True, extract_text(chain.invoke(inputs))
    except Exception as exc:
        return False, f"{fallback_message}\n\nDetails: {exc}"
