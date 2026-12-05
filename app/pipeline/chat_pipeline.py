from app.config import MAX_HISTORY_MESSAGES
from app.generation.query_rewriter import rewrite_query
from app.retrieval.retriever import retrieve_documents, build_context
from app.generation.answer_service import generate_answer

def format_chat_history(messages) -> str:
    recent_messages = messages[-MAX_HISTORY_MESSAGES:]
    lines = []
    for message in recent_messages:
        role = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{role}: {message['content']}")
    return "\n".join(lines)

def answer_question(question, messages, vector_store, llm):
    chat_history = format_chat_history(messages[:-1])
    search_query = rewrite_query(question, chat_history, llm)
    try:
        documents = retrieve_documents(vector_store, search_query)
    except Exception as exc:
        raise RuntimeError(f"Could not search the webpage content: {exc}") from exc
    context = build_context(documents)
    return generate_answer(question, context, chat_history, llm)
