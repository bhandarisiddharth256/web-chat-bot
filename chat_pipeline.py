from time import perf_counter

from config import MAX_HISTORY_MESSAGES
from query_rewriter import rewrite_query
from retriever import retrieve_documents, build_context
from answer_service import generate_answer
from monitoring import record_rag_event


def format_chat_history(messages) -> str:
    recent_messages = messages[-MAX_HISTORY_MESSAGES:]
    lines = []

    for message in recent_messages:
        role = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{role}: {message['content']}")

    return "\n".join(lines)


def answer_question(question, messages, vector_store, llm):
    """Run the RAG request and record privacy-conscious operational metrics."""
    request_started = perf_counter()
    rewrite_ms = retrieval_ms = generation_ms = None
    documents = []

    try:
        chat_history = format_chat_history(messages[:-1])

        started = perf_counter()
        search_query = rewrite_query(question, chat_history, llm)
        rewrite_ms = (perf_counter() - started) * 1000

        started = perf_counter()
        try:
            documents = retrieve_documents(vector_store, search_query)
        except Exception as exc:
            raise RuntimeError(f"Could not search the webpage content: {exc}") from exc
        retrieval_ms = (perf_counter() - started) * 1000

        context = build_context(documents)
        started = perf_counter()
        answer = generate_answer(question, context, chat_history, llm)
        generation_ms = (perf_counter() - started) * 1000

        sources = {
            document.metadata.get("source")
            for document in documents
            if document.metadata.get("source")
        }
        generation_failed = answer.startswith(
            "Sorry, something went wrong while generating an answer."
        )
        record_rag_event(
            status="degraded" if generation_failed else "success",
            total_ms=(perf_counter() - request_started) * 1000,
            query_rewrite_ms=rewrite_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            retrieved_chunks=len(documents),
            source_count=len(sources),
            error_type="generation_error" if generation_failed else None,
        )
        return answer

    except Exception as exc:
        sources = {
            document.metadata.get("source")
            for document in documents
            if document.metadata.get("source")
        }
        record_rag_event(
            status="error",
            total_ms=(perf_counter() - request_started) * 1000,
            query_rewrite_ms=rewrite_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            retrieved_chunks=len(documents),
            source_count=len(sources),
            error_type=type(exc).__name__,
        )
        raise
