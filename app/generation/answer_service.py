from app.generation.prompt_builder import build_answer_chain
from app.services.llm_service import safe_invoke

NOT_FOUND_ANSWER = "I couldn't find that information on the webpage."

def generate_answer(question: str, context: str, chat_history: str, llm) -> str:
    if not context.strip():
        return NOT_FOUND_ANSWER
    chain = build_answer_chain(llm)
    _, result = safe_invoke(
        chain,
        {"context": context, "chat_history": chat_history, "question": question},
        "Sorry, something went wrong while generating an answer. Please try asking again."
    )
    return result
