from langchain_core.prompts import ChatPromptTemplate
from app.services.llm_service import safe_invoke

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
Rewrite the user's question into a standalone search query.
Use the conversation history to understand what the user is referring to.
If the question is already standalone, keep it unchanged.
Return ONLY the search query.
"""),
    ("human", """
Conversation history:
{chat_history}

Current question:
{question}

Standalone search query:
"""),
])

def rewrite_query(question: str, chat_history: str, llm) -> str:
    chain = REWRITE_PROMPT | llm
    ok, result = safe_invoke(
        chain, {"chat_history": chat_history, "question": question},
        "Something went wrong while understanding your question."
    )
    return result if ok and result else question
