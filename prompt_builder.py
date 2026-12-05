from langchain_core.prompts import ChatPromptTemplate

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
You are a chatbot that answers questions about a webpage.
Use ONLY the webpage context provided below.
Rules:
1. Do not use outside knowledge.
2. Do not make up information.
3. If the answer is not present in the webpage context, say:
   "I couldn't find that information on the webpage."
4. Give a clear and concise answer.

Webpage context:
{context}
"""),
    ("human", """
Conversation history:
{chat_history}

Current question:
{question}
"""),
])


def build_answer_chain(llm):
    return ANSWER_PROMPT | llm
