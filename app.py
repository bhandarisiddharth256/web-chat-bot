import os

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)


# ============================================================
# 1. BASIC SETUP
# ============================================================

st.set_page_config(
    page_title="WebChat",
    layout="centered"
)

load_dotenv()

# Some websites are picky and hang/refuse requests that don't
# look like they're coming from a real browser. Setting this
# fixes that AND removes a warning message in your terminal.
os.environ.setdefault(
    "USER_AGENT",
    "Mozilla/5.0 (compatible; WebChatBot/1.0)"
)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error(
        "Google API key not found. "
        "Add GOOGLE_API_KEY to your .env file."
    )
    st.stop()


# ============================================================
# 2. SIMPLE UI DESIGN
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
    }

    .title {
        text-align: center;
        font-size: 2.3rem;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: gray;
        margin-bottom: 30px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="title">WebChat</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Chat with any webpage</div>',
    unsafe_allow_html=True
)


# ============================================================
# 3. GEMINI
# ============================================================

# NOTE: double-check "gemini-3.6-flash" is a model name that is
# actually enabled for your API key. If it's wrong or has been
# retired, every question you ask will fail. If you're not sure,
# "gemini-2.0-flash" or "gemini-1.5-flash" are safe, widely
# available fallbacks.
LLM_MODEL = "gemini-3.6-flash"
EMBEDDING_MODEL = "gemini-embedding-001"

llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    temperature=0.2,
    api_key=GOOGLE_API_KEY
)

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=GOOGLE_API_KEY
)


# ============================================================
# 4. SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "loaded_url" not in st.session_state:
    st.session_state.loaded_url = None


# ============================================================
# 5. SMALL HELPER FUNCTIONS
# (this avoids repeating the same "extract text from response"
# code twice further down, and keeps error messages consistent)
# ============================================================

def extract_text(response) -> str:
    """
    Pulls plain text out of a Gemini response, no matter whether
    it comes back as a plain string or as a list of content
    blocks (which can happen with some models/versions).
    """

    if isinstance(response.content, str):
        return response.content.strip()

    text = ""

    for block in response.content:
        if isinstance(block, dict) and block.get("type") == "text":
            text += block.get("text", "")

    return text.strip()


def safe_invoke(chain, inputs, fallback_message):
    """
    Calls a LangChain chain and never lets an exception crash
    the app. Returns (success, result_or_error_message).
    """

    try:
        response = chain.invoke(inputs)
        return True, extract_text(response)

    except Exception as e:
        # This is where things like invalid model names, rate
        # limits, quota errors, or network issues get caught.
        return False, f"{fallback_message}\n\nDetails: {e}"


# ============================================================
# 6. URL INPUT
# ============================================================

url = st.text_input(
    "Webpage URL",
    placeholder="https://example.com"
)

load_button = st.button(
    "Load Webpage",
    use_container_width=True
)


# ============================================================
# 7. LOAD WEBPAGE
# ============================================================

if load_button:

    cleaned_url = url.strip()

    if not cleaned_url:

        st.warning("Please enter a webpage URL.")

    elif not (
        cleaned_url.startswith("http://")
        or cleaned_url.startswith("https://")
    ):

        # Beginner-friendly guard: WebBaseLoader will throw a
        # confusing low-level error if the URL is missing the
        # http(s):// prefix, so we catch it early with a clear
        # message instead.
        st.warning(
            "Please include http:// or https:// at the "
            "start of the URL."
        )

    else:

        try:

            with st.spinner("Loading webpage..."):

                # --------------------------------------------
                # Load webpage
                # (timeout added so a slow/unresponsive site
                # fails fast instead of hanging forever)
                # --------------------------------------------

                loader = WebBaseLoader(
                    cleaned_url,
                    requests_kwargs={"timeout": 15}
                )

                documents = loader.load()

                if not documents or not documents[0].page_content.strip():
                    raise ValueError(
                        "No readable text was found on this "
                        "page. It might be JavaScript-heavy, "
                        "blocked, or empty."
                    )

                # --------------------------------------------
                # Split webpage into smaller chunks
                # --------------------------------------------

                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = text_splitter.split_documents(documents)

                if not chunks:
                    raise ValueError(
                        "The page loaded, but no usable text "
                        "chunks could be created from it."
                    )

                # --------------------------------------------
                # Create vector store
                # (this is the step that calls Google's
                # embedding API, so it's where quota/rate-limit
                # errors usually show up)
                # --------------------------------------------

                try:
                    vector_store = InMemoryVectorStore(
                        embedding=embeddings
                    )
                    vector_store.add_documents(chunks)

                except Exception as embed_error:
                    raise RuntimeError(
                        "The page was loaded, but creating "
                        "embeddings failed. This is often a "
                        "rate limit or quota issue with the "
                        f"Gemini API.\n\nDetails: {embed_error}"
                    )

                # --------------------------------------------
                # Save vector store
                # --------------------------------------------

                st.session_state.vector_store = vector_store
                st.session_state.loaded_url = cleaned_url

                # New webpage = new conversation
                st.session_state.messages = []

            st.success(
                f"Webpage loaded successfully! "
                f"{len(chunks)} chunks created."
            )

        except Exception as e:

            st.error(f"Could not load this webpage.\n\n{e}")


# ============================================================
# 8. SHOW PREVIOUS MESSAGES
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# ============================================================
# 9. CHAT INPUT
# ============================================================

question = st.chat_input(
    "Ask something about the webpage..."
)


# ============================================================
# 10. PROCESS QUESTION
# ============================================================

if question:

    # --------------------------------------------------------
    # Check if webpage is loaded
    # --------------------------------------------------------

    if st.session_state.vector_store is None:
        st.warning("Please load a webpage first.")
        st.stop()

    # ========================================================
    # 11. SHOW USER QUESTION
    # ========================================================

    with st.chat_message("user"):
        st.write(question)

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    # ========================================================
    # 12. CREATE CONVERSATION HISTORY
    # (capped to the last few turns so very long chats don't
    # eventually blow past the model's context window)
    # ========================================================

    MAX_HISTORY_MESSAGES = 10

    recent_messages = st.session_state.messages[:-1][-MAX_HISTORY_MESSAGES:]

    chat_history = []

    for message in recent_messages:
        if message["role"] == "user":
            chat_history.append(HumanMessage(content=message["content"]))
        else:
            chat_history.append(AIMessage(content=message["content"]))

    history_text = ""

    for message in chat_history:
        if isinstance(message, HumanMessage):
            history_text += f"User: {message.content}\n"
        elif isinstance(message, AIMessage):
            history_text += f"Assistant: {message.content}\n"

    # ========================================================
    # 13. QUERY REWRITING
    # ========================================================

    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
                Rewrite the user's question into a standalone
                search query.

                Use the conversation history to understand
                what the user is referring to.

                For example:

                Conversation:
                User: What is RAG?
                Assistant: RAG is a technique...

                Current question:
                What are its advantages?

                Search query:
                What are the advantages of RAG?

                If the question is already standalone,
                keep it unchanged.

                Return ONLY the search query.
                """
            ),
            (
                "human",
                """
                Conversation history:

                {chat_history}

                Current question:

                {question}

                Standalone search query:
                """
            )
        ]
    )

    rewrite_chain = rewrite_prompt | llm

    rewrite_ok, rewrite_result = safe_invoke(
        rewrite_chain,
        {"chat_history": history_text, "question": question},
        "Something went wrong while understanding your question."
    )

    # If the rewrite step fails or comes back empty, fall back
    # to using the user's original question directly. This way
    # one failed step doesn't block the whole answer.
    if rewrite_ok and rewrite_result:
        search_query = rewrite_result
    else:
        search_query = question

    # ========================================================
    # 14. RETRIEVAL
    # ========================================================

    try:
        retriever = st.session_state.vector_store.as_retriever(
            search_kwargs={"k": 4}
        )
        relevant_documents = retriever.invoke(search_query)

    except Exception as e:
        relevant_documents = []
        st.warning(
            f"Could not search the webpage content: {e}"
        )

    # ========================================================
    # 15. CREATE CONTEXT
    # ========================================================

    context = ""

    for document in relevant_documents:
        context += document.page_content
        context += "\n\n"

    # ========================================================
    # 16. RAG PROMPT
    # ========================================================

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
                You are a chatbot that answers questions
                about a webpage.

                Use ONLY the webpage context provided below.

                Rules:

                1. Do not use outside knowledge.
                2. Do not make up information.
                3. If the answer is not present in the
                   webpage context, say:

                   "I couldn't find that information
                   on the webpage."

                4. Give a clear and concise answer.

                Webpage context:

                {context}
                """
            ),
            (
                "human",
                """
                Conversation history:

                {chat_history}

                Current question:

                {question}
                """
            )
        ]
    )

    answer_chain = answer_prompt | llm

    # ========================================================
    # 17. GENERATE ANSWER
    # ========================================================

    if not context.strip():
        # Nothing relevant was retrieved — skip the API call
        # entirely and give the standard "not found" message.
        answer = "I couldn't find that information on the webpage."

    else:
        answer_ok, answer_result = safe_invoke(
            answer_chain,
            {
                "context": context,
                "chat_history": history_text,
                "question": question
            },
            "Sorry, something went wrong while generating an answer. "
            "Please try asking again."
        )

        answer = answer_result

    # ========================================================
    # 18. SHOW ANSWER
    # ========================================================

    with st.chat_message("assistant"):
        st.write(answer)

    # ========================================================
    # 19. SAVE ANSWER
    # ========================================================

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )