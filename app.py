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


# 1. BASIC SETUP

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


# 2. SIMPLE UI DESIGN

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

# 3. GEMINI

# NOTE: Make sure "gemini-3.6-flash" is available for your API key. If not, use a supported model like "gemini-2.0-flash".

LLM_MODEL = "gemini-3.6-flash"
EMBEDDING_MODEL = "gemini-embedding-001"

# creating instance of llm model
llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    temperature=0.2,
    api_key=GOOGLE_API_KEY
)

# creating embeddings model instance
embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=GOOGLE_API_KEY
)

# 4. SESSION STATE

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "loaded_url" not in st.session_state:
    st.session_state.loaded_url = None


# 5. SMALL HELPER FUNCTIONS

def extract_text(response) -> str:
    """
    Extract text from the Gemini response. 
    Handles both string and content-block responses.
    """

    if isinstance(response.content, str):
        return response.content.strip()

    text = ""

    for block in response.content:
        if isinstance(block, dict) and block.get("type") == "text":
            text += block.get("text", "")

    return text.strip()


def safe_invoke(chain, inputs, fallback_message):
    # Run the chain safely and return the result or error message
    try:
        response = chain.invoke(inputs)
        return True, extract_text(response)
    except Exception as e:
        return False, f"{fallback_message}\n\nDetails: {e}"


# 6. URL INPUT

url = st.text_input(
    "Webpage URL",
    placeholder="https://example.com"
)

load_button = st.button(
    "Load Webpage",
    use_container_width=True
)


# 7. LOAD WEBPAGE

if load_button:
    cleaned_url = url.strip()
    if not cleaned_url:
        st.warning("Please enter a webpage URL.")
    elif not (
        cleaned_url.startswith("http://")
        or cleaned_url.startswith("https://")
    ):
        st.warning(
            "Please include http:// or https:// at the start of the URL."
        )
    else:
        try:
            with st.spinner("Loading webpage..."):
                # Load webpage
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
                # Split text into chunks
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
                # Create vector store and embeddings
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
                        f"\n\nDetails: {embed_error}"
                    )
                # Save vector store
                st.session_state.vector_store = vector_store
                st.session_state.loaded_url = cleaned_url

                # Start a new conversation
                st.session_state.messages = []
            st.success(
                f"Webpage loaded successfully! "
                f"{len(chunks)} chunks created."
            )
        except Exception as e:
            st.error(f"Could not load this webpage.\n\n{e}")


# 8. SHOW PREVIOUS MESSAGES
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# 9. CHAT INPUT
question = st.chat_input(
    "Ask something about the webpage..."
)

# 10. PROCESS QUESTION
if question:
    # Check if webpage is loaded
    if st.session_state.vector_store is None:
        st.warning("Please load a webpage first.")
        st.stop()


    # 11. SHOW USER QUESTION ON SCREEN
    with st.chat_message("user"):
        st.write(question)
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    # 12. CREATE CONVERSATION HISTORY

    MAX_HISTORY_MESSAGES = 15

    recent_messages = st.session_state.messages[:-1][-MAX_HISTORY_MESSAGES:]
    chat_history = []

    # Convert stored messages into LangChain message objects
    for message in recent_messages:
        if message["role"] == "user":
            chat_history.append(HumanMessage(content=message["content"]))
        else:
            chat_history.append(AIMessage(content=message["content"]))

    # Convert history into text for the prompt
    history_text = ""

    for message in chat_history:
        if isinstance(message, HumanMessage):
            history_text += f"User: {message.content}\n"
        elif isinstance(message, AIMessage):
            history_text += f"Assistant: {message.content}\n"

    # 13. QUERY REWRITING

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

    # Generate a standalone search query
    rewrite_ok, rewrite_result = safe_invoke(
        rewrite_chain,
        {"chat_history": history_text, "question": question},
        "Something went wrong while understanding your question."
    )

    # Use rewritten query if successful; otherwise use original question
    if rewrite_ok and rewrite_result:
        search_query = rewrite_result
    else:
        search_query = question

    # 14. RETRIEVAL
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

    # 15. CREATE CONTEXT
    context = ""

    for document in relevant_documents:
        context += document.page_content
        context += "\n\n"

    # 16. RAG PROMPT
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

    # 17. GENERATE ANSWER
    if not context.strip():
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

    # 18. SHOW ANSWER

    with st.chat_message("assistant"):
        st.write(answer)

    # 19. SAVE ANSWER
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )