import streamlit as st

from config import GOOGLE_API_KEY
from llm_service import get_llm, get_embedding_model
from ingestion_pipeline import ingest_urls
from chat_pipeline import answer_question

st.set_page_config(page_title="WebChat", layout="centered")
st.markdown("""
<style>
.block-container { max-width: 850px; padding-top: 2rem; }
.title { text-align: center; font-size: 2.3rem; font-weight: bold; margin-bottom: 5px; }
.subtitle { text-align: center; color: gray; margin-bottom: 30px; }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="title">WebChat</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Chat with multiple webpages</div>', unsafe_allow_html=True)

if not GOOGLE_API_KEY:
    st.error("Google API key not found. Add GOOGLE_API_KEY to your .env file or Streamlit secrets.")
    st.stop()


@st.cache_resource
def load_models():
    return get_llm(), get_embedding_model()


llm, embeddings = load_models()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "loaded_urls" not in st.session_state:
    st.session_state.loaded_urls = []

url_text = st.text_area(
    "Webpage URLs",
    placeholder="Enter one URL per line\\nhttps://example.com\\nhttps://another-example.com",
    height=120,
)

if st.button("Load Webpages", use_container_width=True):
    submitted_urls = list(dict.fromkeys(
        line.strip() for line in url_text.splitlines() if line.strip()
    ))

    valid_urls = [
        url for url in submitted_urls
        if url.startswith(("http://", "https://"))
    ]
    invalid_urls = [
        url for url in submitted_urls
        if not url.startswith(("http://", "https://"))
    ]

    for invalid_url in invalid_urls:
        st.warning(f"Skipped invalid URL: {invalid_url}. Include http:// or https://.")

    if not submitted_urls:
        st.warning("Please enter at least one webpage URL.")
    elif not valid_urls:
        st.error("No valid URLs were provided.")
    else:
        try:
            with st.spinner(
                f"Loading {len(valid_urls)} webpage(s), creating chunks and embeddings..."
            ):
                vector_store, chunk_count, loaded_urls, failed_urls = ingest_urls(
                    valid_urls, embeddings
                )

            st.session_state.vector_store = vector_store
            st.session_state.loaded_urls = loaded_urls
            st.session_state.messages = []

            st.success(
                f"Knowledge base created from {len(loaded_urls)} webpage(s). "
                f"{chunk_count} chunks indexed."
            )

            for failed_url, error in failed_urls.items():
                st.warning(f"Could not load {failed_url}: {error}")

        except Exception as exc:
            st.error(f"Could not create the knowledge base.\\n\\n{exc}")

if st.session_state.loaded_urls:
    st.caption("Webpages in your knowledge base:")
    for loaded_url in st.session_state.loaded_urls:
        st.write(f"- {loaded_url}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask something about your webpages...")

if question:
    if st.session_state.vector_store is None:
        st.warning("Please load at least one webpage first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = answer_question(
                    question=question,
                    messages=st.session_state.messages,
                    vector_store=st.session_state.vector_store,
                    llm=llm,
                )
            except Exception as exc:
                answer = f"Could not process your question.\\n\\nDetails: {exc}"

        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
