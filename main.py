import streamlit as st

from app.config import GOOGLE_API_KEY
from app.services.llm_service import get_llm, get_embedding_model
from app.pipeline.ingestion_pipeline import ingest_url
from app.pipeline.chat_pipeline import answer_question

st.set_page_config(page_title="WebChat", layout="centered")
st.markdown("""
<style>
.block-container { max-width: 850px; padding-top: 2rem; }
.title { text-align: center; font-size: 2.3rem; font-weight: bold; margin-bottom: 5px; }
.subtitle { text-align: center; color: gray; margin-bottom: 30px; }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="title">WebChat</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Chat with any webpage</div>', unsafe_allow_html=True)

if not GOOGLE_API_KEY:
    st.error("Google API key not found. Add GOOGLE_API_KEY to your .env file.")
    st.stop()

@st.cache_resource
def load_models():
    return get_llm(), get_embedding_model()

llm, embeddings = load_models()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "loaded_url" not in st.session_state:
    st.session_state.loaded_url = None

url = st.text_input("Webpage URL", placeholder="https://example.com")
if st.button("Load Webpage", use_container_width=True):
    cleaned_url = url.strip()
    if not cleaned_url:
        st.warning("Please enter a webpage URL.")
    elif not cleaned_url.startswith(("http://", "https://")):
        st.warning("Please include http:// or https:// at the start of the URL.")
    else:
        try:
            with st.spinner("Loading webpage, creating chunks and embeddings..."):
                vector_store, chunk_count = ingest_url(cleaned_url, embeddings)
            st.session_state.vector_store = vector_store
            st.session_state.loaded_url = cleaned_url
            st.session_state.messages = []
            st.success(f"Webpage loaded successfully! {chunk_count} chunks created.")
        except Exception as exc:
            st.error(f"Could not load this webpage.\n\n{exc}")

if st.session_state.loaded_url:
    st.caption(f"Loaded webpage: {st.session_state.loaded_url}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask something about the webpage...")
if question:
    if st.session_state.vector_store is None:
        st.warning("Please load a webpage first.")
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
                answer = f"Could not process your question.\n\nDetails: {exc}"
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
