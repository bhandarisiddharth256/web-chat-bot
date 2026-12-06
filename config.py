import os
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("USER_AGENT", "Mozilla/5.0 (compatible; WebChatBot/1.0)")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Streamlit Community Cloud stores deployment secrets in st.secrets.
# Keep the environment variable as the first choice for local/dev environments.
if not GOOGLE_API_KEY:
    try:
        import streamlit as st

        GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        GOOGLE_API_KEY = None

LLM_MODEL = "gemini-3.6-flash"
EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVAL_K = 4
MAX_HISTORY_MESSAGES = 15
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", ".chroma")
