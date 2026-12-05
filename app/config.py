import os
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("USER_AGENT", "Mozilla/5.0 (compatible; WebChatBot/1.0)")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
LLM_MODEL = "gemini-3.6-flash"
EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETRIEVAL_K = 4
MAX_HISTORY_MESSAGES = 15
