import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# root paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "pdfs"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
LOG_DIR = BASE_DIR / "logs"

# make sure the directories actually exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ---- embedding ----
# all-MiniLM-L6-v2 is small, fast, and free from HuggingFace
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_DIMENSION = 384

# ---- chunking ----
# 800 tokens per chunk, 100 token overlap (~12%)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# ---- retrieval ----
TOP_K_RETRIEVAL = 8    # how many chunks to pull from vector DB
TOP_K_RERANK = 4       # how many to keep after reranking

# ---- reranker ----
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ---- LLM ----
# set LLM_PROVIDER=ollama in .env to use a local model instead
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ---- PDF / OCR ----
OCR_DPI = 300
OCR_LANGUAGE = "eng"
# pages with fewer characters than this are treated as scanned / image-based
MIN_CHARS_PER_PAGE = 100
