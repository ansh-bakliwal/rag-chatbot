"""
Run this script once after installation to verify that all components
are working before you start ingesting PDFs.

    python check_setup.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

import os

PASS = "  OK"
FAIL = "  FAILED"
WARN = "  WARNING"


def check(label: str, fn):
    try:
        result = fn()
        status = WARN if result is False else PASS
        msg = "" if result is None or result is True or result is False else f"  ({result})"
        print(f"{status}  {label}{msg}")
        return status != FAIL
    except Exception as exc:
        print(f"{FAIL}  {label}  -> {exc}")
        return False


print("\n=== RAG Chatbot — Setup Check ===\n")

# --- Python version ---
check("Python >= 3.10", lambda: sys.version_info >= (3, 10))

# --- Core imports ---
check("PyMuPDF (fitz)", lambda: __import__("fitz"))
check("sentence-transformers", lambda: __import__("sentence_transformers"))
check("chromadb", lambda: __import__("chromadb"))
check("tiktoken", lambda: __import__("tiktoken"))
check("streamlit", lambda: __import__("streamlit"))
check("tqdm", lambda: __import__("tqdm"))
check("dotenv", lambda: __import__("dotenv"))

# --- Optional OCR ---
try:
    import pytesseract
    pytesseract.get_tesseract_version()
    print(f"{PASS}  Tesseract OCR")
except Exception as exc:
    print(f"{WARN}  Tesseract OCR not found  ({exc})")
    print("       Scanned PDF pages will be skipped — install Tesseract to enable OCR")

# --- Groq API key ---
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("GROQ_API_KEY", "")
if api_key and len(api_key) > 10:
    print(f"{PASS}  GROQ_API_KEY is set")
else:
    print(f"{FAIL}  GROQ_API_KEY is missing or empty")
    print("       Get a free key at https://console.groq.com and add it to your .env file")

# --- Config import ---
check("config.py", lambda: __import__("config"))

# --- Data directory ---
import config
check(
    f"data/pdfs directory exists ({config.DATA_DIR})",
    lambda: config.DATA_DIR.exists(),
)

pdf_count = len(list(config.DATA_DIR.glob("*.pdf"))) if config.DATA_DIR.exists() else 0
if pdf_count == 0:
    print(f"{WARN}  No PDFs found in {config.DATA_DIR}")
    print("       Add at least 10 PDFs (200+ pages each) before running ingestion")
else:
    print(f"{PASS}  Found {pdf_count} PDF(s) in data/pdfs/")

# --- Embedding model (quick load test) ---
print("\nTesting embedding model (first run downloads ~80 MB)...")
try:
    from src.embedding.embedder import Embedder
    emb = Embedder(model_name=config.EMBEDDING_MODEL_NAME)
    vec = emb.embed_query("test sentence")
    check(
        f"Embedding model ({config.EMBEDDING_MODEL_NAME})",
        lambda: vec.shape[0] == config.EMBEDDING_DIMENSION,
    )
except Exception as exc:
    print(f"{FAIL}  Embedding model  -> {exc}")

# --- ChromaDB ---
try:
    import chromadb
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    col = client.get_or_create_collection("setup-check")
    count = col.count()
    client.delete_collection("setup-check")
    print(f"{PASS}  ChromaDB (persistent at {config.CHROMA_DIR})")
except Exception as exc:
    print(f"{FAIL}  ChromaDB  -> {exc}")

# --- Groq API connectivity ---
if api_key and len(api_key) > 10:
    print("\nTesting Groq API connection...")
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[{"role": "user", "content": "Reply with the word OK only."}],
            max_tokens=5,
        )
        reply = resp.choices[0].message.content.strip()
        print(f"{PASS}  Groq API  (model: {config.GROQ_MODEL}, reply: '{reply}')")
    except Exception as exc:
        print(f"{FAIL}  Groq API  -> {exc}")

print("\n=== Check complete ===")
print("\nNext steps:")
print("  1. Place your PDFs in:  data/pdfs/")
print("  2. Run ingestion:       python scripts/ingest_pdfs.py")
print("  3. Launch the UI:       streamlit run ui/app.py")
print()