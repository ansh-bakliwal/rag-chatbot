# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from a large private PDF corpus using a fully open-source stack. Every answer includes citations showing which document and page the information came from.

## What it does

You upload PDFs. The system indexes them. You ask questions. The chatbot searches the index, finds the most relevant passages, and uses an LLM to write a grounded answer — with source references.

```
User question
      |
      v
  Embed query  (all-MiniLM-L6-v2)
      |
      v
  Vector search  (ChromaDB HNSW)
      |
      v
  Rerank top results  (cross-encoder)
      |
      v
  Generate answer  (Llama 3 via Groq API)
      |
      v
  Answer + citations  (PDF filename + page number)
```

## Tech stack

| Layer | Tool | Cost |
|---|---|---|
| PDF extraction | PyMuPDF | Free |
| OCR (scanned pages) | Tesseract + pytesseract | Free |
| Text embedding | all-MiniLM-L6-v2 (sentence-transformers) | Free |
| Vector database | ChromaDB (HNSW index, on disk) | Free |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Free |
| LLM | Llama 3 8B via Groq API | Free tier |
| Web UI | Streamlit | Free |

## Project structure

```
rag-chatbot/
├── config.py                    # all tunable settings in one place
├── requirements.txt
├── .env.example                 # copy to .env and fill in your API key
│
├── src/
│   ├── ingestion/
│   │   ├── pdf_extractor.py     # PyMuPDF text extraction + OCR fallback
│   │   ├── ocr_handler.py       # Tesseract wrapper
│   │   └── text_cleaner.py      # Unicode normalisation, header/footer removal
│   ├── chunking/
│   │   └── chunker.py           # token-based chunking with overlap
│   ├── embedding/
│   │   └── embedder.py          # sentence-transformers embedder
│   ├── retrieval/
│   │   ├── vector_store.py      # ChromaDB read/write
│   │   └── reranker.py          # cross-encoder reranker
│   ├── generation/
│   │   └── llm_handler.py       # Groq + Ollama LLM backends
│   └── pipeline/
│       ├── ingestion_pipeline.py   # end-to-end ingestion
│       └── query_pipeline.py       # end-to-end query
│
├── ui/
│   └── app.py                   # Streamlit web interface
│
├── scripts/
│   ├── ingest_pdfs.py           # CLI ingestion tool
│   └── evaluate.py              # latency + relevance evaluation
│
└── data/
    └── pdfs/                    # put your PDFs here (gitignored)
```

---

## Setup guide (step by step)

### Step 1 — Prerequisites

You need Python 3.10 or newer. Check your version:

```bash
python --version
```

If you need Python, download it from https://www.python.org/downloads/

### Step 2 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-chatbot.git
cd rag-chatbot
```

### Step 3 — Create a virtual environment

This keeps the project's dependencies separate from your system Python.

```bash
# create the environment
python -m venv venv

# activate it (Linux / Mac)
source venv/bin/activate

# activate it (Windows Command Prompt)
venv\Scripts\activate.bat

# activate it (Windows PowerShell)
venv\Scripts\Activate.ps1
```

You should see `(venv)` in your terminal prompt after activation.

### Step 4 — Install Python dependencies

```bash
pip install -r requirements.txt
```

This will take a few minutes the first time. The sentence-transformers package
downloads model weights (~80 MB) when you first run the app.

### Step 5 — Install Tesseract (optional, for scanned PDFs)

Tesseract enables OCR on image-based or scanned PDF pages.
Skip this if all your PDFs contain selectable text.

**Ubuntu / Debian:**
```bash
sudo apt-get install tesseract-ocr
```

**Mac (Homebrew):**
```bash
brew install tesseract
```

**Windows:**
Download the installer from: https://github.com/UB-Mannheim/tesseract/wiki
Add Tesseract to your PATH during installation.

### Step 6 — Get a free Groq API key

Groq provides free, fast inference for Llama 3 models.

1. Go to https://console.groq.com
2. Sign up (free, no credit card required)
3. Click "API Keys" in the left sidebar
4. Click "Create API Key" and copy the key

### Step 7 — Configure your environment

```bash
# copy the example file
cp .env.example .env
```

Open `.env` in any text editor and paste your Groq key:

```
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_actual_key_here
GROQ_MODEL=llama3-8b-8192
```

### Step 8 — Get your PDF files

You need at least 10 PDFs, each with 200+ pages. Here are some free sources:

- **OpenStax textbooks** (free, CC-licensed): https://openstax.org
  Biology, Physics, Chemistry, Economics, etc. — all 400-800 pages.

- **arXiv PhD theses and survey papers**: https://arxiv.org
  Search for "survey" or "thesis" + your topic of interest.

- **World Bank reports**: https://openknowledge.worldbank.org

- **MIT OpenCourseWare lecture notes**: https://ocw.mit.edu
  Many courses have PDF compilations of all lecture slides.

- **Government / public domain**: search for "[topic] report filetype:pdf" on Google.

Place all your PDFs in the `data/pdfs/` directory.

### Step 9 — Ingest the PDFs

```bash
python scripts/ingest_pdfs.py
```

This processes every PDF in `data/pdfs/`, creates embeddings, and stores them in ChromaDB.
Depending on the number and size of your PDFs this can take 10–60 minutes on first run.

Subsequent runs skip already-indexed files automatically.

### Step 10 — Run the web app

```bash
streamlit run ui/app.py
```

Open the URL shown in your terminal (usually `http://localhost:8501`) in your browser.

---

## Usage

**Ingesting PDFs via the web UI:**
Go to the "Ingest Documents" tab, upload your PDFs, and click "Start Ingestion".
The progress is shown in real time.

**Asking questions:**
Go to the "Chat" tab and type your question in the input box at the bottom.
Each answer shows the response time and an expandable "Retrieved sources" section
listing the exact document name and page number for each piece of evidence.

**Ingesting via command line:**
```bash
# ingest a specific directory
python scripts/ingest_pdfs.py --dir /path/to/pdfs

# ingest specific files
python scripts/ingest_pdfs.py --files file1.pdf file2.pdf

# re-process files already in the index
python scripts/ingest_pdfs.py --force
```

**Running the evaluation script:**
```bash
python scripts/evaluate.py
```

---

## Configuration

All settings live in `config.py`. Key ones to know:

| Setting | Default | What it does |
|---|---|---|
| `CHUNK_SIZE` | 800 | Tokens per chunk |
| `CHUNK_OVERLAP` | 100 | Overlap between consecutive chunks |
| `TOP_K_RETRIEVAL` | 8 | Chunks pulled from vector DB |
| `TOP_K_RERANK` | 4 | Chunks kept after reranking |
| `GROQ_MODEL` | llama3-8b-8192 | LLM model name |
| `MIN_CHARS_PER_PAGE` | 100 | Below this, page is treated as scanned |

---

## Using Ollama instead of Groq (fully local, no internet required)

1. Install Ollama from https://ollama.com
2. Pull a model: `ollama pull mistral`
3. Update your `.env`:
   ```
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=mistral
   OLLAMA_BASE_URL=http://localhost:11434
   ```

Ollama runs the LLM on your own hardware. Latency depends on your GPU/CPU.

---

## Troubleshooting

**"GROQ_API_KEY is not set" error**
Open your `.env` file and make sure the key is there without extra spaces or quotes.

**OCR not working**
Run `tesseract --version` in your terminal. If the command is not found, Tesseract
is not installed or not in your PATH. The app still works without it — scanned pages
will just be skipped.

**Slow response times (> 5 seconds)**
- Try a smaller Groq model: `GROQ_MODEL=llama3-8b-8192` (already the fastest)
- Reduce `TOP_K_RETRIEVAL` in config.py (e.g., from 8 to 5)
- If using Ollama, a GPU is strongly recommended

**Empty answers**
The index might be empty. Run `python scripts/ingest_pdfs.py` first and check
the summary output to confirm chunks were added.

**ChromaDB errors after upgrading**
Delete `data/chroma_db/` and re-run ingestion to rebuild the index from scratch.

---

## How to upload this to GitHub

1. Create a new repository on https://github.com (click the + icon, "New repository")
2. Name it `rag-chatbot`, set it to Public, do NOT add a README (we have one)
3. In your terminal, inside the project folder:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: RAG chatbot with ChromaDB and Groq"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/rag-chatbot.git
   git push -u origin main
   ```
4. Your `.env` file is in `.gitignore` so your API key will NOT be uploaded.
