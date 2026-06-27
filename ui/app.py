import sys
from pathlib import Path

# make sure the project root is on the path regardless of where streamlit is launched from
sys.path.append(str(Path(__file__).resolve().parent.parent))

import tempfile
import logging
import streamlit as st

import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


# ------------------------------------------------------------------ #
# page setup
# ------------------------------------------------------------------ #

st.set_page_config(
    page_title="RAG Chatbot",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .stChatMessage { border-radius: 8px; }
        .source-card {
            background: #f8f9fa;
            border-left: 3px solid #4c72b0;
            padding: 0.6rem 0.9rem;
            margin: 0.4rem 0;
            border-radius: 4px;
            font-size: 0.85rem;
        }
        .latency-badge {
            display: inline-block;
            background: #e8f5e9;
            color: #2e7d32;
            border-radius: 12px;
            padding: 2px 10px;
            font-size: 0.78rem;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ #
# cached resources  (loaded once, shared across reruns)
# ------------------------------------------------------------------ #

@st.cache_resource(show_spinner="Loading pipeline models...")
def load_query_pipeline():
    from src.pipeline.query_pipeline import QueryPipeline
    return QueryPipeline()


@st.cache_resource(show_spinner="Initialising ingestion pipeline...")
def load_ingestion_pipeline():
    from src.pipeline.ingestion_pipeline import IngestionPipeline
    return IngestionPipeline()


# ------------------------------------------------------------------ #
# session state defaults
# ------------------------------------------------------------------ #

if "messages" not in st.session_state:
    st.session_state.messages = []       # list of {role, content}
if "last_result" not in st.session_state:
    st.session_state.last_result = None  # most recent pipeline result


# ------------------------------------------------------------------ #
# sidebar
# ------------------------------------------------------------------ #

with st.sidebar:
    st.title("RAG Chatbot")
    st.caption("Retrieval-Augmented Generation over your PDFs")
    st.divider()

    # -- indexed documents --
    st.subheader("Indexed Documents")
    try:
        qp = load_query_pipeline()
        sources = qp.vector_store.list_sources()
        chunk_count = qp.vector_store.get_count()

        if sources:
            st.caption(f"{len(sources)} document(s)  |  {chunk_count:,} chunks total")
            for src in sources:
                st.markdown(f"- {src}")
        else:
            st.info("No documents indexed yet. Go to the Ingestion tab.")
    except Exception as e:
        st.warning(f"Could not load index info: {e}")

    st.divider()

    # -- clear chat button --
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.session_state.last_result = None
        st.rerun()


# ------------------------------------------------------------------ #
# main area — tabs
# ------------------------------------------------------------------ #

tab_chat, tab_ingest, tab_about = st.tabs(["Chat", "Ingest Documents", "About"])


# ================================================================== #
# TAB 1 — CHAT
# ================================================================== #

with tab_chat:
    st.header("Ask a question")

    if not st.session_state.messages:
        st.markdown(
            "Start a conversation below. "
            "The chatbot will answer from your indexed PDF documents "
            "and show you exactly which pages the information came from."
        )

    # render existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # chat input
    user_input = st.chat_input("Ask something about your documents...")

    if user_input:
        # show user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # run pipeline
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    qp = load_query_pipeline()
                    result = qp.run(user_input)
                    st.session_state.last_result = result

                    answer = result["answer"]
                    latency = result["latency_seconds"]
                    chunks = result["retrieved_chunks"]

                    # answer text
                    st.markdown(answer)

                    # latency badge
                    st.markdown(
                        f'<span class="latency-badge">Response time: {latency}s</span>',
                        unsafe_allow_html=True,
                    )

                    # retrieved sources
                    if chunks:
                        with st.expander(f"Retrieved sources ({len(chunks)} chunks)"):
                            for i, chunk in enumerate(chunks, start=1):
                                meta = chunk["metadata"]
                                score = chunk.get("rerank_score", chunk.get("score", 0))
                                st.markdown(
                                    f'<div class="source-card">'
                                    f"<strong>Source {i}</strong> &nbsp;|&nbsp; "
                                    f"{meta['source']}  &nbsp;|&nbsp; "
                                    f"Page {meta['page_num']}  &nbsp;|&nbsp; "
                                    f"Score: {score:.3f}"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                                st.caption(chunk["text"][:400] + "..." if len(chunk["text"]) > 400 else chunk["text"])
                                if i < len(chunks):
                                    st.divider()

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )

                except Exception as exc:
                    error_msg = f"Something went wrong: {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg}
                    )


# ================================================================== #
# TAB 2 — INGEST DOCUMENTS
# ================================================================== #

with tab_ingest:
    st.header("Ingest Documents")
    st.markdown(
        "Upload your PDF files here. The system will extract text, "
        "split it into chunks, embed each chunk, and store everything in the "
        "vector database so the chatbot can search over it."
    )

    # pipeline steps visual
    with st.expander("How the ingestion pipeline works", expanded=False):
        col_a, col_b, col_c, col_d, col_e = st.columns(5)
        col_a.metric("Step 1", "PDF Extraction", "PyMuPDF + OCR")
        col_b.metric("Step 2", "Text Cleaning", "Unicode / noise")
        col_c.metric("Step 3", "Chunking", "800 tok / 100 overlap")
        col_d.metric("Step 4", "Embedding", "all-MiniLM-L6-v2")
        col_e.metric("Step 5", "Vector DB", "ChromaDB HNSW")

    st.divider()

    uploaded_files = st.file_uploader(
        "Select PDF files",
        type="pdf",
        accept_multiple_files=True,
        help="You can select multiple files at once.",
    )

    force_reingest = st.checkbox(
        "Re-ingest files that are already indexed",
        value=False,
    )

    if uploaded_files and st.button("Start Ingestion", type="primary"):
        progress_bar = st.progress(0, text="Preparing...")
        status_area = st.empty()
        results_area = st.empty()

        with tempfile.TemporaryDirectory() as tmpdir:
            # save uploaded files to a temp directory
            saved_paths = []
            for uf in uploaded_files:
                dest = Path(tmpdir) / uf.name
                dest.write_bytes(uf.read())
                saved_paths.append(str(dest))

            total = len(saved_paths)
            ingested_names = []

            def update_progress(filename, current, total_files):
                pct = int((current / total_files) * 100)
                progress_bar.progress(pct, text=f"Processing {filename}  ({current}/{total_files})")
                ingested_names.append(filename)

            try:
                ip = load_ingestion_pipeline()
                stats = ip.run(
                    pdf_paths=saved_paths,
                    skip_existing=not force_reingest,
                    progress_callback=update_progress,
                )

                progress_bar.progress(100, text="Done")
                st.success(
                    f"Ingestion complete.  "
                    f"Processed: {stats['processed']}  |  "
                    f"Skipped: {stats['skipped']}  |  "
                    f"Failed: {stats['failed']}  |  "
                    f"Chunks added: {stats['total_chunks']:,}"
                )

                # clear the cached query pipeline so it picks up new chunks
                load_query_pipeline.clear()

            except Exception as exc:
                progress_bar.empty()
                st.error(f"Ingestion failed: {exc}")


# ================================================================== #
# TAB 3 — ABOUT
# ================================================================== #

with tab_about:
    st.header("About this project")

    st.markdown(
        """
        This is a **Retrieval-Augmented Generation (RAG) chatbot** built entirely
        on free and open-source tools.

        **How it works**

        When you ask a question, the system does four things in sequence:

        1. **Embed the query** — your question is converted to a vector using the
           same embedding model used during ingestion.
        2. **Vector search** — the query vector is compared against all stored chunk
           vectors using cosine similarity (HNSW index in ChromaDB).
        3. **Rerank** — a cross-encoder model re-scores the top candidates for
           higher relevance accuracy.
        4. **Generate** — the top chunks are passed to an LLM as context, which
           writes a grounded answer with source citations.

        **Tech stack**

        | Component | Tool |
        |-----------|------|
        | PDF extraction | PyMuPDF |
        | OCR (scanned pages) | Tesseract via pytesseract |
        | Embedding model | all-MiniLM-L6-v2 (sentence-transformers) |
        | Vector database | ChromaDB (HNSW index) |
        | Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
        | LLM | Llama 3 via Groq API (or Ollama locally) |
        | Web UI | Streamlit |

        **Latency target:** 2-5 seconds end-to-end for typical queries.

        **Source references** are included in every answer so you can verify
        which page and document each piece of information came from.
        """
    )
