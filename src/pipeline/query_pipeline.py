import logging
import time
from typing import Any, Dict, Optional

import config
from src.embedding.embedder import Embedder
from src.retrieval.vector_store import VectorStore
from src.retrieval.reranker import Reranker
from src.generation.llm_handler import build_prompt, get_llm

logger = logging.getLogger(__name__)


class QueryPipeline:
    """
    query -> embed -> retrieve -> rerank -> generate -> answer

    Heavy objects (models, DB connection) are created once in __init__.
    Call .run(query) for each user question.
    """

    def __init__(
        self,
        llm_provider: Optional[str] = None,
        use_reranker: bool = True,
    ):
        self.embedder = Embedder(
            model_name=config.EMBEDDING_MODEL_NAME,
            batch_size=config.EMBEDDING_BATCH_SIZE,
        )
        self.vector_store = VectorStore(persist_dir=str(config.CHROMA_DIR))

        self.reranker = None
        if use_reranker:
            try:
                self.reranker = Reranker(model_name=config.RERANKER_MODEL)
            except Exception as exc:
                logger.warning(f"Could not load reranker ({exc}). Skipping reranking.")

        provider = llm_provider or config.LLM_PROVIDER
        self.llm = get_llm(
            provider=provider,
            api_key=config.GROQ_API_KEY,
            model=config.GROQ_MODEL if provider == "groq" else config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
        )

    def run(self, query: str) -> Dict[str, Any]:
        """
        Run the full RAG pipeline for a single query.

        Returns a dict with:
            query, answer, retrieved_chunks, latency_seconds
        """
        t0 = time.perf_counter()

        if self.vector_store.get_count() == 0:
            return {
                "query": query,
                "answer": (
                    "No documents have been ingested yet. "
                    "Please upload and ingest your PDFs first."
                ),
                "retrieved_chunks": [],
                "latency_seconds": 0.0,
            }

        # 1. embed the query
        query_vec = self.embedder.embed_query(query)

        # 2. vector search
        candidates = self.vector_store.search(
            query_embedding=query_vec,
            top_k=config.TOP_K_RETRIEVAL,
        )

        # 3. rerank
        if self.reranker and candidates:
            final_chunks = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=config.TOP_K_RERANK,
            )
        else:
            final_chunks = candidates[: config.TOP_K_RERANK]

        # 4. generate answer
        prompt = build_prompt(query, final_chunks)
        answer = self.llm.generate(prompt)

        elapsed = round(time.perf_counter() - t0, 2)
        logger.info(f"Query answered in {elapsed}s ({len(final_chunks)} chunks used)")

        return {
            "query": query,
            "answer": answer,
            "retrieved_chunks": final_chunks,
            "latency_seconds": elapsed,
        }
