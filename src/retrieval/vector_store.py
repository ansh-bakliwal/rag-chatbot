import logging
from typing import Any, Dict, List

import numpy as np
import chromadb

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Persistent vector store backed by ChromaDB with an HNSW index.

    ChromaDB stores embeddings on disk under persist_dir so you don't
    have to re-embed every time you restart the application.
    """

    def __init__(self, persist_dir: str, collection_name: str = "rag_chunks"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"Vector store ready at '{persist_dir}'  "
            f"({self.collection.count()} chunks indexed)"
        )

    # ------------------------------------------------------------------ #
    # writing
    # ------------------------------------------------------------------ #

    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """
        Insert chunks with their pre-computed embeddings.

        IDs are deterministic so re-running ingestion on the same PDF is safe
        (ChromaDB will reject duplicate IDs without crashing).
        """
        ids = [
            f"{c['source']}__p{c['page_num']}__c{c['chunk_index']}"
            for c in chunks
        ]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {
                "source": c["source"],
                "page_num": int(c["page_num"]),
                "chunk_index": int(c["chunk_index"]),
                "token_count": int(c.get("token_count", 0)),
            }
            for c in chunks
        ]

        # ChromaDB handles batching internally but keeping batches ≤500
        # avoids memory spikes when dealing with very large PDFs
        batch_size = 500
        for i in range(0, len(ids), batch_size):
            s, e = i, i + batch_size
            try:
                self.collection.add(
                    ids=ids[s:e],
                    embeddings=embeddings[s:e].tolist(),
                    documents=documents[s:e],
                    metadatas=metadatas[s:e],
                )
            except Exception as exc:
                # duplicate IDs raise here — log and continue
                logger.warning(f"Batch insert warning (possibly duplicates): {exc}")

        logger.info(f"Stored {len(ids)} chunks")

    # ------------------------------------------------------------------ #
    # reading
    # ------------------------------------------------------------------ #

    def search(
        self, query_embedding: np.ndarray, top_k: int = 8
    ) -> List[Dict[str, Any]]:
        """Return the top-k most similar chunks with metadata and scores."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, Any]] = []
        for i in range(len(results["ids"][0])):
            # ChromaDB returns cosine distance (lower = more similar)
            # convert to similarity score so higher is better
            similarity = 1.0 - results["distances"][0][i]
            hits.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": round(similarity, 4),
                }
            )

        return hits

    def get_count(self) -> int:
        return self.collection.count()

    def list_sources(self) -> List[str]:
        """Return sorted list of unique PDF filenames in the index."""
        try:
            result = self.collection.get(include=["metadatas"])
            if not result["metadatas"]:
                return []
            return sorted(set(m["source"] for m in result["metadatas"]))
        except Exception:
            return []
