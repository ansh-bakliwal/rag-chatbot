import logging
from typing import Any, Dict, List

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Reranker:
    """
    Re-scores retrieval candidates using a cross-encoder model.

    A cross-encoder looks at the query and a candidate passage together,
    so it is much more accurate than the bi-encoder used for retrieval —
    but also slower, which is why we only apply it to the top-K results
    from the vector search rather than the full corpus.

    ms-marco-MiniLM-L-6-v2 is a lightweight model that balances
    accuracy and speed well for this task.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info(f"Loading reranker model: {model_name}")
        self.model = CrossEncoder(model_name)
        logger.info("Reranker ready")

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Score each candidate against the query and return the best top_k.

        Adds a 'rerank_score' key to each candidate dict.
        """
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)

        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = float(score)

        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
