import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    """
    Generates dense vector embeddings using a sentence-transformers model.

    all-MiniLM-L6-v2 is a good default — it is small (80 MB), fast,
    and produces 384-dimensional vectors that work well for retrieval tasks.
    The model is downloaded from HuggingFace on first use and cached locally.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 32):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        logger.info("Embedding model ready")

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts. Returns shape (N, dim)."""
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
            normalize_embeddings=True,   # unit vectors -> cosine sim == dot product
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns shape (dim,)."""
        return self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
