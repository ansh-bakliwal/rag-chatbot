import logging
from typing import Any, Dict, List

import tiktoken

logger = logging.getLogger(__name__)


class TextChunker:
    """
    Splits page text into overlapping token-based chunks.

    Using tokens (rather than characters or words) keeps chunk sizes consistent
    across different kinds of text, which matters because embedding models have
    a fixed token limit.

    chunk_size   -- target number of tokens per chunk
    chunk_overlap -- number of tokens shared between consecutive chunks
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        encoding_name: str = "cl100k_base",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoder = tiktoken.get_encoding(encoding_name)

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

    def chunk_page(self, page_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Produce overlapping chunks for a single page.

        Each chunk dict carries:
            text, source, page_num, chunk_index, token_count
        """
        text = page_data["text"].strip()
        if not text:
            return []

        tokens = self.encoder.encode(text)
        chunks: List[Dict[str, Any]] = []
        start = 0

        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoder.decode(chunk_tokens).strip()

            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "source": page_data["source"],
                        "page_num": page_data["page_num"],
                        "chunk_index": len(chunks),
                        "token_count": len(chunk_tokens),
                    }
                )

            # slide forward by (chunk_size - overlap) tokens
            step = self.chunk_size - self.chunk_overlap
            start += step

        return chunks

    def chunk_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunk all pages from a single PDF."""
        all_chunks: List[Dict[str, Any]] = []
        for page in pages:
            all_chunks.extend(self.chunk_page(page))
        return all_chunks
