import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from tqdm import tqdm

import config
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.ocr_handler import OCRHandler
from src.ingestion.text_cleaner import TextCleaner
from src.chunking.chunker import TextChunker
from src.embedding.embedder import Embedder
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    PDF -> text -> clean -> chunk -> embed -> vector DB

    All heavy objects (models, DB connection) are created once in __init__
    and reused across calls to .run().
    """

    def __init__(self):
        ocr = OCRHandler(dpi=config.OCR_DPI, lang=config.OCR_LANGUAGE)

        self.extractor = PDFExtractor(
            ocr_handler=ocr,
            min_chars_per_page=config.MIN_CHARS_PER_PAGE,
        )
        self.cleaner = TextCleaner()
        self.chunker = TextChunker(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        self.embedder = Embedder(
            model_name=config.EMBEDDING_MODEL_NAME,
            batch_size=config.EMBEDDING_BATCH_SIZE,
        )
        self.vector_store = VectorStore(persist_dir=str(config.CHROMA_DIR))

    def run(
        self,
        pdf_paths: List[str],
        skip_existing: bool = True,
        progress_callback: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, int]:
        """
        Ingest a list of PDF files.

        skip_existing  -- skip PDFs that are already in the vector store
        progress_callback -- optional fn(filename, current, total) for UI progress

        Returns a summary dict with counts for processed / skipped / failed / chunks.
        """
        existing = set(self.vector_store.list_sources()) if skip_existing else set()
        stats: Dict[str, int] = {
            "processed": 0,
            "skipped": 0,
            "failed": 0,
            "total_chunks": 0,
        }

        total = len(pdf_paths)
        for idx, pdf_path in enumerate(tqdm(pdf_paths, desc="Ingesting PDFs")):
            filename = Path(pdf_path).name

            if progress_callback:
                progress_callback(filename, idx + 1, total)

            if skip_existing and filename in existing:
                logger.info(f"Skipping {filename} (already indexed)")
                stats["skipped"] += 1
                continue

            try:
                pages = self.extractor.extract_from_file(pdf_path)
                if not pages:
                    logger.warning(f"No content extracted from {filename}")
                    stats["failed"] += 1
                    continue

                pages = [self.cleaner.clean(p) for p in pages]
                pages = [p for p in pages if p["text"].strip()]

                chunks = self.chunker.chunk_pages(pages)
                if not chunks:
                    logger.warning(f"No chunks produced for {filename}")
                    stats["failed"] += 1
                    continue

                texts = [c["text"] for c in chunks]
                embeddings = self.embedder.embed(texts)

                self.vector_store.add_chunks(chunks, embeddings)

                stats["processed"] += 1
                stats["total_chunks"] += len(chunks)
                logger.info(
                    f"Ingested {filename}: "
                    f"{len(pages)} pages, {len(chunks)} chunks"
                )

            except Exception as exc:
                logger.error(f"Failed to ingest {filename}: {exc}", exc_info=True)
                stats["failed"] += 1

        return stats
