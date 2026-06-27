import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class PDFExtractor:
    """
    Extracts text from PDF files page by page using PyMuPDF.

    For pages that contain actual text (native PDFs), it reads the text directly.
    For pages that are scanned images or have very little text, it hands off
    to the OCRHandler if one is provided.
    """

    def __init__(self, ocr_handler=None, min_chars_per_page: int = 100):
        self.ocr_handler = ocr_handler
        self.min_chars_per_page = min_chars_per_page

    def extract_from_file(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract text from every page of a single PDF.

        Returns a list of dicts, one per page:
            {
                "page_num": int,        # 1-indexed
                "text": str,
                "source": str,          # original filename
                "extraction_method": "native" | "ocr"
            }
        """
        pdf_path = Path(pdf_path)
        filename = pdf_path.name
        pages: List[Dict[str, Any]] = []

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            logger.error(f"Could not open {filename}: {exc}")
            return pages

        logger.info(f"Extracting {filename}  ({len(doc)} pages)")

        for idx in range(len(doc)):
            page = doc[idx]
            text = page.get_text("text")
            method = "native"

            # if the page returned almost no text it's probably a scanned image
            if len(text.strip()) < self.min_chars_per_page:
                if self.ocr_handler is not None and self.ocr_handler.available:
                    logger.debug(f"{filename} p{idx+1}: sparse text, falling back to OCR")
                    img_bytes = page.get_pixmap(dpi=300).tobytes("png")
                    text = self.ocr_handler.run_ocr(img_bytes)
                    method = "ocr"
                else:
                    logger.debug(
                        f"{filename} p{idx+1}: sparse text and no OCR handler available"
                    )

            pages.append(
                {
                    "page_num": idx + 1,
                    "text": text,
                    "source": filename,
                    "extraction_method": method,
                }
            )

        doc.close()
        return pages
