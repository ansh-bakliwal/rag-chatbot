import logging
from io import BytesIO

logger = logging.getLogger(__name__)


class OCRHandler:
    """
    Thin wrapper around pytesseract for running OCR on page images.

    If Tesseract is not installed or pytesseract is not importable the handler
    marks itself as unavailable and returns empty strings silently — the rest
    of the pipeline keeps running with whatever native text was found.
    """

    def __init__(self, dpi: int = 300, lang: str = "eng"):
        self.dpi = dpi
        self.lang = lang
        self.available = self._check_tesseract()

    def _check_tesseract(self) -> bool:
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            logger.info("Tesseract is available — OCR enabled")
            return True
        except Exception as exc:
            logger.warning(
                f"Tesseract not found ({exc}). "
                "Scanned pages will be skipped. "
                "Install Tesseract to enable OCR."
            )
            return False

    def run_ocr(self, image_bytes: bytes) -> str:
        """Run OCR on raw PNG/JPEG bytes and return the extracted text."""
        if not self.available:
            return ""

        try:
            import pytesseract
            from PIL import Image

            img = Image.open(BytesIO(image_bytes))
            text = pytesseract.image_to_string(img, lang=self.lang)
            return text
        except Exception as exc:
            logger.warning(f"OCR failed on page image: {exc}")
            return ""
