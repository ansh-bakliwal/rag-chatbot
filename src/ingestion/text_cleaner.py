import re
import unicodedata
from typing import Any, Dict


class TextCleaner:
    """
    Normalises text that comes out of PDF extraction.

    Common issues in extracted PDFs:
    - Smart quotes, ligatures, and other Unicode variants
    - Lone page numbers or "Page X of Y" lines left by headers/footers
    - Consecutive blank lines from multi-column layouts
    - Trailing whitespace on lines
    """

    # Lines that match any of these patterns are dropped.
    # Keep the list small — aggressive filtering can remove real content.
    _NOISE_LINE_PATTERNS = [
        r"^\s*\d+\s*$",                        # lone page number:  42
        r"^\s*-\s*\d+\s*-\s*$",               # dash-wrapped:  - 42 -
        r"^\s*page\s+\d+\s+of\s+\d+\s*$",     # Page 3 of 120
    ]

    def __init__(self):
        combined = "|".join(self._NOISE_LINE_PATTERNS)
        self._noise_re = re.compile(combined, re.IGNORECASE)

    def clean(self, page_data: Dict[str, Any]) -> Dict[str, Any]:
        """Return a copy of page_data with the 'text' field cleaned."""
        text = page_data["text"]
        text = self._normalize_unicode(text)
        text = self._remove_noise_lines(text)
        text = self._collapse_whitespace(text)
        page_data = dict(page_data)   # avoid mutating the original
        page_data["text"] = text
        return page_data

    def _normalize_unicode(self, text: str) -> str:
        # NFKC handles ligatures (fi, fl), smart quotes, full-width chars, etc.
        return unicodedata.normalize("NFKC", text)

    def _remove_noise_lines(self, text: str) -> str:
        lines = text.split("\n")
        filtered = [line for line in lines if not self._noise_re.match(line)]
        return "\n".join(filtered)

    def _collapse_whitespace(self, text: str) -> str:
        # reduce three or more blank lines down to one
        text = re.sub(r"\n{3,}", "\n\n", text)
        # strip trailing spaces per line
        lines = [line.rstrip() for line in text.split("\n")]
        return "\n".join(lines).strip()
